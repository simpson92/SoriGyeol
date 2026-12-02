"""자체 CNN(log-mel → 작은 합성곱 신경망)을 처음부터 학습해서, "YAMNet + 작은 분류기"와 같은 규칙으로 비교한다. (⑦)

입력
    data/yamnet/{train,val,test}_windows.csv   조각 목록 (extract_yamnet.py 결과와 같은 순서 → 비교가 1:1)
    data/processed/audio16k/...                16kHz 소리 (path16k)
    data/yamnet/{val,test}_scores.npy · _emb.npy · labels.json   비교용 YAMNet 그대로 · 작은 분류기
    data/yamnet/head/all/head_mlp.json         11-23 채택한 작은 분류기 (없으면 비교에서 빠짐)

1) 특징 만들기 (처음 한 번, data/cnn/features/에 저장 → 다음부터는 다시 안 만듦)
    - 조각마다 웹과 같은 0.975초(15,600샘플)를 잘라서
    - YAMNet과 같은 방식의 log-mel: 25ms 창(400) · 10ms 간격(160) · FFT 512 · mel 64개(125 ~ 7,500Hz)
      → 조각 하나 = 96프레임 × 64 mel (YAMNet 입력과 같은 크기)
2) 학습 (GPU)
    - 합성곱 블록 4개(32 → 64 → 128 → 128) + 평균 풀링 + 3클래스 · 파라미터 약 58만 개
    - 증강: 무작위 음량(±6dB) · SpecAugment(시간 · 주파수 가리기)
    - 적은 클래스에 가중치 · val 손실이 5번 연속 나아지지 않으면 멈춤 (train_head.py와 같은 방식)
3) 평가: eval_yamnet.py · train_head.py와 같은 알림 규칙 · 같은 threshold 고르는 법 · 같은 test

사용법
    python src/train_cnn.py                       # 특징 만들기(처음만) + 학습 + 평가
    python src/train_cnn.py --select-on korean    # 멈출 시점 · 기준을 한국 val로
    python src/train_cnn.py --epochs 2 --limit 20000   # 빨리 시험 (train 조각 20,000개만)
    python src/train_cnn.py --seed 1                   # 시드만 바꿔 다시 학습 (결과 폴더 끝에 _seed1, 특징은 그대로 씀)

결과 (data/cnn/<train-on>/, --select-on korean이면 <train-on>_sel-korean/, --seed를 주면 끝에 _seed<N>, --tag를 주면 그 뒤에 _<tag>)
    report.md · cnn.pt(가중치 + 정규화 값) · calibration_cnn.json(score: cnn_v1) · history.csv · files.csv
    summary.json (알림 전체 표 · AUC · 학습 정보 → seed_summary.py가 읽음)
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from datetime import date

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from tqdm import tqdm

import eval_yamnet as ev       # 알림 규칙 · 변환표 · 표 출력
import extract_yamnet as ex    # 웹과 같은 0.975초 자르기 (clips_of)
import train_head as th        # 파일 단위 평가 함수 · 작은 분류기 계산

ROOT, YDIR = ev.ROOT, ev.YDIR
CDIR = ROOT / "data" / "cnn"
FEAT = CDIR / "features"
GROUPS = ev.GROUPS
SEED = 42

SR, N_FFT, WIN_LEN, HOP, N_MELS, FMIN, FMAX = 16000, 512, 400, 160, 64, 125.0, 7500.0
N_FRAMES = 1 + (ex.CLIP - WIN_LEN) // HOP   # 96

TOP = [0.991, 0.992, 0.993, 0.994, 0.995, 0.996, 0.997, 0.998, 0.999, 0.9995, 0.9999, 0.99995, 0.99999]
GRID = np.unique(np.round(np.concatenate([np.arange(0.01, 0.995, 0.01), TOP]), 5))
GRID_FA = np.unique(np.round(np.concatenate([np.arange(0.02, 0.975, 0.02), np.arange(0.98, 0.9905, 0.002), TOP]), 5))


# ---------------------------------------------------------------- 1) log-mel 특징
_MEL = _WINDOW = None


def _init_feat():
    global _MEL, _WINDOW
    _MEL = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, htk=True).astype(np.float32)
    n = np.arange(WIN_LEN)
    _WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * n / WIN_LEN)).astype(np.float32)   # periodic hann (YAMNet과 같음)


def logmel(clip):
    """0.975초(15,600) → [96, 64] = log(mel 크기 + 0.001)"""
    frames = np.lib.stride_tricks.sliding_window_view(clip, WIN_LEN)[::HOP]       # [96, 400]
    spec = np.abs(np.fft.rfft(frames * _WINDOW, n=N_FFT)).astype(np.float32)     # [96, 257]
    return np.log(spec @ _MEL.T + 0.001)


def feat_file(job):
    path, starts = job
    y, sr = sf.read(ROOT / path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr}Hz (16kHz 파일이어야 함)")
    y = y.mean(axis=1)
    return np.stack([logmel(c) for c in ex.clips_of(y, starts)]).astype(np.float16)


def build_features(split, w, workers):
    """w(조각 목록) 순서 그대로 [N, 96, 64] float16 저장. 이미 있고 개수가 같으면 그대로 씀"""
    path, meta_path = FEAT / f"{split}_mel.npy", FEAT / f"{split}_mel.json"
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("n") == len(w) and meta.get("first") == w["path16k"].iat[0] and meta.get("last") == w["path16k"].iat[-1]:
            return np.load(path, mmap_mode="r")
    FEAT.mkdir(parents=True, exist_ok=True)
    groups, sizes = [], []
    for p, g in w.groupby("path16k", sort=False):
        groups.append((p, g["start"].to_numpy()))
        sizes.append(len(g))
    if len(groups) != w["path16k"].nunique():   # 같은 파일의 조각이 붙어 있어야 순서가 맞음
        raise SystemExit(f"{split}: 조각 목록이 파일별로 모여 있지 않음 (extract_yamnet.py 결과가 맞는지 확인)")
    offsets = np.cumsum([0] + sizes)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(w), N_FRAMES, N_MELS))
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init_feat) as pool:
        for k, m in enumerate(tqdm(pool.imap(feat_file, groups, chunksize=8), total=len(groups),
                                   unit="file", desc=f"특징 {split}")):
            out[offsets[k]:offsets[k + 1]] = m
    out.flush()
    del out
    bad = np.load(path, mmap_mode="r")
    n_inf = int(np.isinf(bad[: min(len(w), 50000)]).sum())
    meta_path.write_text(json.dumps({"n": len(w), "first": w["path16k"].iat[0], "last": w["path16k"].iat[-1],
                                     "date": str(date.today()), "minutes": round((time.time() - t0) / 60, 1),
                                     "frames": N_FRAMES, "mels": N_MELS}, ensure_ascii=False), encoding="utf-8")
    print(f"  저장: data/cnn/features/{split}_mel.npy [{len(w):,}, {N_FRAMES}, {N_MELS}] · "
          f"{(time.time() - t0) / 60:.1f}분 · inf {n_inf}개 (0이 정상)")
    return bad


# ---------------------------------------------------------------- 2) 모델 · 학습
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """[B, 1, 96, 64] → [B, 3]"""

    def __init__(self, n_cls, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def to_gpu(arr, dev, chunk=20000):
    """mmap float16 → GPU float16 (메모리를 아끼려고 나눠서 올림)"""
    out = torch.empty(arr.shape, dtype=torch.float16, device=dev)
    for i in range(0, len(arr), chunk):
        out[i:i + chunk] = torch.from_numpy(np.array(arr[i:i + chunk])).to(dev)
    return out


def augment(x, gen):
    """x: 정규화된 [B, 1, 96, 64]. 음량 ±6dB · 시간 가리기 2번(≤10프레임) · 주파수 가리기 2번(≤8 mel)"""
    B, dev = x.shape[0], x.device
    x = x + torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.69, 0.69, generator=gen)   # log 영역에서 ±ln 2 ≈ ±6dB
    t = torch.arange(N_FRAMES, device=dev).view(1, N_FRAMES)
    f = torch.arange(N_MELS, device=dev).view(1, N_MELS)
    for _ in range(2):
        w = torch.randint(0, 11, (B, 1), device=dev, generator=gen)
        s = (torch.rand(B, 1, device=dev, generator=gen) * (N_FRAMES - w)).long()
        mt = (t >= s) & (t < s + w)                              # [B, 96]
        w = torch.randint(0, 9, (B, 1), device=dev, generator=gen)
        s = (torch.rand(B, 1, device=dev, generator=gen) * (N_MELS - w)).long()
        mf = (f >= s) & (f < s + w)                              # [B, 64]
        x = x.masked_fill(mt.view(B, 1, N_FRAMES, 1) | mf.view(B, 1, 1, N_MELS), 0.0)
    return x


def run_model(model, X, mean, std, dev, batch=1024):
    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", enabled=(dev == "cuda")):
        for i in range(0, len(X), batch):
            x = ((X[i:i + batch].float() - mean) / std).unsqueeze(1)
            out.append(torch.softmax(model(x).float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def train(Xtr, ytr, Xva, yva, n_cls, args, dev):
    seed = getattr(args, "seed_value", SEED)
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    idx = torch.randperm(len(Xtr), device=dev)[:20000]
    sample = Xtr[idx].float()
    mean = sample.mean(dim=(0, 1)).view(1, 1, N_MELS)          # mel마다 평균 · 표준편차
    std = sample.std(dim=(0, 1)).view(1, 1, N_MELS) + 1e-5
    counts = torch.bincount(ytr, minlength=n_cls).float()
    lossf = nn.CrossEntropyLoss(weight=counts.sum() / (n_cls * counts))
    model = SmallCNN(n_cls).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  모델 파라미터 {n_params:,}개 · train {len(Xtr):,}조각 · val(멈출 시점용) {len(Xva):,}조각")

    best, best_state, best_ep, wait, hist = float("inf"), None, 0, 0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), device=dev, generator=gen)
        tot = 0.0
        for i in range(0, len(Xtr), args.batch):
            b = perm[i:i + args.batch]
            x = ((Xtr[b].float() - mean) / std).unsqueeze(1)
            if not args.no_augment:
                x = augment(x, gen)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(dev == "cuda")):
                loss = lossf(model(x).float(), ytr[b])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(b)
        model.eval()
        vl, n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", enabled=(dev == "cuda")):
            for i in range(0, len(Xva), 2048):
                x = ((Xva[i:i + 2048].float() - mean) / std).unsqueeze(1)
                vl += lossf(model(x).float(), yva[i:i + 2048]).item() * len(x)
                n += len(x)
        vl /= n
        sched.step(vl)
        lr = opt.param_groups[0]["lr"]
        hist.append({"epoch": ep, "train_loss": tot / len(Xtr), "val_loss": vl, "lr": lr,
                     "seconds": round(time.time() - t0, 1)})
        print(f"  epoch {ep:2d} · train 손실 {tot / len(Xtr):.4f} · val 손실 {vl:.4f} · lr {lr:.1e} · "
              f"{time.time() - t0:.0f}초")
        if vl < best - 1e-4:
            best, best_ep, wait = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state)
    info = {"best_epoch": best_ep, "epochs_run": ep, "val_loss": best, "params": n_params,
            "class_weight": [round(float(x), 3) for x in counts.sum() / (n_cls * counts)]}
    return model, mean, std, hist, info


# ---------------------------------------------------------------- 3) 평가
def pick(f, series, c, key, target, max_fa, ds):
    rec = [(t, th.recall(f, c, key, t, ds)) for t in GRID]
    ok = [t for t, r in rec if r >= target]
    t_rec = max(ok) if ok else max(rec, key=lambda z: (z[1], z[0]))[0]
    for t in GRID_FA:
        if th.fa_per_hour(f, series, {key: t}, ds) <= max_fa:
            return (float(t_rec), bool(ok)), (float(t), True)
    return (float(t_rec), bool(ok)), (float(GRID_FA[-1]), False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-on", choices=["all", "korean", "overseas"], default="all")
    ap.add_argument("--select-on", choices=["all", "korean"], default="all")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="train 조각을 앞에서 섞어 N개만 (시험용)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--target-recall", type=float, default=0.90)
    ap.add_argument("--max-fa", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None,
                    help="시드 (안 주면 42 · 원래 폴더). 주면 결과 폴더 끝에 _seed<N>")
    ap.add_argument("--tag", default="", help="결과 폴더 끝에 붙일 꼬리표 (예: lr3e-4) → 같은 시드 결과를 덮어쓰지 않음")
    args = ap.parse_args()
    args.seed_value = SEED if args.seed is None else args.seed

    sel = args.select_on
    out = CDIR / ((args.train_on if sel == "all" else f"{args.train_on}_sel-{sel}")
                  + ("" if args.seed is None else f"_seed{args.seed}") + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    np.random.seed(args.seed_value)
    names, alert, web_th = th.load_classes()
    print(f"클래스 {names} · 알림 대상 {alert} · 학습 데이터 {args.train_on} · 고르는 val {sel} · "
          f"시드 {args.seed_value} · 장치 {dev}")

    # 조각 목록 (extract_yamnet.py가 저장한 순서 그대로) + 특징
    win, feats = {}, {}
    for sp in ("train", "val", "test"):
        w = pd.read_csv(YDIR / f"{sp}_windows.csv", low_memory=False)
        feats[sp] = build_features(sp, w, args.workers)
        win[sp] = w
    for sp in ("train", "val", "test"):
        print(f"[{sp}] 조각 {len(win[sp]):,}개 · 특징 {tuple(feats[sp].shape)}")

    cls_id = {c: i for i, c in enumerate(names)}
    wtr = win["train"]
    m = (wtr["class"].isin(names) & wtr["keep"].astype(bool) & wtr["dataset"].isin(GROUPS[args.train_on])).to_numpy()
    tr_idx = np.flatnonzero(m)
    if args.limit:
        tr_idx = np.sort(np.random.default_rng(args.seed_value).permutation(tr_idx)[: args.limit])
    Xtr = to_gpu(feats["train"][tr_idx] if len(tr_idx) < len(wtr) else feats["train"], dev)
    ytr = torch.from_numpy(np.array(wtr["class"].iloc[tr_idx].map(cls_id), dtype=np.int64)).to(dev)

    wva = win["val"]
    mv = (wva["class"].isin(names) & wva["keep"].astype(bool) & wva["dataset"].isin(GROUPS[sel])).to_numpy()
    va_idx = np.flatnonzero(mv)
    Xva_all = to_gpu(feats["val"], dev)
    Xva = Xva_all[torch.from_numpy(va_idx).to(dev)]
    yva = torch.from_numpy(np.array(wva["class"].iloc[va_idx].map(cls_id), dtype=np.int64)).to(dev)

    # 학습
    t0 = time.time()
    model, mean, std, hist, info = train(Xtr, ytr, Xva, yva, len(names), args, dev)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    del Xtr, Xva
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False, encoding="utf-8-sig")
    torch.save({"state_dict": model.state_dict(), "mean": mean.cpu(), "std": std.cpu(), "classes": names,
                "frontend": {"sr": SR, "clip": ex.CLIP, "win": WIN_LEN, "hop": HOP, "n_fft": N_FFT,
                             "n_mels": N_MELS, "fmin": FMIN, "fmax": FMAX, "log_offset": 0.001, "htk": True},
                "info": info, "train_on": args.train_on, "select_on": sel}, out / "cnn.pt")

    # 예측 (val · test 모든 조각) + 비교 점수 붙이기
    probs = {"val": run_model(model, Xva_all, mean, std, dev)}
    del Xva_all
    probs["test"] = run_model(model, to_gpu(feats["test"], dev), mean, std, dev)

    _, mapping = ev.load_config()
    labels = json.loads((YDIR / "labels.json").read_text(encoding="utf-8"))
    idx = ev.label_index(mapping, alert, labels)
    head_path = YDIR / "head" / "all" / "head_mlp.json"
    head = json.loads(head_path.read_text(encoding="utf-8")) if head_path.exists() else None
    if head is None:
        print("  (data/yamnet/head/all/head_mlp.json 없음 → 작은 분류기는 비교에서 뺌)")
    srcs = ["yamnet"] + (["head"] if head else []) + ["cnn"]

    data = {}
    for sp in ("val", "test"):
        base, _ = ev.load_split(sp, idx)                     # 같은 windows.csv 순서
        keep_rows = base["class"].isin(names).to_numpy()
        w = base[keep_rows].reset_index(drop=True)
        for c in alert:
            w[f"yamnet_{c}"] = w[f"{c}_max"]
            w[f"cnn_{c}"] = probs[sp][keep_rows, names.index(c)]
        if head:
            e = np.load(YDIR / f"{sp}_emb.npy")[keep_rows]
            p = np.concatenate([th.forward_np(head["layers"], e[i:i + 20000]) for i in range(0, len(e), 20000)])
            for c in alert:
                w[f"head_{c}"] = p[:, head["classes"].index(c)]
        data[sp] = w

    cols = {f"{s}_{c}": f"{s}_{c}" for s in srcs for c in alert}
    files, series = {}, {}
    for sp in ("val", "test"):
        files[sp], series[sp] = th.file_series(data[sp], cols)
    pd.concat([f.assign(split=sp) for sp, f in files.items()]).to_csv(out / "files.csv", index=False,
                                                                       encoding="utf-8-sig")

    settings, reached = [("yamnet", "지금 웹 (classes.yaml)", dict(web_th))], {}
    for s in srcs:
        rec_th, fa_th, ok_r, ok_f = {}, {}, [], []
        for c in alert:
            (rec_th[c], a), (fa_th[c], b) = pick(files["val"], series["val"], c, f"{s}_{c}",
                                                 args.target_recall, args.max_fa, GROUPS[sel])
            ok_r.append(a)
            ok_f.append(b)
        settings += [(s, "재현율 목표", rec_th), (s, "오알림 목표", fa_th)]
        reached[(s, "재현율 목표")] = " / ".join("예" if x else "아니오" for x in ok_r)
        reached[(s, "오알림 목표")] = " / ".join("예" if x else "아니오" for x in ok_f)

    rows = []
    for s, how, ths in settings:
        r = {"모델": s, "기준": how, "threshold": " / ".join(f"{ths[c]:g}" for c in alert),
             "목표 도달": reached.get((s, how), "-")}
        for c in alert:
            r[f"{c} 재현율 val·{sel}"] = th.recall(files["val"], c, f"{s}_{c}", ths[c], GROUPS[sel])
        for c in alert:
            r[f"{c} 재현율 test·korean"] = th.recall(files["test"], c, f"{s}_{c}", ths[c], GROUPS["korean"])
        for c in alert:
            r[f"{c} 재현율 test·overseas"] = th.recall(files["test"], c, f"{s}_{c}", ths[c], GROUPS["overseas"])
        kk = {f"{s}_{c}": ths[c] for c in alert}
        r[f"시간당 오알림 val·{sel}"] = th.fa_per_hour(files["val"], series["val"], kk, GROUPS[sel])
        r["시간당 오알림 test·korean"] = th.fa_per_hour(files["test"], series["test"], kk, GROUPS["korean"])
        rows.append(r)
    table = pd.DataFrame(rows)

    wt = data["test"]
    auc_rows = []
    for g in ("korean", "overseas"):
        k = wt[wt["keep"].astype(bool) & wt["dataset"].isin(GROUPS[g])]
        for c in alert:
            y = (k["class"] == c).to_numpy()
            r = {"묶음": g, "class": c}
            for s in srcs:
                r[s] = roc_auc_score(y, k[f"{s}_{c}"]) if 0 < y.sum() < len(y) else np.nan
            auc_rows.append(r)

    fa_th = {s: next(t for s2, how, t in settings if s2 == s and how == "오알림 목표") for s in srcs}
    ft = files["test"]
    sub_rows = []
    for c in alert:
        for (ds, ol), g in ft[ft["class"] == c].groupby(["dataset", "orig_label"]):
            r = {"class": c, "dataset": ds, "소분류": ol, "파일": len(g),
                 "yamnet 지금 웹": float((g[f"yamnet_{c}"] >= web_th[c]).mean())}
            for s in srcs:
                r[f"{s} 오알림 목표"] = float((g[f"{s}_{c}"] >= fa_th[s][c]).mean())
            sub_rows.append(r)

    # 변환표 (score: cnn_v1)
    kvw = data["val"][data["val"]["keep"].astype(bool) & data["val"]["dataset"].isin(GROUPS[sel])]
    ktw = wt[wt["keep"].astype(bool) & wt["dataset"].isin(GROUPS["korean"])]
    cal = {"version": 1, "score": "cnn_v1", "method": "isotonic",
           "eval": {"set": "val" if sel == "all" else f"val_{sel}", "n": int(kvw["path16k"].nunique()),
                    "date": str(date.today())}, "levels": ev.LEVELS, "classes": {}}
    cal_rows = []
    for c in alert:
        _, pts = ev.iso_points(kvw[f"cnn_{c}"].to_numpy(), (kvw["class"] == c).to_numpy().astype(float))
        cal["classes"][c] = pts
        x, y = ktw[f"cnn_{c}"].to_numpy(), (ktw["class"] == c).to_numpy().astype(float)
        p = np.interp(x, pts["x"], pts["y"])
        cal_rows.append({"class": c, "점 개수": len(pts["x"]), "ECE 그대로": ev.ece(x, y), "ECE 변환 후": ev.ece(p, y),
                         "Brier 그대로": np.mean((x - y) ** 2), "Brier 변환 후": np.mean((p - y) ** 2)})
    (out / "calibration_cnn.json").write_text(json.dumps(cal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 보고서
    R = [f"# 자체 CNN 학습 · 평가 (cnn_v1) · {date.today()}", "",
         f"- 학습 데이터: **{args.train_on}** (train keep 조각 {len(tr_idx):,}개) · 고르는 val: **{sel}**",
         f"- 입력: 웹과 같은 0.975초 → log-mel {N_FRAMES}프레임 × {N_MELS} mel (25ms 창 · 10ms 간격 · {FMIN:g} ~ {FMAX:g}Hz, YAMNet과 같은 방식)",
         f"- 모델: 합성곱 블록 4개(32 → 64 → 128 → 128) + 평균 풀링 · 파라미터 {info['params']:,}개 · "
         f"증강 {'없음' if args.no_augment else '음량 ±6dB · SpecAugment'}",
         "- 평가 규칙 · threshold 고르는 법: eval_yamnet.py · train_head.py와 같음 (val로 고르고 test로 보고)",
         "- 비교: `yamnet` = YAMNet 그대로(max) · `head` = YAMNet 임베딩 + 작은 분류기(11-23 채택 mlp) · `cnn` = 이번 모델", "",
         "## 1. 학습", "",
         f"- best epoch {info['best_epoch']} / {info['epochs_run']} · val 손실 {info['val_loss']:.4f} · "
         f"{info['minutes']}분 · 클래스 가중치 {' · '.join(map(str, info['class_weight']))}", "",
         "## 2. 알림 전체 (클래스 기준을 같이 적용)", "", ev.md_table(table), "",
         "## 3. 조각 단위 구분력 (test keep 조각, AUC)", "", ev.md_table(pd.DataFrame(auc_rows)), "",
         "## 4. test 소분류별 재현율 (오알림 목표)", "", ev.md_table(pd.DataFrame(sub_rows)), "",
         "## 5. 점수 → 확률 변환표 (score: cnn_v1, test 한국 keep 조각)", "",
         ev.md_table(pd.DataFrame(cal_rows), "{:.4f}"), ""]
    (out / "report.md").write_text("\n".join(R), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({
        "script": "train_cnn", "date": str(date.today()), "seed": args.seed_value, "train_on": args.train_on,
        "select_on": sel, "tag": args.tag, "lr": args.lr, "table": table.to_dict("records"), "auc": auc_rows,
        "info": info}, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")

    show = table[["모델", "기준", "threshold", "목표 도달"] + [f"{c} 재현율 test·korean" for c in alert]
                 + ["시간당 오알림 test·korean"]]
    print("\n" + ev.md_table(show))
    print(f"\n저장: {out.relative_to(ROOT)}/ (report.md · cnn.pt · calibration_cnn.json · history.csv · files.csv)")


if __name__ == "__main__":
    main()
