"""실제 거리 녹음(⑨)으로 네 모델을 웹과 같은 알림 규칙으로 평가한다.

AI Hub test는 학습 데이터와 같은 녹음 사업이라 실제 거리보다 좋게 나왔을 수 있다 → 폰으로 직접 녹음한 소리로 다시 확인.
녹음 방법 · 파일 이름 · 라벨 다는 법: docs/recording-guide.md

폴더 (data/recordings/, git 제외)
    raw/<이름>.m4a|wav        폰에서 옮긴 원본
    labels/<이름>.txt          Audacity 라벨 (시작초 TAB 끝초 TAB 클래스) — 클래스: siren · horn · skip
    work/                      스크립트가 만듦 (16kHz 소리 · 조각 목록 · 점수 · 임베딩)
    eval/                      결과 (report.md · events.csv · alerts.csv)

단계 (가상환경이 달라서 3번에 나눠 실행)
    1) python src/eval_recordings.py prep       # .venv     원본 → 16kHz 모노 · 0.5초 간격 조각 목록 · 라벨 확인
    2) python src/eval_recordings.py extract    # .venv-mp  YAMNet 점수 521개 · 임베딩 1,024개 (extract_yamnet.py와 같은 방식)
    3) python src/eval_recordings.py eval       # .venv     네 모델 → 같은 알림 규칙 → 이벤트 재현율 · 오알림
    (미리 돌려 보기) python src/eval_recordings.py demo   # .venv  AI Hub test 파일을 이어 붙여 가짜 "녹음" 1개 만들기

네 모델 (웹 · Python과 같은 0.975초 입력, 0.5초마다)
    yamnet  YAMNet 그대로 (묶음 라벨 max) · 기준 = configs/classes.yaml (지금 웹 0.45 / 0.15)
    head    YAMNet + 작은 분류기 · web/models/head_v1.json (기준 · 계산 모두 파일 그대로 = 웹 H6과 같음)
    cnn     자체 CNN · data/cnn/all/cnn.pt (없으면 빠짐) · 기준 --cnn-threshold (12-01 비교 0.986 / 0.997)
    ens     앙상블 = 조각마다 (head 확률 + cnn 확률) ÷ 2 (CNN이 있을 때만) · 기준 --ens-threshold
            (12-04 ensemble_test.py 시드 42에서 val로 고른 0.84 / 0.76)

채점 (녹음은 파일 하나에 여러 소리가 섞여 있어서 '파일 단위'가 아니라 '이벤트 단위')
    - 알림 규칙: 최근 3번 중 2번 기준 이상이면 확정 · 같은 클래스 5초 재알림 금지 (eval_yamnet.py와 같음)
    - 알림 시각 = 그 조각이 끝나는 때 (start + 1.0초)
    - 이벤트를 잡음 = 같은 클래스 확정이 [라벨 시작, 라벨 끝 + 2초] 안에 있음 (판단에 1초쯤 걸림) · 늦음 = 첫 확정 − 라벨 시작
    - 오알림 = 같은 클래스 이벤트 구간에도, skip 구간에도 없는 확정 (다른 클래스 이벤트 중 울린 것도 오알림)
    - 시간당 오알림 = 오알림 수 ÷ (녹음 전체 − skip 구간) 시간
"""
import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RDIR = ROOT / "data" / "recordings"
RAW, LAB, WORK, OUT = RDIR / "raw", RDIR / "labels", RDIR / "work", RDIR / "eval"
AUDIO_EXT = {".m4a", ".wav", ".mp3", ".aac", ".flac", ".ogg", ".3gp", ".amr"}
EVENT = ("siren", "horn")          # 라벨에 쓸 수 있는 알림 클래스
SKIP = "skip"                      # 채점에서 뺄 구간 (내 목소리 · 잘 모르는 소리 · 녹음 잡음)
SR, WIN, HOP_S = 16000, 1.0, 0.5   # make_windows.py와 같은 1초 조각 · 0.5초 간격
MATCH_AFTER = 2.0                  # 라벨 끝 뒤로 2초까지 확정되면 잡은 것으로
COOLDOWN = 10                      # 5초 = 10번 (eval_yamnet.COOLDOWN과 같음)
DEFAULT_CNN_TH = ["siren=0.986", "horn=0.997"]
DEFAULT_ENS_TH = ["siren=0.84", "horn=0.76"]    # ensemble_test.py 시드 42 (head_v1 + CNN all) · val 오알림 목표


# ---------------------------------------------------------------- 공통
def read_labels(path):
    """Audacity 라벨 파일 → [(시작, 끝, 클래스)]. 빈 줄 · '\\' 로 시작하는 줄(주파수 정보)은 건너뜀"""
    rows = []
    for k, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("\\"):
            continue
        parts = re.split(r"\t+", line.strip())
        if len(parts) < 3:
            raise SystemExit(f"{path.name} {k}번째 줄: '시작<TAB>끝<TAB>클래스' 형식이 아님 → {line!r}")
        s, e, c = float(parts[0]), float(parts[1]), parts[2].strip().lower()
        if c not in EVENT + (SKIP,):
            raise SystemExit(f"{path.name} {k}번째 줄: 클래스 '{c}'는 쓸 수 없음 (siren · horn · skip)")
        if e <= s:
            raise SystemExit(f"{path.name} {k}번째 줄: 끝({e})이 시작({s})보다 같거나 빠름 — 점 라벨 말고 구간으로")
        rows.append((s, e, c))
    return rows


def name_parts(stem):
    """파일 이름 규칙 MMDD_장소_폰위치_번호 → dict (규칙과 다르면 빈 칸)"""
    p = stem.split("_")
    return dict(zip(["날짜", "장소", "폰위치", "번호"], p)) if len(p) == 4 else {}


def two_of_three(x):
    """eval_yamnet.two_of_three와 같음: 조각마다 '최근 3번 중 두 번째로 큰 점수'"""
    if len(x) == 1:
        return x.copy()
    p = np.concatenate([[-np.inf, -np.inf], x])
    return np.sort(np.stack([p[:-2], p[1:-1], p[2:]], axis=1), axis=1)[:, 1]


def alert_steps(c2, th):
    """eval_yamnet.count_alerts와 같은 규칙으로 확정된 조각 번호 목록"""
    out, last = [], -COOLDOWN
    for t in np.flatnonzero(c2 >= th):
        if t - last >= COOLDOWN:
            out.append(int(t))
            last = t
    return out


def peak(x, t_start, a, b):
    """라벨 구간 [a, b]과 겹치는 조각 중 가장 높은 점수 (놓친 이벤트가 기준에 얼마나 못 미쳤는지)"""
    m = (t_start + WIN > a) & (t_start < b)
    return round(float(x[m].max()), 4) if m.any() else np.nan


def md(df, floatfmt="{:.3f}"):
    """eval_yamnet.md_table과 같은 마크다운 표 (sklearn 없이)"""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else
                 ("-" if pd.isna(v) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_th(items):
    th = {}
    for t in items:
        c, v = t.split("=")
        th[c] = float(v)
    return th


# ---------------------------------------------------------------- 1) prep (.venv)
def load_audio(path):
    """원본 → 16kHz 모노 float32. wav · flac은 soundfile, m4a 등은 ffmpeg로 풀어서 읽음 (원래 Hz 그대로)
    리샘플은 resample_16k.py와 같은 librosa soxr_hq"""
    import io
    import shutil
    import subprocess
    import librosa
    import soundfile as sf
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        if not shutil.which("ffmpeg"):
            raise SystemExit(f"{path.name}: m4a 같은 파일은 ffmpeg가 필요함 → sudo apt install ffmpeg")
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "wav", "-acodec", "pcm_f32le", "-"],
                           capture_output=True)
        if r.returncode:
            raise SystemExit(f"{path.name}를 못 읽음: {r.stderr.decode(errors='ignore')[:300]}")
        y, sr = sf.read(io.BytesIO(r.stdout), dtype="float32", always_2d=True)
    y = y.mean(axis=1)                                   # 모노 (resample_16k.py와 같음)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return np.clip(y, -1.0, 1.0).astype(np.float32), sr


def cmd_prep(args):
    import soundfile as sf
    files = sorted(p for p in RAW.glob("*") if p.suffix.lower() in AUDIO_EXT)
    if not files:
        raise SystemExit(f"녹음 파일이 없음: {RAW.relative_to(ROOT)}/ 에 넣어 주세요 (또는 demo로 미리 돌려 보기)")
    (WORK / "audio16k").mkdir(parents=True, exist_ok=True)
    win_rows, info = [], []
    for p in files:
        lab = LAB / f"{p.stem}.txt"
        events = read_labels(lab) if lab.exists() else None
        y, sr0 = load_audio(p)
        dst = WORK / "audio16k" / f"{p.stem}.wav"
        sf.write(dst, y, SR, subtype="PCM_16")
        dur = len(y) / SR
        n = int(np.floor((dur - WIN) / HOP_S)) + 1 if dur >= WIN else 1
        rel = str(dst.relative_to(ROOT))
        win_rows += [{"file": p.stem, "path16k": rel, "start": round(k * HOP_S, 3)} for k in range(n)]
        cnt = {c: sum(1 for e in events if e[2] == c) for c in EVENT + (SKIP,)} if events is not None else {}
        info.append({"file": p.stem, "원본": p.suffix.lower()[1:], "원래 Hz": sr0, "길이(분)": round(dur / 60, 2),
                     "조각": n, "라벨": "있음" if events is not None else "없음", **cnt})
        print(f"  {p.name}: {sr0}Hz → 16kHz · {dur / 60:.1f}분 · 조각 {n}개 · "
              + (" · ".join(f"{c} {v}" for c, v in cnt.items()) if events is not None else "라벨 없음 (eval에서 빠짐)"))
    pd.DataFrame(win_rows).to_csv(WORK / "windows.csv", index=False, encoding="utf-8")
    pd.DataFrame(info).to_csv(WORK / "files.csv", index=False, encoding="utf-8-sig")
    for f in ("scores.npy", "emb.npy"):                 # 조각 목록이 바뀌었으니 예전 점수는 지움
        (WORK / f).unlink(missing_ok=True)
    print(f"저장: {WORK.relative_to(ROOT)}/ (audio16k · windows.csv {len(win_rows):,}행 · files.csv) → 다음: .venv-mp에서 extract")


# ---------------------------------------------------------------- 2) extract (.venv-mp)
def cmd_extract(args):
    import extract_yamnet as ex        # 웹과 같은 0.975초 자르기 · MediaPipe 0.10.21
    w = pd.read_csv(WORK / "windows.csv")
    ex._init_worker()
    scores, embs, names = [], [], None
    t0 = time.time()
    for path, g in w.groupby("path16k", sort=False):
        s, e, nm = ex.run_file((path, g["start"].to_numpy()))
        scores.append(s)
        embs.append(e)
        names = names or nm
        print(f"  {Path(path).name}: 조각 {len(g)}개")
    np.save(WORK / "scores.npy", np.concatenate(scores))
    np.save(WORK / "emb.npy", np.concatenate(embs))
    (WORK / "labels.json").write_text(json.dumps([names[i] for i in range(len(names))], ensure_ascii=False),
                                      encoding="utf-8")
    print(f"저장: {WORK.relative_to(ROOT)}/scores.npy · emb.npy ({time.time() - t0:.0f}초) → 다음: .venv에서 eval")


# ---------------------------------------------------------------- 3) eval (.venv)
def yamnet_scores(scores, alert):
    import yaml
    mapping = yaml.safe_load((ROOT / "configs/yamnet_map.yaml").read_text(encoding="utf-8"))["mapping"]
    classes = yaml.safe_load((ROOT / "configs/classes.yaml").read_text(encoding="utf-8"))["classes"]
    labels = json.loads((WORK / "labels.json").read_text(encoding="utf-8"))
    th = {c["id"]: c.get("threshold", 0.3) for c in classes if c["id"] in alert}
    out = {c: scores[:, [labels.index(l) for l in mapping[c]]].max(axis=1) for c in alert}
    return out, th


def head_scores(emb, path):
    h = json.loads(path.read_text(encoding="utf-8"))
    x = emb.astype(np.float64)
    for L in h["layers"]:                                    # export_head.forward()와 같은 계산
        x = x @ np.asarray(L["W"]).T + np.asarray(L["b"])
        if L["activation"] == "relu":
            x = np.maximum(x, 0)
        else:
            x = np.exp(x - x.max(axis=1, keepdims=True))
            x = x / x.sum(axis=1, keepdims=True)
    return {c: x[:, i] for i, c in enumerate(h["classes"]) if c in h["threshold"]}, h["threshold"], h["name"]


def cnn_scores(w, path):
    import soundfile as sf
    import torch
    import extract_yamnet as ex
    import train_cnn as tc
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = tc.SmallCNN(len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    tc._init_feat()
    feats = []
    for p, g in w.groupby("path16k", sort=False):
        y, _ = sf.read(ROOT / p, dtype="float32")
        feats.append(np.stack([tc.logmel(c) for c in ex.clips_of(y, g["start"].to_numpy())]))
    X = torch.from_numpy(np.concatenate(feats).astype(np.float16).astype(np.float32))   # 학습 특징처럼 float16을 거침
    p = tc.run_model(model, X, ck["mean"].float(), ck["std"].float(), "cpu")
    return {c: p[:, i] for i, c in enumerate(ck["classes"]) if c in EVENT}


def cmd_eval(args):
    w = pd.read_csv(WORK / "windows.csv")
    if not (WORK / "emb.npy").exists():
        raise SystemExit("work/emb.npy가 없음 → 먼저 .venv-mp에서 extract")
    scores, emb = np.load(WORK / "scores.npy").astype(np.float32), np.load(WORK / "emb.npy").astype(np.float32)
    if not len(w) == len(scores) == len(emb):
        raise SystemExit(f"조각 수가 다름: windows {len(w)} · scores {len(scores)} · emb {len(emb)} → prep · extract 다시")

    alert = list(EVENT)
    models = {}
    s, th = yamnet_scores(scores, alert)
    models["yamnet"] = (s, th, "YAMNet 그대로 (지금 웹)")
    s, th, hname = head_scores(emb, ROOT / args.head)
    models["head"] = (s, th, f"YAMNet + 분류기 ({hname})")
    cnn_path = ROOT / args.cnn
    if cnn_path.exists() and not args.no_cnn:
        models["cnn"] = (cnn_scores(w, cnn_path), parse_th(args.cnn_threshold), "자체 CNN")
        hs, cs = models["head"][0], models["cnn"][0]
        models["ens"] = ({c: (hs[c] + cs[c]) / 2 for c in alert}, parse_th(args.ens_threshold),
                         "앙상블 (분류기 + CNN 평균)")
    else:
        print(f"  CNN · 앙상블 빠짐: {args.cnn} 없음" if not args.no_cnn else "  CNN · 앙상블 빠짐: --no-cnn")

    labels = json.loads((WORK / "labels.json").read_text(encoding="utf-8"))
    ev_rows, al_rows, file_rows = [], [], []
    for f, g in w.groupby("file", sort=False):
        lab = LAB / f"{f}.txt"
        if not lab.exists():
            print(f"  {f}: 라벨 없음 → 빠짐")
            continue
        events = read_labels(lab)
        idx = g.index.to_numpy()
        t_start = g["start"].to_numpy()
        t_end = t_start + WIN                                               # 확정 시각 = 조각 끝
        dur = float(t_end[-1])
        skips = [(a, b) for a, b, c in events if c == SKIP]
        skip_s = sum(min(b, dur) - max(a, 0) for a, b in skips if b > 0 and a < dur)
        file_rows.append({"file": f, **name_parts(f), "분": round(dur / 60, 2), "skip 분": round(skip_s / 60, 2),
                          **{c: sum(1 for e in events if e[2] == c) for c in EVENT}})
        for m, (sc, th, _) in models.items():
            for c in alert:
                steps = alert_steps(two_of_three(sc[c][idx]), th[c])
                times = [float(t_end[k]) for k in steps]
                used = set()
                for a, b, ec in events:
                    if ec != c:
                        continue
                    hit = [k for k, t in zip(steps, times) if a <= t <= b + MATCH_AFTER]
                    used.update(hit)
                    ev_rows.append({"model": m, "file": f, "class": c, "시작": a, "끝": b, "잡음": bool(hit),
                                    "늦음(초)": round(float(t_end[hit[0]]) - a, 1) if hit else np.nan,
                                    "구간 최고 점수": peak(sc[c][idx], t_start, a, b)})
                for k, t in zip(steps, times):
                    in_skip = any(a <= t <= b + MATCH_AFTER for a, b in skips)
                    other = next((ec for a, b, ec in events if ec in EVENT and a <= t <= b + MATCH_AFTER), "")
                    kind = "맞음" if k in used else ("skip" if in_skip else "오알림")
                    top = np.argsort(scores[idx[k]])[::-1][:3]
                    al_rows.append({"model": m, "file": f, "class": c, "시각(초)": round(t, 1), "점수": round(float(sc[c][idx[k]]), 4),
                                    "판정": kind, "그때 라벨": other or "-",
                                    "YAMNet 상위": " · ".join(f"{labels[i]} {scores[idx[k], i]:.2f}" for i in top)})

    if not file_rows:
        raise SystemExit("라벨 있는 녹음이 없음 → labels/<이름>.txt 확인")
    ev_df, al_df, fl_df = pd.DataFrame(ev_rows), pd.DataFrame(al_rows), pd.DataFrame(file_rows)
    hours = (fl_df["분"].sum() - fl_df["skip 분"].sum()) / 60
    summ = []
    for m, (_, th, title) in models.items():
        e = ev_df[ev_df["model"] == m] if len(ev_df) else ev_df
        a = al_df[al_df["model"] == m] if len(al_df) else al_df
        r = {"모델": title, "기준": " / ".join(f"{th[c]:g}" for c in alert)}
        for c in alert:
            ec = e[e["class"] == c] if len(e) else e
            r[f"{c} 재현율"] = f"{ec['잡음'].mean():.3f} ({int(ec['잡음'].sum())}/{len(ec)})" if len(ec) else "-"
        r["평균 늦음(초)"] = round(float(e.loc[e["잡음"], "늦음(초)"].mean()), 1) if len(e) and e["잡음"].any() else np.nan
        n_fa = int((a["판정"] == "오알림").sum()) if len(a) else 0
        r["오알림"] = n_fa
        r["시간당 오알림"] = round(n_fa / hours, 2) if hours > 0 else np.nan
        summ.append(r)
    sm = pd.DataFrame(summ)

    OUT.mkdir(parents=True, exist_ok=True)
    ev_df.to_csv(OUT / "events.csv", index=False, encoding="utf-8-sig")
    al_df.to_csv(OUT / "alerts.csv", index=False, encoding="utf-8-sig")
    R = [f"# 실제 녹음 평가 · {date.today()}", "",
         f"- 녹음 {len(fl_df)}개 · 채점 시간 {hours:.2f}시간 (skip 빼고) · 이벤트 "
         + " · ".join(f"{c} {int(fl_df[c].sum())}개" for c in alert),
         "- 규칙: 0.5초마다 최근 0.975초 · 3번 중 2번 · 같은 클래스 5초 재알림 금지 (웹과 같음)",
         f"- 잡음 = 같은 클래스 확정이 [라벨 시작, 라벨 끝 + {MATCH_AFTER:g}초] 안에 · 오알림 = 이벤트 · skip 구간 밖의 확정",
         "- 주의: 이벤트 수가 적으면 1개 차이로 재현율이 크게 움직임 → 개수(괄호)를 같이 볼 것", "",
         "## 1. 요약", "", md(sm), "",
         "## 2. 녹음 파일", "", md(fl_df), ""]
    if len(ev_df):
        miss = ev_df[~ev_df["잡음"]]
        R += ["## 3. 놓친 이벤트", "", md(miss) if len(miss) else "없음", ""]
    if len(al_df):
        fa = al_df[al_df["판정"] == "오알림"]
        R += ["## 4. 오알림 (YAMNet 상위 라벨로 무슨 소리였는지 짐작)", "", md(fa) if len(fa) else "없음", ""]
    (OUT / "report.md").write_text("\n".join(R), encoding="utf-8")
    print("\n" + md(sm))
    print(f"\n저장: {OUT.relative_to(ROOT)}/ (report.md · events.csv · alerts.csv)")


# ---------------------------------------------------------------- demo (.venv) — 실제 녹음 전 미리 돌려 보기
def cmd_demo(args):
    """AI Hub test(한국) 파일을 배경 · 사이렌 · 경적 순서로 이어 붙여 '녹음' 1개 + 라벨을 만든다.
    결과가 test 결과와 비슷하면 스크립트가 제대로 도는 것 (실제 거리 성능은 아님)"""
    import soundfile as sf
    w = pd.read_csv(ROOT / "data/yamnet/test_windows.csv", usecols=["path16k", "class", "dataset"], low_memory=False)
    f = w[w["dataset"] == "aihub"].drop_duplicates("path16k")
    rng = np.random.default_rng(args.seed)
    pick = {c: f[f["class"] == c].sample(n, random_state=int(rng.integers(1 << 31)))["path16k"].tolist()
            for c, n in (("background", args.n * 2), ("siren", args.n), ("horn", args.n))}
    order = []
    for k in range(args.n):
        order += [("background", pick["background"][2 * k]), ("siren", pick["siren"][k]),
                  ("background", pick["background"][2 * k + 1]), ("horn", pick["horn"][k])]
    ys, labs, t = [], [], 0.0
    for c, p in order:
        y, sr = sf.read(ROOT / p, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if c != "background":
            labs.append(f"{t:.3f}\t{t + len(y) / SR:.3f}\t{c}")
        ys.append(y)
        t += len(y) / SR
    RAW.mkdir(parents=True, exist_ok=True)
    LAB.mkdir(parents=True, exist_ok=True)
    stem = f"demo_aihub-seed{args.seed}"
    sf.write(RAW / f"{stem}.wav", np.concatenate(ys), SR, subtype="PCM_16")
    (LAB / f"{stem}.txt").write_text("\n".join(labs) + "\n", encoding="utf-8")
    print(f"만듦: raw/{stem}.wav ({t / 60:.1f}분 · 배경 {args.n * 2} · 사이렌 {args.n} · 경적 {args.n}개) + labels/{stem}.txt")
    print("주의: 실제 녹음을 넣기 전에 raw/ · labels/의 demo_* 파일은 지우기 (같이 채점됨)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep", help="원본 → 16kHz · 조각 목록 (.venv)")
    sub.add_parser("extract", help="YAMNet 점수 · 임베딩 (.venv-mp)")
    e = sub.add_parser("eval", help="네 모델 평가 (.venv)")
    e.add_argument("--head", default="web/models/head_v1.json")
    e.add_argument("--cnn", default="data/cnn/all/cnn.pt")
    e.add_argument("--cnn-threshold", nargs="+", default=DEFAULT_CNN_TH, metavar="CLASS=VALUE")
    e.add_argument("--ens-threshold", nargs="+", default=DEFAULT_ENS_TH, metavar="CLASS=VALUE")
    e.add_argument("--no-cnn", action="store_true", help="CNN과 앙상블을 빼고 평가")
    d = sub.add_parser("demo", help="AI Hub test로 가짜 녹음 만들기 (.venv)")
    d.add_argument("--n", type=int, default=5, help="사이렌 · 경적 개수 (배경은 2배)")
    d.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    {"prep": cmd_prep, "extract": cmd_extract, "eval": cmd_eval, "demo": cmd_demo}[args.cmd](args)


if __name__ == "__main__":
    main()
