"""소음 섞기 실험 (SNR별 성능): 한국 test의 사이렌 · 경적 파일에 배경 소음을 더 크게 섞어, 시끄러워질수록 세 모델이 얼마나 버티는지 본다.

왜: AI Hub test는 학습 데이터와 같은 녹음 사업이라 실제 거리보다 조용하고 깔끔할 수 있음
    → 실제 녹음 전에, 소음이 커지면 어느 모델(YAMNet 그대로 · 분류기 · CNN)이 덜 떨어지는지 미리 확인

섞는 법 (같은 결과가 나오게 고정)
    - 대상: 한국 test(AI Hub Validation)의 사이렌 · 경적 파일 전부 (16kHz, data/yamnet/test_windows.csv와 같은 조각)
    - 소음: 한국 test의 배경 파일 (교통 소리 6종) — 대상 파일마다 1개를 고정 시드로 골라, 짧으면 이어 붙이고 시작 위치도 고정
    - SNR = 10 · log10(원래 파일 세기 ÷ 섞은 소음 세기). 원래 파일에 이미 있던 소음은 그대로 둔 채 '더하는' 소음의 크기
      20dB = 소음이 원래 소리의 1/100 세기 (약간) · 10dB = 1/10 · 5dB ≈ 1/3 · 0dB = 같은 세기 (아주 시끄러움)
    - 합친 뒤 1을 넘으면 전체를 줄임 (비율은 그대로)
    - '원본' = 섞지 않은 파일 → 기존 test 결과와 같아야 함 (스크립트 확인용)
    - 기본(--set target)은 사이렌 · 경적 파일에만 섞어 재현율을 봄
    - --set background: 배경 파일(5.77시간)에 다른 배경 파일을 섞어 시끄러울 때의 시간당 오알림을 봄 (자기 자신은 안 고름)

단계 (가상환경이 달라서 2번)
    1) python src/snr_test.py extract     # .venv-mp  섞기 → YAMNet 점수 · 임베딩 (SNR마다)
    2) python src/snr_test.py eval        # .venv     세 모델 → 웹과 같은 알림 규칙 → 파일 단위 재현율 · 그래프
    오알림: 위 두 줄에 --set background (결과 파일 이름 앞에 bg_)

결과 (data/snr/, git 제외): plan.csv(파일마다 고른 소음) · <level>_scores.npy · <level>_emb.npy · windows.csv
    report.md · recall.csv · snr_recall.png
    --set background면 같은 이름 앞에 bg_ (bg_report.md · bg_fa.csv · bg_snr_fa.png)
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
YDIR = ROOT / "data" / "yamnet"
OUT = ROOT / "data" / "snr"
SR = 16000
KOREAN = ["aihub"]
TARGETS = ("siren", "horn")
DEFAULT_LEVELS = ["orig", "20", "10", "5", "0"]
DEFAULT_CNN_TH = ["siren=0.986", "horn=0.997"]
SEED = 42


# ---------------------------------------------------------------- 공통 (.venv-mp · .venv 둘 다에서 씀: numpy · pandas · soundfile만)
def P(kind, name):
    """결과 파일 경로: --set background면 이름 앞에 bg_ (labels.json은 같이 씀)"""
    return OUT / (name if kind == "target" or name == "labels.json" else f"bg_{name}")


def load_targets(kind="target"):
    """한국 test 조각 (파일마다 정렬): target = 사이렌 · 경적, background = 배경"""
    w = pd.read_csv(YDIR / "test_windows.csv", low_memory=False)
    cls = list(TARGETS) if kind == "target" else ["background"]
    w = w[w["dataset"].isin(KOREAN) & w["class"].isin(cls)]
    return w.sort_values(["path16k", "start"], kind="stable").reset_index(drop=True)


def make_plan(w):
    """대상 파일마다 소음 파일 · 시작 위치를 고정 시드로 고름 → plan.csv (배경 파일이면 자기 자신은 안 고름)"""
    t = pd.read_csv(YDIR / "test_windows.csv", usecols=["path16k", "class", "dataset"], low_memory=False)
    noise = sorted(t.loc[t["dataset"].isin(KOREAN) & (t["class"] == "background"), "path16k"].unique())
    rng = np.random.default_rng(SEED)
    rows = []
    for path in w["path16k"].unique():
        for _ in range(20):                                 # 자기 자신 · 거의 무음인 배경은 건너뜀
            n = noise[int(rng.integers(len(noise)))]
            if n == path:
                continue
            y, _ = sf.read(ROOT / n, dtype="float32", always_2d=True)
            if float(np.mean(y.mean(axis=1) ** 2)) > 1e-8:
                break
        rows.append({"path16k": path, "noise": n, "offset": int(rng.integers(len(y)))})
    return pd.DataFrame(rows)


def mixed(path, noise, offset, level):
    """대상 파일 + 소음 (level = 'orig' 또는 SNR dB 문자열) → 16kHz 모노 float32"""
    y, sr = sf.read(ROOT / path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if level == "orig":
        return y
    n, _ = sf.read(ROOT / noise, dtype="float32", always_2d=True)
    n = n.mean(axis=1)
    reps = int(np.ceil((offset + len(y)) / len(n))) + 1
    n = np.tile(n, reps)[offset: offset + len(y)]           # 짧으면 이어 붙임 · 고정 위치에서
    py, pn = float(np.mean(y ** 2)), float(np.mean(n ** 2))
    if pn <= 0 or py <= 0:
        return y
    g = np.sqrt(py / (pn * 10 ** (float(level) / 10)))
    out = y + g * n
    m = float(np.abs(out).max())
    return (out / m * 0.99 if m > 1.0 else out).astype(np.float32)


# ---------------------------------------------------------------- 1) extract (.venv-mp)
def _extract_job(job):
    import extract_yamnet as ex
    from mediapipe.tasks.python.components.containers.audio_data import AudioData
    path, noise, offset, level, starts = job
    y = mixed(path, noise, offset, level)
    scores = np.zeros((len(starts), ex.N_LABELS), np.float16)
    embs = np.zeros((len(starts), ex.N_EMB), np.float16)
    names = None
    for i, c in enumerate(ex.clips_of(y, starts)):
        data = AudioData.create_from_array(c, SR)
        cats = ex._clf.classify(data)[0].classifications[0].categories
        for cat in cats:
            scores[i, cat.index] = cat.score
        if names is None:
            names = {cat.index: cat.category_name for cat in cats}
        embs[i] = ex._emb.embed(data)[0].embeddings[0].embedding
    return scores, embs, names


def cmd_extract(args):
    import extract_yamnet as ex
    from tqdm import tqdm
    OUT.mkdir(parents=True, exist_ok=True)
    kind = args.set
    w = load_targets(kind)
    if args.limit_files:
        w = w[w["path16k"].isin(w["path16k"].drop_duplicates().head(args.limit_files))].reset_index(drop=True)
    plan = make_plan(w)
    plan.to_csv(P(kind, "plan.csv"), index=False, encoding="utf-8")
    w.to_csv(P(kind, "windows.csv"), index=False, encoding="utf-8")
    pl = plan.set_index("path16k")
    groups = [(p, g["start"].to_numpy()) for p, g in w.groupby("path16k", sort=False)]
    what = "사이렌 · 경적" if kind == "target" else "배경"
    print(f"대상: 한국 test {what} 파일 {len(groups):,}개 · 조각 {len(w):,}개 · 소음 = 한국 test 배경 · "
          f"작업 프로세스 {args.workers}개")
    offsets = np.cumsum([0] + [len(s) for _, s in groups])
    for level in args.levels:
        t0 = time.time()
        jobs = [(p, pl.at[p, "noise"], int(pl.at[p, "offset"]), level, s) for p, s in groups]
        scores = np.zeros((len(w), ex.N_LABELS), np.float16)
        embs = np.zeros((len(w), ex.N_EMB), np.float16)
        names = None
        with mp.get_context("spawn").Pool(args.workers, initializer=ex._init_worker) as pool:
            for k, (s, e, nm) in enumerate(tqdm(pool.imap(_extract_job, jobs, chunksize=4), total=len(jobs),
                                                desc=f"SNR {level}")):
                scores[offsets[k]:offsets[k + 1]] = s
                embs[offsets[k]:offsets[k + 1]] = e
                names = names or nm
        np.save(P(kind, f"{level}_scores.npy"), scores)
        np.save(P(kind, f"{level}_emb.npy"), embs)
        (OUT / "labels.json").write_text(json.dumps([names[i] for i in range(len(names))], ensure_ascii=False),
                                         encoding="utf-8")
        print(f"  SNR {level}: 저장 ({time.time() - t0:.0f}초)")
    print("→ 다음: .venv에서 python src/snr_test.py eval" + (" --set background" if kind != "target" else ""))


# ---------------------------------------------------------------- 2) eval (.venv)
def _cnn_job(job):
    import extract_yamnet as ex
    import train_cnn as tc
    path, noise, offset, level, starts = job
    y = mixed(path, noise, offset, level)
    return np.stack([tc.logmel(c) for c in ex.clips_of(y, starts)]).astype(np.float16)


def two_of_three(x):
    if len(x) == 1:
        return x.copy()
    p = np.concatenate([[-np.inf, -np.inf], x])
    return np.sort(np.stack([p[:-2], p[1:-1], p[2:]], axis=1), axis=1)[:, 1]


def file_peaks(w, sc):
    """파일마다 '최근 3번 중 2번째로 큰 값'의 최댓값 = 확정 점수 (train_head.file_series와 같음)"""
    out = {}
    for path, g in w.groupby("path16k", sort=False):
        out[path] = float(two_of_three(sc[g.index.to_numpy()]).max())
    return pd.Series(out)


def cmd_eval(args):
    import yaml
    kind = args.set
    w = pd.read_csv(P(kind, "windows.csv"), low_memory=False)
    plan = pd.read_csv(P(kind, "plan.csv")).set_index("path16k")
    labels = json.loads((OUT / "labels.json").read_text(encoding="utf-8"))
    mapping = yaml.safe_load((ROOT / "configs/yamnet_map.yaml").read_text(encoding="utf-8"))["mapping"]
    classes = yaml.safe_load((ROOT / "configs/classes.yaml").read_text(encoding="utf-8"))["classes"]
    th_y = {c["id"]: c.get("threshold", 0.3) for c in classes if c["id"] in TARGETS}
    head = json.loads((ROOT / args.head).read_text(encoding="utf-8"))
    cnn_th = {t.split("=")[0]: float(t.split("=")[1]) for t in args.cnn_threshold}
    cnn_path = ROOT / args.cnn
    use_cnn = cnn_path.exists() and not args.no_cnn

    if use_cnn:
        import torch
        import train_cnn as tc
        ck = torch.load(cnn_path, map_location="cpu", weights_only=False)
        model = tc.SmallCNN(len(ck["classes"]))
        model.load_state_dict(ck["state_dict"])
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(dev).eval()

    files = w.drop_duplicates("path16k")[["path16k", "class"] + (["orig_label"] if "orig_label" in w else [])]
    files = files.set_index("path16k")
    groups = [(p, g["start"].to_numpy()) for p, g in w.groupby("path16k", sort=False)]
    rows = []
    for level in args.levels:
        if not P(kind, f"{level}_emb.npy").exists():
            print(f"  SNR {level}: 점수 없음 → 건너뜀 (.venv-mp에서 extract)")
            continue
        sc = np.load(P(kind, f"{level}_scores.npy")).astype(np.float32)
        em = np.load(P(kind, f"{level}_emb.npy")).astype(np.float64)
        prob = {}
        prob["yamnet"] = ({c: sc[:, [labels.index(l) for l in mapping[c]]].max(axis=1) for c in TARGETS}, th_y)
        x = em
        for L in head["layers"]:
            x = x @ np.asarray(L["W"]).T + np.asarray(L["b"])
            x = np.maximum(x, 0) if L["activation"] == "relu" else np.exp(x - x.max(axis=1, keepdims=True))
        x = x / x.sum(axis=1, keepdims=True)
        prob["head"] = ({c: x[:, head["classes"].index(c)] for c in TARGETS}, head["threshold"])
        if use_cnn:
            t0 = time.time()
            jobs = [(p, plan.at[p, "noise"], int(plan.at[p, "offset"]), level, s) for p, s in groups]
            with mp.get_context("spawn").Pool(args.workers, initializer=tc._init_feat) as pool:
                X = np.concatenate(pool.map(_cnn_job, jobs, chunksize=8))
            X = torch.from_numpy(X).to(dev)                     # run_model은 입력이 모델과 같은 장치에 있다고 봄
            p = tc.run_model(model, X, ck["mean"].float().to(dev), ck["std"].float().to(dev), dev)
            prob["cnn"] = ({c: p[:, ck["classes"].index(c)] for c in TARGETS}, cnn_th)
            print(f"  SNR {level}: CNN 특징 · 계산 {time.time() - t0:.0f}초")
        if kind == "background":
            hours = sum((len(g) - 1) * 0.5 + 1.0 for _, g in w.groupby("path16k", sort=False)) / 3600
            for m, (s, th) in prob.items():
                n = {c: sum(alert_count(two_of_three(s[c][g.index.to_numpy()]), th[c])
                            for _, g in w.groupby("path16k", sort=False)) for c in TARGETS}
                rows.append({"SNR": level, "model": m, "사이렌 오알림": n["siren"], "경적 오알림": n["horn"],
                             "합계": n["siren"] + n["horn"], "시간": round(hours, 2),
                             "시간당 오알림": (n["siren"] + n["horn"]) / hours})
            continue
        for m, (s, th) in prob.items():
            for c in TARGETS:
                pk = file_peaks(w, s[c])
                f = files[files["class"] == c]
                hit = pk.reindex(f.index) >= th[c]
                rows.append({"SNR": level, "model": m, "class": c, "group": "전체",
                             "재현율": float(hit.mean()), "잡음": int(hit.sum()), "파일": len(f)})
                if "orig_label" in f:
                    for ol, idx in f.groupby("orig_label").groups.items():
                        h = hit.reindex(idx)
                        rows.append({"SNR": level, "model": m, "class": c, "group": str(ol),
                                     "재현율": float(h.mean()), "잡음": int(h.sum()), "파일": len(idx)})
    if not rows:
        raise SystemExit("결과가 없음 → 먼저 extract")
    if kind == "background":
        return report_background(pd.DataFrame(rows), args.levels, cnn_th)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "recall.csv", index=False, encoding="utf-8-sig")

    names = {"yamnet": "YAMNet 그대로", "head": "분류기 head_v1", "cnn": "자체 CNN"}
    order = [l for l in args.levels if l in set(df["SNR"])]
    main = df[df["group"] == "전체"].pivot_table(index=["class", "model"], columns="SNR", values="재현율")[order]
    main = main.reset_index()
    main["model"] = main["model"].map(names)
    main.columns = ["클래스", "모델"] + [("원본" if l == "orig" else f"{l}dB") for l in order]
    sub = None
    if (df["group"] != "전체").any():
        sub = df[df["group"] != "전체"].pivot_table(index=["class", "group", "model"], columns="SNR",
                                                    values="재현율")[order].reset_index()
        sub["model"] = sub["model"].map(names)
        sub.columns = ["클래스", "소분류", "모델"] + [("원본" if l == "orig" else f"{l}dB") for l in order]

    def md(t):
        lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
        for _, r in t.iterrows():
            lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    _plot(df, order, names)
    n_f = df[(df["group"] == "전체") & (df["SNR"] == order[0]) & (df["model"] == "head")].set_index("class")["파일"]
    R = ["# 소음 섞기 실험 (SNR별 재현율)", "",
         f"- 대상: 한국 test 사이렌 {n_f.get('siren', 0)} · 경적 {n_f.get('horn', 0)}파일 · 섞은 소음: 한국 test 배경 (파일마다 고정)",
         "- SNR = 원래 파일 세기 ÷ 더한 소음 세기 (dB) · 낮을수록 시끄러움 · '원본'은 섞지 않음 (기존 test 결과와 같아야 함)",
         "- 기준: YAMNet = classes.yaml · 분류기 = head_v1.json · CNN = " + " / ".join(f"{v:g}" for v in cnn_th.values())
         + " · 알림 규칙: 3번 중 2번 (파일 안에서 한 번이라도 확정되면 잡음)",
         "- 배경 파일에는 섞지 않았으므로 오알림은 기존 결과 그대로 → 이 표는 재현율만", "",
         "## 1. 재현율", "", md(main), "", "![SNR별 재현율](snr_recall.png)", "",
         "## 2. 소분류별", "", md(sub) if sub is not None else "(소분류 정보 없음)", ""]
    (OUT / "report.md").write_text("\n".join(R), encoding="utf-8")
    print("\n" + md(main))
    print(f"\n저장: {OUT.relative_to(ROOT)}/ (report.md · recall.csv · snr_recall.png)")


def alert_count(c2, th, cooldown=10):
    """eval_yamnet.count_alerts와 같음: 5초(10번) 안 재알림 금지를 지키며 확정 횟수"""
    n, last = 0, -cooldown
    for t in np.flatnonzero(c2 >= th):
        if t - last >= cooldown:
            n, last = n + 1, t
    return n


def report_background(df, levels, cnn_th):
    names = {"yamnet": "YAMNet 그대로", "head": "분류기 head_v1", "cnn": "자체 CNN"}
    order = [l for l in levels if l in set(df["SNR"])]
    lab = {l: ("원본" if l == "orig" else f"{l}dB") for l in order}
    df["모델"] = df["model"].map(names)
    df["SNR 표시"] = df["SNR"].map(lab)
    df.to_csv(P("background", "fa.csv"), index=False, encoding="utf-8-sig")
    piv = df.pivot_table(index="모델", columns="SNR", values="시간당 오알림")[order]
    piv.columns = [lab[l] for l in order]
    cnt = df.pivot_table(index="모델", columns="SNR", values="합계")[order]
    hours = float(df["시간"].iat[0])

    def md(t, fmt):
        lines = ["| 모델 | " + " | ".join(t.columns) + " |", "|" + "---|" * (len(t.columns) + 1)]
        for m, r in t.iterrows():
            lines.append(f"| {m} | " + " | ".join(fmt(v) for v in r) + " |")
        return "\n".join(lines)

    cnt.columns = piv.columns
    # 그래프
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    for fam in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if fam in have:
            plt.rcParams["font.family"] = fam
            break
    colors = {"YAMNet 그대로": "#9aa0a6", "분류기 head_v1": "#00908f", "자체 CNN": "#9a4fb5"}
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
    xs = list(range(len(order)))
    for m in [n for n in names.values() if n in piv.index]:
        ax.plot(xs, piv.loc[m].to_numpy(), marker="o", lw=2, ms=6, color=colors[m], label=m)
    ax.set_xticks(xs)
    ax.set_xticklabels(list(piv.columns))
    ax.set_title("한국 배경 시간당 오알림 (사이렌 + 경적)")
    ax.set_xlabel("← 조용함   더한 소음 (SNR)   시끄러움 →")
    ax.set_ylabel("시간당 오알림")
    ax.grid(axis="y", color="#e5e7eb")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(P("background", "snr_fa.png"), bbox_inches="tight")
    plt.close(fig)
    R = ["# 소음 섞기 실험 — 오알림 (배경에 다른 배경을 섞음)", "",
         f"- 대상: 한국 test 배경 {hours:.2f}시간 · 파일마다 다른 한국 배경 1개를 고정 시드로 섞음 (자기 자신 제외)",
         f"- 시간당 오알림 = 사이렌 + 경적 확정 수 ÷ {hours:.2f}시간 · 1번 = 시간당 {1 / hours:.2f}회",
         "- 기준: YAMNet = classes.yaml · 분류기 = head_v1.json · CNN = " + " / ".join(f"{v:g}" for v in cnn_th.values()),
         "- '원본'은 기존 test 결과와 같아야 함 (분류기 0.35 · CNN 0.17 · YAMNet 0.35)", "",
         "## 시간당 오알림", "", md(piv, lambda v: f"{v:.2f}"), "",
         "## 확정 횟수", "", md(cnt, lambda v: f"{int(v)}"), "", "![SNR별 오알림](bg_snr_fa.png)", ""]
    P("background", "report.md").write_text("\n".join(R), encoding="utf-8")
    print("\n[시간당 오알림]\n" + md(piv, lambda v: f"{v:.2f}"))
    print("\n[확정 횟수]\n" + md(cnt, lambda v: f"{int(v)}"))
    print(f"\n저장: {OUT.relative_to(ROOT)}/ (bg_report.md · bg_fa.csv · bg_snr_fa.png)")


def _plot(df, order, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    for fam in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if fam in have:
            plt.rcParams["font.family"] = fam
            break
    colors = {"yamnet": "#9aa0a6", "head": "#00908f", "cnn": "#9a4fb5"}
    xs = list(range(len(order)))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150, sharey=True)
    for ax, c, title in zip(axes, TARGETS, ("한국 사이렌", "한국 경적")):
        for m in [m for m in ("yamnet", "head", "cnn") if m in set(df["model"])]:
            d = df[(df["group"] == "전체") & (df["class"] == c) & (df["model"] == m)].set_index("SNR")
            ax.plot(xs, [d.at[l, "재현율"] for l in order], marker="o", lw=2, ms=6, color=colors[m], label=names[m])
        ax.set_xticks(xs)
        ax.set_xticklabels([("원본" if l == "orig" else f"{l}dB") for l in order])
        ax.set_title(title)
        ax.set_xlabel("← 조용함   더한 소음 (SNR)   시끄러움 →")
        ax.grid(axis="y", color="#e5e7eb")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("파일 단위 재현율 (test)")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "snr_recall.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="섞기 → YAMNet 점수 · 임베딩 (.venv-mp)")
    e.add_argument("--set", choices=["target", "background"], default="target",
                   help="target = 사이렌 · 경적에 섞어 재현율 · background = 배경에 섞어 오알림")
    e.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS, help="orig · SNR dB (예: orig 20 10 5 0)")
    e.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    e.add_argument("--limit-files", type=int, default=0, help="앞에서 N개 파일만 (빠른 시험)")
    v = sub.add_parser("eval", help="세 모델 재현율 · 오알림 (.venv)")
    v.add_argument("--set", choices=["target", "background"], default="target")
    v.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS)
    v.add_argument("--head", default="web/models/head_v1.json")
    v.add_argument("--cnn", default="data/cnn/all/cnn.pt")
    v.add_argument("--cnn-threshold", nargs="+", default=DEFAULT_CNN_TH, metavar="CLASS=VALUE")
    v.add_argument("--no-cnn", action="store_true")
    v.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    {"extract": cmd_extract, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
