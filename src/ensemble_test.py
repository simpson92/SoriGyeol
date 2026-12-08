"""앙상블 실험: 분류기(YAMNet 임베딩 + 작은 분류기)와 자체 CNN의 확률을 평균 내면 두 모델의 장점을 같이 갖는지 본다. (⑦ 추가 · 근거용)

왜: 시드 5개 비교(12-02)와 소음 섞기(12-03)에서 같은 맞교환이 나옴
    - 한국 경적(익숙한 녹음): CNN이 5 / 5번 나음
    - 해외 사이렌(처음 듣는 녹음) AUC: 분류기가 5 / 5번 나음
    → 둘의 확률을 평균 내면 양쪽을 다 잡는지, 아니면 중간에 그치는지
    웹에는 붙이지 않음 (CNN을 웹에서 돌리려면 log-mel · ONNX가 필요) → 결과는 근거와 다음 결정용

방법 (train_cnn.py와 같은 평가)
    - 조각마다 앙상블 확률 = (분류기 확률 + CNN 확률) ÷ 2 (클래스마다)
    - 분류기 · CNN · 앙상블 모두 같은 방법으로 기준을 다시 고름:
      val 전체에서 클래스마다 시간당 오알림 ≤ 1.0인 가장 낮은 값 (train_head.py · train_cnn.py의 '오알림 목표')
      → 시드 42에서 분류기 0.98 / 0.991 · CNN 0.986 / 0.997이 그대로 나오면 경로 정상
    - YAMNet 그대로는 비교용으로 지금 웹 기준(classes.yaml 0.45 / 0.15) 그대로
    - 같은 알림 규칙(3번 중 2번 · 5초 재알림 금지) · 파일 단위 재현율 · 한국 test 시간당 오알림 · 조각 단위 AUC
    - --seeds 42 1 2 3 4: 같은 시드의 분류기와 CNN끼리 짝지어 → "앙상블이 나은 시드 n / 5"

입력 (학원 PC, git 제외)
    data/yamnet/{val,test}_windows.csv · _scores.npy · _emb.npy · labels.json
    data/cnn/features/{val,test}_mel.npy                   train_cnn.py가 만든 특징 (조각 순서 같음)
    분류기  시드 42 = data/yamnet/head/all/head_mlp.json     (웹 head_v1.json과 같은 모델)
            그 밖 = data/yamnet/head/all_seed<N>[_<tag>]/head_mlp.json
    CNN     시드 42 = data/cnn/all/cnn.pt · 그 밖 = data/cnn/all_seed<N>/cnn.pt

사용법 (.venv, GPU 있으면 GPU)
    python src/ensemble_test.py                                       # 시드 42 (웹 head_v1 + CNN 시드 42)
    python src/ensemble_test.py --seeds 42 1 2 3 4                    # 시드 5쌍
    python src/ensemble_test.py --seeds 42 1 2 3 4 --head-tag lr3e-4  # 분류기는 학습률 3e-4 결과로

결과 (data/ensemble/, git 제외): report.md · summary.csv · files.csv (첫 시드의 파일 단위 점수)
    --head-tag를 주면 파일 이름 뒤에 _<tag>
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_yamnet as ev       # 알림 규칙 · 표 출력
import train_cnn as tc         # SmallCNN · run_model · to_gpu
import train_head as th        # 파일 단위 평가 · 기준 고르기(pick, common.GRID) · 작은 분류기 계산

ROOT, YDIR = ev.ROOT, ev.YDIR
OUT = ROOT / "data" / "ensemble"
GROUPS = ev.GROUPS
MODELS = ("head", "cnn", "ens")
NAME = {"yamnet": "YAMNet 그대로 (지금 웹)", "head": "분류기", "cnn": "자체 CNN", "ens": "앙상블 (평균)"}


# ---------------------------------------------------------------- 불러오기
def head_path(seed, tag):
    d = "all" if seed == 42 and not tag else f"all_seed{seed}" + (f"_{tag}" if tag else "")
    return YDIR / "head" / d / "head_mlp.json"


def cnn_path(seed):
    return ROOT / "data" / "cnn" / ("all" if seed == 42 else f"all_seed{seed}") / "cnn.pt"


def head_probs(path, emb, rows, alert):
    head = json.loads(path.read_text(encoding="utf-8"))
    e = emb[rows]
    p = np.concatenate([th.forward_np(head["layers"], e[i:i + 20000]) for i in range(0, len(e), 20000)])
    return {c: p[:, head["classes"].index(c)] for c in alert}


def cnn_probs(path, X, rows, alert, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = tc.SmallCNN(len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).eval()
    # run_model은 입력 · mean · std가 모델과 같은 장치에 있다고 봄
    p = tc.run_model(model, X, ck["mean"].float().to(dev), ck["std"].float().to(dev), dev)[rows]
    return {c: p[:, ck["classes"].index(c)] for c in alert}


# ---------------------------------------------------------------- 평가 한 번 (시드 하나)
def evaluate(data, alert, web_th, args, with_yamnet):
    srcs = (["yamnet"] if with_yamnet else []) + list(MODELS)
    cols = {f"{s}_{c}": f"{s}_{c}" for s in srcs for c in alert}
    files, series = {}, {}
    for sp in ("val", "test"):
        files[sp], series[sp] = th.file_series(data[sp], cols)

    rows, ths = [], {}
    for s in srcs:
        if s == "yamnet":
            t = dict(web_th)
        else:
            t = {c: th.pick(files["val"], series["val"], c, f"{s}_{c}", 0.9, args.max_fa, GROUPS["all"])[1][0]
                 for c in alert}
        ths[s] = t
        kk = {f"{s}_{c}": t[c] for c in alert}
        r = {"model": s, **{f"th_{c}": t[c] for c in alert}}
        for c in alert:
            r[f"kr_{c}"] = th.recall(files["test"], c, f"{s}_{c}", t[c], GROUPS["korean"])
        r["kr_fa"] = th.fa_per_hour(files["test"], series["test"], kk, GROUPS["korean"])
        for c in alert:
            r[f"os_{c}"] = th.recall(files["test"], c, f"{s}_{c}", t[c], GROUPS["overseas"])
        r["val_fa"] = th.fa_per_hour(files["val"], series["val"], kk, GROUPS["all"])
        wt = data["test"]
        for g, gn in (("korean", "kr"), ("overseas", "os")):
            k = wt[wt["keep"].astype(bool) & wt["dataset"].isin(GROUPS[g])]
            for c in alert:
                y = (k["class"] == c).to_numpy()
                r[f"auc_{gn}_{c}"] = roc_auc_score(y, k[f"{s}_{c}"]) if 0 < y.sum() < len(y) else np.nan
        rows.append(r)

    ft = files["test"]
    sub = []
    for c in alert:
        for (ds, ol), g in ft[ft["class"] == c].groupby(["dataset", "orig_label"]):
            r = {"class": c, "dataset": ds, "소분류": ol, "파일": len(g)}
            for s in srcs:
                r[NAME[s]] = float((g[f"{s}_{c}"] >= ths[s][c]).mean())
            sub.append(r)
    return pd.DataFrame(rows), pd.DataFrame(sub), files


# ---------------------------------------------------------------- 보고서
def main_table(df, alert):
    out = pd.DataFrame({
        "모델": df["model"].map(NAME),
        "기준 (" + " / ".join(alert) + ")": df.apply(lambda r: " / ".join(f"{r[f'th_{c}']:g}" for c in alert), axis=1),
        **{f"한국 {c}": df[f"kr_{c}"] for c in alert},
        "한국 시간당 오알림": df["kr_fa"],
        **{f"해외 {c}": df[f"os_{c}"] for c in alert},
        "val 시간당 오알림": df["val_fa"],
    })
    return out


def auc_table(df, alert):
    return pd.DataFrame({"모델": df["model"].map(NAME),
                         **{f"{'한국' if g == 'kr' else '해외'} {c}": df[f"auc_{g}_{c}"]
                            for g in ("kr", "os") for c in alert}})


def seed_tables(S, alert):
    keys = [(f"kr_{c}", f"한국 {c} 재현율") for c in alert] + [("kr_fa", "한국 시간당 오알림")] + \
           [(f"auc_os_{c}", f"해외 {c} AUC") for c in alert]
    rng = []
    for m in MODELS:
        d = S[S["model"] == m]
        r = {"모델": NAME[m]}
        for k, lab in keys:
            r[lab] = f"{d[k].min():.3f} ~ {d[k].max():.3f} (평균 {d[k].mean():.3f})"
        rng.append(r)
    cmp_rows = []
    piv = {m: S[S["model"] == m].set_index("seed") for m in MODELS}
    for other in ("head", "cnn"):
        r = {"비교": f"앙상블 − {NAME[other]}"}
        for k, lab in keys:
            if k == "kr_fa":
                continue
            d = (piv["ens"][k] - piv[other][k]).dropna()
            win, tie = int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum())
            r[lab] = f"앙상블이 나은 시드 {win} / {len(d)}" + (f" (같음 {tie})" if tie else "") + f" · 평균 {d.mean():+.3f}"
        cmp_rows.append(r)
    both = []
    for s in sorted(S["seed"].unique()):
        e, h, c_ = piv["ens"].loc[s], piv["head"].loc[s], piv["cnn"].loc[s]
        both.append({"시드": s,
                     **{f"한국 {c} ≥ 둘 중 높은 쪽": "예" if e[f"kr_{c}"] >= max(h[f"kr_{c}"], c_[f"kr_{c}"]) - 1e-9
                        else "아니오" for c in alert},
                     **{f"해외 {c} AUC ≥ 둘 중 높은 쪽": "예" if e[f"auc_os_{c}"] >= max(h[f"auc_os_{c}"],
                                                                                    c_[f"auc_os_{c}"]) - 1e-9
                        else "아니오" for c in alert}})
    return pd.DataFrame(rng), pd.DataFrame(cmp_rows), pd.DataFrame(both)


def per_seed(S, alert):
    d = S[S["model"] != "yamnet"].sort_values(["seed", "model"], key=lambda x: x.map(
        {m: i for i, m in enumerate(MODELS)}) if x.name == "model" else x)
    t = main_table(d, alert)
    t.insert(0, "시드", d["seed"].to_numpy())
    return t


# ---------------------------------------------------------------- 본체
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--head-tag", default="", help="분류기 결과 폴더 꼬리표 (예: lr3e-4 → all_seed<N>_lr3e-4)")
    ap.add_argument("--max-fa", type=float, default=1.0, help="기준 고르기: val 시간당 오알림 목표 (클래스마다)")
    args = ap.parse_args()

    pairs = [(s, head_path(s, args.head_tag), cnn_path(s)) for s in args.seeds]
    missing = [str(p.relative_to(ROOT)) for _, h, c in pairs for p in (h, c) if not p.exists()]
    if missing:
        raise SystemExit("없는 파일:\n  " + "\n  ".join(missing))

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names, alert, web_th = th.load_classes()
    _, mapping = ev.load_config()
    labels = json.loads((YDIR / "labels.json").read_text(encoding="utf-8"))
    idx = ev.label_index(mapping, alert, labels)
    print(f"클래스 {names} · 알림 대상 {alert} · 시드 {args.seeds} · 장치 {dev}", flush=True)

    base, emb, X, rows = {}, {}, {}, {}
    for sp in ("val", "test"):
        w, _ = ev.load_split(sp, idx)
        rows[sp] = w["class"].isin(names).to_numpy()
        feat = np.load(tc.FEAT / f"{sp}_mel.npy", mmap_mode="r")
        e = np.load(YDIR / f"{sp}_emb.npy", mmap_mode="r")
        if not (len(w) == len(feat) == len(e)):
            raise SystemExit(f"{sp}: windows.csv {len(w)}행 · CNN 특징 {len(feat)}행 · 임베딩 {len(e)}행이 다름")
        b = w[rows[sp]].reset_index(drop=True)
        for c in alert:
            b[f"yamnet_{c}"] = b[f"{c}_max"]
        base[sp], emb[sp] = b, e
        X[sp] = tc.to_gpu(feat, dev)
        print(f"[{sp}] 조각 {len(w):,}개 (평가 {rows[sp].sum():,}) · 파일 {b['path16k'].nunique():,}개", flush=True)

    tables, first = [], None
    for i, (seed, hp, cp) in enumerate(pairs):
        t1 = time.time()
        data = {}
        for sp in ("val", "test"):
            d = base[sp].copy()
            ph = head_probs(hp, emb[sp], rows[sp], alert)
            pc = cnn_probs(cp, X[sp], rows[sp], alert, dev)
            for c in alert:
                d[f"head_{c}"], d[f"cnn_{c}"] = ph[c], pc[c]
                d[f"ens_{c}"] = (ph[c] + pc[c]) / 2
            data[sp] = d
        df, sub, files = evaluate(data, alert, web_th, args, with_yamnet=(i == 0))
        df.insert(0, "seed", seed)
        tables.append(df)
        if i == 0:
            first = (seed, df, sub)
            files["test"].to_csv(OUT_FILE(args, "files.csv"), index=False, encoding="utf-8-sig")
        e = df[df["model"] == "ens"].iloc[0]
        ths = " / ".join(f"{e['th_' + c]:g}" for c in alert)
        print(f"  시드 {seed}: 앙상블 기준 {ths} · 한국 "
              + " · ".join(f"{c} {e[f'kr_{c}']:.3f}" for c in alert)
              + f" · 오알림 {e['kr_fa']:.2f} · 해외 사이렌 AUC {e['auc_os_siren']:.3f} ({time.time() - t1:.0f}초)",
              flush=True)

    S = pd.concat(tables, ignore_index=True)
    S.to_csv(OUT_FILE(args, "summary.csv"), index=False, encoding="utf-8-sig")

    seed0, df0, sub0 = first
    h0, c0 = pairs[0][1], pairs[0][2]
    R = [f"# 앙상블 실험 (분류기 + 자체 CNN 확률 평균) · {date.today()}", "",
         f"- 분류기 `{h0.relative_to(ROOT)}` · CNN `{c0.relative_to(ROOT)}`" + (" (첫 시드)" if len(pairs) > 1 else ""),
         "- 앙상블 = 조각마다 (분류기 확률 + CNN 확률) ÷ 2",
         f"- 기준: 분류기 · CNN · 앙상블 모두 val 전체에서 클래스마다 시간당 오알림 ≤ {args.max_fa:g}인 가장 낮은 값 "
         "(test는 보지 않고 고름) · YAMNet 그대로는 지금 웹 기준",
         "- 재현율 = 파일 단위(3번 중 2번 · 5초 재알림 금지) · 한국 = AI Hub Validation · 해외 = ESC-50 fold 5 + US8K fold 10",
         "- 웹에는 붙이지 않음 (근거용)", "",
         f"## 1. 결과 (시드 {seed0})", "", ev.md_table(main_table(df0, alert)), "",
         "- 한국 오알림 0.17 = 배경 5.77시간에 확정 1번", "",
         f"## 2. 조각 단위 구분력 (test keep 조각, AUC, 시드 {seed0})", "", ev.md_table(auc_table(df0, alert)), "",
         f"## 3. test 소분류별 재현율 (시드 {seed0})", "", ev.md_table(sub0), ""]
    if len(pairs) > 1:
        rng, cmp_, both = seed_tables(S, alert)
        R += [f"## 4. 시드 {len(pairs)}쌍 ({', '.join(map(str, args.seeds))}"
              + (f" · 분류기 {args.head_tag}" if args.head_tag else "") + ")", "",
              "### 범위 (최소 ~ 최대)", "", ev.md_table(rng), "",
              "### 같은 시드끼리", "", ev.md_table(cmp_), "",
              "### 앙상블이 두 모델 중 높은 쪽 이상인가", "", ev.md_table(both), "",
              "### 시드마다", "", ev.md_table(per_seed(S, alert)), ""]
    OUT_FILE(args, "report.md").write_text("\n".join(R), encoding="utf-8")

    print(f"\n완료 {time.time() - t0:.0f}초 → {OUT_FILE(args, 'report.md').relative_to(ROOT)}")
    show = main_table(df0, alert)
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def OUT_FILE(args, name):
    OUT.mkdir(parents=True, exist_ok=True)
    stem, ext = name.rsplit(".", 1)
    return OUT / (f"{stem}_{args.head_tag}.{ext}" if args.head_tag else name)


if __name__ == "__main__":
    main()
