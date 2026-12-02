"""시드만 바꿔 다시 학습한 결과를 모아, 작은 분류기(mlp)와 자체 CNN의 차이가 시드에 따른 흔들림보다 큰지 본다. (B)

12-01 비교(시드 42 하나)에서 CNN이 한국 경적 +2.2%p(약 20파일) · 분류기가 해외 사이렌 AUC +0.055였음
→ 같은 조건에서 시드만 바꿔 여러 번 학습하면, 이 차이가 매번 나오는지(진짜) 시드마다 뒤집히는지(우연) 알 수 있음

입력 (--seed를 준 실행만 모음, 채택 모델 폴더 head/all · cnn/all은 읽지 않음)
    data/yamnet/head/all_seed<N>[_<tag>]/summary.json   train_head.py --seed N [--tag ...]
    data/cnn/all_seed<N>[_<tag>]/summary.json           train_cnn.py --seed N [--tag ...]
    꼬리표(tag)가 다르면 다른 설정으로 보고 따로 묶음 (예: 분류기 mlp · lr3e-4)

사용법 (학원 PC, .venv)
    for s in 42 1 2 3 4; do python src/train_head.py --seed $s; done     # 1번에 약 25초
    for s in 42 1 2 3 4; do python src/train_cnn.py --seed $s; done      # 1번에 약 10분 (특징은 이미 있음)
    python src/seed_summary.py
    for s in 42 1 2 3 4; do python src/train_head.py --seed $s --lr 3e-4 --tag lr3e-4; done   # 학습률 비교
    python src/seed_summary.py                                                                # 같이 모아 봄

결과: data/seeds/report.md · seeds.csv
    - 시드마다: 기준(오알림 목표) · 한국 사이렌 · 경적 · 한국 오알림 · 해외 사이렌 · 해외 사이렌 AUC · best epoch
    - 모델마다: 평균 · 표준편차 · 최소 ~ 최대
    - 같은 시드끼리 비교: CNN − mlp, (꼬리표 있으면) mlp·꼬리표 − mlp · CNN − mlp·꼬리표 → 몇 번 중 몇 번 앞쪽이 나았나
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "seeds"
METRICS = [("한국 사이렌", "siren 재현율 test·korean"), ("한국 경적", "horn 재현율 test·korean"),
           ("한국 오알림", "시간당 오알림 test·korean"), ("해외 사이렌", "siren 재현율 test·overseas"),
           ("val 오알림", None)]


def md_table(df, floatfmt="{:.3f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else
                 ("-" if pd.isna(v) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rows_of(path, model, label):
    s = json.loads(path.read_text(encoding="utf-8"))
    if s.get("tag"):
        label = f"{label} · {s['tag']}"
    row = next(r for r in s["table"] if r["모델"] == model and r["기준"] == "오알림 목표")
    auc = {(a["묶음"], a["class"]): a.get(model) for a in s["auc"]}
    info = s["info"][model] if s["script"] == "train_head" else s["info"]
    out = {"모델": label, "시드": s["seed"], "기준": row["threshold"], "목표 도달": row["목표 도달"]}
    for name, key in METRICS:
        if key is None:
            key = next(k for k in row if k.startswith("시간당 오알림 val"))
        out[name] = row[key]
    out["해외 사이렌 AUC"] = auc.get(("overseas", "siren"))
    out["한국 경적 AUC"] = auc.get(("korean", "horn"))
    out["best epoch"] = f"{info['best_epoch']} / {info['epochs_run']}"
    out["학습률"] = s.get("lr", 1e-3)          # --tag 전에 만든 summary.json은 기본 학습률 1e-3
    out["select_on"] = s["select_on"]
    return out


def pair_table(df, front, back, nums):
    """같은 시드끼리 front − back. 오알림은 낮을수록 나음"""
    a = df[df["모델"] == back].set_index("시드")
    b = df[df["모델"] == front].set_index("시드")
    common = sorted(set(a.index) & set(b.index))
    rows = []
    for k in nums:
        d = b.loc[common, k].astype(float) - a.loc[common, k].astype(float)
        better = (d < 0) if "오알림" in k else (d > 0)
        rows.append({"지표": k, "시드 수": len(common), "차이 평균": d.mean() if len(d) else math.nan,
                     "최소 ~ 최대": f"{d.min():+.3f} ~ {d.max():+.3f}" if len(d) else "-",
                     "앞쪽이 나은 시드": f"{int(better.sum())} / {len(d)}", "같음": int((d == 0).sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-on", default="all")
    args = ap.parse_args()

    pat = re.compile(rf"^{re.escape(args.train_on)}_seed\d+(_.+)?$")
    rows = []
    for base, model, label in (("data/yamnet/head", "mlp", "분류기 mlp"), ("data/cnn", "cnn", "자체 CNN")):
        for p in sorted((ROOT / base).glob(f"{args.train_on}_seed*/summary.json")):
            if pat.match(p.parent.name):
                rows.append(rows_of(p, model, label))
    if not rows:
        raise SystemExit("summary.json이 없음 → train_head.py · train_cnn.py를 --seed N으로 먼저 실행")
    df = pd.DataFrame(rows).sort_values(["모델", "시드"]).reset_index(drop=True)
    if df["select_on"].nunique() > 1:
        raise SystemExit("고르는 val(--select-on)이 섞여 있음 → 같은 조건끼리만 비교")

    nums = [m for m, _ in METRICS] + ["해외 사이렌 AUC", "한국 경적 AUC"]
    agg = []
    for m, g in df.groupby("모델", sort=False):
        for k in nums:
            v = g[k].astype(float)
            agg.append({"모델": m, "지표": k, "시드 수": len(v), "평균": v.mean(),
                        "표준편차": v.std(ddof=1) if len(v) > 1 else math.nan,
                        "최소 ~ 최대": f"{v.min():.3f} ~ {v.max():.3f}"})
    agg = pd.DataFrame(agg)

    print(md_table(df.drop(columns=["select_on", "목표 도달", "학습률"])))

    # 같은 시드끼리 비교: CNN − mlp, mlp·꼬리표 − mlp, CNN − mlp·꼬리표
    labels = list(dict.fromkeys(df["모델"]))
    tagged = [m for m in labels if m.startswith("분류기 mlp · ")]
    pairs = [(f, b) for f, b in [("자체 CNN", "분류기 mlp")] + [(t, "분류기 mlp") for t in tagged]
             + [("자체 CNN", t) for t in tagged] if f in labels and b in labels]
    pair_md = []
    for f, b in pairs:
        pt = pair_table(df, f, b, nums)
        pair_md += [f"### {f} − {b}", "", md_table(pt, "{:+.4f}"), ""]
        print(f"\n[{f} − {b}]\n" + md_table(pt, "{:+.4f}"))

    OUT.mkdir(parents=True, exist_ok=True)
    df.drop(columns="select_on").to_csv(OUT / "seeds.csv", index=False, encoding="utf-8-sig")
    R = ["# 시드 비교 (B) — 작은 분류기 mlp vs 자체 CNN", "",
         f"- 학습 데이터 {args.train_on} · 고르는 val {df['select_on'].iat[0]} · 기준 = 시드마다 val로 고른 오알림 목표 "
         "(클래스마다 시간당 1.0회 이하)",
         "- 시드: " + " · ".join(f"{m} {sorted(df.loc[df['모델'] == m, '시드'].tolist())}" for m in labels),
         "- 한국 test: 사이렌 249 · 경적 918파일 → 경적 1파일 = 0.11%p · 오알림 1번 = 시간당 0.17회 (배경 5.77시간)", "",
         "## 1. 시드마다", "", md_table(df.drop(columns="select_on")), "",
         "## 2. 모델마다 (평균 · 흔들림)", "", md_table(agg, "{:.4f}"), "",
         "## 3. 같은 시드끼리 비교 (앞쪽 − 뒤쪽 · 오알림은 낮을수록 나음)", ""] + pair_md + [
         "읽는 법: '앞쪽이 나은 시드'가 모든 시드(예: 5 / 5)면 차이가 꾸준함 · 시드마다 엇갈리면 우연에 가까움"]
    (OUT / "report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"\n저장: {OUT.relative_to(ROOT)}/ (report.md · seeds.csv)")


if __name__ == "__main__":
    main()
