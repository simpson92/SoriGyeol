"""학습한 작은 분류기를 웹이 읽는 형식(docs/head-format.md)으로 내보낸다 → web/models/head_v1.json

다시 학습하지 않고, train_head.py가 저장해 둔 결과를 그대로 묶는다 (채택한 모델 · 숫자가 바뀌지 않게).

입력 (train_head.py 결과, git 제외)
    data/yamnet/head/all/head_mlp.json         가중치 (정규화는 이미 첫 층에 합쳐져 있음)
    data/yamnet/head/all/calibration_mlp.json  변환표 (score: head_v1, val로 만듦)
    data/yamnet/val_windows.csv · val_emb.npy  check에 넣을 시험 임베딩 (한국 val, 클래스마다 1개 · 확률이 중간인 조각)
    configs/classes.yaml · web/classes.json    클래스 순서 · 웹이 아는 클래스 확인

threshold는 사람이 고른 값이라 옵션으로 받는다 (기본 = 11-23 채택 A: 사이렌 0.98 · 경적 0.991)

사용법 (학원 PC, .venv)
    python src/export_head.py
    python src/export_head.py --model logreg --threshold siren=0.984 horn=0.98   # 폰에서 느리면

확인 (head-format.md "파일을 읽을 때 확인" 6가지를 Python으로 똑같이)
    - 웹처럼 W · x를 float32로 바꿔 다시 계산 → check.output과 차이 1e-4 이하인지
    - 하나라도 틀리면 파일을 쓰지 않고 멈춤
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
YDIR = ROOT / "data" / "yamnet"
KOREAN = ["aihub"]                     # eval_yamnet.GROUPS["korean"]과 같음
DEFAULT_TH = ["siren=0.98", "horn=0.991"]
TOL = 1e-4


def r6(a):
    """유효숫자 6자리 (head-format.md 숫자 규칙)"""
    return [float(f"{v:.6g}") for v in np.ravel(a)]


def load_classes():
    """train_head.load_classes()와 같은 규칙: enabled = 모델 출력 순서, priority > 0 = 알림 대상"""
    classes = yaml.safe_load((ROOT / "configs/classes.yaml").read_text(encoding="utf-8"))["classes"]
    names = [c["id"] for c in classes if c["enabled"]]
    alert = [c["id"] for c in classes if c["enabled"] and c["priority"] > 0]
    return names, alert


def forward(layers, X, f32=False):
    """train_head.forward_np()와 같은 계산. f32=True면 웹처럼 W · b · 입력을 float32로 바꿔서 계산"""
    cast = (lambda a: np.asarray(a, np.float32).astype(np.float64)) if f32 else (lambda a: np.asarray(a, np.float64))
    h = cast(X)
    for L in layers:
        h = h @ cast(L["W"]).T + cast(L["b"])
        if f32:
            h = cast(h)                 # 층 출력은 Float32Array에 담김
        if L["activation"] == "relu":
            h = np.maximum(h, 0)
        else:
            h = np.exp(h - h.max(axis=1, keepdims=True))
            h = h / h.sum(axis=1, keepdims=True)
    return h


def check_head(h, known_ids):
    """docs/head-format.md의 checkHead()를 그대로 옮김. 문제 없으면 None"""
    if h["version"] != 1:
        return f"version {h['version']}"
    inp = h["input"]
    if inp["dim"] != 1024 or inp["l2_normalize"] is not False or inp["normalize"] != "folded":
        return "input"
    n = 1024
    for k, L in enumerate(h["layers"]):
        last = k == len(h["layers"]) - 1
        if L["in"] != n:
            return f"layers[{k}].in"
        if len(L["W"]) != L["out"] or any(len(row) != L["in"] for row in L["W"]) or len(L["b"]) != L["out"]:
            return f"layers[{k}] 모양"
        if L["activation"] != ("softmax" if last else "relu"):
            return f"layers[{k}].activation"
        n = L["out"]
    if n != len(h["classes"]):
        return "마지막 층 out ≠ classes 개수"
    if any(c not in known_ids for c in h["classes"]):
        return "classes.json에 없는 클래스"
    if any(c not in h["classes"] for c in h["threshold"]):
        return "threshold 클래스"
    return None


def pick_check(layers, names):
    """한국 val keep 조각에서 클래스마다 1개: 그 클래스 확률이 0.6에 가장 가까운 조각 (같은 결과가 나오게 고정)
    확률이 1.0 / 0.0에 붙은 조각은 계산이 조금 틀려도 같은 답이 나와서 시험이 안 됨 → 중간 값인 조각을 씀"""
    w = pd.read_csv(YDIR / "val_windows.csv", low_memory=False)
    e = np.load(YDIR / "val_emb.npy", mmap_mode="r")
    if len(w) != len(e):
        raise SystemExit(f"val: windows.csv {len(w)}행 ≠ 임베딩 {len(e)}행")
    keep = w["keep"].astype(bool) if "keep" in w else pd.Series(True, index=w.index)
    rows, info = [], []
    for i, c in enumerate(names):
        idx = np.flatnonzero((keep & (w["class"] == c) & w["dataset"].isin(KOREAN)).to_numpy())
        if not len(idx):
            raise SystemExit(f"check용 한국 val '{c}' 조각이 없음")
        p = forward(layers, np.asarray(e[idx], np.float32))[:, i]
        j = int(idx[int(np.argmin(np.abs(p - 0.6)))])
        rows.append(r6(np.asarray(e[j], np.float32)))
        info.append(f"{c}: {Path(str(w['path16k'].iat[j])).name} @ {float(w['start'].iat[j]):g}초")
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/yamnet/head/all", help="train_head.py 결과 폴더")
    ap.add_argument("--model", choices=["mlp", "logreg"], default="mlp")
    ap.add_argument("--threshold", nargs="+", default=DEFAULT_TH, metavar="CLASS=VALUE",
                    help="알림 대상 클래스마다 (기본: 11-23 채택 A)")
    ap.add_argument("--name", default="head_v1", help="점수 이름 = 파일 이름")
    ap.add_argument("--out", default=None, help="기본 web/models/<name>.json")
    args = ap.parse_args()

    src = ROOT / args.src
    out = ROOT / (args.out or f"web/models/{args.name}.json")
    names, alert = load_classes()

    # 1) 가중치 (train_head.py가 이미 정규화를 첫 층에 합치고 6자리로 저장)
    raw = json.loads((src / f"head_{args.model}.json").read_text(encoding="utf-8"))
    if raw["classes"] != names:
        raise SystemExit(f"클래스 순서가 다름: 파일 {raw['classes']} · classes.yaml {names}")
    ri = raw["input"]
    if (ri["dim"], ri["window_s"], ri["l2_normalize"]) != (1024, 0.975, False):
        raise SystemExit(f"입력 설정이 다름: {ri}")
    layers = [{"in": L["in"], "out": L["out"], "activation": L["activation"],
               "W": [r6(row) for row in L["W"]], "b": r6(L["b"])} for L in raw["layers"]]

    # 2) 변환표
    cal = json.loads((src / f"calibration_{args.model}.json").read_text(encoding="utf-8"))
    if cal.get("score") != "head_v1" or cal.get("model") != args.model:
        raise SystemExit(f"변환표가 이 모델 것이 아님: score {cal.get('score')} · model {cal.get('model')}")
    if sorted(cal["classes"]) != sorted(alert):
        raise SystemExit(f"변환표 클래스 {sorted(cal['classes'])} ≠ 알림 대상 {sorted(alert)}")
    calibration = {k: cal[k] for k in ("method", "eval", "levels", "classes")}

    # 3) threshold (알림 대상만, 배경 빼고)
    th = {}
    for t in args.threshold:
        c, v = t.split("=")
        th[c] = float(v)
    if sorted(th) != sorted(alert):
        raise SystemExit(f"threshold 클래스 {sorted(th)} ≠ 알림 대상 {sorted(alert)}")
    th = {c: th[c] for c in alert}           # classes.yaml 순서로

    # 4) check: 시험 임베딩 → 반올림한 숫자로 계산한 확률
    check_x, check_info = pick_check(layers, names)
    check_y = forward(layers, np.asarray(check_x))

    head = {
        "version": 1, "name": args.name, "model": args.model,
        "input": {"type": "yamnet_embedding", "dim": 1024, "window_s": 0.975, "sample_rate": 16000,
                  "l2_normalize": False, "normalize": "folded"},
        "classes": names,
        "layers": layers,
        "threshold": th,
        "calibration": calibration,
        "check": {"input": check_x, "output": [r6(y) for y in check_y]},
        "train": {**raw["train"], "source": f"{args.src}/head_{args.model}.json", "exported": str(date.today())},
    }

    # 5) 웹과 같은 확인 6가지 (파일로 다시 읽은 뒤)
    text = json.dumps(head, ensure_ascii=False, separators=(",", ":")) + "\n"
    back = json.loads(text)
    known = {c["id"] for c in json.loads((ROOT / "web/classes.json").read_text(encoding="utf-8"))["classes"]}
    err = check_head(back, known)
    p32 = forward(back["layers"], np.asarray(back["check"]["input"]), f32=True)
    diff = float(np.abs(p32 - np.asarray(back["check"]["output"])).max())
    if err or not diff <= TOL:
        raise SystemExit(f"확인 실패 → 파일을 쓰지 않음: {err or ''} check 차이 {diff:.1e}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")

    print(f"모델 {args.model} · 층 " + " → ".join([str(layers[0]['in'])] + [str(L['out']) for L in layers])
          + f" · 클래스 {names}")
    print("threshold " + " · ".join(f"{c} {v:g}" for c, v in th.items())
          + f" · 변환표 {cal['eval']['set']} 파일 {cal['eval']['n']}개 ({cal['eval']['date']}) · 점 "
          + " · ".join(f"{c} {len(v['x'])}개" for c, v in calibration["classes"].items()))
    for c, s, y in zip(names, check_info, check_y):
        print(f"check {s} → " + " · ".join(f"{n} {v:.4f}" for n, v in zip(names, y)))
    print(f"웹 확인 6가지 통과 · float32 다시 계산 차이 {diff:.1e} (기준 {TOL:g})")
    print(f"저장: {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.2f}MB)")


if __name__ == "__main__":
    main()