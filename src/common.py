"""여러 스크립트가 같이 쓰는 계산 (12-08 코드 검수로 한곳에 모음)

전에는 같은 계산이 파일마다 따로 있어서, 한쪽만 바뀌면 결과가 어긋날 수 있었음
(예: 기준 후보 GRID를 train_head는 소수점 4자리, train_cnn은 5자리로 반올림 → 같은 모델인데 고르는 기준이 달랐음)

numpy · pandas · (load_classes만) pyyaml만 씀 → .venv(학습) · .venv-mp(MediaPipe 추출) 둘 다에서 import 가능
torch · sklearn · mediapipe를 여기에 넣지 말 것

웹과 맞춘 알림 규칙 (web/alert.js)
    - 0.5초마다 판단 · 최근 3번 중 2번 이상 기준 이상이면 확정
    - 같은 소리는 5초(10번) 안에 다시 알리지 않음
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

HOP_S = 0.5              # 판단 간격 (초)
COOLDOWN = 10            # 5초 = 10번 (같은 소리 재알림 금지)

# 분류기 · CNN 기준 후보 (확률이 1 근처에 몰려 있어서 0.99 위도 촘촘하게)
# 소수점 5자리로 반올림 → 0.99995 · 0.99999가 1.0으로 뭉개지지 않음 (1.0은 '거의 안 울림'이라 후보에서 뺌)
TOP = [0.991, 0.992, 0.993, 0.994, 0.995, 0.996, 0.997, 0.998, 0.999, 0.9995, 0.9999, 0.99995, 0.99999]
GRID = np.unique(np.round(np.concatenate([np.arange(0.01, 0.995, 0.01), TOP]), 5))            # 재현율 계산용
GRID_FA = np.unique(np.round(np.concatenate([np.arange(0.02, 0.975, 0.02),
                                             np.arange(0.98, 0.9905, 0.002), TOP]), 5))       # 시간당 오알림 계산용


# ---------------------------------------------------------------- 알림 규칙
def two_of_three(x):
    """조각마다 '최근 3번 중 두 번째로 큰 점수' → 이 값이 기준 이상이면 그 시점에 확정
    조각이 1개뿐인 짧은 파일(1초 미만)은 3번 중 2번이 불가능해서 그 1개만 넘으면 확정으로 봄"""
    x = np.asarray(x)
    if len(x) == 1:
        return x.copy()
    p = np.concatenate([[-np.inf, -np.inf], x])
    return np.sort(np.stack([p[:-2], p[1:-1], p[2:]], axis=1), axis=1)[:, 1]


def alert_steps(c2, th, cooldown=COOLDOWN):
    """5초 안 재알림 금지를 지키며 확정된 조각 번호 목록"""
    out, last = [], -cooldown
    for t in np.flatnonzero(np.asarray(c2) >= th):
        if t - last >= cooldown:
            out.append(int(t))
            last = t
    return out


def count_alerts(c2, th, cooldown=COOLDOWN):
    """확정 횟수 (alert_steps의 개수)"""
    return len(alert_steps(c2, th, cooldown))


# ---------------------------------------------------------------- 분류기 계산
def forward(layers, X, f32=False):
    """작은 분류기: dense 층(W x + b) → relu … → softmax (웹 web/head.js runHead와 같은 계산)
    f32=True면 웹처럼 W · b · 입력 · 층 출력을 float32로 바꿔서 계산 (export_head.py 확인용)"""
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


# ---------------------------------------------------------------- 설정 · 출력
def load_classes():
    """configs/classes.yaml → (모델 출력 순서 = enabled, 알림 대상 = enabled · priority > 0, 지금 웹 기준 점수)"""
    import yaml
    classes = yaml.safe_load((ROOT / "configs/classes.yaml").read_text(encoding="utf-8"))["classes"]
    names = [c["id"] for c in classes if c["enabled"]]
    alert = [c["id"] for c in classes if c["enabled"] and c["priority"] > 0]
    web_th = {c["id"]: c.get("threshold", 0.3) for c in classes if c["id"] in alert}
    return names, alert, web_th


def parse_th(items):
    """['siren=0.98', 'horn=0.991'] → {'siren': 0.98, 'horn': 0.991}"""
    th = {}
    for t in items:
        c, v = t.split("=")
        th[c] = float(v)
    return th


def md_table(df, floatfmt="{:.3f}"):
    """DataFrame → 마크다운 표 (실수는 floatfmt, 빈 값은 '-')"""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else
                 ("-" if pd.isna(v) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
