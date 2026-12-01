# 작은 분류기 가중치 파일 형식 (head_v1.json)

YAMNet 임베딩(1,024개) 위에 붙이는 **작은 분류기**를 웹이 읽는 형식이에요.
준형님이 `src/train_head.py`로 학습한 뒤 이 형식으로 내보내면, 웹이 그대로 읽어서 브라우저 안에서 계산해요.

- 정하는 사람: 하민 (웹이 읽는 형식)
- 만드는 사람: 준형 (`src/train_head.py` 출력)
- 파일 위치: `web/models/head_v1.json`
  - 배포는 `web/` 폴더만 올라가므로 웹이 직접 읽는 모델 파일은 `web/` 안에 둬요. `configs/`에 같은 파일을 한 번 더 두지 않아요 (약 3MB를 두 번 넣지 않으려고)
  - Python 쪽은 이 파일을 읽지 않고 만들기만 해요
- 한 파일에 **가중치 · 기준 점수 · 변환표**를 같이 넣어요. 분류기를 다시 학습하면 세 가지가 같이 바뀌기 때문이에요
- 지금 YAMNet 라벨 방식(`yamnet521_max`)은 그대로 `configs/classes.yaml`의 `threshold`와 `configs/calibration.json`을 써요. 웹은 개발 정보 칸에서 두 방식을 바꿔 가며 볼 수 있어요 (H6)

## 입력 (웹 · Python 같아야 함)

| 항목 | 값 |
|---|---|
| 소리 | 16kHz 모노 |
| 창 | 0.5초마다 **최근 0.975초**(15,600샘플) → 임베딩 **1개** (첫 조각만) |
| 임베딩 | MediaPipe `AudioEmbedder` + `yamnet_embedding_metadata.tflite` 출력 1,024개 |
| `l2_normalize` | `false` (값을 그대로 씀) |
| 정규화 | **첫 층에 합쳐 넣음** → 웹은 임베딩을 그대로 넣으면 돼요 (아래 "정규화를 첫 층에 합치는 방법") |

## 형식

```json
{
  "version": 1,
  "name": "head_v1",
  "model": "mlp",
  "input": {
    "type": "yamnet_embedding",
    "dim": 1024,
    "window_s": 0.975,
    "sample_rate": 16000,
    "l2_normalize": false,
    "normalize": "folded"
  },
  "classes": ["siren", "horn", "background"],
  "layers": [
    { "in": 1024, "out": 256, "activation": "relu",    "W": [[0.0123, -0.0456, "… 1,024개"], "… 256줄"], "b": [0.01, "… 256개"] },
    { "in": 256,  "out": 3,   "activation": "softmax", "W": [[0.21, -0.33, "… 256개"], "… 3줄"],       "b": [0.1, 0.2, -0.3] }
  ],
  "threshold": { "siren": 0.98, "horn": 0.991 },
  "calibration": {
    "method": "isotonic",
    "eval": { "set": "val", "n": 3671, "date": "2026-11-23" },
    "levels": [
      { "min": 0.8, "name": "확실" },
      { "min": 0.5, "name": "보통" },
      { "min": 0.0, "name": "낮음" }
    ],
    "classes": {
      "siren": { "x": [0.0, 0.5, 0.98, 1.0], "y": [0.0, 0.1, 0.7, 0.99] },
      "horn":  { "x": [0.0, 0.5, 0.991, 1.0], "y": [0.0, 0.05, 0.6, 0.98] }
    }
  },
  "check": {
    "input":  [[0.0, 1.6266, 0.1824, "… 1,024개"]],
    "output": [[0.9991, 0.0004, 0.0005]]
  },
  "train": { "date": "2026-11-23", "train_on": "all", "n_windows": 233029, "best_epoch": 16 }
}
```

(`"… 1,024개"`처럼 쓴 곳과 숫자는 예시예요. 실제 파일은 숫자만 들어 있어요.)

| 필드 | 뜻 | 웹이 쓰는지 |
|---|---|---|
| `version` | 형식 버전. 지금은 1. 웹은 1이 아니면 파일을 쓰지 않음 | 확인 |
| `name` | **점수 이름** = 이 분류기 출력의 이름. 개발 정보 칸에 표시. 다시 학습하면 `head_v2`처럼 바꾸고 파일도 새로 (`web/models/head_v2.json`) | 표시 |
| `model` | `mlp` 또는 `logreg` (기록용) | 표시 |
| `input` | 위 "입력" 표와 같아야 함. 웹은 `dim` = 1024, `l2_normalize` = false, `normalize` = `"folded"`인지 확인 | 확인 |
| `classes` | 출력 순서. **마지막 층 출력 i번째 = `classes[i]`의 확률**. id는 `configs/classes.yaml`의 id와 같아야 함 (지금은 `enabled: true`인 클래스를 classes.yaml 순서대로) | 씀 |
| `layers` | 앞에서부터 차례로 계산하는 층 목록 (아래 "계산") | 씀 |
| `threshold` | 이 분류기용 클래스별 기준 점수. 알림 대상 클래스만 (배경은 넣지 않음). **분류기 방식일 때는 classes.yaml의 threshold 대신 이 값을 씀** | 씀 |
| `calibration` | 이 분류기 점수용 변환표. 형식과 규칙은 `docs/calibration-format.md`와 같음 (`score`는 `name`으로 대신하므로 빠짐) | 표시 |
| `check` | 시험용 입력(임베딩)과 Python이 계산한 출력(softmax 확률). 1 ~ 2개면 충분. 웹이 파일을 읽을 때 같은 값이 나오는지 스스로 확인 | 확인 |
| `train` | 학습 정보 (기록용, 내용 자유) | 안 씀 |

### `layers` 한 칸

| 필드 | 뜻 |
|---|---|
| `in` | 이 층에 들어오는 값 개수. 첫 층은 1024, 그다음은 앞 층의 `out`과 같아야 함 |
| `out` | 나가는 값 개수. 마지막 층은 `classes` 개수(3)와 같아야 함 |
| `activation` | `relu` 또는 `softmax`. **softmax는 마지막 층에만** |
| `W` | 2차원 배열, 모양 **`[out][in]`** (줄 하나 = 출력 하나). PyTorch `nn.Linear.weight`와 같은 모양 |
| `b` | 1차원 배열, 길이 `out` |

지금 쓸 수 있는 모양은 두 가지예요.

| `model` | 층 | 파일 크기 |
|---|---|---|
| `logreg` | 1024 → 3 (softmax) | 약 36KB |
| `mlp` | 1024 → 256 (relu) → 3 (softmax) | 약 3MB |

같은 형식이라 웹 코드는 하나로 둘 다 돌아가요. 먼저 `mlp`로 붙이고, 폰에서 불러오는 시간이 너무 길면 `logreg`로 바꿔요.

## 계산 (웹이 이렇게 해요)

1. 임베딩 1,024개를 `x`로 둬요.
2. 층마다 `y[o] = b[o] + Σ W[o][i] · x[i]` (o = 0 … out−1)
3. `relu`면 `y[o] = max(0, y[o])`
4. `softmax`면 가장 큰 값을 빼고 `exp` → 합으로 나눔 (넘침 방지)
5. 다음 층의 `x`는 이번 `y`
6. 마지막 출력 `p[i]`가 `classes[i]`의 점수(0 ~ 1)예요

그다음은 지금 알림 엔진과 같아요.

- 클래스 점수 = `p[i]` (YAMNet 방식의 "묶음 라벨 max" 대신)
- `threshold`에 있는 클래스만 알림 후보. 최근 3번 중 2번 `threshold` 이상이면 확정, 같은 소리 5초 재알림 금지
- 화면의 "확실 / 보통 / 낮음"은 `calibration`으로 점수를 확률로 바꿔서 표시

## 파일을 읽을 때 확인 (하나라도 틀리면 분류기를 쓰지 않고 YAMNet 방식으로)

1. `version` = 1, `input.dim` = 1024, `input.l2_normalize` = false, `input.normalize` = `"folded"`
2. 첫 층 `in` = 1024, 층마다 `in` = 앞 층 `out`, 마지막 층 `out` = `classes.length`
3. `W`는 `out`줄 × 줄마다 `in`개, `b`는 `out`개
4. 마지막 층만 `softmax`, 나머지는 `relu`
5. `classes`의 id가 모두 `web/classes.json`에 있음, `threshold`의 id가 모두 `classes`에 있음
6. `check.input`을 계산한 결과와 `check.output`의 차이가 모두 **1e-4 이하** (어긋나면 개발 정보 칸에 표시)

## 숫자 규칙

- 소수는 유효숫자 6자리면 충분해요 (`f"{v:.6g}"`). 내보낸 숫자로 다시 계산해도 torch 결과와 차이 약 2e-6
- `threshold`는 소수 그대로 (0.98, 0.991처럼 1에 가까워도 됨 — 분류기 확률이 0 아니면 1 쪽으로 몰려서 그래요. 화면 확률은 `calibration`으로 맞춰요)
- `calibration`의 `x` · `y`는 4자리

## 정규화를 첫 층에 합치는 방법 (준형)

학습 때 입력을 `(x − mean) / std`로 맞췄다면, 첫 층을 이렇게 바꿔서 내보내면 웹은 정규화를 몰라도 돼요.

```
W' = W / std          (각 입력 열 i를 std[i]로 나눔)
b' = b − W' · mean
→ W'·x + b' = W·((x − mean) / std) + b
```

`src/train_head.py`의 `export_layers()`가 이미 이렇게 해요.

## 내보내는 코드 예시 (준형)

지금 `train_head.py`의 `to_json()` 결과에서 바꿀 곳은 네 군데예요.

- `"note"` 빼기
- `"input"`의 `"normalize"`를 `"folded"`로, `"sample_rate": 16000` 넣기
- `"threshold"` 넣기 (오알림 목표로 고른 값, 알림 대상 클래스만)
- `"calibration"`(지금 `calibration_mlp.json`에서 `version` · `score` · `model`을 뺀 것)과 `"check"` 넣기

```python
def to_json(layers, names, name, info, train_on, n_train, threshold, cal, check_x):
    r = lambda a: [float(f"{v:.6g}") for v in np.ravel(a)]
    layers_out = [{"in": L["in"], "out": L["out"], "activation": L["activation"],
                   "W": [r(row) for row in L["W"]], "b": r(L["b"])} for L in layers]
    check_y = forward_np(layers_out, np.asarray(check_x))     # 반올림한 숫자로 계산한 값
    return {
        "version": 1, "name": "head_v1", "model": name,
        "input": {"type": "yamnet_embedding", "dim": 1024, "window_s": 0.975, "sample_rate": 16000,
                  "l2_normalize": False, "normalize": "folded"},
        "classes": names,
        "layers": layers_out,
        "threshold": {c: float(threshold[c]) for c in threshold},
        "calibration": {k: cal[k] for k in ("method", "eval", "levels", "classes")},
        "check": {"input": [r(x) for x in check_x], "output": [r(y) for y in check_y]},
        "train": {"date": str(date.today()), "train_on": train_on, "n_windows": int(n_train), **info},
    }
```

`check_x`는 val 사이렌 조각 1개 + 배경 조각 1개 정도면 돼요 (임베딩 그대로, `float32`).

## JS 계산 예시 (하민, H6에서 씀)

```js
// 분류기 파일 읽기 + 확인
export async function loadHead(url, knownIds) {
  const head = await (await fetch(url)).json();
  const err = checkHead(head, knownIds);
  if (err) throw new Error(`분류기 파일 오류: ${err}`);
  head.layers.forEach((L) => {                 // 계산이 빠르도록 평평한 Float32Array로
    L.Wf = new Float32Array(L.out * L.in);
    L.W.forEach((row, o) => L.Wf.set(row, o * L.in));
    L.bf = Float32Array.from(L.b);
  });
  const diff = Math.max(...head.check.input.flatMap((x, k) =>
    runHead(head, x).map((p, i) => Math.abs(p - head.check.output[k][i]))));
  head.checkDiff = diff;                         // 개발 정보 칸에 표시 (1e-4 넘으면 경고)
  return head;
}

function checkHead(h, knownIds) {
  if (h.version !== 1) return `version ${h.version}`;
  const inp = h.input || {};
  if (inp.dim !== 1024 || inp.l2_normalize !== false || inp.normalize !== 'folded') return 'input';
  let n = 1024;
  for (const [k, L] of h.layers.entries()) {
    const last = k === h.layers.length - 1;
    if (L.in !== n) return `layers[${k}].in`;
    if (L.W.length !== L.out || L.W.some((row) => row.length !== L.in) || L.b.length !== L.out) return `layers[${k}] 모양`;
    if (L.activation !== (last ? 'softmax' : 'relu')) return `layers[${k}].activation`;
    n = L.out;
  }
  if (n !== h.classes.length) return '마지막 층 out ≠ classes 개수';
  if (h.classes.some((id) => !knownIds.has(id))) return 'classes.json에 없는 클래스';
  if (Object.keys(h.threshold).some((id) => !h.classes.includes(id))) return 'threshold 클래스';
  return null;
}

// 임베딩(1,024개) → 클래스 확률 배열 (h.classes 순서)
export function runHead(h, embedding) {
  let x = Float32Array.from(embedding);
  for (const L of h.layers) {
    const W = L.Wf ?? Float32Array.from(L.W.flat());
    const b = L.bf ?? L.b;
    const y = new Float32Array(L.out);
    for (let o = 0; o < L.out; o++) {
      let s = b[o];
      const base = o * L.in;
      for (let i = 0; i < L.in; i++) s += W[base + i] * x[i];
      y[o] = L.activation === 'relu' ? Math.max(0, s) : s;
    }
    if (L.activation === 'softmax') {
      const m = Math.max(...y);
      let sum = 0;
      for (let o = 0; o < y.length; o++) { y[o] = Math.exp(y[o] - m); sum += y[o]; }
      for (let o = 0; o < y.length; o++) y[o] /= sum;
    }
    x = y;
  }
  return Array.from(x);
}

// 사용 예
// const head = await loadHead('models/head_v1.json', new Set(classes.map((c) => c.id)));
// const p = runHead(head, embedding);                       // [사이렌, 경적, 배경]
// const scores = Object.fromEntries(head.classes.map((id, i) => [id, p[i]]));
// 알림 판단: scores[id] >= head.threshold[id]  (3번 중 2번 규칙은 alert.js 그대로)
```

계산량은 mlp 기준 곱하기 약 26만 번이라 폰에서도 몇 ms 안쪽일 거예요. 실제 시간은 H6에서 개발 정보 칸에 "임베딩 ms + 분류기 ms"로 표시해서 확인해요.

## 바뀌면 이렇게

| 상황 | 할 일 |
|---|---|
| 같은 구조로 다시 학습 | `name`을 `head_v2`로 올리고 새 파일 `web/models/head_v2.json`. 웹은 읽을 파일 이름만 바꿈 |
| 형식 자체를 바꿔야 함 (예: 새 activation) | 이 문서를 먼저 고치는 PR (하민) → `version` 2 |
| 클래스 추가 (예: 경보음 켜기) | `classes.yaml` · `classes.json` 먼저, 그다음 분류기 다시 학습 |
