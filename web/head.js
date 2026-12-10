// 작은 분류기(head): YAMNet 임베딩 1,024개 → 클래스 확률 (사이렌 · 경적 · 배경)
// 파일 형식은 docs/head-format.md. 브라우저와 상관없는 계산이라 node로도 시험할 수 있다.

export const HEAD_URL = 'models/head_v1.json';
export const CHECK_MAX_DIFF = 1e-4; // check 칸과 이보다 크게 다르면 웹 계산이 어긋난 것

// classes.json에 있는 모든 id (배경처럼 알림 대상이 아닌 클래스도 포함) → 확인 5번에 씀
// names: id → 한국어 이름 (배경 표시용)
export async function loadClassInfo(url = 'classes.json') {
  const res = await fetch(url, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`classes.json을 읽지 못했어요 (${res.status})`);
  const { classes } = await res.json();
  return {
    ids: new Set(classes.map((c) => c.id)),
    names: Object.fromEntries(classes.map((c) => [c.id, c.name_ko])),
  };
}

// 분류기 파일 읽기 + 확인 6가지. 하나라도 틀리면 throw → 부르는 쪽은 YAMNet 방식으로
export async function loadHead(url, knownIds) {
  return prepareHead(await fetchHeadJson(url), knownIds);
}

// 파일만 받기 (확인 · 준비 전). main.js가 모델과 같이 미리 받아 둘 때 씀
export async function fetchHeadJson(url = HEAD_URL) {
  const res = await fetch(url, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`분류기 파일을 읽지 못했어요 (${res.status})`);
  return res.json();
}

// fetch 없이 확인 · 준비만 (node 시험용으로 따로 둠)
export function prepareHead(head, knownIds) {
  const err = checkHead(head, knownIds);
  if (err) throw new Error(`분류기 파일 오류: ${err}`);

  // 계산이 빠르도록 평평한 Float32Array로 바꾸고, 큰 원본 배열은 버린다 (메모리 절약)
  for (const L of head.layers) {
    L.Wf = new Float32Array(L.out * L.in);
    L.W.forEach((row, o) => L.Wf.set(row, o * L.in));
    L.bf = Float32Array.from(L.b);
    delete L.W;
  }

  // 확인 6: check 입력을 계산해 Python 출력과 비교
  let diff = 0;
  head.check.input.forEach((x, k) => {
    runHead(head, x).forEach((p, i) => {
      diff = Math.max(diff, Math.abs(p - head.check.output[k][i]));
    });
  });
  head.checkDiff = diff;
  if (!(diff <= CHECK_MAX_DIFF)) throw new Error(`분류기 계산이 Python과 달라요 (차이 ${diff.toExponential(1)})`);
  return head;
}

// 확인 1 ~ 5 (틀린 곳을 글로 돌려주고, 맞으면 null)
function checkHead(h, knownIds) {
  if (h.version !== 1) return `version ${h.version}`;
  const inp = h.input || {};
  if (inp.dim !== 1024 || inp.l2_normalize !== false || inp.normalize !== 'folded') return 'input';
  if (!Array.isArray(h.layers) || h.layers.length === 0) return 'layers 없음';
  let n = 1024;
  for (const [k, L] of h.layers.entries()) {
    const last = k === h.layers.length - 1;
    if (L.in !== n) return `layers[${k}].in`;
    if (!Array.isArray(L.W) || L.W.length !== L.out || L.W.some((row) => row.length !== L.in) ||
        !Array.isArray(L.b) || L.b.length !== L.out) return `layers[${k}] 모양`;
    if (L.activation !== (last ? 'softmax' : 'relu')) return `layers[${k}].activation`;
    n = L.out;
  }
  if (!Array.isArray(h.classes) || n !== h.classes.length) return '마지막 층 out ≠ classes 개수';
  if (h.classes.some((id) => !knownIds.has(id))) return 'classes.json에 없는 클래스';
  if (!h.threshold || Object.keys(h.threshold).some((id) => !h.classes.includes(id))) return 'threshold 클래스';
  if (!h.check?.input?.length || h.check.input.length !== h.check.output?.length) return 'check';
  return null;
}

// 임베딩(1,024개) → 클래스 확률 배열 (h.classes 순서)
export function runHead(h, embedding) {
  let x = Float32Array.from(embedding);
  for (const L of h.layers) {
    const W = L.Wf;
    const b = L.bf;
    const y = new Float32Array(L.out);
    for (let o = 0; o < L.out; o++) {
      let s = b[o];
      const base = o * L.in;
      for (let i = 0; i < L.in; i++) s += W[base + i] * x[i];
      y[o] = L.activation === 'relu' ? Math.max(0, s) : s;
    }
    if (L.activation === 'softmax') {
      let m = -Infinity;
      for (let o = 0; o < y.length; o++) m = Math.max(m, y[o]);
      let sum = 0;
      for (let o = 0; o < y.length; o++) { y[o] = Math.exp(y[o] - m); sum += y[o]; }
      for (let o = 0; o < y.length; o++) y[o] /= sum;
    }
    x = y;
  }
  return Array.from(x);
}

// 분류기 확률 → 알림 엔진이 받는 모양 (classifier.analyze의 결과와 같게)
// targets: loadTargets() 결과 (이름 · 우선순위 · 긴급도는 그대로, 기준 점수만 분류기 것으로 바꿈)
// names: id → 한국어 이름 (배경처럼 targets에 없는 클래스 표시용)
export function scoreWithHead(h, probs, targets, names = {}) {
  const p = Object.fromEntries(h.classes.map((id, i) => [id, probs[i]]));
  const scored = targets
    .filter((t) => t.id in h.threshold)
    .map((t) => ({ ...t, score: p[t.id] ?? 0, threshold: h.threshold[t.id], label: h.name }));
  const top = h.classes
    .map((id) => ({ label: id, name: names[id] ?? id, score: p[id] }))
    .sort((a, b) => b.score - a.score);
  return { top, targets: scored, windows: 1 };
}