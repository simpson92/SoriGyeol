// 소리결: 마이크 입력을 받아 소리 크기(dBFS)와 소리 종류를 화면에 보여 준다.
// 소리는 브라우저 안에서만 분석하고 저장·전송하지 않는다.

import { loadModels, loadTargets, analyze, embed, MEDIAPIPE_VERSION } from './classifier.js';
import { createStereoProbe, judgeStereo } from './stereo.js';
import { createAlertEngine } from './alert.js';
import { createApproachTracker, TREND_TEXT } from './approach.js';
import { HEAD_URL, loadClassInfo, fetchHeadJson, prepareHead, runHead, scoreWithHead } from './head.js';
import { yamnetTables, headTables, calibrate } from './calibration.js';
import { createRecorder } from './recorder.js';

// ── 소리 크기 표시 설정 ──
const MIN_DB = -80;          // 화면에 표시할 가장 작은 값
const QUIET_DB = -50;        // 이보다 작으면 '조용함'
const LOUD_DB = -20;         // 이보다 크면 '큼'
const HISTORY_SECONDS = 10;  // 그래프에 보여 줄 시간
const PEAK_HOLD_MS = 1500;   // 최대값 표시를 유지하는 시간

// ── 소리 분류 설정 ──
// YAMNet은 0.975초(16kHz 15,600샘플) 단위로 본다. 1초를 넣으면 남는 0.025초에 빈 소리를 채운
// 두 번째 결과가 생기므로, 최근 0.975초만 넣어 결과를 1개로 맞춘다. Python 평가·임베딩도 같은 방식 (11-20)
const WINDOW_SEC = 0.975;
const CLASSIFY_EVERY_SEC = 0.5; // 0.5초마다 최근 0.975초를 분석
// ── 알림 설정 ──
// 진동 패턴 (ms): 긴급 = 길게 3회, 주의 = 짧게 2회. iPhone Safari는 진동을 지원하지 않아 화면 깜빡임만 동작
const VIBRATE = { urgent: [500, 200, 500, 200, 500], normal: [100, 150, 100] };
const FLASH_MS = 1500;       // 화면 깜빡임 시간 (초당 2회 → 광과민 기준인 초당 3회 미만)

// ── 방향 실험 설정 ──
const STEREO_EVERY_MS = 250; // 측정값 갱신 간격
const STEREO_MIN_DB = -50;   // 이보다 작은 소리는 측정하지 않음 (잡음만 있을 때 값이 튀지 않게)

const el = {
  start: document.getElementById('startBtn'),
  stop: document.getElementById('stopBtn'),
  status: document.getElementById('status'),
  db: document.getElementById('dbValue'),
  label: document.getElementById('levelLabel'),
  meter: document.getElementById('meter'),
  fill: document.getElementById('meterFill'),
  peak: document.getElementById('meterPeak'),
  canvas: document.getElementById('history'),
  info: document.getElementById('info'),
  soundCard: document.getElementById('soundCard'),
  soundName: document.getElementById('soundName'),
  soundDetail: document.getElementById('soundDetail'),
  soundTrend: document.getElementById('soundTrend'),
  soundHint: document.getElementById('soundHint'),
  alertTitle: document.getElementById('alertTitle'),
  trendInfo: document.getElementById('trendInfo'),
  topList: document.getElementById('topList'),
  modelStatus: document.getElementById('modelStatus'),
  stVerdict: document.getElementById('stereoVerdict'),
  stChannels: document.getElementById('stChannels'),
  stLeft: document.getElementById('stLeft'),
  stRight: document.getElementById('stRight'),
  stDiff: document.getElementById('stDiff'),
  stCorr: document.getElementById('stCorr'),
  stLag: document.getElementById('stLag'),
  thresholds: document.getElementById('thresholds'),
  embedInfo: document.getElementById('embedInfo'),
  scoreMode: document.getElementById('scoreMode'),
  headInfo: document.getElementById('headInfo'),
  recToggle: document.getElementById('recToggle'),
  recSave: document.getElementById('recSave'),
  recInfo: document.getElementById('recInfo'),
  flash: document.getElementById('flash'),
  flashText: document.getElementById('flashText'),
  dev: document.querySelector('.dev-card'),
};

// 오디오 상태
let stream = null;
let audioCtx = null;
let analyser = null;
let captureNode = null;
let samples = null;
let rafId = null;

// 소리 크기 상태
let history = [];            // [{t, db}]
let peakDb = MIN_DB;
let peakAt = 0;
let shownDb = MIN_DB;        // 숫자가 너무 빨리 바뀌지 않게 부드럽게 만든 값

// 소리 분류 상태
let classifier = null;
let embedder = null;         // YAMNet 임베딩 모델 (못 불러오면 null, 분류는 그대로 동작)
let lastEmbedding = null;    // 최근 0.975초 임베딩 1,024개 (H6 작은 분류기의 입력)
let targets = [];            // 알림 대상 클래스 (web/classes.json에서 읽음)
let head = null;             // 작은 분류기 (web/models/head_v1.json, 못 불러오면 null → YAMNet 방식만)
let classNames = {};         // id → 한국어 이름 (배경 표시용)
let scoreMode = 'yamnet';    // 'yamnet' = YAMNet 라벨 묶음 max · 'head' = 임베딩 → 분류기 (개발 정보 칸에서 전환)
let calTables = { yamnet: new Map(), head: new Map() }; // 점수 → 확률 변환표 (방식마다 따로, H3)
let ring = null;            // 최근 1초 오디오 (원형 버퍼)
let ringPos = 0;
let ringFilled = 0;
let sinceLastClassify = 0;
const alertEngine = createAlertEngine();
const approach = createApproachTracker(); // 가까워지는 중 / 멀어지는 중
const recorder = createRecorder();         // 기록(CSV), 개발 정보 칸의 버튼으로 시작 · 저장
let wakeLock = null;
let flashTimer = null;

// 방향 실험 상태
let stereoProbe = null;
let channelCount = null;
let lastStereoAt = 0;

// ─────────────────────────── 공통 ───────────────────────────

function setStatus(text, isError = false) {
  el.status.textContent = text;
  el.status.classList.toggle('is-error', isError);
}

function setModelStatus(text, isError = false) {
  el.modelStatus.textContent = text;
  el.modelStatus.classList.toggle('is-error', isError);
}

// 값이 바뀔 때만 DOM에 쓴다 (소리 크기는 매 프레임 갱신이라, 같은 값을 다시 써서 생기는 스타일 재계산을 줄임)
function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}
function setClass(node, name) {
  if (node.className !== name) node.className = name;
}

// 개발 정보 칸이 열려 있는지. 닫혀 있으면 화면에 안 보이는 측정(방향 실험 · YAMNet 방식의 임베딩)은 건너뛴다
// (알림 판단에는 쓰지 않는 값이라 감지 · 알림 동작은 그대로)
const devOpen = () => el.dev.open;

// ─────────────────────────── 소리 크기 ───────────────────────────

function toPercent(db) {
  const clamped = Math.max(MIN_DB, Math.min(0, db));
  return ((clamped - MIN_DB) / -MIN_DB) * 100;
}

function levelOf(db) {
  if (db < QUIET_DB) return { key: 'quiet', text: '조용함' };
  if (db < LOUD_DB) return { key: 'normal', text: '보통' };
  return { key: 'loud', text: '큼' };
}

// 한 프레임의 RMS를 dBFS로 바꾼다 (최대 크기 = 0 dBFS)
function measureDb() {
  analyser.getFloatTimeDomainData(samples);
  let sum = 0;
  for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
  const rms = Math.sqrt(sum / samples.length);
  return rms > 0 ? 20 * Math.log10(rms) : -Infinity;
}

function renderLevel(rawDb, now) {
  // 완전한 무음(-Infinity)도 화면 최솟값으로 맞춘다
  const db = Number.isFinite(rawDb) ? Math.max(rawDb, MIN_DB) : MIN_DB;

  // 표시용 값: 올라갈 때는 바로, 내려갈 때는 천천히
  shownDb = db > shownDb ? db : shownDb * 0.9 + db * 0.1;

  if (db > peakDb || now - peakAt > PEAK_HOLD_MS) {
    peakDb = db;
    peakAt = now;
  }

  const level = levelOf(shownDb);
  setText(el.db, shownDb <= MIN_DB + 0.5 ? `≤${MIN_DB}` : shownDb.toFixed(0));
  setText(el.label, level.text);
  setClass(el.label, `level-label is-${level.key}`);
  setClass(el.fill, `meter-fill is-${level.key}`);
  el.fill.style.width = `${toPercent(shownDb)}%`;
  el.peak.style.left = `calc(${toPercent(peakDb)}% - 3px)`;
  const valueNow = String(Math.round(Math.max(MIN_DB, shownDb)));
  if (el.meter.getAttribute('aria-valuenow') !== valueNow) el.meter.setAttribute('aria-valuenow', valueNow);

  drawHistory(now);
}

let historyCtx = null; // 캔버스 2D 컨텍스트 (한 번만 가져옴)

function drawHistory(now) {
  const canvas = el.canvas;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = historyCtx ??= canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const y = (db) => h - (toPercent(db) / 100) * h;

  // '조용함'과 '큼' 기준선
  ctx.strokeStyle = '#d5dceb';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  for (const ref of [QUIET_DB, LOUD_DB]) {
    ctx.beginPath();
    ctx.moveTo(0, y(ref));
    ctx.lineTo(w, y(ref));
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // 최근 HISTORY_SECONDS 동안의 값
  const start = now - HISTORY_SECONDS * 1000;
  // 오래된 값은 앞에서부터 뺀다 (매 프레임 새 배열을 만들던 filter 대신)
  let old = 0;
  while (old < history.length && history[old].t < start) old++;
  if (old) history.splice(0, old);
  if (history.length < 2) return;

  ctx.strokeStyle = '#2862c9';
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((p, i) => {
    const x = ((p.t - start) / (HISTORY_SECONDS * 1000)) * w;
    const yy = y(p.db);
    if (i === 0) ctx.moveTo(x, yy);
    else ctx.lineTo(x, yy);
  });
  ctx.stroke();
}

function loop(now) {
  const db = measureDb();
  history.push({ t: now, db: Number.isFinite(db) ? Math.max(db, MIN_DB) : MIN_DB });
  approach.push(db, now);
  renderLevel(db, now);
  if (stereoProbe && devOpen() && now - lastStereoAt >= STEREO_EVERY_MS) {
    lastStereoAt = now;
    renderStereo(db);
  }
  rafId = requestAnimationFrame(loop);
}

// ─────────────────────────── 방향 실험 ───────────────────────────

function fmtDb(v) {
  return Number.isFinite(v) ? `${v.toFixed(1)} dBFS` : '무음';
}

function renderStereo(db) {
  el.stChannels.textContent = channelCount ?? '알 수 없음';
  if (!(db >= STEREO_MIN_DB)) return; // 소리가 작으면 이전 값을 유지

  const r = stereoProbe.read();
  const verdict = judgeStereo(channelCount, r);
  el.stVerdict.textContent = verdict.text;
  el.stVerdict.className = `dev-verdict is-${verdict.key}`;

  el.stLeft.textContent = fmtDb(r.dbL);
  el.stRight.textContent = fmtDb(r.dbR);
  el.stDiff.textContent = r.diffDb === null ? '—' : `${r.diffDb > 0 ? '+' : ''}${r.diffDb.toFixed(1)} dB`;
  el.stCorr.textContent = r.corr0.toFixed(3);
  el.stLag.textContent = verdict.key === 'stereo'
    ? `${r.bestLag > 0 ? '+' : ''}${r.bestLag} 샘플 (${r.bestLagUs.toFixed(0)}µs, 상관 ${r.bestCorr.toFixed(2)})`
    : '—';
}

function resetStereo() {
  el.stVerdict.textContent = '감지를 시작하면 이 기기가 마이크를 몇 채널로 주는지 확인해요.';
  el.stVerdict.className = 'dev-verdict';
  for (const k of ['stChannels', 'stLeft', 'stRight', 'stDiff', 'stCorr', 'stLag']) el[k].textContent = '—';
}

// ─────────────────────────── 소리 분류 ───────────────────────────

async function prepareClassifier() {
  try {
    const t0 = performance.now();
    // 분류기 파일(약 2.6MB)은 모델과 같이 받기 시작한다 (전에는 모델이 다 준비된 뒤에 받기 시작했음)
    const headLoading = fetchHead();
    let models;
    [models, targets] = await Promise.all([loadModels(), loadTargets()]);
    ({ classifier, embedder } = models);
    calTables.yamnet = yamnetTables(targets);
    if (models.embedderError) console.error('임베딩 모델 실패:', models.embedderError);
    const names = targets.map((t) => t.name).join(', ') || '없음';
    setModelStatus(`모델 준비 완료 (${((performance.now() - t0) / 1000).toFixed(1)}초) · 알림 대상: ${names}`);
    el.embedInfo.textContent = embedder
      ? `임베딩: 준비 완료 (MediaPipe ${MEDIAPIPE_VERSION}) · 감지를 시작하면 0.5초마다 1,024개를 꺼내요`
      : `임베딩: 모델을 불러오지 못했어요 (${models.embedderError?.message ?? '알 수 없음'}) · 분류는 그대로 동작`;
    await prepareHeadModel(headLoading);
  } catch (err) {
    console.error(err);
    setModelStatus('소리 분류 모델을 불러오지 못했어요. 인터넷 연결을 확인하고 새로고침해 주세요. (소리 크기는 계속 볼 수 있어요)', true);
  }
}

// 분류기 파일 읽기 시작 (확인 · 준비는 prepareHeadModel에서). 실패해도 여기서는 오류를 내지 않고 넘긴다
function fetchHead() {
  const t0 = performance.now();
  return Promise.all([loadClassInfo(), fetchHeadJson(HEAD_URL)])
    .then(([info, raw]) => ({ info, raw, ms: performance.now() - t0 }), (error) => ({ error }));
}

// 작은 분류기 불러오기 (H6). 실패하면 YAMNet 방식만 쓰고, 알림은 그대로 동작
async function prepareHeadModel(headLoading) {
  const headOption = el.scoreMode.querySelector('option[value="head"]');
  try {
    const { info, raw, ms, error } = await headLoading;
    if (error) throw error;
    const t0 = performance.now();
    classNames = info.names;
    head = prepareHead(raw, info.ids);
    calTables.head = headTables(head);
    const loadMs = ms + (performance.now() - t0); // 받기 + 확인 · 준비
    headOption.disabled = !embedder; // 분류기 입력이 임베딩이라 임베딩 모델이 없으면 못 씀
    el.headInfo.textContent =
      `분류기: ${head.name} (${head.model} · ${[1024, ...head.layers.map((L) => L.out)].join('→')})` +
      ` · 불러오기 ${loadMs.toFixed(0)}ms · checkDiff ${head.checkDiff.toExponential(1)} (1e-4 이하 통과)` +
      (embedder ? '' : ' · 임베딩 모델이 없어 쓸 수 없어요');
    // 폰 시험용: 주소 끝에 ?score=head를 붙이면 분류기 방식으로 시작
    if (embedder && new URLSearchParams(location.search).get('score') === 'head') setScoreMode('head');
  } catch (err) {
    console.error('분류기 실패:', err);
    head = null;
    headOption.disabled = true;
    el.headInfo.textContent = `분류기: 쓸 수 없어요 (${err.message}) · YAMNet 방식으로 동작`;
  }
}

function setScoreMode(mode) {
  scoreMode = mode === 'head' && head && embedder ? 'head' : 'yamnet';
  el.scoreMode.value = scoreMode;
  alertEngine.reset(); // 방식마다 기준 점수가 달라서 이전 3구간 기록과 섞이면 안 됨
  delete el.info.dataset.classifyMs;
  delete el.info.dataset.headMs;
  renderThresholds();
  updateInfo();
}

// AudioWorklet에서 2048 샘플씩 들어오는 소리를 최근 0.975초 버퍼에 쌓는다
function onAudioChunk(chunk) {
  // 한 샘플씩 나머지 연산하던 것을 끝까지 / 앞부분 두 번 복사로 (결과는 같음)
  const src = chunk.length > ring.length ? chunk.subarray(chunk.length - ring.length) : chunk;
  const first = Math.min(src.length, ring.length - ringPos);
  ring.set(src.subarray(0, first), ringPos);
  ring.set(src.subarray(first), 0);
  ringPos = (ringPos + src.length) % ring.length;
  ringFilled = Math.min(ring.length, ringFilled + chunk.length);
  sinceLastClassify += chunk.length;

  const every = Math.round(audioCtx.sampleRate * CLASSIFY_EVERY_SEC);
  if (classifier && ringFilled === ring.length && sinceLastClassify >= every) {
    // 남는 샘플을 버리지 않고 다음 간격에 넘긴다 → 평균 0.5초마다 (0으로 되돌리면 2,048샘플 단위라 48kHz에서 0.512초였음, 12-08)
    // 나머지만 남겨서 모델을 기다리느라 쌓인 경우에도 한꺼번에 여러 번 돌지 않게 한다
    sinceLastClassify %= every;
    classifyNow();
  }
}

function classifyNow() {
  // 원형 버퍼를 시간 순서대로 펼친다
  const windowed = new Float32Array(ring.length);
  windowed.set(ring.subarray(ringPos));
  windowed.set(ring.subarray(0, ringPos), ring.length - ringPos);

  // 같은 0.975초로 임베딩 1개 (분류기 방식의 입력, YAMNet 방식에서도 개발 정보 칸에 표시)
  lastEmbedding = null; // 이번 구간 임베딩이 없으면 지난 구간 것을 쓰지 않게
  // YAMNet 방식에서 임베딩은 개발 정보 칸 표시용뿐이라 칸이 닫혀 있으면 건너뛴다 (0.5초마다 약 13~20ms 절약)
  if (embedder && (scoreMode === 'head' || devOpen())) {
    const t1 = performance.now();
    const { vector, windows } = embed(embedder, windowed, audioCtx.sampleRate);
    renderEmbedding(vector, windows, performance.now() - t1);
  } else {
    delete el.info.dataset.embedMs; // 계산하지 않은 구간 시간이 합계에 남지 않게
    delete el.info.dataset.embedWindows;
  }

  let result;
  if (scoreMode === 'head' && head && lastEmbedding) {
    // 분류기 방식: 임베딩 → 분류기 → 클래스 확률 (YAMNet 521개 분류는 돌리지 않음)
    const t2 = performance.now();
    const probs = runHead(head, lastEmbedding);
    el.info.dataset.headMs = (performance.now() - t2).toFixed(1);
    result = { ...scoreWithHead(head, probs, targets, classNames), mode: 'head' };
  } else {
    // YAMNet 방식 (분류기 방식인데 이번 구간 임베딩이 없을 때도 이쪽으로)
    const t0 = performance.now();
    result = { ...analyze(classifier, windowed, audioCtx.sampleRate, targets), mode: 'yamnet' };
    el.info.dataset.classifyMs = (performance.now() - t0).toFixed(0);
    el.info.dataset.windows = String(result.windows);
  }

  renderSound(result);
}

// 개발 정보 칸: 임베딩 개수 · 앞 3개 값 · L2 크기 (같은 소리로 Python과 대조할 때 씀, 11-22 대조 표와 같은 항목)
function renderEmbedding(vector, windows, ms) {
  lastEmbedding = vector;
  el.info.dataset.embedMs = ms.toFixed(0);
  el.info.dataset.embedWindows = String(windows);
  if (!vector) {
    el.embedInfo.textContent = `임베딩: 결과가 1,024개가 아니에요 (조각 ${windows}개)`;
    return;
  }
  let sq = 0;
  for (let i = 0; i < vector.length; i++) sq += vector[i] * vector[i];
  el.embedInfo.textContent =
    `임베딩: ${vector.length}개 · 앞 3개 ${Array.from(vector.slice(0, 3), (x) => x.toFixed(4)).join(', ')}` +
    ` · L2 ${Math.sqrt(sq).toFixed(4)} · 조각 ${windows}개`;
}

// 변환표는 점수를 실제로 낸 방식 것으로 고른다 (12-08 검수: 분류기 방식인데 그 구간 임베딩이 없어
// YAMNet 점수로 대신 판단할 때 분류기 변환표를 쓰면 확률 · 등급이 엉뚱하게 나옴)
const tablesFor = (mode) => (mode === 'head' ? calTables.head : calTables.yamnet);

// 화면에 보여 줄 '믿을 만한 정도': 변환표가 있으면 "확실 · 확률 97%", 없으면 "점수 59%" (H3)
function scoreText(mode, id, score) {
  const c = calibrate(tablesFor(mode), id, score);
  return c ? `${c.level} · 확률 ${Math.round(c.prob * 100)}%` : `점수 ${Math.round(score * 100)}%`;
}

// 알림이 확정됐을 때 소리 이름 아래에 보여 줄 설명 (무슨 소리인지 · 어떻게 하면 좋은지)
// 키는 classes.json의 id. 새 클래스를 켜면 여기에도 한 줄 추가 (없으면 설명 줄은 비어 있음)
const SOUND_HINT = {
  siren: '구급차 · 경찰차 · 소방차가 가까이 있을 수 있어요. 길을 비키고 주변을 살펴보세요.',
  horn: '차나 오토바이가 경적을 울렸어요. 걸음을 멈추고 주변 차를 확인하세요.',
};
const ALERT_TITLE = { urgent: '위험한 소리가 감지되었어요!', normal: '주의할 소리가 들려요' };

function renderSound({ top, targets: scored, mode }) {
  const now = performance.now();
  // 서로 다른 클래스를 비교할 수 있게 변환표 확률을 붙여 넘김 (없으면 alert.js가 점수 ÷ 기준으로 비교)
  // mode도 붙여 둠 → 화면에 2초 유지하는 동안에도 확정 때 방식의 변환표로 표시
  const tables = tablesFor(mode);
  const ranked = scored.map((t) => ({ ...t, mode, rank: calibrate(tables, t.id, t.score)?.prob }));
  const { fire, fired, alertTarget, showing, pending } = alertEngine.update(ranked, now);

  // 진동 · 깜빡임은 이번에 울릴 소리 기준 (카드에 보이는 소리가 재알림 대기 중이면 서로 다를 수 있음)
  if (fire) notify(alertTarget);

  if (showing) {
    // 확정 때 점수를 유지 (2초 유지 중 지금 점수가 0으로 떨어져도 "0%"로 보이지 않게, 안건 ④)
    el.soundCard.className = `sound-card is-${showing.level}`;
    el.alertTitle.textContent = ALERT_TITLE[showing.level] ?? ALERT_TITLE.urgent;
    el.soundName.textContent = showing.name;
    el.soundHint.textContent = SOUND_HINT[showing.id] ?? '';
    el.soundDetail.textContent =
      `${showing.level === 'urgent' ? '긴급' : '주의'} · ${scoreText(showing.mode, showing.id, showing.score)}`;
  } else if (pending) {
    el.soundCard.className = 'sound-card';
    el.soundName.textContent = `${pending.name}?`;
    el.soundDetail.textContent = `확인 중… (${scoreText(pending.mode, pending.id, pending.score)})`;
  } else {
    el.soundCard.className = 'sound-card';
    el.soundName.textContent = top[0] ? top[0].name : '—';
    // 이름만 바꾸면 앞 알림의 "긴급 · …" 글자가 남아 "테레민 / 긴급 · …"처럼 보임 (12-08 집 폰 실측)
    el.soundDetail.textContent = '알림 대상 아님 · 기준 아래';
  }

  renderTopList(top);

  const trend = approach.judge(showing?.id ?? null);
  renderTrend(trend);

  // 기록 중이면 이번 판단을 한 줄 추가 (dB는 가장 최근 프레임 값)
  recorder.add({ mode, top, scored, fired, showing, pending, trend, db: history.at(-1)?.db });
  renderRecInfo();

  updateInfo();
}

// 비슷한 소리 순위: 줄을 매번 새로 만들지 않고 있는 줄의 글자만 바꾼다 (0.5초마다 갱신)
function renderTopList(top) {
  const rows = el.topList.children;
  if (rows.length !== top.length || rows[0]?.classList.contains('top-empty')) {
    el.topList.replaceChildren(...top.map(() => {
      const li = document.createElement('li');
      const name = document.createElement('span');
      name.className = 'name';
      const score = document.createElement('span');
      score.className = 'score';
      li.append(name, score);
      return li;
    }));
  }
  top.forEach((t, i) => {
    const li = rows[i];
    const pct = `${Math.round(t.score * 100)}%`;
    li.title = `${t.name} ${pct}`;
    setText(li.firstChild, t.name);
    setText(li.lastChild, pct);
  });
}

// 확정된 사이렌·경적이 화면에 있을 때만 '가까워지는 중 / 멀어지는 중'을 덧붙인다 (애매하면 빈칸)
// 자리는 항상 잡아 두어 표시가 생기고 사라질 때 카드 높이가 바뀌지 않게 한다
function renderTrend({ state, slope, up, down, off = 0 }) {
  el.soundTrend.className = state ? `sound-trend is-${state}` : 'sound-trend';
  el.soundTrend.textContent = state ? TREND_TEXT[state] : '';
  el.trendInfo.textContent = slope === null
    ? '소리 크기 변화: 알림 대상이 확정되면 계산해요'
    : `소리 크기 변화: ${slope > 0 ? '+' : ''}${slope.toFixed(1)} dB/초` +
      ` · 커짐 연속 ${up}번(2번이면 표시) · 작아짐 연속 ${down}번(3번이면 표시)` +
      (state ? ` → ${TREND_TEXT[state]} (벗어남 ${off}/3)` : '');
}

function resetSound() {
  alertEngine.reset();
  approach.reset();
  renderTrend({ state: null, slope: null, up: 0, down: 0 });
  hideFlash();
  el.soundCard.className = 'sound-card';
  el.soundName.textContent = '—';
  el.soundDetail.textContent = '감지를 시작하면 0.5초마다 소리 종류를 판단해요.';
  const li = document.createElement('li');
  li.className = 'top-empty';
  li.textContent = '아직 결과가 없어요';
  el.topList.replaceChildren(li);
}

// ─────────────────────────── 알림 동작 ───────────────────────────

function notify(target) {
  // 진동 (Android Chrome 등 지원 기기만)
  if ('vibrate' in navigator) {
    navigator.vibrate(VIBRATE[target.level] ?? VIBRATE.normal);
  }
  // 화면 전체 깜빡임 (모든 기기). '지금 들리는 소리' 카드는 깜빡임 위에 그대로 보이게 둔다
  // (11-20 시험: 전체를 덮으면 '가까워지는 중' 같은 정보를 못 봄)
  document.body.classList.add('is-flashing');
  el.flashText.textContent = target.name;
  el.flash.className = `flash is-${target.level}`;
  el.flash.hidden = false;
  clearTimeout(flashTimer);
  flashTimer = setTimeout(hideFlash, FLASH_MS);
}

function hideFlash() {
  clearTimeout(flashTimer);
  document.body.classList.remove('is-flashing');
  el.flash.hidden = true;
  el.flash.className = 'flash';
}

// ─────────────────────────── 화면 켜짐 유지 ───────────────────────────
// 화면이 꺼지면 브라우저가 마이크를 멈추므로, 감지 중에는 화면이 꺼지지 않게 한다.

async function keepScreenOn() {
  if (!('wakeLock' in navigator)) return false;
  try {
    wakeLock = await navigator.wakeLock.request('screen');
    wakeLock.addEventListener('release', () => { wakeLock = null; });
    return true;
  } catch (err) {
    console.warn('화면 켜짐 유지 실패:', err);
    return false;
  }
}

function releaseScreen() {
  wakeLock?.release();
  wakeLock = null;
}

// 다른 앱에 갔다가 돌아오면 화면 켜짐 유지가 풀려 있으므로 다시 요청한다
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && stream && !wakeLock) keepScreenOn().then(updateStatusLine);
});

function updateStatusLine() {
  if (!stream) return;
  const base = classifier ? '소리를 듣고 있어요.' : '소리를 듣고 있어요. 분류 모델이 준비되면 소리 종류도 보여 드려요.';
  setStatus(wakeLock ? `${base} 화면 켜짐 유지 중` : `${base} 화면이 꺼지면 감지가 멈춰요`);
}

// ─────────────────────────── 시작 / 멈춤 ───────────────────────────

function updateInfo() {
  if (!audioCtx || !stream) return;
  const track = stream.getAudioTracks()[0];
  const settings = track.getSettings();
  const { classifyMs: ms, embedMs: ems, headMs: hms } = el.info.dataset;
  // 0.5초마다 걸리는 시간: YAMNet 방식 = 분류 + 임베딩, 분류기 방식 = 임베딩 + 분류기
  const parts = [];
  if (ms) parts.push(`분류 ${ms}ms (창 ${WINDOW_SEC}초, 결과 ${el.info.dataset.windows}개)`);
  if (ems) parts.push(`임베딩 ${ems}ms (결과 ${el.info.dataset.embedWindows}개)`);
  if (hms) parts.push(`분류기 ${hms}ms`);
  const total = [ms, ems, hms].reduce((sum, v) => sum + (v ? Number(v) : 0), 0);
  el.info.textContent =
    `샘플레이트 ${audioCtx.sampleRate}Hz · 마이크: ${track.label || '기본 마이크'}` +
    ` · 잡음 억제 ${settings.noiseSuppression ? '켜짐' : '꺼짐'}` +
    ` · MediaPipe ${MEDIAPIPE_VERSION}` +
    (parts.length ? ` · ${parts.join(' + ')} = ${total.toFixed(0)}ms / 0.5초마다` : '');
  renderThresholds();
}

// 알림 기준 점수는 사용자에게는 필요 없는 내부 설정이라 개발 정보 칸에만 보여 준다 (11-19 의논 ③-2)
// 분류기 방식이면 head_v1.json의 threshold, YAMNet 방식이면 classes.json의 threshold
function renderThresholds() {
  const useHead = scoreMode === 'head' && head;
  const list = useHead
    ? targets.filter((t) => t.id in head.threshold).map((t) => ({ name: t.name, threshold: head.threshold[t.id] }))
    : targets;
  const pct = (v) => `${+(v * 100).toFixed(1)}%`; // 0.991 → 99.1%
  const tables = useHead ? calTables.head : calTables.yamnet;
  const calNames = targets.filter((t) => tables.has(t.id)).map((t) => t.name);
  el.thresholds.textContent =
    `알림 기준 (${useHead ? head.name : 'YAMNet'}): ` +
    (list.map((t) => `${t.name} ${pct(t.threshold)}`).join(' · ') || '없음') +
    ` · 변환표: ${calNames.join(' · ') || '없음'}`;
}

async function start() {
  if (!window.isSecureContext) {
    setStatus('이 주소에서는 마이크를 쓸 수 없어요. https:// 주소나 localhost로 열어 주세요.', true);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus('이 브라우저는 마이크 입력을 지원하지 않아요. 최신 Chrome으로 열어 주세요.', true);
    return;
  }

  el.start.disabled = true;
  setStatus('마이크 권한을 확인하는 중이에요…');

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        // 사이렌·경적을 잡음으로 지우지 않도록 브라우저 보정을 끈다
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: { ideal: 2 }, // 방향 실험: 가능하면 2채널로 받는다
      },
      video: false,
    });
  } catch (err) {
    el.start.disabled = false;
    if (err.name === 'NotAllowedError') {
      setStatus('마이크 권한이 거부됐어요. 주소창 옆 자물쇠 아이콘에서 마이크를 허용한 뒤 다시 눌러 주세요.', true);
    } else if (err.name === 'NotFoundError') {
      setStatus('마이크를 찾지 못했어요. 마이크가 연결돼 있는지 확인해 주세요.', true);
    } else {
      setStatus(`마이크를 켜지 못했어요: ${err.name}`, true);
    }
    return;
  }

  audioCtx = new AudioContext();
  if (audioCtx.state === 'suspended') await audioCtx.resume();
  const source = audioCtx.createMediaStreamSource(stream);

  // 소리 크기용
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 2048;
  analyser.smoothingTimeConstant = 0;
  source.connect(analyser);             // 스피커로는 연결하지 않음 (하울링 방지)
  samples = new Float32Array(analyser.fftSize);

  // 방향 실험용: 채널을 나눠서 따로 측정
  channelCount = stream.getAudioTracks()[0].getSettings().channelCount ?? null;
  stereoProbe = createStereoProbe(audioCtx, source);
  lastStereoAt = 0;
  resetStereo();

  // 소리 분류용: AudioWorklet으로 오디오를 받아 최근 0.975초를 모은다
  // (내림: 44.1kHz 등에서 반올림으로 1샘플이 넘치면 빈 소리를 채운 결과가 하나 더 생길 수 있음)
  ring = new Float32Array(Math.floor(audioCtx.sampleRate * WINDOW_SEC));
  ringPos = 0;
  ringFilled = 0;
  sinceLastClassify = 0;
  try {
    await audioCtx.audioWorklet.addModule('capture-worklet.js');
    captureNode = new AudioWorkletNode(audioCtx, 'capture-processor');
    captureNode.port.onmessage = (e) => onAudioChunk(e.data);
    const mute = audioCtx.createGain();
    mute.gain.value = 0;                // 소리는 내보내지 않고, 처리만 계속되게 연결
    source.connect(captureNode).connect(mute).connect(audioCtx.destination);
  } catch (err) {
    console.error(err);
    setModelStatus('이 브라우저에서는 소리 분류를 할 수 없어요 (AudioWorklet 미지원). 소리 크기는 계속 볼 수 있어요.', true);
  }

  // 마이크가 중간에 멈추면 바로 알린다 (권한 해제, 다른 앱 전환 등)
  const track = stream.getAudioTracks()[0];
  track.addEventListener('ended', () => {
    stop();
    setStatus('감지가 멈췄어요. 마이크 연결이 끊겼어요. 다시 시작해 주세요.', true);
  });
  track.addEventListener('mute', () => setStatus('마이크 입력이 잠시 멈췄어요.', true));
  track.addEventListener('unmute', updateStatusLine);

  updateInfo();
  history = [];
  peakDb = MIN_DB;
  shownDb = MIN_DB;
  resetSound();
  el.stop.disabled = false;
  await keepScreenOn();
  updateStatusLine();
  rafId = requestAnimationFrame(loop);
}

function stop() {
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (captureNode) {
    captureNode.port.onmessage = null;
    captureNode.disconnect();
    captureNode = null;
  }
  stereoProbe?.disconnect();
  stereoProbe = null;
  releaseScreen();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  audioCtx?.close();
  audioCtx = null;
  el.start.disabled = false;
  el.stop.disabled = true;
  el.label.textContent = '멈춤';
  el.label.className = 'level-label';
  resetSound();
  setStatus('멈췄어요. 다시 보려면 \'감지 시작\'을 누르세요.');
}

el.start.addEventListener('click', start);
el.stop.addEventListener('click', stop);
el.scoreMode.addEventListener('change', () => setScoreMode(el.scoreMode.value));

// ─────────────────────────── 기록(CSV) ───────────────────────────

function renderRecInfo() {
  el.recToggle.textContent = recorder.recording ? '기록 멈춤' : '기록 시작';
  el.recSave.disabled = recorder.count === 0;
  el.recInfo.textContent = recorder.recording
    ? `기록 중 · ${recorder.count}줄 (${recorder.seconds.toFixed(0)}초) · 감지 중일 때 0.5초마다 1줄`
    : recorder.count
      ? `기록 ${recorder.count}줄 · 'CSV 저장'으로 내려받아요`
      : '기록: 감지 중 0.5초마다 판단 결과를 모아 CSV로 저장해요 (폰 실측용)';
}

el.recToggle.addEventListener('click', () => {
  if (recorder.recording) recorder.stop();
  else recorder.start();
  renderRecInfo();
});
el.recSave.addEventListener('click', () => recorder.download());
renderRecInfo();

// 개발 정보 칸을 열면 방향 실험 값을 바로 다시 잰다 (닫혀 있는 동안은 재지 않음)
el.dev.addEventListener('toggle', () => { if (devOpen()) lastStereoAt = 0; });

// 페이지를 열자마자 모델을 미리 불러 둔다 (처음 한 번 약 25MB)
prepareClassifier();
