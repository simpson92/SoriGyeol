// 소리 종류 분류: MediaPipe Audio Classifier + YAMNet (브라우저 안에서 실행)
// YAMNet은 AudioSet 521개 라벨 중 어떤 소리인지 점수를 낸다.
// 우리는 그중 알림 대상 클래스(configs/classes.yaml 기준)에 해당하는 라벨만 묶어서 판단한다.

import {
  AudioClassifier,
  AudioEmbedder,
  FilesetResolver,
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-audio@0.10.21/audio_bundle.mjs';

// MediaPipe 버전은 0.10.21 하나로 맞춘다 (12-01)
// - 1.2.3에는 AudioEmbedder가 없음 (임베딩 모델도 못 읽음, 11-22 준형 확인)
// - Python 평가 · 분류기 학습(준형)도 mediapipe 0.10.21 → 웹과 Python 점수 · 임베딩이 같은 버전
export const MEDIAPIPE_VERSION = '0.10.21';
const WASM_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-audio@${MEDIAPIPE_VERSION}/wasm`;
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite';
// 공식 임베딩 모델은 이 파일 하나뿐 (web/lab/embedder.html · src/check_yamnet_web.py와 같은 파일)
const EMBEDDER_URL =
  'https://storage.googleapis.com/mediapipe-assets/yamnet_embedding_metadata.tflite?generation=1668295071595506';
export const EMBEDDING_DIM = 1024;

// 기본 기준 점수. 클래스별 값은 classes.yaml의 threshold(준형 평가 결과)가 있으면 그것을 쓴다.
export const THRESHOLD = 0.3;

// 클래스마다 묶을 YAMNet 라벨은 configs/yamnet_map.yaml에서 정하고(Python 평가와 같은 파일),
// src/export_web_classes.py가 web/classes.json의 yamnet_labels로 내보낸다.

const LEVEL_BY_PRIORITY = { 1: 'urgent', 2: 'normal' };

// web/classes.json을 읽어 알림 대상만 고른다
// (enabled: true이고 priority가 1 이상이며, yamnet_map.yaml에 YAMNet 라벨이 정해진 클래스)
export async function loadTargets() {
  const res = await fetch('classes.json', { cache: 'no-cache' });
  if (!res.ok) throw new Error(`classes.json을 읽지 못했어요 (${res.status})`);
  const { classes } = await res.json();
  return classes
    .filter((c) => c.enabled && c.priority > 0 && c.yamnet_labels?.length)
    .map((c) => ({
      id: c.id,
      name: c.name_ko,
      priority: c.priority,
      level: LEVEL_BY_PRIORITY[c.priority] ?? 'normal',
      threshold: c.threshold ?? THRESHOLD, // classes.yaml에 threshold가 있으면 그 값, 없으면 기본값
      labels: c.yamnet_labels,
      calibration: c.calibration ?? null, // 점수 → 확률 변환표 (있으면, H3)
    }));
}

// 상위 결과를 보여 줄 때 쓰는 한국어 이름 (없으면 영어 그대로)
const KO = {
  Speech: '말소리',
  'Child speech, kid speaking': '아이 말소리',
  Conversation: '대화',
  Music: '음악',
  Silence: '조용함',
  'Inside, small room': '실내 소리',
  'Inside, large room or hall': '넓은 실내 소리',
  Television: 'TV',
  Typing: '타자 소리',
  'Computer keyboard': '키보드',
  Clapping: '박수',
  'Hands': '손 소리',
  'Finger snapping': '손가락 튕기기',
  Laughter: '웃음소리',
  Dog: '개',
  Bark: '개 짖는 소리',
  Vehicle: '차량',
  Car: '자동차',
  Traffic: '교통 소음',
  'Traffic noise, roadway noise': '도로 소음',
  Engine: '엔진',
  Wind: '바람',
  Rain: '비',
  Water: '물소리',
  'Beep, bleep': '삐 소리',
  'Sine wave': '단일음',
  Tick: '똑딱 소리',
  'Alarm clock': '알람 시계',
  'Car alarm': '자동차 경보',
  Buzzer: '버저',
  Door: '문 소리',
  Siren: '사이렌',
  'Civil defense siren': '민방위 사이렌',
  'Police car (siren)': '경찰차 사이렌',
  'Ambulance (siren)': '구급차 사이렌',
  'Fire engine, fire truck (siren)': '소방차 사이렌',
  'Emergency vehicle': '긴급 차량',
  'Vehicle horn, car horn, honking': '자동차 경적',
  'Air horn, truck horn': '트럭 경적',
  Toot: '경적',
  'Smoke detector, smoke alarm': '화재감지기',
  'Fire alarm': '화재경보',
  Alarm: '경보음',
  Doorbell: '초인종',
  'Ding-dong': '딩동',
  Knock: '노크',
};

export function koName(label) {
  return KO[label] ?? label;
}

// 분류 모델과 임베딩 모델을 같은 WASM으로 불러온다.
// 임베딩 모델이 실패해도 분류(지금 알림)는 그대로 동작해야 하므로 embedder는 null로 두고 오류만 알려 준다.
export async function loadModels() {
  const fileset = await FilesetResolver.forAudioTasks(WASM_BASE);
  const [classifier, emb] = await Promise.all([
    AudioClassifier.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL },
      maxResults: -1, // 521개 라벨 점수를 모두 받는다
    }),
    AudioEmbedder.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: EMBEDDER_URL },
      l2Normalize: false, // 값을 그대로 (Python · 분류기 학습과 같은 설정, docs/head-format.md)
      quantize: false,
    }).then((embedder) => ({ embedder, error: null }), (error) => ({ embedder: null, error })),
  ]);
  return { classifier, embedder: emb.embedder, embedderError: emb.error };
}

// samples: 최근 0.975초 오디오 → 임베딩 1,024개 (분류와 같은 입력, 첫 조각만)
// 반환: { vector: Float32Array | null, windows: 결과 조각 수 (16kHz 1개, 44.1k · 48kHz 2개) }
export function embed(embedder, samples, sampleRate) {
  const results = embedder.embed(samples, sampleRate);
  const v = results[0]?.embeddings?.[0]?.floatEmbedding;
  return {
    vector: v && v.length === EMBEDDING_DIM ? Float32Array.from(v) : null,
    windows: results.length,
  };
}

// samples: 최근 0.975초 오디오, sampleRate: 그 샘플레이트, targets: loadTargets() 결과
export function analyze(classifier, samples, sampleRate, targets) {
  const results = classifier.classify(samples, sampleRate);

  // 0.975초를 넣어도 리샘플링 끝자락 때문에 빈 소리를 채운 조각이 하나 더 생기면
  // '조용함'이 높게 끼어든다 (11-20 PC 시험). 실제 소리가 담긴 첫 조각만 쓴다.
  const best = new Map();
  for (const result of results.slice(0, 1)) {
    const categories = result.classifications?.[0]?.categories ?? [];
    for (const c of categories) {
      if ((best.get(c.categoryName) ?? 0) < c.score) best.set(c.categoryName, c.score);
    }
  }

  const top = [...best.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([label, score]) => ({ label, name: koName(label), score }));

  const scored = targets.map((t) => {
    let score = 0;
    let label = '';
    for (const l of t.labels) {
      const s = best.get(l) ?? 0;
      if (s > score) { score = s; label = l; }
    }
    return { ...t, score, label };
  });

  const hit =
    scored.filter((t) => t.score >= t.threshold).sort((a, b) => b.score - a.score)[0] ?? null;

  // windows: 입력이 몇 조각으로 분석됐는지 (0.975초를 넣으면 1개가 정상)
  return { top, targets: scored, hit, windows: results.length };
}
