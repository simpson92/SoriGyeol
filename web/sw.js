// 소리결 서비스 워커: 한 번 열었던 화면 파일과 모델을 저장해 두고, 인터넷이 없어도 열리게 한다.
//
// - 우리 화면 파일(같은 주소): 인터넷 먼저 → 실패하면 저장본 (고친 내용이 바로 보이게)
// - MediaPipe · YAMNet 모델(CDN): 저장본 먼저 → 없으면 받아서 저장 (주소에 버전이 있어 내용이 바뀌지 않음, 약 25MB)
// 화면 파일 목록이나 저장 방식을 바꾸면 VERSION을 올린다 (예전 저장본은 activate에서 지움).

const VERSION = 'v3'; // v2: 아이콘 2개 추가 (12-09) · v3: recorder.js 추가 (12-10)
const SHELL = `sorigyeol-shell-${VERSION}`;
const MODELS = `sorigyeol-models-${VERSION}`;

// 처음 설치할 때 미리 저장할 화면 파일
const SHELL_FILES = [
  './',
  './index.html',
  './style.css',
  './main.js',
  './alert.js',
  './approach.js',
  './calibration.js',
  './capture-worklet.js',
  './classifier.js',
  './head.js',
  './stereo.js',
  './recorder.js',
  './yamnet-ko.js',
  './pwa.js',
  './classes.json',
  './models/head_v1.json',
  './manifest.json',
  './icons/icon.svg',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/icon-maskable-512.png', // manifest.json의 maskable 아이콘 (오프라인 설치용)
  './icons/apple-touch-icon.png',  // index.html의 iPhone 홈 화면 아이콘
];

// 저장본을 먼저 쓰는 외부 주소 (MediaPipe 0.10.21 · YAMNet 모델)
const MODEL_HOSTS = ['cdn.jsdelivr.net', 'storage.googleapis.com'];

// 설치할 때 미리 받아 둘 모델 파일 (classifier.js의 주소와 같게 유지).
// 처음 열 때 페이지가 서비스 워커보다 먼저 모델을 받기 시작해서, 미리 받아 두지 않으면 두 번째 방문부터만 오프라인이 된다.
// 브라우저 캐시에 방금 받은 파일이 있으면 그걸 쓰므로 보통 다시 내려받지 않는다.
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-audio@0.10.21';
const MODEL_FILES = [
  `${MP}/audio_bundle.mjs`,
  `${MP}/wasm/audio_wasm_internal.js`,
  `${MP}/wasm/audio_wasm_internal.wasm`,
  'https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite',
  'https://storage.googleapis.com/mediapipe-assets/yamnet_embedding_metadata.tflite?generation=1668295071595506',
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    await (await caches.open(SHELL)).addAll(SHELL_FILES);
    // 모델은 받다가 실패해도 설치는 계속 (다음에 쓸 때 cacheFirst가 다시 받아 저장)
    const models = await caches.open(MODELS);
    await Promise.allSettled(MODEL_FILES.map(async (u) => {
      if (!(await models.match(u))) await models.add(u);
    }));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys.filter((k) => k.startsWith('sorigyeol-') && k !== SHELL && k !== MODELS).map((k) => caches.delete(k)),
      ))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);

  if (MODEL_HOSTS.includes(url.hostname)) {
    event.respondWith(cacheFirst(req));
  } else if (url.origin === self.location.origin) {
    event.respondWith(networkFirst(req));
  }
});

async function cacheFirst(req) {
  const cache = await caches.open(MODELS);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok) cache.put(req, res.clone());
  return res;
}

async function networkFirst(req) {
  const cache = await caches.open(SHELL);
  try {
    const res = await fetch(req);
    if (res.ok) cache.put(req, res.clone());
    return res;
  } catch (err) {
    const hit = await cache.match(req, { ignoreSearch: true }); // ?score=head 같은 주소도 같은 화면
    if (hit) return hit;
    throw err;
  }
}
