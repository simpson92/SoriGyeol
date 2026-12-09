// PWA: 서비스 워커 등록 (홈 화면 설치 · 오프라인으로 열기)
// 감지 기능과는 따로 동작한다. 등록에 실패해도 앱은 그대로 쓸 수 있다.
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('./sw.js').catch((err) => {
      console.warn('서비스 워커 등록 실패 (앱은 그대로 동작):', err);
    });
  });
}
