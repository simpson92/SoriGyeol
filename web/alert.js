// 알림 판단: 0.5초마다 들어오는 클래스 점수를 보고 "확정"과 "알림 발생"을 정한다.
//
// - 최근 WINDOW_COUNT번 중 REQUIRED번 이상 기준 점수를 넘으면 확정
//   (YAMNet은 같은 사이렌도 구간마다 '오페라'로 착각하는 등 흔들리므로 한 번 튄 점수로는 알리지 않는다)
// - 확정되면 알림(진동·화면 깜빡임)을 보내되, 같은 소리는 COOLDOWN_MS 동안 다시 알리지 않는다
//   알림은 클래스마다 따로 판단한다 (12-08: 사이렌 · 경적이 동시에 확정되면 둘 다 알림 대상. 전에는 하나만 골라 나머지가 묻혔음)
//   → Python 평가(eval_yamnet · train_head · eval_recordings의 클래스별 확정 횟수)와 같은 규칙
// - 화면에는 하나만 보여 준다: 우선순위(숫자가 작을수록 긴급) → 믿을 만한 정도(rank)가 큰 쪽
//   rank = 변환표 확률(main.js가 붙여 줌). 없으면 점수 ÷ 기준 (클래스마다 기준이 달라서 원점수끼리는 비교하지 않음)
// - 화면에는 마지막 확정 후 HOLD_MS 동안 그 소리를 계속 보여 준다 (깜빡임 방지)
//
// 화면·브라우저와 무관한 순수 로직이라 단독으로 테스트할 수 있다.

export const WINDOW_COUNT = 3;   // 최근 3구간 (0.5초 간격 → 약 1.5초)
export const REQUIRED = 2;       // 그중 2구간 이상
export const COOLDOWN_MS = 5000; // 같은 소리 재알림 간격
export const HOLD_MS = 2000;     // 확정된 소리를 화면에 유지하는 시간
// 판단 시각은 오디오 조각(2,048샘플 ≈ 43ms)이 도착한 때라 0.5초 간격이 조금씩 흔들린다.
// 5,000ms를 딱 맞춰 비교하면 10번째 판단이 4,98x ms로 잡혀 재알림이 5.5초로 밀리는 경우가 절반쯤 생김 (12-08 검수)
// → 판단 간격의 절반만큼 여유를 둬서 Python(alert_steps: 10번 뒤)과 같게 10번째 판단에서 다시 알린다
export const COOLDOWN_SLACK_MS = 250;

export function createAlertEngine({
  windowCount = WINDOW_COUNT,
  required = REQUIRED,
  cooldownMs = COOLDOWN_MS,
  holdMs = HOLD_MS,
} = {}) {
  const recent = new Map();     // id → [true/false, ...] 최근 windowCount개
  const lastFiredAt = new Map(); // id → 마지막 알림 시각
  const lastPassed = new Map();  // id → 마지막으로 기준을 넘은 구간의 값 (점수 · 확률)
  let shown = null;             // { target, score, at }

  // 서로 다른 클래스를 비교할 때 쓰는 값: 변환표 확률(rank) → 없으면 점수 ÷ 기준
  const rankOf = (t) => (Number.isFinite(t.rank) ? t.rank : t.score / t.threshold);
  // a가 b보다 앞인가 (우선순위 → rank)
  const before = (a, b) => !b || a.priority < b.priority || (a.priority === b.priority && rankOf(a) > rankOf(b));

  return {
    // scored: [{ id, name, level, priority, score, threshold, rank? }, ...]  (classifier.analyze의 targets + 확률)
    // 반환: confirmed = 화면에 보일 확정 소리 · fired = 이번에 알림을 울릴 소리들(클래스마다) ·
    //       alertTarget = fired 중 깜빡임 글자에 쓸 하나 · fire = fired가 있는지 · showing · pending
    update(scored, now) {
      let confirmed = null;
      let pending = null;
      const fired = [];

      for (const cur of scored) {
        const passed = cur.score >= cur.threshold;
        if (passed) lastPassed.set(cur.id, cur);
        // 3번 중 2번이면 이번 구간이 기준 아래여도 확정 → 이때 지금 점수(예: 1%)를 보여 주면
        // "긴급 · 낮음 · 확률 1%"처럼 앞뒤가 안 맞음 (12-08 집 폰 실측) → 마지막으로 넘은 구간 값을 씀
        const t = passed ? cur : (lastPassed.get(cur.id) ?? cur);
        const list = recent.get(t.id) ?? [];
        list.push(passed);
        if (list.length > windowCount) list.shift();
        recent.set(t.id, list);

        const hits = list.filter(Boolean).length;
        if (hits >= required) {
          if (before(t, confirmed)) confirmed = t; // 화면에 보일 하나
          // 알림은 클래스마다: 이 소리가 COOLDOWN_MS 안에 울린 적 없으면 울림
          const last = lastFiredAt.get(t.id) ?? -Infinity;
          if (now - last >= cooldownMs - COOLDOWN_SLACK_MS) {
            fired.push(t);
            lastFiredAt.set(t.id, now);
          }
        } else if (hits >= 1 && (!pending || rankOf(t) > rankOf(pending))) {
          pending = t; // 최근 구간에서 한 번 넘었지만 아직 확정 전
        }
      }

      if (confirmed) shown = { target: confirmed, at: now };
      const alertTarget = fired.reduce((best, t) => (before(t, best) ? t : best), null);

      const showing = shown && now - shown.at < holdMs ? shown.target : null;
      return { confirmed, fire: fired.length > 0, fired, alertTarget, showing, pending: showing ? null : pending };
    },

    reset() {
      recent.clear();
      lastFiredAt.clear();
      lastPassed.clear();
      shown = null;
    },
  };
}
