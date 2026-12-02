// 점수 → 확률 변환표 (H3). 형식 · 규칙은 docs/calibration-format.md
// - YAMNet 방식: web/classes.json 각 클래스의 calibration (score가 'yamnet521_max'일 때만)
// - 분류기 방식: head_v1.json 안의 calibration
// 알림을 울릴지는 지금처럼 threshold(점수)로 정하고, 이 확률은 화면에 보여 주는 용도만.
// 브라우저와 상관없는 계산이라 node로도 시험할 수 있다.

export const YAMNET_SCORE = 'yamnet521_max'; // 지금 웹의 YAMNet 점수 방식 이름

// 표 하나가 규칙에 맞는지 (x · y 길이 같음, x 커지는 순서, y는 0~1이고 줄어들지 않음)
function validTable(x, y) {
  if (!Array.isArray(x) || !Array.isArray(y) || x.length === 0 || x.length !== y.length) return false;
  for (let i = 0; i < x.length; i++) {
    if (!(y[i] >= 0 && y[i] <= 1)) return false;
    if (i > 0 && (x[i] < x[i - 1] || y[i] < y[i - 1])) return false;
  }
  return true;
}

// levels를 min 큰 것부터 정렬해 둔다 (위에서부터 min 이상이면 그 이름)
function sortLevels(levels) {
  return [...(levels ?? [])].sort((a, b) => b.min - a.min);
}

// YAMNet 방식 표: loadTargets() 결과의 t.calibration 중 score가 맞는 것만
// 반환: Map(id → { x, y, levels })
export function yamnetTables(targets) {
  const tables = new Map();
  for (const t of targets) {
    const c = t.calibration;
    if (!c || c.score !== YAMNET_SCORE) continue; // 다른 점수 방식용 표는 무시
    if (!validTable(c.x, c.y)) { console.warn(`변환표 규칙 오류 (${t.id}) → 표시 안 함`); continue; }
    tables.set(t.id, { x: c.x, y: c.y, levels: sortLevels(c.levels) });
  }
  return tables;
}

// 분류기 방식 표: head_v1.json의 calibration
export function headTables(head) {
  const tables = new Map();
  const cal = head?.calibration;
  if (!cal?.classes) return tables;
  const levels = sortLevels(cal.levels);
  for (const [id, c] of Object.entries(cal.classes)) {
    if (!validTable(c.x, c.y)) { console.warn(`분류기 변환표 규칙 오류 (${id}) → 표시 안 함`); continue; }
    tables.set(id, { x: c.x, y: c.y, levels });
  }
  return tables;
}

// 점수 → 확률: x 사이는 두 점을 직선으로 잇고, 범위 밖은 끝 값 (규칙 3 · 4)
export function interpolate(x, y, score) {
  if (score <= x[0]) return y[0];
  const n = x.length - 1;
  if (score >= x[n]) return y[n];
  let i = 1;
  while (x[i] < score) i++;          // x[i-1] < score <= x[i]
  const span = x[i] - x[i - 1];
  if (span === 0) return y[i];
  return y[i - 1] + ((score - x[i - 1]) / span) * (y[i] - y[i - 1]);
}

// 점수 → { prob, level } (표가 없으면 null → 점수만 표시, 규칙 5)
export function calibrate(tables, id, score) {
  const t = tables?.get(id);
  if (!t) return null;
  const prob = interpolate(t.x, t.y, score);
  const level = t.levels.find((l) => prob >= l.min)?.name ?? '';
  return { prob, level };
}