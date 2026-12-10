// 기록(CSV) 기능 (11-22 의논 안건 ①): 0.5초마다 판단 결과를 쌓아 두었다가 CSV 파일로 저장한다.
// 폰 실측에서 알림 순간을 화면 캡처 없이 숫자로 보려는 개발용 기능 (확정까지 걸린 시간 · 가까워짐 기울기, H5)
// 기록은 이 브라우저 메모리에만 있고, '저장'을 누를 때만 폰에 파일로 내려받는다 (어디로도 보내지 않음).

export const MAX_ROWS = 20000; // 0.5초마다 1줄 → 약 2시간 46분. 넘으면 기록을 멈춘다 (메모리 보호)

// 쉼표 · 따옴표 · 줄바꿈이 들어간 값은 따옴표로 감싼다 (CSV 규칙)
function cell(v) {
  if (v === null || v === undefined) return '';
  const s = String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

const num = (v, digits) => (Number.isFinite(v) ? v.toFixed(digits) : '');

// 12:34:56.789 (폰 시계 기준, 메모와 맞춰 보기 쉽게)
function clock(d) {
  const p = (n, w = 2) => String(n).padStart(w, '0');
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}.${p(d.getMilliseconds(), 3)}`;
}

export function createRecorder() {
  let rows = [];
  let ids = [];          // 알림 대상 클래스 id (첫 줄에서 정함, 예: siren · horn)
  let startedAt = 0;     // performance.now() 기준
  let startedDate = null;
  let recording = false;

  return {
    get recording() { return recording; },
    get count() { return rows.length; },
    get seconds() { return recording ? (performance.now() - startedAt) / 1000 : 0; },

    start() {
      rows = [];
      ids = [];
      startedAt = performance.now();
      startedDate = new Date();
      recording = true;
    },

    stop() {
      recording = false;
    },

    // main.js의 renderSound가 0.5초마다 부른다. 기록 중이 아니면 아무것도 안 함
    // mode: 'yamnet' | 'head' · top: 비슷한 소리 순위 · scored: 알림 대상 점수 · fired: 이번에 울린 소리들
    // showing: 화면에 확정으로 보이는 소리 · pending: 확인 중인 소리 · trend: approach.judge 결과 · db: 지금 소리 크기
    add({ mode, top, scored, fired, showing, pending, trend, db }) {
      if (!recording) return;
      if (rows.length >= MAX_ROWS) { recording = false; return; }
      if (!ids.length) ids = scored.map((t) => t.id);

      const score = Object.fromEntries(scored.map((t) => [t.id, t.score]));
      const state = fired.length ? '알림' : showing ? '확정' : pending ? '확인 중' : '';
      const now = performance.now();
      rows.push([
        clock(new Date()),
        num((now - startedAt) / 1000, 2),
        mode,
        ...[0, 1, 2].flatMap((i) => [top[i]?.name ?? '', num(top[i]?.score, 3)]),
        ...ids.map((id) => num(score[id], 3)),
        state,
        fired.map((t) => t.name).join(' · '),
        showing?.name ?? '',
        pending?.name ?? '',
        num(db, 1),
        num(trend?.slope, 2),
        trend?.state ?? '',
      ]);
    },

    toCSV() {
      const header = [
        '시각', '경과초', '방식',
        '1위', '1위점수', '2위', '2위점수', '3위', '3위점수',
        ...ids.map((id) => `${id}점수`),
        '상태', '알림소리', '확정소리', '확인중소리', 'dBFS', '기울기(dB/초)', '가까워짐',
      ];
      const lines = [header, ...rows].map((r) => r.map(cell).join(','));
      return '﻿' + lines.join('\r\n') + '\r\n'; // 앞의 BOM: 엑셀에서 한글이 깨지지 않게 (데일리 CSV와 같음)
    },

    // CSV 파일로 내려받기. 파일 이름: sorigyeol-log-20261210-143012.csv (기록 시작 시각)
    download() {
      if (!rows.length) return false;
      const d = startedDate ?? new Date();
      const p = (n) => String(n).padStart(2, '0');
      const name = `sorigyeol-log-${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}` +
        `-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.csv`;
      const url = URL.createObjectURL(new Blob([this.toCSV()], { type: 'text/csv;charset=utf-8' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      return true;
    },
  };
}