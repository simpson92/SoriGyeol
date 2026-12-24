<p align="center">
  <img src="docs/images/banner.png" alt="소리결 — 위험한 소리를, 진동과 화면으로 먼저" width="820">
</p>

<p align="center">
  <b>폰 브라우저가 주변 소리를 듣고 진동 먼저, 화면으로 알려 주는 위험 소리 알림 웹 앱</b><br>
  <sub>심준형 · 김하민 2인 팀 프로젝트 · 기획부터 데이터 · 모델 · 웹 배포까지 둘이 함께 · 2026.11.16 ~ 12.14 (4주) · 12.23 1차 마무리</sub><br>
  <sub><b>심준형</b> 데이터 · 모델 · 평가 — 데이터 준비 · YAMNet 평가 · 작은 분류기 학습 · 자체 CNN 비교 · 소음 · 앙상블 실험 · 폰 실측 &nbsp;|&nbsp; <b>김하민</b> 웹 · 화면 · 배포 — 임베딩 화면 · 분류기 웹 적용 · 변환표 표시 · 화면 디자인 · 알림 화면 · 소리 이름 한국어 · PWA · 웹 최적화 · PR 검토</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/MediaPipe-0.10.21-0097A7?logo=google&logoColor=white">
  <img src="https://img.shields.io/badge/librosa-0.11-4B8BBE">
  <img src="https://img.shields.io/badge/JavaScript-Web_Audio-F7DF1E?logo=javascript&logoColor=black">
</p>

<p align="center">
  <a href="https://simpson92.github.io/SoriGyeol/"><img src="https://img.shields.io/badge/🔊_사이트_열기-Android_Chrome에서_바로-2A63D6?style=for-the-badge&logo=githubpages&logoColor=white" alt="소리결 사이트 바로가기"></a>
</p>

<table align="center">
  <tr>
    <td align="center" width="230"><h2>0.753 → 0.946</h2>한국 경적 재현율<br><sub>+0.193 · 오알림은 그대로 · test 918파일</sub></td>
    <td align="center" width="230"><h2>0.382 → 0.764</h2>소음이 소리만큼 클 때<br><sub>경적 · SNR 0dB · 효과가 가장 큰 곳</sub></td>
    <td align="center" width="230"><h2>36ms</h2>폰에서 0.5초마다 계산<br><sub>Galaxy S22 · 임베딩 35 + 분류기 1.4</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/images/demo_live.gif" alt="폰 실시간 시연" width="420"><br>
  <sub>Galaxy S22 실시간 — PC 스피커로 사이렌: <b>배경</b> → 확정 · 화면 깜빡임 + 진동 길게 3번 → <b>사이렌 · 확실 · 확률 100%</b> → <b>▲ 가까워지는 중</b></sub>
</p>

<p align="center">
  <a href="#무엇을-했나">무엇을 했나</a> · <a href="#결과">결과</a> · <a href="#웹-앱에서-되는-것">웹 앱에서 되는 것</a> · <a href="#신경-쓴-점">신경 쓴 점</a> · <a href="#앞-프로젝트에서-이어진-것">앞 프로젝트에서 이어진 것</a> · <a href="#한계--다음-할-일">한계 · 다음 할 일</a> · <a href="#실행">실행</a> · <a href="#폴더-구조">폴더 구조</a> · <a href="#문서-바로가기">문서 바로가기</a> · <a href="#데이터-출처-및-라이선스">데이터 출처 및 라이선스</a> · <a href="#사용한-모델--라이브러리">사용한 모델 · 라이브러리</a>
</p>

## 무엇을 했나

| 단계 | 한 일 | 자세히 |
|---|---|---|
| 🎯 **문제** | 청각장애인 · 난청인은 걸을 때 뒤에서 오는 사이렌 · 경적을 놓치기 쉽다. 화면만 보여 주면 걷다가 화면을 봐야 해서 오히려 위험하다 | [기획서](docs/기획서.md) |
| 🔬 **방법** | Google **YAMNet**은 소리를 숫자 1,024개로 요약만 하고, 판단은 **한국 거리 소리(AI Hub)로 새로 학습한 작은 분류기**가 한다 | [아키텍처](docs/architecture.pdf) |
| 📊 **검증** | 기준 점수는 검증셋(val)으로만 고르고, 학습에 쓰지 않은 **한국 test**로 보고. 소음 섞기 · 시드 5번 · 자체 CNN · 앙상블과 비교 | [개발 일지](docs/devlog.md) |
| 🖥️ **시제품** | 설치 없는 웹 — 폰 마이크 → 0.5초마다 판단 → **진동 먼저**, 화면에 무슨 소리인지 · 어떻게 하면 좋은지 · 확실 · 보통 · 낮음 · 가까워지는 중 표시. 서버 없이 폰 안에서만 계산 · 홈 화면 설치와 한 번 연 뒤 오프라인 열기 지원(PWA) | [사이트](https://simpson92.github.io/SoriGyeol/) |

<p align="center"><img src="docs/images/pipeline.png" alt="처리 흐름: 폰 마이크 → YAMNet 요약 1,024개 → 작은 분류기 → 3번 중 2번 확정 → 진동 + 화면" width="900"></p>

## 결과

<p align="center"><img src="docs/images/result_by_noise.png" alt="조건별 재현율" width="760"></p>

| 모델 (시드 42) | 기준 (사이렌 / 경적) | 한국 사이렌 | 한국 경적 | 시간당 오알림 | 해외 사이렌 AUC |
|---|---|---|---|---|---|
| YAMNet 점수 그대로 (기준선) | 0.45 / 0.15 | 0.871 | 0.753 | 0.35 | 0.840 |
| **YAMNet + 작은 분류기 (사이트 기본)** | 0.98 / 0.991 | **0.992** | **0.946** | **0.35** | **0.931** |
| 자체 CNN (log-mel · 처음부터 학습) | 0.986 / 0.997 | 0.992 | 0.968 | 0.17 | 0.876 |
| 앙상블 (분류기 + CNN 평균) | 0.84 / 0.76 | 0.992 | 0.981 | 0.69 | 0.912 |

<sub>한국 test = AI Hub Validation 전체 (사이렌 249 · 경적 918 · 배경 1,877파일 · 배경 5.77시간) · 재현율 = 파일 중 한 번이라도 확정 알림이 난 비율 (웹과 같은 알림 규칙) · 오알림 0.17회 = 5.77시간에 1번 · 해외 사이렌 AUC = 학습에 없던 녹음(UrbanSound8K)을 얼마나 잘 가르나 · 한계: AI Hub 학습 · test는 같은 녹음 사업이라 실제 거리보다 좋게 나왔을 수 있음 → 실제 거리 녹음으로 다시 평가 예정</sub>

<details>
<summary><b>더 보기</b> — 한국 데이터가 필요한가 · 시드 5번 · 소음 섞기 · 앙상블</summary>
<br>

**한국 데이터가 필요한가** — 같은 모델(logreg) · 같은 한국 test에서 학습 데이터만 바꿈

| 학습 데이터 | 한국 사이렌 | 한국 경적 |
|---|---|---|
| 해외만 (ESC-50 + UrbanSound8K) | 0.908 | **0.674** |
| 한국만 (AI Hub) | 0.996 | 0.949 |
| 한국 + 해외 | 0.992 | 0.947 |

**시드 5번씩** — 작은 분류기와 자체 CNN을 시드만 바꿔 5번씩

| 시드 5개 | 한국 경적 재현율 | 해외 사이렌 AUC |
|---|---|---|
| 작은 분류기 (학습률 3e-4) | 0.901 ~ 0.937 | **0.931 ~ 0.952** |
| 자체 CNN | **0.968 ~ 0.996** | 0.837 ~ 0.908 |
| 앙상블 (평균) | **0.974 ~ 0.996** | 0.922 ~ 0.951 |

→ 익숙한 한국 녹음에선 CNN이, 처음 듣는 녹음에선 분류기가 꾸준히 낫고(같은 시드끼리 5 / 5번), 앙상블은 두 장점을 거의 다 가짐

**소음 섞기 (SNR)** — 한국 test 사이렌 · 경적에 배경(교통) 소리를 섞어 20 → 0dB

| 재현율 | 원본 | 20dB | 10dB | 5dB | 0dB |
|---|---|---|---|---|---|
| 사이렌 · YAMNet 그대로 | 0.871 | 0.867 | 0.880 | 0.867 | 0.843 |
| 사이렌 · 작은 분류기 | 0.992 | 0.992 | 0.984 | 0.960 | **0.928** |
| 사이렌 · 자체 CNN | 0.992 | 0.992 | 0.972 | 0.944 | 0.863 |
| 경적 · YAMNet 그대로 | 0.753 | 0.698 | 0.586 | 0.481 | 0.382 |
| 경적 · 작은 분류기 | 0.946 | 0.940 | 0.899 | 0.850 | 0.764 |
| 경적 · 자체 CNN | 0.968 | 0.964 | 0.931 | 0.900 | **0.832** |

→ 소음은 주로 재현율을 낮추고 오알림은 거의 늘리지 않음 (배경 5.77시간 중 0 ~ 4번)

**폰 실측 (Galaxy S22 · Chrome)**

| 항목 | 분류기 방식 (사이트 기본) | YAMNet 방식 (`?score=yamnet`) |
|---|---|---|
| 0.5초당 계산 | 36ms | 45 ~ 61ms |
| 조용 1분 (교실 말소리) | 오알림 0 | 오알림 0 |
| 사이렌 · 경적 (PC 스피커) | 둘 다 확정 · 확실 100% · 진동 길게 3번 | 둘 다 확정 · 확실 97% · 진동 길게 3번 |
| 사이렌 30초 계속 | 확정 카드 확실 93 ~ 100% 유지 · 재알림 정확히 5.0초 간격 (7번) | — |
| PWA 설치 · 비행기 모드 | 홈 화면 설치 · 앱 실행 모델 0.4초 · 비행기 모드에서도 사이렌 확실 98% | — |
| 화면 끄기 · 다른 앱 전환 | 그동안 감지 멈춤 → 돌아오면 이어짐 | 같음 |
| 1시간 켜 두기 (학원 책상 · 말소리) | 오알림 0 · 배터리 22% (61 → 39%, 밝기 55 ~ 60%) | — |

</details>

## 웹 앱에서 되는 것

| 기능 | 내용 | 파일 |
|---|---|---|
| 🎧&nbsp;**감지&nbsp;·&nbsp;판단** | 최근 0.975초 소리를 0.5초마다 사이렌 · 경적 · 배경으로 판단. 기본은 YAMNet 요약 1,024개 → 작은 분류기 `head_v1`. 말소리 · 음악 같은 **다른 소리 순위도 보고 싶으면** 주소 끝에 `?score=yamnet`(또는 개발 정보 칸 → 점수 방식)으로 YAMNet 라벨 방식으로 바꿀 수 있음 (알림은 두 방식 모두 사이렌 · 경적만) | `main.js` · `classifier.js` · `head.js` |
| 🛡️&nbsp;**오알림&nbsp;방지** | 최근 3번 중 2번 넘으면 확정 · 같은 소리는 5초 동안 다시 알리지 않음 (Python 채점과 같은 규칙) | `alert.js` |
| 📳&nbsp;**진동&nbsp;먼저** | 확정되면 진동(길게 3번) + 화면 전체 깜빡임(초당 2번, 광과민 기준 초당 3번 미만). 진동이 안 되는 기기(아이폰)는 깜빡임만 | `main.js` |
| 🚨&nbsp;**알림&nbsp;화면** | 경고 아이콘 · "위험한 소리가 감지되었어요!" · 소리 이름 · **무슨 소리인지와 어떻게 하면 좋은지 설명** (예: 사이렌 → "길을 비키고 주변을 살펴보세요") · 확실 · 보통 · 낮음과 확률 | `main.js` · `calibration.js` · `style.css` |
| ▲&nbsp;**가까워지는&nbsp;중** | 확정된 소리의 크기 기울기로 가까워짐 / 멀어짐 표시 (멀어짐은 더 엄격하게) · 색만이 아니라 ▲ ▼ 화살표와 글자로 | `approach.js` |
| 🇰🇷&nbsp;**한국어&nbsp;소리&nbsp;이름** | YAMNet 라벨 521개 모두 한국어 이름 ("비슷한 소리" 순위에 영어가 안 나옴). 점수 계산은 영어 라벨 그대로 | `yamnet-ko.js` |
| 📲&nbsp;**PWA** | 홈 화면에 앱처럼 설치 · 한 번 연 뒤에는 인터넷 없이 열기 (MediaPipe · YAMNet 모델까지 저장) | `manifest.json` · `sw.js` · `icons/` |
| 🔋&nbsp;**가볍게** | 감지 중 화면 켜짐 유지(Wake Lock) · 개발 정보 칸이 닫혀 있으면 안 보이는 계산 생략 → PC에서 33초 동안 스크립트 시간 2.38 → 1.40초 (알림은 그대로) · 칸 크기 고정으로 화면이 흔들리지 않음 · '움직임 줄이기' 설정 따름 | `main.js` · `style.css` |

## 신경 쓴 점

| 포인트 | 내용 |
|---|---|
| 🔒 **숫자를 믿을 수 있게** | 기준은 val로만 고르고 test는 보고만 · 같은 녹음이 학습과 test에 나뉘지 않게 원본 녹음 ID로 묶어 나눔 · 시드 5번으로 운이 아닌지 확인 → [개발 일지](docs/devlog.md) |
| 🚶 **걷는 사람 기준** | 놓치지 않는 쪽(재현율)을 우선하되 오알림은 시간당 1회 이하 · 화면을 안 봐도 되게 **진동 먼저** · 다가오는 차를 '멀어지는 중'으로 잘못 알리지 않게 멀어짐 표시는 더 엄격하게 |
| 🧪 **웹 = 실험** | 웹과 Python이 같은 0.975초 입력 · 같은 알림 규칙 · 같은 분류기 계산 (차이 4.7 × 10⁻⁷) → 실험 숫자가 실제 사이트에서도 그대로 |
| 🇰🇷 **한국 거리 소리** | 해외 데이터만 배우면 한국 경적 0.674 → AI Hub 한국 도시 소리로 0.95 근처 |

## 앞 프로젝트에서 이어진 것

같은 두 사람이 먼저 만든 [TrueHue](https://github.com/simpson92/TrueHue)(조명에 속지 않는 색 이름 감별기)의 **평가 · 검증 습관**을 그대로 가져왔습니다. 눌러서 펼쳐 보세요.

<details>
<summary><b>TrueHue → 소리결</b> — 그대로 가져온 습관 6가지</summary>
<br>

> **TrueHue** — 학습 없이 조명 색을 추정해 지운 뒤 색 이름을 붙이는 감별기 (색 이름 정답률 72.2% → 85.1%, 2026.10.27 ~ 11.13)<br>
> 소리결은 영상 대신 **소리**, 규칙 대신 **학습한 모델**이지만, 숫자를 믿을 수 있게 만드는 방법은 같습니다

| TrueHue에서 한 일 | 익힌 습관 | 소리결에서 쓴 곳 |
|---|---|---|
| 보정용 190장 / 평가용 378장 봉인 · 평가용은 한 번만 | 기준은 따로 고르고, test는 보고만 한다 | 기준 점수 · 학습 멈출 시점 · 변환표를 모두 val로 고르고, 학습에 안 쓴 AI Hub Validation 전체를 한국 test로 |
| 고정 보정 vs 조명 추정 — 한 단계만 다르게 | 한 번에 하나만 바꿔 비교한다 | 같은 모델(logreg) · 같은 test에서 학습 데이터만 해외 / 한국 / 섞음으로 바꿈 → 한국 데이터가 필요한 이유를 숫자로 |
| 웹 계산 = 평가 계산 600 / 600 일치 | 웹이 실험과 같은 계산을 하는지 스스로 확인한다 | `head_v1.json` 안의 시험 값을 웹이 다시 계산 (차이 4.7 × 10⁻⁷) · 웹 알림 규칙 = Python 채점 규칙 (무작위 300개 × 2클래스 확정 횟수 불일치 0) |
| "판단하기 어려워요" 표시 | 틀릴 수 있을 땐 그렇게 말한다 | 점수를 실제 맞는 비율로 바꾼 변환표로 **확실 · 보통 · 낮음** 표시 |
| 결정 기록 `decisions.md` | 왜 그렇게 정했는지 남긴다 | `devlog.md`에 날마다 결정 · 이유 · **바로잡은 것** |
| 실제 폰으로 시험 | 데이터 숫자 밖에서도 확인한다 | Galaxy S22 실측 1 · 2차 (불러오기 · 계산 시간 · 오알림 · 진동) → 실제 거리 녹음 평가 준비 |

</details>

## 한계 · 다음 할 일

1차는 2026-12-23에 마무리했습니다. 아래는 알고 있는 한계와 다음 단계 후보입니다 ([마지막 회고](docs/devlog.md)).

**한계**

- 폰 마이크가 1채널(모노)이라 **소리 방향은 알 수 없음** · 다른 앱으로 가거나 화면을 끄면 감지가 멈추고, 돌아오면 이어서 동작 (웹 앱의 한계. PWA(#47)로 홈 화면에 설치해도 같음 — 설치 · 오프라인 감지는 됨, 12-15 폰 확인)
- 1차 대상은 사이렌 · 경적만 (화재 경보음 등은 다음 단계) · 실제 청각장애인 · 난청인 사용자 시험 전

**다음 할 일**

- **실제 거리 녹음 평가** — AI Hub test는 학습 데이터와 같은 녹음 사업이라 실제 거리보다 좋게 나왔을 수 있음 → 폰으로 직접 녹음해 네 모델(YAMNet · 분류기 · CNN · 앙상블)을 같이 채점 ([녹음 가이드](docs/recording-guide.md) · `src/eval_recordings.py`)
- **화면을 꺼도 계속 듣기 (네이티브 앱)** — 웹 앱은 안드로이드 포그라운드 서비스를 쓸 수 없고(설치된 앱만 마이크용 포그라운드 서비스 + 상단 알림 가능), 서비스 워커는 마이크를 못 써서 화면을 끄면 멈춤 → 화면은 지금 웹 코드를 그대로 두고 마이크 · 포그라운드 서비스만 안드로이드 코드로 감싸기(Capacitor 등) 검토
- **감지 기록 · 통계 페이지** — 감지 시작 ~ 멈춤을 자동 기록(10초 요약 + 알림 순간, 녹음 없음 · 폰 브라우저에만 저장)하고 기록 페이지에서 사용 시간 · 소리별 알림 횟수 · 시간대별 통계를 보여 주기 (이번 범위에서는 제외, 12-10 결정)

## 실행

```bash
# 웹 — 폰 Chrome으로 사이트를 열고 "감지 시작" → 마이크 허용 (기본 = 분류기 방식 · 주소 끝 ?score=yamnet = 다른 소리 순위도 보는 YAMNet 방식)
cd web && python -m http.server 8000      # 내 PC에서 → http://localhost:8000
```

```text
# Python — 데이터 준비 → 평가 → 학습 → 웹용 파일 (자세한 옵션은 각 파일 맨 위 설명)
unzip_aihub → build_manifest → make_split → resample_16k → make_windows
→ extract_yamnet (.venv-mp, MediaPipe 0.10.21) → eval_yamnet
→ train_head → export_head (→ web/models/head_v1.json)
   (비교) train_cnn · seed_summary · snr_test · ensemble_test · eval_recordings
```

설치 → [docs/setup.md](docs/setup.md) · 데이터 받기 → [docs/data-download.md](docs/data-download.md) · 개발 과정 → [docs/devlog.md](docs/devlog.md)

## 폴더 구조

| 폴더 | 내용 |
|---|---|
| [`web/`](web) | 웹 앱 (GitHub Pages) — 화면 · 마이크 · MediaPipe 분류 · 임베딩 · 작은 분류기 · 알림 규칙 · 변환표 · 가까워짐 · 방향 실험 · 한국어 소리 이름(`yamnet-ko.js`) · PWA(`manifest.json` · `sw.js` · `icons/`) |
| [`web/lab/`](web/lab) | 개발용 확인 페이지 — 임베딩 꺼내기(`embedder.html`) · MediaPipe 버전별 분류 점수 비교(`compare.html`) |
| [`web/models/`](web/models) | 웹이 읽는 작은 분류기 `head_v1.json` (1024 → 256 → 3 · 약 2.6MB) |
| [`src/`](src) | Python — 데이터 준비 → YAMNet 점수 · 임베딩 추출 → 평가 · 학습 → 웹용 파일 내보내기 |
| [`configs/`](configs) | 클래스 · 기준 점수 · YAMNet 라벨 묶음 · 변환표 |
| [`notebooks/`](notebooks) | 소리 듣기 · 스펙트로그램 확인 (1초 조각 규칙을 정하기 전 탐색) |
| [`docs/`](docs) | 기획서 · 아키텍처 · 개발 일지 · 형식 문서 · 녹음 가이드 · 협업 규칙 · 데일리 CSV · README 그림 |
| `data/` · `models/` | 데이터셋 원본 · 실행 결과 · YAMNet 모델 파일 (깃 제외) |
| [`.github/workflows/`](.github/workflows) | `main`의 `web/`이 바뀌면 GitHub Pages로 자동 배포 (`deploy.yml`) |

## 문서 바로가기

| 바로가기 | 담긴 내용 |
|---|---|
| 🧭 [기획서](docs/기획서.md) | 문제 정의 · 1차 범위(사이렌 · 경적 · 배경) · 역할 · 일정 |
| 🗺️ [아키텍처](docs/architecture.pdf) ([HTML](docs/architecture.html)) | 학습(Python)과 웹(브라우저)이 같은 계산을 하는 구조 · 모델 · 파일 흐름 |
| 📒 [개발 일지](docs/devlog.md) | 날짜별 실행한 명령 · 결과 숫자 · 결정 · 바로잡은 것 |
| 🔗 [분류기 파일 형식](docs/head-format.md) · [변환표 형식](docs/calibration-format.md) | Python → 웹으로 넘기는 약속 (`head_v1.json` · 확실 · 보통 · 낮음) |
| 🎙️ [녹음 가이드](docs/recording-guide.md) | 실제 거리 녹음 방법 · 라벨 다는 법 · 네 모델 채점 |
| 🤝 [협업 규칙](docs/git-workflow.md) · [데일리 CSV](docs/daily_csv) | 브랜치 → PR → 서로 검토 후 Merge · 날짜별 작업 기록 |

## 데이터 출처 및 라이선스

이 레포에는 **소리 파일과 라벨 파일을 포함하지 않습니다.** 각 데이터셋의 이용 조건에 따라 직접 받아야 하며, 받는 방법은 [`docs/data-download.md`](docs/data-download.md)에 있습니다.

### AI Hub · 도시 소리 데이터 (한국)

- 링크: [aihub.or.kr · 도시 소리 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=585) (재난안전환경 · 오디오 · 2021년 구축)
- 이 프로젝트에서의 사용: 교통소음(차량경적, 이륜차경적, 차량사이렌 등) 소리를 1차 학습·평가에 사용. AI Hub Validation 전체를 **한국 테스트셋**으로 사용

> 이 연구는 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 "도시 소리 데이터"를 활용하여 수행된 연구입니다. 본 연구에 활용된 데이터는 AI 허브(aihub.or.kr)에서 다운로드 받으실 수 있습니다.

- AI 허브 이용정책에 따라 데이터를 다른 사람에게 복사·전달하지 않습니다. 필요한 경우 AI 허브에서 직접 신청해 주세요.
- 이 데이터로 학습한 모델과 결과물에도 위 출처를 밝힙니다.

### ESC-50 (해외)

- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," *Proceedings of the 23rd ACM International Conference on Multimedia*, 2015.
- 라이선스: [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) (비상업적 이용)
- 원본: [github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50)

### UrbanSound8K (해외)

- J. Salamon, C. Jacoby and J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research," *22nd ACM International Conference on Multimedia (ACM-MM'14)*, Orlando, FL, USA, 2014.
- 라이선스: [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) (비상업적 이용)
- 원본: [Zenodo](https://zenodo.org/records/1203745)

### FSD50K (해외, 라벨 파일만 사용)

- E. Fonseca, X. Favory, J. Pons, F. Font and X. Serra, "FSD50K: An Open Dataset of Human-Labeled Sound Events," *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 30, pp. 829–852, 2022.
- 이 프로젝트에서의 사용: 정답 라벨 파일(`FSD50K.ground_truth`)만 받아 클래스 구성을 검토. 소리 파일은 사용하지 않음
- 원본: [Zenodo](https://zenodo.org/records/4060432) (소리 파일은 클립마다 Creative Commons 라이선스가 다름)

### 이용 조건 요약

| 데이터 | 상업적 이용 | 출처 표시 | 재배포 |
|---|---|---|---|
| AI Hub 도시 소리 | 이용정책 범위 내 | **필수** (위 문구) | 불가 (각자 신청) |
| ESC-50 | 불가 | 필수 | 비상업 목적이면 가능 |
| UrbanSound8K | 불가 | 필수 | 비상업 목적이면 가능 |
| FSD50K | 클립별 라이선스 확인 | 필수 | 클립별 라이선스 확인 |

이 프로젝트는 **비상업적 포트폴리오 프로젝트**입니다. ESC-50·UrbanSound8K로 학습한 모델을 상업적으로 쓰려면 별도 검토가 필요합니다.

ESC-50, UrbanSound8K, FSD50K는 모두 [Freesound](https://freesound.org)에서 모은 녹음이라 같은 녹음이 여러 데이터셋에 들어 있을 수 있습니다. 학습·검증·테스트를 나눌 때 원본 녹음 ID로 묶어 같은 녹음이 나뉘지 않게 했습니다 (`src/make_split.py`).

## 사용한 모델 · 라이브러리

| 이름 | 용도 | 라이선스 |
|---|---|---|
| [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) (Google) | 소리 요약(임베딩 1,024개) · 소리 종류 점수 (AudioSet 521개 라벨) | Apache 2.0 |
| [MediaPipe Audio Classifier · Embedder](https://developers.google.com/edge/mediapipe/solutions/audio/audio_classifier/web_js) (`@mediapipe/tasks-audio` 0.10.21) | 웹 · Python에서 YAMNet 실행 | Apache 2.0 |
| [PyTorch](https://pytorch.org) | 작은 분류기 · CNN 학습 | BSD-3-Clause |
| [librosa](https://librosa.org) | 리샘플 · log-mel | ISC |
