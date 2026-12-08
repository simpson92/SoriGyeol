# 소리결 (SoriGyeol)

**걷는 중에 사이렌 · 경적을 놓치지 않게** — 청각장애인 · 난청인을 위해 폰 브라우저가 주변 소리를 듣고 **진동 먼저, 화면으로** 알려 주는 웹 앱

- 사이트: **https://simpson92.github.io/SoriGyeol/** (Android Chrome 권장 · 설치 없음 · 서버 없음, 소리는 폰 밖으로 나가지 않음)
- 팀: 심준형(데이터 · 모델 · 평가) · 김하민(웹)
- 상태: 🚧 진행 중 (2026-12) — 웹에 작은 분류기 적용 (기본 전환은 폰 실측 후), 실제 거리 녹음 평가 준비 중

## 무엇을 하나

| 기능 | 내용 |
|---|---|
| 위험 소리 알림 | **사이렌 · 경적**을 0.5초마다 판단 → 확정되면 진동(길게 3번) + 화면 깜빡임 (iPhone은 화면만) · 긴급 / 주의 진동 패턴 구분 준비됨 |
| 잘못 울리지 않게 | 최근 3번 중 2번 이상일 때만 확정 · 같은 소리는 5초 안에 다시 울리지 않음 |
| 믿을 만한 정도 | 점수를 실제 맞는 비율로 바꾼 변환표로 **확실 · 보통 · 낮음** 표시 |
| 가까워짐 · 멀어짐 | 확정된 소리의 크기 변화(dB/초)로 표시 (알림을 줄이지는 않음) |
| 한국 거리 소리 | AI Hub 한국 도시 소리로 학습 · 평가 → 한국 경적을 해외 데이터보다 훨씬 잘 잡음 (아래 결과) |
| 서버 없음 | 모든 계산이 브라우저 안에서 (MediaPipe + 작은 분류기) |

## 동작 흐름

```mermaid
flowchart LR
  A[폰 마이크] --> B[최근 0.975초 · 0.5초마다]
  B --> C[YAMNet<br/>소리 요약 1,024개]
  C --> D[작은 분류기<br/>사이렌 · 경적 · 배경]
  D --> E[3번 중 2번 확정<br/>5초 재알림 금지]
  E --> F[진동 + 화면 알림<br/>확실 · 보통 · 낮음]
```

- **YAMNet**(Google, 소리 521종 사전학습)은 소리를 숫자 1,024개로 요약만 하고, 판단은 한국 데이터로 새로 학습한 **작은 분류기**(1024 → 256 → 3, 약 2.6MB)가 합니다.
- 학습은 Python(PyTorch), 웹은 학습 결과를 JSON 한 파일(`web/models/head_v1.json`)로 받아 같은 계산을 합니다. 파일 안의 시험 값으로 웹 · Python 결과가 같은지 스스로 확인합니다(차이 4.7 × 10⁻⁷).
- 지금 사이트의 기본은 YAMNet 점수 방식이고, 분류기 방식은 개발 정보 칸 또는 주소 끝 `?score=head`로 켭니다 (폰 실측 후 기본으로 바꿀 예정).

## 결과

평가는 **한국 test = AI Hub Validation 전체**(학습에 쓰지 않은 묶음: 사이렌 249 · 경적 918 · 배경 1,877파일, 배경 5.77시간)로 합니다.

- **재현율**: 사이렌 · 경적 파일 중 한 번이라도 확정 알림이 난 비율 (웹과 같은 알림 규칙)
- **오알림**: 배경 파일에서 확정 알림이 난 횟수 ÷ 배경 시간 (0.17회 = 5.77시간에 1번)
- 기준 점수(threshold)는 **검증셋(val)으로 고르고**, test는 결과 보고에만 씁니다

### 1. 작은 분류기로 경적 재현율 0.753 → 0.946 (오알림은 그대로)

| 모델 | 기준 (사이렌 / 경적) | 한국 사이렌 | 한국 경적 | 시간당 오알림 |
|---|---|---|---|---|
| YAMNet 점수 그대로 | 0.45 / 0.15 | 0.871 | 0.753 | 0.35 |
| **YAMNet + 작은 분류기 (웹 적용)** | 0.98 / 0.991 | **0.992** | **0.946** | **0.35** |

YAMNet 그대로는 기준을 낮춰 경적을 0.928까지 잡으면 오알림이 시간당 7.1회로 늘어납니다. 놓친 경적이 YAMNet에선 주로 'Music' 같은 다른 라벨로 흩어졌기 때문에, 판단을 한국 데이터로 다시 배우게 했습니다.

### 2. 한국 데이터가 필요한가 — 해외 데이터만 배우면 한국 경적 0.674

| 학습 데이터 (같은 모델 logreg · 같은 test) | 한국 사이렌 | 한국 경적 |
|---|---|---|
| 해외만 (ESC-50 + UrbanSound8K) | 0.908 | **0.674** |
| 한국만 (AI Hub) | 0.996 | 0.949 |
| 한국 + 해외 | 0.992 | 0.947 |

### 3. 직접 만든 CNN과 비교 — 시드 5번씩

YAMNet 없이 처음부터 학습한 작은 CNN(log-mel 입력 · 파라미터 58만 개)과, 같은 조건에서 시드만 바꿔 5번씩 학습해 비교했습니다.

| 시드 5개 | 한국 경적 재현율 | 해외 사이렌 AUC (처음 듣는 녹음) |
|---|---|---|
| 작은 분류기 (학습률 3e-4) | 0.901 ~ 0.937 | **0.931 ~ 0.952** |
| 자체 CNN | **0.968 ~ 0.996** | 0.837 ~ 0.908 |
| 같은 시드끼리 | CNN이 5 / 5번 나음 | 분류기가 5 / 5번 나음 |

익숙한 한국 녹음에선 CNN이, 처음 듣는 녹음에선 YAMNet 위 분류기가 꾸준히 낫습니다. 실제 거리는 학습 데이터와 녹음 조건이 다르므로, 웹은 분류기를 쓰고 **실제 거리 녹음**으로 다시 가릴 예정입니다.

### 4. 시끄러운 길에서도 — 배경 소음을 섞어 SNR별로

한국 test의 사이렌 · 경적 파일에 한국 test의 배경 소리(교통 소음)를 섞어, 신호 대 잡음비(SNR)를 20dB에서 0dB(소리와 소음 세기가 같음)까지 낮췄습니다. 오알림은 배경 파일에 다른 배경 파일을 섞어 같은 방법으로 셌습니다.

| 재현율 | 원본 | 20dB | 10dB | 5dB | 0dB |
|---|---|---|---|---|---|
| 사이렌 · YAMNet 점수 그대로 | 0.871 | 0.867 | 0.880 | 0.867 | 0.843 |
| 사이렌 · 작은 분류기 (웹 적용) | 0.992 | 0.992 | 0.984 | 0.960 | **0.928** |
| 사이렌 · 자체 CNN (시드 42) | 0.992 | 0.992 | 0.972 | 0.944 | 0.863 |
| 경적 · YAMNet 점수 그대로 | 0.753 | 0.698 | 0.586 | 0.481 | 0.382 |
| 경적 · 작은 분류기 (웹 적용) | 0.946 | 0.940 | 0.899 | 0.850 | 0.764 |
| 경적 · 자체 CNN (시드 42) | 0.968 | 0.964 | 0.931 | 0.900 | **0.832** |

- 오알림(배경 5.77시간 중 확정 횟수, 원본 → 0dB): YAMNet 2 → 4번 · 분류기 2 → 1번 · CNN 1 → 0번. **소음은 주로 재현율을 낮추고, 오알림은 거의 늘리지 않았습니다.**
- 0dB에서 YAMNet 그대로는 경적을 절반 넘게 놓치지만(0.382), 분류기는 0.764까지 버팁니다. 사이렌은 분류기가, 경적은 CNN이 더 버텨 3번 비교와 같은 맞교환이 나왔습니다.
- 섞은 소음도 AI Hub 교통 소리라 말소리 · 바람 같은 실제 거리 소음은 거리 녹음 평가에서 확인합니다 (`src/snr_test.py`).

### 5. 두 모델을 합치면 — 분류기 + CNN 확률 평균 (앙상블)

맞교환하던 두 모델의 확률을 조각마다 평균 내고, 세 모델 모두 같은 방법(val에서 오알림 목표)으로 기준을 다시 골라 시드 5쌍으로 비교했습니다.

| 시드 5개 | 한국 경적 재현율 | 해외 사이렌 AUC (처음 듣는 녹음) |
|---|---|---|
| 작은 분류기 (학습률 3e-4) | 0.901 ~ 0.937 | 0.931 ~ 0.952 |
| 자체 CNN | 0.968 ~ 0.996 | 0.837 ~ 0.908 |
| **앙상블 (평균)** | **0.974 ~ 0.996** | **0.922 ~ 0.951** |
| 같은 시드끼리 | 분류기보다 5 / 5번 나음 · CNN과 비슷 | CNN보다 5 / 5번 나음 · 분류기와 비슷 |

- 한국 경적은 CNN만큼, 처음 듣는 사이렌은 분류기만큼 → 두 장점을 거의 다 가집니다 (둘보다 확실히 낫지는 않음). 한국 사이렌 0.992 ~ 0.996 · 오알림은 5.77시간에 2 ~ 4번으로 두 모델 범위 안입니다.
- 웹에 붙이려면 CNN도 브라우저에서 돌려야 해서(log-mel · ONNX), 거리 녹음 평가에서 네 모델(YAMNet 그대로 · 분류기 · CNN · 앙상블)을 같이 채점해 정합니다 (`src/ensemble_test.py`).

## 한계 · 다음 할 일

- AI Hub의 학습 · test 데이터는 같은 녹음 사업이라 **실제 거리보다 좋게 나왔을 수 있음** → 폰으로 직접 녹음한 거리 소리로 평가 준비 중 ([녹음 가이드](docs/recording-guide.md) · `src/eval_recordings.py`)
- 폰 마이크가 1채널(모노)이라 소리 방향은 알 수 없음 · 감지 중엔 화면 켜짐을 유지하지만, 다른 앱으로 가거나 화면을 끄면 멈춤 (웹 앱의 한계 → PWA 검토)
- 1차 대상은 사이렌 · 경적만 (화재 경보음 등은 다음 단계)

## 폴더 구조

| 폴더 | 내용 |
|---|---|
| `web/` | 웹 앱 (GitHub Pages로 배포) — `main.js`(화면 · 흐름) · `classifier.js`(MediaPipe 분류 · 임베딩) · `head.js`(작은 분류기) · `alert.js`(알림 규칙 · 진동) · `calibration.js`(확실 · 보통 · 낮음) · `approach.js`(가까워짐) · `stereo.js`(방향 실험) · `capture-worklet.js`(마이크 소리 받기) · `classes.json`(YAMNet 방식 기준 점수 · 라벨 묶음 · 변환표) · `models/head_v1.json` · `lab/`(실험 페이지) |
| `src/` | Python — 데이터 준비 → YAMNet 점수 · 임베딩 추출 → 평가 · 학습 → 웹용 파일 내보내기 |
| `configs/` | 클래스 · 기준 점수(`classes.yaml`) · YAMNet 라벨 묶음(`yamnet_map.yaml`) · 변환표 |
| `docs/` | 기획서 · 아키텍처 · 개발 일지(`devlog.md`) · 형식 문서 · 협업 규칙 · 데일리 CSV |
| `data/` | 데이터 · 결과 (git에 올리지 않음) |

## 직접 돌려 보기

- **웹**: 사이트를 폰 Chrome으로 열고 "감지 시작" → 마이크 허용. 내 PC에서는 `cd web && python -m http.server 8000` → `http://localhost:8000`
- **Python**: 환경은 [`docs/setup.md`](docs/setup.md), 데이터 받기는 [`docs/data-download.md`](docs/data-download.md). 실행 순서 (자세한 옵션은 각 파일 맨 위 설명)

```text
unzip_aihub → build_manifest → make_split → resample_16k → make_windows   # 데이터 준비
→ extract_yamnet (.venv-mp, MediaPipe 0.10.21) → eval_yamnet              # YAMNet 평가 · 기준 점수
→ train_head → export_head (→ web/models/head_v1.json)                    # 작은 분류기
   (비교) train_cnn · seed_summary · snr_test · ensemble_test · eval_recordings
```

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/기획서.md`](docs/기획서.md) · [`docs/architecture.pdf`](docs/architecture.pdf) | 기획 · 구조 |
| [`docs/devlog.md`](docs/devlog.md) | 날짜별 개발 일지 (실행한 명령 · 결과 숫자 · 결정 · 바로잡은 것) |
| [`docs/head-format.md`](docs/head-format.md) · [`docs/calibration-format.md`](docs/calibration-format.md) | 분류기 · 변환표 파일 형식 (Python ↔ 웹 약속) |
| [`docs/recording-guide.md`](docs/recording-guide.md) | 실제 거리 녹음 방법 |
| [`docs/git-workflow.md`](docs/git-workflow.md) | 브랜치 → PR → 서로 리뷰 규칙 |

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
