# NOTES — 새 모델(NAD) 구현 기록

## 파일
| 파일 | 내용 |
|---|---|
| `colab_nad.ipynb` | 코랩 실행 노트북 (위에서부터 순서대로) |
| `nad_run.py` | 모든 단계 명령 (`python -B nad_run.py <단계> --preset ... --set key=value`) |
| `configs/nad_base.yaml`, `configs/owl_prompts.yaml` | 설정 기본값, OWL-ViT 클래스 문장 |
| `nad/onthefly.py` | 즉석 변환 로더 (생성기 `dsgen.py` 함수 그대로 import) |
| `nad/prerender.py` | 미리 렌더링 데이터 캐시 (zip 에서 wav/라벨만 읽음) |
| `nad/features.py` | (A) 음향 특징 7채널 GPU 계산 (NTU 식 + ΔIV) |
| `nad/semantic.py`, `nad/visual.py` | (B) CLAP 캐시, (C) OWL-ViT 열 특징 캐시 |
| `nad/model.py`, `nad/loss.py`, `nad/postproc.py` | 모델 (A~F), 새 ADPIT 손실, 추론 후처리 |
| `nad/data.py`, `nad/runner.py` | 데이터셋, 학습(이어 하기)/평가/예측/채점 |
| `colab_diag.ipynb`, `diag_run.py`, `nad/diag.py` | 1차 결과 진단(DIGNOSIS_1.md, 추론만) -> `diag/DIAG_01/` (W1: `--n2 N2w --diag W1_N2w`, 비교 쌍 `--n1a/--n1b/--n1_out`, 노트북 7절) |
| `err_run.py`, `nad/errdiag.py` | 오라클 교체(앞/뒤, onscreen, 각도, 거리)와 오류 분해. 기존 예측 csv 만 읽음 -> `diag/ERR_01/` (colab_diag 8절) |
| `colab_synth.ipynb`, `nad/synth_stats.py` | 합성 데이터(SpatialScaper + FSD50K + TAU-SRIR, FOA) 만들기와 데이터 통계 -> `synth/<이름>/data/` (학습 `--synth_dir`), 실제 통계 `diag/STATS_01/` |
| `nad/w1check.py` | W1 구현 전 확인 2, 3번 (`nad_run.py w1_check --preset N2w`) |

프리셋: `N1-pre`(1단계, main20 train+S1), `N1-otf`(1단계, 즉석 변환), `N2`(2단계 AV, `init_from`=1단계 실행 이름).

## 정한 것 (CLAUDE.md 에 없거나 애매했던 부분)
- 1단계는 앞/뒤, onscreen 손실이 꺼져 있으므로 추론 때 모두 앞(+), onscreen 0 으로 낸다. 모델 선택 기준은 1단계 val `F_basic`, 2단계 val `F_ext`.
  (생성기 스테레오는 W±(sinθ·X+cosθ·Y) 이라 앞/뒤 대칭이다. 소리만으로는 앞/뒤를 알 수 없다.)
- CLAP: train 은 원본 녹음 W(=Mid, 궤적·반전과 무관) 에서 녹음 단위로 0.5초 간격 창을 뽑고, 클립 시작 프레임으로 잘라 보간한다(N1-pre, N1-otf 공통).
  val/test 는 클립 Mid 에서 클립 단위. 클립마다 뽑으면 train 만 약 33만 창이라 바꿨다. 클립 가장자리 1초만 창이 클립 밖까지 걸치는 점이 다르다.
- 2단계는 미리 렌더링 데이터로만 학습한다(즉석 변환 영상에 OWL-ViT 를 매번 돌리는 것은 비용이 커서). 1단계에서 즉석 변환이 이기면 그 1단계 모델을 `init_from` 으로 쓴다((A) 는 고정).
- 즉석 변환 녹음 길이는 오디오 길이로 잰다(생성기는 오디오·영상 중 짧은 쪽, 차이 최대 0.3초). 영상 없는 녹음(room21 mix001~012)은 기본 제외(`otf_include_no_video`).
- 좌우 반전 영상 캐시는 거울이 아닌 train 클립만 만든다(S1 거울 클립은 다시 뒤집지 않음).
- 특징 정규화 통계는 학습 데이터 처음 40배치로 구해 실행 폴더에 저장한다(N2 는 1단계 통계를 그대로 씀).
- 학습: AdamW, 학습률 1e-3, 워밍업 1000, 코사인(최저 5%), 배치 32, 총 20,000 갱신, 에폭 = 500 갱신. 모두 제안값.

## 확인한 것 (로컬 CPU, 2026-11-20)
- 즉석 변환 = 생성기 출력: main20 train 3클립(train_00311, train_01025, train_01587)에서 오디오 비트 단위 일치, 라벨·궤적 일치.
  train 방 녹음 59개(영상 있는 것), 3.08시간, FOA 메모리 1.99GB. 생성기에는 게인 정규화가 없다.
- GPU 특징 식 = NTU numpy 식 (val_00005): log-mel 최대 차이 약 2e-4 dB, IV 5e-7, MSC 2e-5 (float32 오차 수준).
- 정답 -> 새 출력 형식 -> 후처리 -> csv -> 베이스라인 채점: val 123클립 F_ext 99.3%, DOA 0.05°.
- 작은 설정(배치 2, 갱신 몇 번, 가짜 CLAP/OWL 캐시)으로 N1-otf 학습 -> 이어 하기 -> eval, N2 학습(1단계 불러오기, 반전 영상, 중간 고정 해제) -> tune_post -> eval 이 끝까지 돈다.
- 확인 못 한 것: 실제 CLAP/OWL-ViT 실행(로컬에 transformers 없음), GPU 속도와 메모리, 전체 학습. OWL-ViT 전처리 방식은 `owl_check` 가 코랩에서 processor 설정을 읽어 출력한다.

## W1 (MODEL_DEV_2.md, 2026-11-21) — 프리셋 `N1w`, `N2w`, `N1w-rb` (`loss_version: w1`). 기존 프리셋 동작은 그대로
- 접은 각도 출력은 기존 sinθ 자리 값 × 20° = α̂ 이다(선형, 손실은 Huber(출력 − α/20°)). 읽을 때 ±90°로 자르고, 앞/뒤 판정은 기존 그대로 f ≥ 0.5.
- 소프트 onscreen: 생성기 `dsgen.to_cam` 카메라 좌표에서 투영각 h=atan2(|y|,x), v=atan2(|z|,x)로 σ((50°−h)/τ)·σ((33.84°−v)/τ)·1[x>0].
  (생성기 판정 `x>0, |y|≤x·tan50°, |z|≤x·tanV` 와 같은 경계, |θ|<90° 대신 x>0). 학습 클립 `meta/*_ext.csv` 로 `cache/meta/train_s*_onsoft_tau5.pkl` 에 미리 계산.
- 영상 드롭아웃은 표준화한 영상 특징을 0 으로 한다(DIAG_01 '영상 0'과 같음). 열 드롭아웃은 (샘플, 프레임, 열)마다. (D) 노이즈 σ = 0.05(표준화 특징 기준), 드롭한 샘플에는 안 넣음.
- val 손실(기록용)은 하드 onscreen 라벨로 계산한다(val 에는 소프트 캐시를 만들지 않음).
- EMA 는 파라미터만 섞고 버퍼(BN 통계 등)는 복사. `best_model.pth` 의 model = EMA 가중치, `last.pth` 에 일반+EMA 둘 다. `eval_ckpt=last` 는 결과 파일에 `_last`.
- 그래디언트 노름(`grad_norms.csv`)은 가중치를 곱한 항별 값, 공유 몸통 = fuse + (E-2) 시간 Conformer. ⑥(Δψ)은 (D)만 지나므로 이 기준에서 0 이다.
- N2w 후처리는 `postproc_from=nad_N2_S01_s1` (기존 postproc.json, 조합 a). W1 은 `tune_post` 를 돌리지 않는다.
- 로컬 확인(2026-11-21): 소프트 라벨 0.5 이진화 = 하드 라벨 S0 99.564%, S1 99.551% (234만 행). θ→(α,f)→θ 최대 차이 1e-13°(반전 포함).
  α 형식 오라클 val F_ext 99.3%. 정답 입력 손실 ②④⑥ = 0, ③ 0.12688 = 하한, ⑤ 0.11385 = 하한. 무작위 입력으로 N1w/N2w/N2 순전파·역전파·EMA·복원 동작.

## ① 세기 실험 (2026-11-21) — 프리셋 `N1w-a5`, `N1w-a10` (노트북 12절, 보고 `RESULT_03.md`)
- N1w 와 `w_act`(5, 10)만 다르다(프리셋 강제 값). ① 정규화(전체 칸 평균)는 그대로이고, 순열 선택 가중 합에도 같은 w_act 가 들어간다(W1 손실 식 그대로).
- `grad_norms.csv` 의 act 는 w_act 를 곱한 값이다. 노트북 12번 설정 칸이 학습 전에 실제 N1w `config_used.yaml` 과 비교해 w_act 외 차이가 없음을 확인한다.

- 2단계 `N2w-a5` (노트북 13절): N2w 와 `init_from`(= `nad_N1w-a5_otf_s1`), `w_act`=5 만 다르다. 후처리는 N2 postproc.json, 진단은 `diag/W1_N2w-a5/`.

## 합성 데이터 (2026-11-29) — `colab_synth.ipynb`, 옵션 `--synth_dir`, `--synth_ratio` (= `--set synth_dir=`, `synth_ratio=`)
- 1단계 즉석 변환 학습에만 쓴다(`synth_ratio > 0` 이면 다른 프리셋/데이터는 오류). val 은 항상 실제 데이터. 비우거나 0 이면 기존과 같다(로컬에서 항목 단위로 확인).
- 배치(순서대로 묶음)의 앞쪽 round(비율 × 배치) 개 항목이 합성(`OTFTrainDataset`, 항목 i 의 배치 안 위치 = i % 배치). 나머지 항목은 비율 0 일 때와 같은 창이다.
- 합성 녹음은 `SynthBank`(RecordingBank 와 같은 생성기 함수: 궤적, FOA->스테레오, 라벨 변환, 30프레임/피크 거르기)로 읽는다. CLAP 은 `{synth_dir}/clap_rec.pt`.
- `synth_ratio > 0` 이면 실행 이름 뒤에 `_syn<비율>` 이 붙는다(기존 실행 폴더를 이어 쓰지 않게). 특징 정규화 통계(처음 40배치)에도 같은 비율로 합성이 들어간다.
- 첫 학습(2026-11-30, `colab_nad.ipynb` 14절): `N1w-a5` + `synth_v1`, `synth_ratio` 0.25 -> `nad_N1w-a5_otf_s1_syn0.25`. 합성 data/ 는 `/content/synth/synth_v1/data` 로 복사해 읽는다. 설정 칸이 실제 N1w-a5 `config_used.yaml` 과 synth_dir·synth_ratio 외 차이가 없음을 확인한다.
- synth_v1 표본 확인(2026-11-30): FOA 방향 검사는 실제 STARSS23 과 같은 수준(방위 오차 중앙값 30° 대 33°). 이벤트 크기가 클래스 무관 약 -28 dBFS 로 실제보다 큼(SNR_RANGE 2~25, 769/810 클립 피크 때문에 전체 감쇠).
- synth_v2(2026-11-30): `colab_synth.ipynb` 1번 칸 `VERSION`. v1 대비 두 가지가 다름: SNR_RANGE (2,25) -> (-8,15), 박수(2) 가중치 0 -> 1.0.
  클래스 확률이 바뀌어 클립 구성도 v1 과 다르다(같은 시드여도). 박수 클립은 보관본에 없어 첫 실행 때 FSD50K dev/eval 을 다시 받는다.
  학습은 `colab_nad.ipynb` 14절 `SYN_NAME=synth_v2` -> `run_tag=v2` -> `nad_N1w-a5_otf_s1_syn0.25_v2` (v1 실행 이름은 그대로).
- SpatialScaper 는 PyPI 에 없고 setup.py 가 Python 3.12 에서 안 돌아, 커밋을 고정해 경로로 import 한다. 배경 소음은 4채널로 직접 넣는다(이 커밋은 모노를 4채널에 복사).

## 1단계 제거 실험 (2026-11-30) — `colab_nad.ipynb` 15절
- 전체 모델 = N1w-a5 + synth_v2(0.25), 실행 이름 `nad_N1w-a5_otf_s1_syn0.25_<꼬리표>`. 하나씩 뺌: `use_clap=false`((B)+CMC), `use_div=false`(ΔIV),
  `temporal_layers=0`((E-2) 전체), `temporal_pe=false`((E-2) 위치 인코딩), `ema_decay=0`, `loss_version=v0`(W1 손실 -> 기존 손실). 합성 없음은 기존 `nad_N1w-a5_otf_s1`.
- 스위치(`use_clap`, `use_div`, `temporal_pe`)는 비우면 켜짐이라 기존 실행·설정 비교가 그대로다. 모듈은 만들어 두고 계산에서만 뺀다(체크포인트 형태 유지).
  ΔIV 끄기는 정규화 뒤 채널을 0 으로 한다(줄기 합성곱 편향 없음 = 채널 제거와 같음). 로컬에서 스위치마다 순전파 출력이 바뀌는 것을 확인.
- 15-2: 2단계 `nad_N2w-a5_S01_s1_v2` = 기존 N2w-a5 와 init_from(1단계 `..._syn0.25_v2` best EMA), run_tag 만 다름. 진단 `diag/W1_N2w-a5_v2/`.
  준비 칸 `STAGE2` 를 켜면 train 미리 렌더링 캐시(약 17GB)도 처음에 만든다.
- 15-3: 2단계 제거 실험 `nad_N2w-a5_S01_s1_v2-<꼬리표>` (모두 같은 1단계에서 시작). `use_rot=false`((D) 전체, 회전 특징 0·Δψ 없음), `loss_rot=false`(⑥ 만),
  `use_lca=false`((E-1)), `av_window=0`, `col_az=false`((C) 열 방위각 임베딩), `video_drop/col_drop/d_noise=0`(W1 영상 정규화), `on_soft=false`(하드 onscreen).
  snap 켜기/끄기와 영상 0 추론은 학습이 필요 없어 N2w 진단(15-2)에 맡긴다. 로컬에서 스위치마다 출력 또는 손실 항이 바뀌는 것을 확인.
- `nad_run.py prepare_eval` = prepare_pre 의 val/test 만. 1단계 즉석 변환 학습은 train 미리 렌더링 캐시(약 17GB)를 쓰지 않는다.

## 최종 모델 후보 (2026-12-10) — `colab_nad.ipynb` 16절, 분석 `RESULT_05.md` 5~7절
- 2단계 후보 3개(모두 2단계 전체 모델 `nad_N2w-a5_S01_s1_v2` 설정에서 표의 값만 다름, 16-1 이 학습 전에 확인):
  `v2-fin1` = `use_lca=false, on_soft=false` / `v2-fin2` = fin1 + `loss_rot=false` / `v2-fin3` = fin1 + `init_from=nad_N1w-a5_otf_s1_syn0.25_v2-noE2`((E-2) 는 2단계에서 새로, temporal_layers 4).
- 16-1 은 `v2-hardon` 평가·채점만 다시 한다(학습 안 함). 16-2 는 2단계 전체·제거 7개·후보 3개를 val F_ext(best) 로 줄 세워 1등을 최종 모델로 하고, 후보면 N2w 진단(`diag/W1_N2w-a5_<꼬리표>/`).
- 전제: 15번 준비 칸(STAGE2 켬), 15번 설정 칸, 15-2 를 먼저 실행(변수 `n2kw`, `sets2`, `c2`, `S2_RUN`, `OLD_N2` 는 15-2 칸에서 정의. 제거 실험 7개는 16-2 가 실행 이름 `S2_RUN-<꼬리표>` 로 직접 읽는다).

- 결과(2026-12-11, `RESULT_06.md`): val 1등 fin1(47.61) → 규칙상 최종. 단 test F_ext 28.78 로 전체 모델(31.40)보다 낮음. 2단계 11개 실행의 val–test 순위 상관 −0.35~−0.55. 최종 모델 판단은 사용자가 함(보류). fin3 = test 최고. 최종 모델에서는 `use_lca=false` 라 (C) 열 토큰·열 방위각도 출력에 안 쓰임 → 영상은 (D) 회전 특징으로만 들어감.

## fin4 = fin3 + 열 풀링 (2026-12-11) — `colab_nad.ipynb` 17절
- 새 스위치 `vis_cat`(비우면 없음, true 면 켬), `vis_cat_dim`(비우면 64), `vis_cat_heads`(비우면 4). 켰을 때만 `vpool`(ColumnPool) 모듈을 만들어 기존 체크포인트 형태는 그대로(fin3, v2, noE2 strict 로드 확인).
- ColumnPool: Q=음향 토큰 t, K/V=같은 프레임 열 토큰 24개(열 방위각 포함) → 선형 64 → LayerNorm. 영상 지운 샘플·영상 없음은 0. (E-2) 입력 [음향 256 ; 회전 32 ; 열 64] → fuse 352→256.
- `load_init`: 1단계 fuse.weight(256×288)를 앞 288칸에 넣고 새 64칸은 0 → 학습 시작 출력이 fin3 시작과 같음(로컬 확인). `VISUAL_PREFIX` 에 `vpool.` 추가.
- 실행: `nad_N2w-a5_S01_s1_v2-fin4` = fin3 설정 + `vis_cat=true`. 파라미터 +0.30 M(vpool 0.28 + fuse 0.02).
- 결과(RESULT_06 8절): val 12개 중 최저(best 39.51, 평균 36.48), test F_ext 32.77 / 33.36(fin3과 같은 수준), DOAE_ext 31.9°·OSA 81.4 는 fin3보다 나으나 종·노크·박수에 몰림. 쌍 기준 앞/뒤 69.9%로 앞쪽 쏠림(fin1과 같음). 영상 0 → test F_ext −10.9.
- fin3 진단(RESULT_06 8절): 쌍 기준 앞/뒤 75.9%·onscreen F1 70.2 로 네 모델(v2, fin1, fin3, fin4) 중 최고, 앞쪽 쏠림 없음. 클래스 평균 OSA 74.9·DOAE_ext 37.6° 가 나쁜 것은 박수·종·노크 탓. 영상 0 → −6.4 로 영상 의존 가장 적음. fin1 쏠림의 '(D) 통로' 해석은 틀림(fin3 은 2단계 설정 같은데 쏠림 없음).

## 사전학습 가중치 (출처)
- LAION-CLAP: `laion/clap-htsat-unfused` (HuggingFace)
- OWL-ViT: `google/owlvit-base-patch32` (HuggingFace)
