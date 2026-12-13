# SIDEWalk: 비학습 물리 근거 접지 기반 1인칭 시각장애인 보행 안내 프레임워크

웨어러블 카메라의 1인칭 보행 영상으로부터 재학습 없이 고정된(frozen) 멀티모달 대형 언어 모델(MLLM)에 물리 기반 공간 근거를 주입하여 1~2문장의 능동형 보행 안내문을 생성하고 평가하는 코드베이스입니다.

- **S (`Step Geometry`)**: 단안 깊이와 RANSAC 지면 평면 보정을 통한 착용자 기준 걸음 수 및 계단 상·하행 추정
- **I (`In-Sidewalk Corridor`)**: 차도 마스크 및 연석 경계 배제 기반 안전 보행 통로 산출(전 구역 차단 시 방향 권고 보류)
- **D (`Depth-Verified Cues`)**: 3D 높이·폭·표면 질감(Sobel 그래디언트) 기반 손잡이 및 점자블록 후보 검증
- **E (`Evidence Grounding`)**: 경로 게이트 기반 긴급도 Top-$K$ 선별, 위험·단서 채널 분리 프롬프트(`NONE` 언급 보류) 및 Set-of-Mark 시각 태그 결합

---

## 1. 사용 모델 (Models)

최초 실행 시 HuggingFace Hub에서 자동 다운로드됩니다(48 GB VRAM GPU 1장 기준 구동).

| 구분 | 역할 | HuggingFace Model ID / 체크포인트 |
|---|---|---|
| **지각 (Perception)** | 개방형 객체 탐지 | `IDEA-Research/grounding-dino-base` |
| | 영역 분할 마스크 | `facebook/sam-vit-base` |
| | 단안 거리 깊이 추정 | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` |
| **생성 (MLLM 백본)** | 주 실험 및 모듈 분석 | `Qwen/Qwen2.5-VL-7B-Instruct` |
| | 다종 백본 비교 | `OpenGVLab/InternVL3_5-8B-HF`, `llava-hf/llava-onevision-qwen2-7b-ov-hf` |
| | 보행 특화 비교 모델 | `WalkStream-2B` (`WALKSTREAM_CKPT` 경로 지정) |
| **평가 (선택)** | 키워드 유사도 / VLM 심판 | `openai/clip-vit-base-patch32`, `OpenGVLab/InternVL3_5-38B-HF` |

---

## 2. 코드 구조 및 모듈별 구현 위치

```text
.
├── README.md
├── requirements.txt
└── eva_afford/
    ├── eva/                                # SIDEWalk 핵심 모듈 패키지
    │   ├── perception.py                   # 지각 파이프라인 및 점자블록·손잡이 물리 검증 (D)
    │   ├── geometry_3d.py                  # 3D 역투영, 지면 RANSAC, 걸음 수·계단 방향 (S), 안전 통로 (I)
    │   ├── motion_ttc.py                   # 머리 흔들림(호모그래피) 보정 접근·횡단 속도 추정 (E)
    │   ├── pairing.py                      # 경로 게이트, 긴급도 정렬, Top-K 선별 및 단서 보류 플래그 (E)
    │   ├── som_renderer.py                 # 위험([H*] 빨강)·보조 단서([A*] 초록) 시각 표지 렌더링 (E)
    │   ├── prompt_builder.py               # 입력 조건별(M0, M_naive, M3_full 등) 구조화 프롬프트 생성 (E)
    │   └── paths.py                        # 저장소 루트(EVA_WORKSPACE) 및 데이터 기본 경로 설정
    ├── scripts/                            # 데이터 전처리·캐싱·추론·평가 실행 스크립트
    │   ├── cache_perception.py             # 1단계: 탐지·분할·깊이·통로 지각 결과 캐싱
    │   ├── run_v2_vlm.py                   # 2단계: 단일 백본 × 입력 모드 추론
    │   ├── run_v2_batch.py                 # 2단계(배치): 전체 백본·모드 매트릭스 병렬 실행
    │   ├── evaluate_v2_all.py              # 3단계: 위험 F1, ROUGE-L, 단서·계단 지표 일괄 산출
    │   └── build_wad_hazard_subset.py, build_viabench_subset.py, prepare_korean_dataset.py
    ├── experiments/corridor_revision/      # 통로 보류 교정 후 주 비교(Image/List/Full) 및 S·I·D·E 제어 실험
    │   ├── replay_geometry.py              # 캐시된 지각 결과에 교정된 안전 통로(I) 재적용
    │   ├── interventions.py                # S·I·D·E 모듈별 제거·대체 입력 변형 생성기
    │   ├── run_predictions.py              # 백본별 비교 조건 및 모듈 제어 실험 추론 실행
    │   └── score_revision.py               # 병렬 부정문이 교정된 위험 F1 및 단서 오언급(Err)·적중(Hit) 채점
    └── tests/                              # 통로 계산 및 부정 표현 판정 단위 테스트
```

### 핵심 모듈별 주요 함수 매핑

| 모듈 | 파일 경로 | 핵심 클래스 / 함수 |
|---|---|---|
| **Perception & `D`** | `eva_afford/eva/perception.py` | `PerceptionPipeline.process_image()`, `detect_ground_tactile_strip()`, `verify_physical_plausibility()` |
| **`S` (Step Geometry)** | `eva_afford/eva/geometry_3d.py` | `backproject_depth_to_xyz()`, `fit_ground_plane_ransac()`, `dist_to_personalized_steps()`, `infer_stair_polarity()` |
| **`I` (In-Sidewalk Corridor)** | `eva_afford/eva/geometry_3d.py` | `compute_safe_corridor()` |
| **`E` (Evidence Grounding)** | `eva_afford/eva/pairing.py`<br>`eva_afford/eva/som_renderer.py`<br>`eva_afford/eva/prompt_builder.py` | `compute_path_gate()`, `compute_urgency()`, `select_top_k_scene()`<br>`render_som_overlay()`<br>`build_vlm_prompt()` |

---

## 3. 환경 설치 및 데이터 배치

### 3.1 환경 설치 (Python 3.10, CUDA 12.4 기준)

```bash
conda create -n eva python=3.10 -y
conda activate eva
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 3.2 데이터 디렉터리 구조

라이선스 정책에 따라 원본 영상 및 평가 분할 JSONL은 Git 추적에서 제외되어 있습니다(`.gitignore`). 재현 시 저장소 루트(또는 `export EVA_WORKSPACE=/path/to/EVA`) 아래에 다음과 같이 배치합니다.

```text
<WORKSPACE_ROOT>/
├── dataset/
│   ├── wad_dataset/                           # WalkVLM WAD 공식 이미지 (image_data/, test_alter.json)
│   └── korean_pedestrian_dataset/             # AI-Hub #189(인도 노면)·#159(계단) 전처리 이미지 및 마스크
└── eva_afford/data/
    ├── wad_hazard_150.jsonl                   # WAD-150 평가 분할 (150 scenes)
    ├── viabench_subset/viabench_eval.jsonl    # VIABench-49 평가 분할 및 추출 프레임 (frames/)
    └── kor_eval_120.jsonl                     # KOR-120 평가 분할 (120 scenes)
```

- 전처리 보조 스크립트(`eva_afford/` 기준): `scripts/build_wad_hazard_subset.py`, `scripts/build_viabench_subset.py`, `scripts/prepare_korean_dataset.py`

---

## 4. 실행 및 재현 방법

모든 명령어는 `eva_afford/` 디렉터리에서 실행합니다.

```bash
cd eva_afford
```

### Step 0. 단위 테스트 (GPU 불필요)

안전 통로 계산(장애물 깊이 인덱싱, 전 구역 차단 시 방향 보류, 횡단보도 예외) 및 단서 부정문 채점 규칙을 즉시 검증합니다.

```bash
python -m unittest discover -s tests -v
```

### Step 1. 지각(Perception) 캐시 생성

탐지·분할·단안 깊이 추론을 1회 수행하여 `cache_v2/` 아래에 장면 JSON과 마스크(`.npz`)를 저장합니다.

```bash
python scripts/cache_perception.py --dataset data/wad_hazard_150.jsonl \
    --cache_dir cache_v2/wad_150 --enable_motion --device cuda:0

python scripts/cache_perception.py --dataset data/viabench_subset/viabench_eval.jsonl \
    --cache_dir cache_v2/viabench_49 --enable_motion --device cuda:0

python scripts/cache_perception.py --dataset data/kor_eval_120.jsonl \
    --cache_dir cache_v2/kor_120 --device cuda:0
```

### Step 2. 보행 안내문 생성 (MLLM 추론)

`--mode` 인자로 입력 조건(`M0`: 영상 단독, `M_naive`: 탐지 목록, `M3_full`: SIDEWalk 제안 방법)을 선택합니다.

```bash
# 1) 영상 단독 (Image only)
python scripts/run_v2_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --mode M0 \
    --dataset data/wad_hazard_150.jsonl --output outputs_v2/qwen25vl7b_m0_wad150.jsonl

# 2) 탐지 목록 (Detection List, 상위 8개 인식 결과 + 박스 평균 깊이)
python scripts/run_v2_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --mode M_naive \
    --dataset data/wad_hazard_150.jsonl --cache_dir cache_v2/wad_150 \
    --output outputs_v2/qwen25vl7b_m_naive_wad150.jsonl

# 3) SIDEWalk (제안 방법: K=2, WAD λ=1.0 / VIABench λ=0.5 / KOR λ=0.0)
python scripts/run_v2_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --mode M3_full \
    --top_k 2 --dyn_lambda 1.0 --dist_unit steps \
    --dataset data/wad_hazard_150.jsonl --cache_dir cache_v2/wad_150 \
    --output outputs_v2/qwen25vl7b_m3_full_k2_lam10_steps_wad150.jsonl
```

- 채널별 절제 모드: `--mode M1_depth` (위험·통로만), `M3_text` (시각 표지 제거), `M3_som` (텍스트 슬롯 제거), `M0_cot` (영상 단독 + 단계별 확인 지시).

### Step 3. 정량 평가 및 `S · I · D · E` 모듈 제어 실험 재현

```bash
# 기본 정량 지표 산출 (outputs_v2/v2_metrics_summary.json 생성)
python scripts/evaluate_v2_all.py --outputs_dir outputs_v2 --device cuda:0
```

교정된 통로(`I`) 기반 3종 백본 주 비교(`Image only` / `List` / `SIDEWalk`)와 `Qwen2.5-VL-7B`의 `S · I · D · E` 모듈별 제어 실험(`no_step_fields`, `no_corridor_slot`, `coarse_cues`, `nearest_hazards`, `no_path_gate`) 및 최종 표 재현은 `experiments/corridor_revision/`에서 실행합니다.

```bash
cd experiments/corridor_revision
python replay_geometry.py capture && python replay_geometry.py apply
for M in qwen25vl7b internvl35_8b llava_ov_7b; do
    python run_predictions.py $M --independent
done
python run_predictions.py qwen25vl7b --variants
python run_predictions.py internvl35_8b && python run_predictions.py llava_ov_7b
python score_revision.py && python validate_scores.py && python make_tables.py
```

---

## 5. 단일 프레임 Python API 사용 예시

```python
from eva.perception import PerceptionPipeline
from eva.pairing import select_top_k_scene
from eva.prompt_builder import build_vlm_prompt, use_visual_som
from eva.som_renderer import render_som_overlay

pipe = PerceptionPipeline(device="cuda:0", mount="head")
scene = pipe.process_image("frame.jpg", prev_image_path="prev.jpg", dt_sec=0.5)
paired = select_top_k_scene(scene, top_k=2, dyn_lambda=1.0)

prompt = build_vlm_prompt("M3_full", scene, paired, lang="en", dist_unit="steps")
image_for_vlm = "frame.jpg"
if use_visual_som("M3_full"):
    render_som_overlay("frame.jpg", paired, out_path="frame_som.jpg")
    image_for_vlm = "frame_som.jpg"
# (image_for_vlm, prompt)를 고정된 MLLM 백본에 입력하여 1~2문장 보행 안내문 생성
```
