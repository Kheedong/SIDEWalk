# 통로 수정 실험 재현

실행 위치는 이 디렉터리이며 Python 환경은 기존 eva 환경이다. 승인받은 RTX A6000은 물리 번호 3이다. 각 GPU 프로세스에는 CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=3, HF_HUB_OFFLINE=1을 지정한다. 이 안에서 cuda:0은 물리 3번을 뜻한다. 가족별 실행기는 한 가족당 하나씩, 여유 메모리 범위에서 최대 두 백본을 병렬 실행한다. 같은 가족의 생성 저널은 동시에 쓰지 않는다.

1. `python replay_geometry.py capture`로 각 현재 프레임의 Depth Anything, Grounding DINO, SAM 결과와 지면 보정을 얻는다. 이전 프레임에서 이미 산출한 객체 및 움직임 값은 원본 캐시에서 가져온다. 현재 프레임 깊이와 고도는 float32 원본 정밀도 그대로, 차도와 인도 마스크는 무손실 비트팩으로 남긴다.
2. `python replay_geometry.py apply`가 같은 깊이·마스크에 배포본의 통로 함수와 수정 통로 함수를 모두 적용한다. 배포본의 잘못된 정수 인덱싱은 첫 두 행의 가중 백분위로 계산하여 큰 중간 배열 생성을 피한다. 각 데이터셋의 첫 장면 및 기존 캐시와 0.01m 반올림이라도 어긋나는 장면에서 배포본의 직접 계산을 사용한다. `corridor_diff.jsonl`은 저장된 통로, 동일 입력 기반 기존 통로 재계산, 수정 통로를 보관한다. `cache`에는 통로만 교체한 장면과 기존 마스크 링크가 있다.
3. 각 백본 `FAMILY`에 대해 `python run_predictions.py FAMILY --independent`를 실행한다. Qwen의 통로 슬롯 제거 설정과 미실행 Naive 조건은 I 출력이 입력에 들어가지 않아 1단계와 겹쳐 실행할 수 있다. 이후 Qwen은 `python run_predictions.py qwen25vl7b --variants`, 나머지는 `python run_predictions.py FAMILY`를 실행한다. FAMILY는 qwen25vl7b, internvl35_8b, llava_ov_7b 중 하나다.
4. `python score_revision.py`로 동일 ID의 안내문을 평가한다. 기존 원본 파일은 변경하지 않는다.

같은 입력은 모델 식별자, 영상 파일 바이트의 SHA-256, 프롬프트 UTF-8 바이트의 SHA-256, greedy decoding 및 최대 80토큰 설정으로 식별한다. 통로만 달라지는 기존 비교에서는 객체 목록 및 마스크가 두 조건에 동일하기 때문에 영상 태그도 같다. 기존 제공 코드와 배포본에서 prompt_builder, pairing, som_renderer의 구현이 동일함을 확인했다. 수정된 새 출력과 집계는 기존 결과와 별도 경로로 저장한다. 각 출력 행의 revision.source는 다음 중 하나이다.

- historical_same_input: 그 조건과 장면의 기존 출력이고 실제 입력 문구가 동일함.
- corrected_full_same_input: 수정된 정적 Full과 동일한 입력을 가진 제거 조건. Full의 출력을 공유함.
- reused_fresh_generation: 이번 실험의 생성 저널에 같은 모델·입력이 있어 그 출력을 공유함.
- corrected_inference / new_inference: 이번 실험에서 생성한 출력.

결과 파일은 장면 전체가 모인 뒤 원자적으로 저장한다. 생성 저널은 장면별로 추가 저장하여 재시작할 수 있다. *_repeat_controls.jsonl은 세 백본 각각에 대해 데이터셋별 동일 입력 한 건을 새로 생성해 확인한다. 설정별 시간과 torch CUDA 피크는 generation_runs.jsonl, 인식 시간은 perception_timing.json, 모델 버전과 코드 해시는 run_environment.json에 남긴다. 체크포인트가 다른 실행과 GPU를 공유하므로 새 latency_ms는 통제된 속도 비교에 사용하지 않는다.

주 실험 시작 후 기존 게이트 제거 계획을 직접 비교하기 위해 no_path_gate 조건을 세 평가셋에 추가하였다. 유효 후보, 유형 우선 및 K는 Full과 같고 경로 게이트만 1이다. 선택 코드의 새 use_path_gate 인자는 기본값 True이며, 기존 전체 구성에서는 항상 활성화된다. 기본 동작을 배포본과 319장 × K 4개 × 동적 가중치 3개에 대해 대조했다. 온전한 목록은 기존 의존 결과 19개, 세 평가셋의 Qwen 입력 비교 15개, 미실행 단순 목록 7개로 총 41개이다. run_environment_initial.json은 변경 전 소스 해시, run_environment.json은 보충 비교를 포함한 최종 소스 해시를 담는다.

배포본의 통로 함수를 단축 계산 없이 319장에 직접 실행한 결과, 저장된 원본 통로와 319장 모두 일치했다(`python replay_geometry.py verify-legacy`, `direct_legacy_check.json`). 2026년 12월 11일 06:48 UTC에 생성 실행기가 종료 신호를 받아 중단됐으며, 마지막 영구 저장은 06:48:31, 재실행은 06:49:03이었다. Qwen 419개, LLaVA 245개, InternVL 319개의 고유 입력 결과를 복구했다. 같은 입력의 재시도는 저장된 응답을 사용했다. `python validate_rerun.py`가 결과 ID·키·응답 출처, 고유 생성 횟수와 동일 입력 재생성을 대조하고 `run_validation.json` 및 `run_resources.json`을 만든다. 메모리는 각 프로세스의 PyTorch 할당 및 예약 피크를 따로 집계한다. 설정별 시간은 병렬 실행, 복구 및 결과 재사용을 포함한다.

전체 처리 시간 측정은 결과 매트릭스가 끝난 뒤 같은 GPU에서 별도 실행한다. `python measure_latency.py`는 WAD-150의 ID를 정렬한 후 시드 42로 31장을 추출한다. 첫 장면을 세 조건의 워밍업에 쓰고 동일한 30장에서 Zero-shot, List, 수정 Full을 측정한다. 세 조건의 여섯 가지 실행 순서를 각각 다섯 번 사용한다. List는 배포 구현과 같은 인식 결과를 계산해 목록으로 전달한다. 모델 로드를 제외하고 원본 영상 읽기부터 최종 텍스트까지 측정하며, Full은 이전 프레임이 있을 때의 움직임, 깊이·탐지·분할, 정렬·태그 렌더링을 매번 새로 계산한다. 카메라 취득, 시점 선택, 음성 합성 시간은 측정 범위 밖이다. 개별 측정은 latency_per_scene.csv, 평균·중앙값·90백분위수와 메모리는 latency_summary.json에 저장한다.

계량 재현 시 기본 `python score_revision.py`는 교정된 단서 부정 표현을 적용한다. `python score_revision.py --legacy`는 같은 모든 출력에 원래 문장 판정 규칙을 적용하며, `--historical-only`는 원래 설정만 원래 규칙으로 집계한다. 두 규칙으로 집계를 마친 후 `python validate_scores.py`는 기존 저장 지표와의 일치 및 위험·계단·차도 지표의 불변성을 확인한다. `python paired_intervals.py`로 단순 목록과 Full의 원본 영상 단위 대응 재표집 결과를 만들고, `python make_tables.py`와 `python plot_cues.py`로 결과표와 점자블록 비교 그림을 재생성한다.
