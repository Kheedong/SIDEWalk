"""
저장소 기준 경로 상수.

스크립트에 절대 경로를 하드코딩하지 않도록 한곳에서 계산한다.

- ``PROJECT_ROOT``  : ``eva_afford/`` (이 패키지의 상위 폴더). 평가 분할(``data/``),
  지각 캐시(``cache_v2/``), 생성 결과(``outputs_v2/``)가 이 아래에 있다.
- ``WORKSPACE_ROOT``: ``PROJECT_ROOT`` 의 상위 폴더(저장소 루트). 원본 데이터셋은
  ``WORKSPACE_ROOT / "dataset"`` 아래에 둔다. 환경 변수 ``EVA_WORKSPACE`` 로 바꿀 수 있다.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(os.environ.get("EVA_WORKSPACE", PROJECT_ROOT.parent)).resolve()
DATASET_ROOT = WORKSPACE_ROOT / "dataset"
