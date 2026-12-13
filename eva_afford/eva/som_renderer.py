#!/usr/bin/env python3
"""
[핵심 모듈 4] Visual Channel: 역할별 색상 코딩 Set-of-Mark (SoM) 오버레이 렌더러.
- Hazard [H1, H2...]: 빨간 윤곽선 (#EF4444) + 좌상단 소형 태그 (내부 질감 가림 최소화)
- Affordance [A1, A2...]: 초록 윤곽선 (#22C55E) + 좌상단 소형 태그
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

COLOR_HAZARD_BGR = (50, 50, 235)      # 선명한 빨강
COLOR_AFFORD_BGR = (70, 195, 34)      # 선명한 초록


def _draw_tag(canvas: np.ndarray, text: str, x: int, y: int, bg_bgr: tuple[int, int, int]):
    """(x, y) 근처에 배경색 박스 + 흰 글씨 태그를 그린다. 영상 밖으로 나가지 않게 좌표를 자른다."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = canvas.shape[:2]
    x = int(np.clip(x, 4, max(4, w - tw - 12)))
    y = int(np.clip(y, th + 10, h - 6))

    cv2.rectangle(canvas, (x - 4, y - th - 6), (x + tw + 6, y + baseline + 2), bg_bgr, -1)
    cv2.rectangle(canvas, (x - 4, y - th - 6), (x + tw + 6, y + baseline + 2), (255, 255, 255), 1)
    cv2.putText(canvas, text, (x + 1, y - 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_som_overlay(
    image_path: str,
    paired_scene: dict,
    masks_by_det_index: dict[int, np.ndarray] | None = None,
    out_path: str | Path | None = None,
) -> Image.Image:
    """
    선택된 Top-K 위험 및 검증 어포던스만 깔끔한 윤곽선+ID 태그로 렌더링.

    Args:
        image_path: 원본 프레임 경로.
        paired_scene: ``select_top_k_scene`` 결과 (``tag_id`` 가 붙은 객체 목록).
        masks_by_det_index: 캐시에서 읽은 {det_index: 마스크}. 없으면 객체의 ``mask`` 를 쓰고,
            마스크도 없으면 박스를 그린다.
        out_path: 지정하면 JPEG(quality 92)로 저장한다.

    Returns:
        오버레이된 PIL 이미지.
    """
    pil_img = Image.open(image_path).convert("RGB")
    canvas = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    items = [
        (h, COLOR_HAZARD_BGR) for h in paired_scene.get("selected_hazards", [])
    ] + [
        (a, COLOR_AFFORD_BGR) for a in paired_scene.get("selected_affordances", [])
    ]

    for obj, color in items:
        tag = obj["tag_id"]
        det_idx = obj.get("det_index")
        mask = None
        if masks_by_det_index is not None and det_idx in masks_by_det_index:
            mask = masks_by_det_index[det_idx]
        elif isinstance(obj.get("mask"), np.ndarray):
            mask = obj["mask"]

        if mask is not None and np.any(mask):
            mask_u8 = (mask.astype(np.uint8)) * 255
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 2, lineType=cv2.LINE_AA)
            ys, xs = np.where(mask)
            tx, ty = int(np.percentile(xs, 15)), int(np.percentile(ys, 15))
        else:
            x1, y1, x2, y2 = [int(round(v)) for v in obj["box_xyxy"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
            tx, ty = x1 + 4, y1 + 22

        _draw_tag(canvas, f"[{tag}]", tx, ty, color)

    out_pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_pil.save(out_path, quality=92)
    return out_pil
