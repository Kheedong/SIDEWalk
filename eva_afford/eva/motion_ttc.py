#!/usr/bin/env python3
"""
[보조 핵심 모듈 1B] 카메라 머리 흔들림(Ego-Motion) 보정 Optical Flow & 동적 접근/횡단 속도(v_rad, v_lat) 추정기.

원리:
1) 동적 객체 마스크(차량·자전거·보행자)를 제외한 정적 배경 코너점들을 Lucas-Kanade로 추적.
2) RANSAC Homography H_ego를 추정하여 직전 프레임(t-Δt)의 이미지와 깊이 맵을 현재 시점(t) 좌표계로 정렬(Warp).
   -> 내 머리 회전/흔들림으로 인한 배경 광류(Global Ego-Motion Flow) 상쇄!
3) 정렬된 직전 프레임과 현재 프레임 사이의 잔차 광류(Residual Optical Flow) 및 깊이 감소량으로부터:
   - v_rad_mps: 나에게 다가오는 반경 방향 접근 속도 max(0, (Z_prev - Z_curr) / Δt) [m/s]
   - v_lat_mps: 내 정면 진행선(cx)을 향해 가로질러 파고드는 횡방향 수렴 속도 [m/s]
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry_3d import default_intrinsics

DYNAMIC_OBJECT_TYPES = frozenset({"vehicle", "bicycle", "pedestrian"})


def estimate_ego_compensated_motion(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    prev_depth_m: np.ndarray | None,
    curr_depth_m: np.ndarray,
    detections: list[dict],
    dt_sec: float = 0.5,
) -> dict:
    """
    직전 프레임(prev_rgb)과 현재 프레임(curr_rgb)으로부터 카메라 흔들림을 보정한 뒤,
    동적 객체별 (v_rad_mps, v_lat_mps, motion_state) 딕셔너리를 반환.

    Args:
        prev_rgb / curr_rgb: (H, W, 3) RGB. 크기가 다르면 prev 를 curr 에 맞춘다.
        prev_depth_m / curr_depth_m: 같은 스케일로 보정된 깊이(m). prev 가 None 이면 v_rad=0.
        detections: ``PerceptionPipeline`` 탐지 목록 (``type``, ``mask`` 필요).
        dt_sec: 프레임 간격(초). 0.1 미만은 0.1 로 올린다.

    Returns:
        ``ego_compensation`` ("homography_ok" | "uncompensated"), ``dt_sec``,
        ``per_det``: {탐지 인덱스: {``v_rad_mps``, ``v_lat_mps``, ``motion_state``}}.
        motion_state 는 "static"(비동적 타입), "stationary_or_receding", "approaching",
        "crossing_into_path", "approaching_and_crossing" 중 하나다 (0.5 m/s 기준).
    """
    h, w = curr_rgb.shape[:2]
    if prev_rgb.shape[:2] != (h, w):
        prev_rgb = cv2.resize(prev_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    if prev_depth_m is not None and prev_depth_m.shape[:2] != (h, w):
        prev_depth_m = cv2.resize(prev_depth_m, (w, h), interpolation=cv2.INTER_LINEAR)

    prev_gray = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)

    # 동적 객체 영역을 제외한 정적 배경 마스크 생성
    bg_mask = np.ones((h, w), dtype=np.uint8) * 255
    for d in detections:
        if d["type"] in DYNAMIC_OBJECT_TYPES and "mask" in d:
            bg_mask[d["mask"]] = 0

    ego_status = "uncompensated"
    H_ego = np.eye(3, dtype=np.float32)

    pts_prev = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=400, qualityLevel=0.01, minDistance=12, mask=bg_mask
    )
    if pts_prev is not None and len(pts_prev) >= 16:
        pts_curr, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts_prev, None)
        if pts_curr is not None and st is not None:
            good_p = pts_prev[st.ravel() == 1]
            good_c = pts_curr[st.ravel() == 1]
            if len(good_p) >= 12:
                H_found, inliers = cv2.findHomography(good_p, good_c, cv2.RANSAC, 3.0)
                if H_found is not None and inliers is not None and np.mean(inliers) >= 0.35:
                    H_ego = H_found.astype(np.float32)
                    ego_status = "homography_ok"

    # 직전 프레임 이미지 & 깊이를 현재 카메라 시점으로 정렬
    prev_gray_warped = cv2.warpPerspective(prev_gray, H_ego, (w, h), flags=cv2.INTER_LINEAR)
    valid_warp = cv2.warpPerspective(
        np.ones((h, w), dtype=np.uint8), H_ego, (w, h), flags=cv2.INTER_NEAREST
    ) > 0
    prev_depth_warped = None
    if prev_depth_m is not None:
        prev_depth_warped = cv2.warpPerspective(prev_depth_m, H_ego, (w, h), flags=cv2.INTER_LINEAR)

    # 저해상도 축소 후 Dense Farneback 잔차 광류 계산 (속도 최적화: ~10ms)
    scale = 0.5
    small_w, small_h = max(64, int(w * scale)), max(64, int(h * scale))
    flow_small = cv2.calcOpticalFlowFarneback(
        cv2.resize(prev_gray_warped, (small_w, small_h)),
        cv2.resize(curr_gray, (small_w, small_h)),
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    flow_u = cv2.resize(flow_small[..., 0], (w, h), interpolation=cv2.INTER_LINEAR) / scale

    fx, _, cx, _ = default_intrinsics(h, w)
    dt = max(dt_sec, 0.1)
    per_det_motion = {}

    for idx, d in enumerate(detections):
        if d["type"] not in DYNAMIC_OBJECT_TYPES or "mask" not in d:
            per_det_motion[idx] = {
                "v_rad_mps": 0.0,
                "v_lat_mps": 0.0,
                "motion_state": "static",
            }
            continue

        mask = d["mask"] & valid_warp
        ys, xs = np.where(mask)
        if ys.size < 30:
            per_det_motion[idx] = {
                "v_rad_mps": 0.0,
                "v_lat_mps": 0.0,
                "motion_state": "static",
            }
            continue

        z_curr = float(np.percentile(curr_depth_m[ys, xs], 25))
        du_med = float(np.median(flow_u[ys, xs]))
        cx_obj = float(np.mean(xs))

        # 횡방향 미터 속도: vx = (du / dt) * Z / fx
        vx_mps = (du_med / dt) * z_curr / fx
        # 내 정면 중앙(cx) 쪽으로 파고드는 수렴 속도만 양수(+)로 취함
        offset_x = cx_obj - cx
        if abs(offset_x) < 0.04 * w:
            # 이미 정면 중앙에 있는 경우 횡방향 이동 자체보다 반경 접근이 핵심
            v_lat = 0.0
        else:
            sign_side = 1.0 if offset_x > 0 else -1.0
            v_lat = max(0.0, -sign_side * vx_mps)

        # 반경 방향 접근 속도: 직전 깊이 대비 가까워진 속도 (m/s)
        v_rad = 0.0
        if prev_depth_warped is not None:
            z_prev = float(np.percentile(prev_depth_warped[ys, xs], 25))
            v_rad = max(0.0, (z_prev - z_curr) / dt)

        # 미세 노이즈 제거 데드존 (0.30 m/s 미만은 정지로 간주, 상한 클리핑)
        v_lat = round(float(np.clip(v_lat if v_lat >= 0.30 else 0.0, 0.0, 12.0)), 2)
        v_rad = round(float(np.clip(v_rad if v_rad >= 0.35 else 0.0, 0.0, 12.0)), 2)

        if v_lat >= 0.50 and v_rad >= 0.50:
            m_state = "approaching_and_crossing"
        elif v_lat >= 0.50:
            m_state = "crossing_into_path"
        elif v_rad >= 0.50:
            m_state = "approaching"
        else:
            m_state = "stationary_or_receding"

        per_det_motion[idx] = {
            "v_rad_mps": v_rad,
            "v_lat_mps": v_lat,
            "motion_state": m_state,
        }

    return {
        "ego_compensation": ego_status,
        "dt_sec": dt,
        "per_det": per_det_motion,
    }
