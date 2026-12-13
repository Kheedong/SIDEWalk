#!/usr/bin/env python3
"""
[핵심 모듈 1 — v2] 3D 핀홀 역투영, 3단 방어 RANSAC 바닥 평면 보정,
카메라 높이 기반 스케일 불변 개인화 보폭(Steps) 변환, 계단 극성 및 차도 배제(Roadway-Aware) 안전 통로 계산.

좌표계: 카메라 기준 X=오른쪽(+), Y=아래쪽(+), Z=전방(+), 단위는 미터(단안 깊이의 스케일 오차 포함).
고도(elevation) E 는 보정된 지면 평면으로부터의 부호 있는 거리이며, 지면 위 물체는 E>0 이다.

공개 API
- backproject_depth_to_xyz      : (H, W) 깊이 → (H, W, 3) 3D 점
- fit_ground_plane_ransac       : 지면 평면·카메라 높이·깊이 스케일 보정
- dist_to_personalized_steps    : 거리 → 걸음 수와 근접 구간 문구
- infer_stair_polarity          : 계단 마스크 → 상행/하행/불확실
- compute_safe_corridor         : 좌·중앙·우 구역 중 진행 가능한 방향 선택
- pixel_x_to_clock_and_angle    : 픽셀 x → 시계 방향 문자열과 방위각

핵심 v2 수식:
1) Ground-Plane RANSAC Self-Calibration:
     a*X + b*Y + c*Z + d_plane = 0  (sqrt(a^2+b^2+c^2)=1, b < 0)
     원시 카메라 지면 높이: H_cam_raw = |d_plane|
2) Scale-Invariant Personalized Step Count (화각 스케일 s 자동 상쇄 + 신장 비례 보폭):
     L_step(H_cam) = (beta / gamma_mount) * H_cam = kappa * H_cam
     N_steps_i = round( d_raw_i / (kappa * H_cam_raw) )
     (안경/눈높이 mount='head': kappa ≈ 0.406, 가슴 거치 mount='chest': kappa ≈ 0.528)
3) 3-Layer Roadway-Aware Safe Corridor:
     - Semantic roadway mask 배제 (차도 아스팔트 영역 walkable=False)
     - Curb Half-Space Boundary Rule (횡단보도 부재 시 좌/우 연석 바깥쪽 구역을 차도로 간주해 차단)
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import RANSACRegressor

# O&M 보행역학 상수 (흰지팡이/주의 보행 beta ≈ 0.38, 눈높이 gamma=0.936 -> kappa=0.406; 가슴 gamma=0.72 -> kappa=0.528)
MOUNT_KAPPA = {
    "head": 0.406,
    "chest": 0.528,
}


def default_intrinsics(height: int, width: int, hfov_factor: float = 0.85):
    """카메라 내부 파라미터 미제공 시 표준 1인칭 광각(~65° HFOV) 근사치 반환."""
    fx = fy = hfov_factor * float(width)
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def backproject_depth_to_xyz(
    depth_m: np.ndarray,
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
) -> np.ndarray:
    """(H, W) 깊이 맵을 (H, W, 3) 카메라 기준 3D 좌표 (X, Y, Z)로 변환."""
    h, w = depth_m.shape
    if fx is None or fy is None or cx is None or cy is None:
        fx, fy, cx, cy = default_intrinsics(h, w)

    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    z = depth_m.astype(np.float32)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=-1)


def fit_ground_plane_ransac(
    xyz: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    canonical_cam_height: float = 1.55,
    max_tilt_deg: float = 30.0,
    min_inlier_ratio: float = 0.45,
    raw_height_bounds: tuple[float, float] = (0.75, 4.80),
) -> tuple[np.ndarray, float, dict]:
    """
    3단 방어선 RANSAC 지면 평면 피팅 및 원시 카메라 높이(raw_cam_height_m = H_cam_raw) 추출.

    1) 영상 하단 중앙 ROI(세로 76~98%, 가로 22~78%) 중 0.4~16m 깊이 점만 지면 후보로 쓴다.
       ``exclude_mask`` (위험 객체 마스크)는 후보에서 뺀다.
    2) Y = f(X, Z) 형태로 RANSAC 회귀 후, 정상점 비율·기울기·카메라 높이 범위의
       세 가지 sanity check 를 모두 통과해야 채택한다.
    3) 실패하면 수평 지면(카메라 높이 ``canonical_cam_height``)을 가정하고, 근거리 깊이
       중앙값으로만 스케일을 보정하는 fallback 을 쓴다.

    Args:
        xyz: ``backproject_depth_to_xyz`` 결과 (H, W, 3).
        exclude_mask: 지면 후보에서 제외할 픽셀 (H, W) bool.
        canonical_cam_height: 기준 카메라 높이(m). 깊이 스케일 alpha = H_raw / 이 값.
        max_tilt_deg: 허용하는 지면 법선 기울기 상한(도).
        min_inlier_ratio: 허용하는 최소 정상점 비율.
        raw_height_bounds: 허용하는 원시 카메라 높이 범위(m).

    Returns:
        (elev_m, alpha, meta)
        - elev_m: (H, W) float32, 스케일 보정된 지면 대비 고도(m).
        - alpha: 깊이 스케일 계수. 보정 깊이 = 원시 깊이 / alpha.
        - meta: ``status`` ("ransac_ok" | "fallback_*"), ``inlier_ratio``, ``tilt_deg``,
          ``raw_cam_height_m``, ``depth_scale_alpha``, ``cam_height_m``, ``plane`` 등.
    """
    h, w, _ = xyz.shape
    fallback_plane = np.array([0.0, -1.0, 0.0, canonical_cam_height], dtype=np.float32)

    roi_mask = np.zeros((h, w), dtype=bool)
    v_start, v_end = int(0.76 * h), int(0.98 * h)
    u_start, u_end = int(0.22 * w), int(0.78 * w)
    roi_mask[v_start:v_end, u_start:u_end] = True

    z = xyz[..., 2]
    valid = roi_mask & np.isfinite(z) & (z >= 0.4) & (z <= 16.0)
    if exclude_mask is not None:
        valid &= ~exclude_mask.astype(bool)

    pts = xyz[valid]
    meta = {
        "status": "fallback_horizontal",
        "num_ground_candidates": int(pts.shape[0]),
        "inlier_ratio": 0.0,
        "tilt_deg": 0.0,
        "raw_cam_height_m": round(float(canonical_cam_height), 3),
        "depth_scale_alpha": 1.0,
        "cam_height_m": round(float(canonical_cam_height), 3),
    }

    if pts.shape[0] >= 200:
        if pts.shape[0] > 4000:
            rng = np.random.default_rng(42)
            idx = rng.choice(pts.shape[0], size=4000, replace=False)
            pts_fit = pts[idx]
        else:
            pts_fit = pts

        try:
            ransac = RANSACRegressor(
                residual_threshold=0.08,
                max_trials=100,
                random_state=42,
            )
            ransac.fit(pts_fit[:, [0, 2]], pts_fit[:, 1])
            mx, mz = ransac.estimator_.coef_
            c0 = float(ransac.estimator_.intercept_)

            norm = float(np.sqrt(mx * mx + 1.0 + mz * mz))
            plane = np.array([mx / norm, -1.0 / norm, mz / norm, c0 / norm], dtype=np.float32)

            perp_err = np.abs(pts_fit @ plane[:3] + plane[3])
            raw_h = float(plane[3])
            rel_tol = max(0.05, 0.035 * max(raw_h, 1.0))
            inlier_ratio = float(np.mean(perp_err <= rel_tol))
            cos_tilt = float(np.clip(-plane[1], 0.0, 1.0))
            tilt_deg = float(np.rad2deg(np.arccos(cos_tilt)))

            if (
                inlier_ratio >= min_inlier_ratio
                and tilt_deg <= max_tilt_deg
                and raw_height_bounds[0] <= raw_h <= raw_height_bounds[1]
            ):
                alpha = float(np.clip(raw_h / canonical_cam_height, 0.65, 3.20))
                xyz_scaled = xyz / alpha
                plane_scaled = np.array([plane[0], plane[1], plane[2], raw_h / alpha], dtype=np.float32)
                elev = xyz_scaled @ plane_scaled[:3] + plane_scaled[3]
                meta.update({
                    "status": "ransac_ok",
                    "inlier_ratio": round(inlier_ratio, 3),
                    "tilt_deg": round(tilt_deg, 2),
                    "raw_cam_height_m": round(raw_h, 3),
                    "depth_scale_alpha": round(alpha, 3),
                    "cam_height_m": round(float(plane_scaled[3]), 3),
                    "plane": [round(float(v), 4) for v in plane_scaled],
                })
                return elev.astype(np.float32), alpha, meta
            else:
                meta.update({
                    "status": "fallback_sanity_rejected",
                    "inlier_ratio": round(inlier_ratio, 3),
                    "tilt_deg": round(tilt_deg, 2),
                    "raw_cam_height_m": round(raw_h, 3),
                })
        except Exception as exc:
            meta["status"] = f"fallback_exception:{type(exc).__name__}"

    near_band = z[int(0.82 * h):int(0.96 * h), int(0.30 * w):int(0.70 * w)]
    valid_nb = near_band[np.isfinite(near_band) & (near_band > 0.4)]
    alpha_fb = 1.0
    if valid_nb.size >= 100:
        med_nb = float(np.median(valid_nb))
        if med_nb > 4.2:
            alpha_fb = float(np.clip(med_nb / 3.2, 1.0, 3.0))
    xyz_fb = xyz / alpha_fb
    elev = xyz_fb @ fallback_plane[:3] + fallback_plane[3]
    meta["depth_scale_alpha"] = round(alpha_fb, 3)
    meta["raw_cam_height_m"] = round(float(canonical_cam_height * alpha_fb), 3)
    meta["plane"] = [round(float(v), 4) for v in fallback_plane]
    return elev.astype(np.float32), alpha_fb, meta


def dist_to_personalized_steps(
    raw_dist_m: float,
    raw_cam_height_m: float,
    mount: str = "head",
) -> dict:
    """
    [v2 핵심 수식] 카메라 지면 높이(H_cam_raw) 기반 스케일 불변 개인화 보폭 수(Steps) 및 O&M 근접 단계 산출:
        N_steps = round( raw_dist_m / (kappa * raw_cam_height_m) )
    화각(FOV) 오차 스케일 s가 분자·분모에서 자동 소거되며 착용자 신장에 비례한 보폭이 적용됨.

    Args:
        raw_dist_m: 스케일 보정 전 원시 깊이 기준 접촉 거리(m).
        raw_cam_height_m: 같은 원시 스케일의 카메라 지면 높이(m) (``fit_ground_plane_ransac`` meta).
        mount: "head" (안경/눈높이) 또는 "chest" (가슴 거치). ``MOUNT_KAPPA`` 참조.

    Returns:
        ``steps`` (int, >=1), ``exact_steps``, ``step_zone``
        ("immediate" <=2 | "near" <=6 | "advisory" <=10 | "far"),
        ``step_cue_en`` / ``step_cue_ko`` (프롬프트에 그대로 넣는 근접 문구).
    """
    kappa = MOUNT_KAPPA.get(mount, MOUNT_KAPPA["head"])
    eff_step_raw = max(0.25, kappa * max(float(raw_cam_height_m), 0.70))
    exact_steps = float(raw_dist_m) / eff_step_raw
    steps_int = max(1, int(round(exact_steps)))

    if steps_int <= 2:
        zone = "immediate"
        cue_en = "1-2 steps ahead (immediately ahead)"
        cue_ko = "바로 앞 1~2걸음"
    elif steps_int <= 6:
        zone = "near"
        cue_en = f"about {steps_int} steps ahead"
        cue_ko = f"약 {steps_int}걸음 앞"
    elif steps_int <= 10:
        zone = "advisory"
        cue_en = f"about {steps_int} steps ahead"
        cue_ko = f"약 {steps_int}걸음 앞"
    else:
        zone = "far"
        cue_en = "far ahead"
        cue_ko = "전방 멀리"

    return {
        "steps": steps_int,
        "exact_steps": round(exact_steps, 2),
        "step_zone": zone,
        "step_cue_en": cue_en,
        "step_cue_ko": cue_ko,
    }


def infer_stair_polarity(
    mask: np.ndarray,
    depth_m: np.ndarray,
    elev_m: np.ndarray,
) -> dict:
    """
    계단 마스크 내부의 근거리(하단 30%) vs 원거리(상단 30%) 고도 변화율(ΔE / ΔZ)로
    오르막(ascending) / 내리막(descending) / 불확실(level_or_uncertain) 판별.

    판정 규칙(휴리스틱):
    - ascending : (기울기 >= 0.10 이고 ΔE >= 0.18m) 또는 고도 75분위수 >= 0.40m
    - descending: (기울기 <= -0.08 이고 ΔE <= -0.15m) 또는 고도 25분위수 <= -0.25m
    - 그 외 또는 유효 픽셀 부족: level_or_uncertain

    Returns:
        ``polarity``, ``slope`` (ΔE/ΔZ), ``delta_elev_m``, (가능하면) ``elev_p25_m``, ``elev_p75_m``.
    """
    valid = mask.astype(bool) & np.isfinite(depth_m) & (depth_m >= 0.4) & (depth_m <= 18.0)
    ys, xs = np.where(valid)
    if ys.size < 50:
        return {"polarity": "level_or_uncertain", "slope": 0.0, "delta_elev_m": 0.0}

    v_low_thr = np.percentile(ys, 70)
    v_high_thr = np.percentile(ys, 30)

    near_sel = ys >= v_low_thr
    far_sel = ys <= v_high_thr
    if np.sum(near_sel) < 10 or np.sum(far_sel) < 10:
        return {"polarity": "level_or_uncertain", "slope": 0.0, "delta_elev_m": 0.0}

    z_vals = depth_m[ys, xs]
    e_vals = elev_m[ys, xs]

    z_near = float(np.median(z_vals[near_sel]))
    z_far = float(np.median(z_vals[far_sel]))
    e_near = float(np.median(e_vals[near_sel]))
    e_far = float(np.median(e_vals[far_sel]))

    delta_e = e_far - e_near
    delta_z = max(abs(z_far - z_near), 0.30)
    slope = delta_e / delta_z
    e_p75 = float(np.percentile(e_vals, 75))
    e_p25 = float(np.percentile(e_vals, 25))

    if (slope >= 0.10 and delta_e >= 0.18) or e_p75 >= 0.40:
        polarity = "ascending"
    elif (slope <= -0.08 and delta_e <= -0.15) or e_p25 <= -0.25:
        polarity = "descending"
    else:
        polarity = "level_or_uncertain"

    return {
        "polarity": polarity,
        "slope": round(slope, 3),
        "delta_elev_m": round(delta_e, 3),
        "elev_p25_m": round(e_p25, 3),
        "elev_p75_m": round(e_p75, 3),
    }


def compute_safe_corridor(
    depth_m: np.ndarray,
    elev_m: np.ndarray,
    roadway_mask: np.ndarray | None = None,
    sidewalk_mask: np.ndarray | None = None,
    curb_boxes_xyxy: list[list[float]] | None = None,
    has_crosswalk_ahead: bool = False,
) -> dict:
    """
    [v2 3중 차도 배제(Roadway-Aware) 안전 통로 계산]:
    1) Semantic Roadway Mask-out: 차도(road/street) 픽셀은 평평해도 절대 보행 가능 영역으로 치지 않고 위험 장벽으로 간주.
    2) Curb Half-Space Boundary Rule: 정면 횡단보도가 없는 상태에서 좌측(<0.44W) 또는 우측(>0.56W)에 연석(curb)이 있으면
       연석 바깥쪽 구역은 차도(Roadway)로 판정하여 안전 통로 후보에서 원천 배제!
    3) 차도가 배제된 인도(Sidewalk) 내부에서 가장 여유 있는 안전 방향과 자연어 가이드를 생성.

    영상 하단 띠(세로 55~95%)를 좌·중앙·우 세 구역으로 나눠 구역별 유효 여유 거리(clearance)를 구한다.
    - 장애물 픽셀: |E| 가 지면 범위를 벗어나거나(돌출 > 0.30m, 함몰 < -0.35m), 정면 횡단보도가 없을 때의 차도 픽셀.
      장애물 거리 = 해당 구역 장애물 픽셀 깊이의 15분위수.
    - 보행 가능 픽셀: |E| <= 0.25m 이고 차도가 아닌 픽셀. 도달 거리 = 깊이 75분위수.
    - 차도로 차단된 구역은 여유 거리를 0.5m 이하로 낮추고 후보에서 뺀다.
    - 세 구역이 모두 차단되면 ``clearer_side=None`` 과 "방향을 권고하지 말라"는 문구를 돌려준다.

    Note:
        통로 수정(corridor revision) 이후 버전이다. 이전 배포본과의 차이는 두 가지다.
        (1) 배포본은 차도 항을 ``sr & ~has_crosswalk_ahead`` (파이썬 bool 의 비트 반전)로 계산해
            장애물 마스크가 정수 배열이 되었고, ``sz[obs]`` 가 해당 픽셀이 아닌 첫 두 행을 읽었다.
        (2) 배포본은 세 구역이 모두 막혀도 중앙을 골랐다. 현재는 방향 권고를 보류한다.
        재현 절차는 ``experiments/corridor_revision/replay_protocol.md`` 참조.

    Args:
        depth_m: (H, W) 스케일 보정된 깊이(m).
        elev_m: (H, W) 지면 대비 고도(m).
        roadway_mask: (H, W) 순수 차도 픽셀 (인도·횡단보도 제외 후).
        sidewalk_mask: (H, W) 인도 픽셀.
        curb_boxes_xyxy: 연석 탐지 박스 목록.
        has_crosswalk_ahead: 정면 하단에 횡단보도가 있으면 True (차도 차단 규칙을 끈다).

    Returns:
        ``clearer_side`` ("left" | "center" | "right" | None), ``blocked_roadway_sides``,
        ``sector_clearance_m``, ``road_ratios``, ``guidance_en`` / ``guidance_ko`` (프롬프트 통로 슬롯 문구).
    """
    h, w = depth_m.shape
    v0, v1 = int(0.55 * h), int(0.95 * h)
    band_z = depth_m[v0:v1, :]
    band_e = elev_m[v0:v1, :]
    band_road = roadway_mask[v0:v1, :] if roadway_mask is not None else np.zeros_like(band_z, dtype=bool)
    band_sw = sidewalk_mask[v0:v1, :] if sidewalk_mask is not None else np.zeros_like(band_z, dtype=bool)

    thirds = {
        "left": (0, w // 3),
        "center": (w // 3, (2 * w) // 3),
        "right": ((2 * w) // 3, w),
    }

    blocked_by_roadway: set[str] = set()
    wall_ratios: dict[str, float] = {}
    for name, (u0, u1) in thirds.items():
        se_tmp = band_e[:, u0:u1]
        sz_tmp = band_z[:, u0:u1]
        valid_tmp = np.isfinite(sz_tmp) & (sz_tmp > 0.3)
        wall_ratios[name] = float(np.mean(se_tmp[valid_tmp] > 0.35)) if np.sum(valid_tmp) > 30 else 0.0

    # Rule A: Curb Half-Space Boundary (정면 횡단보도가 없고 연석 너머가 벽/건물이 아닌 평탄 개활지일 때만 차도로 판정)
    if curb_boxes_xyxy and not has_crosswalk_ahead:
        for bx in curb_boxes_xyxy:
            cx = 0.5 * (bx[0] + bx[2])
            if cx >= 0.56 * w and wall_ratios["right"] < 0.22:
                blocked_by_roadway.add("right")
            elif cx <= 0.44 * w and wall_ratios["left"] < 0.22:
                blocked_by_roadway.add("left")

    clearances: dict[str, float] = {}
    road_ratios: dict[str, float] = {}
    sw_ratios: dict[str, float] = {}

    for name, (u0, u1) in thirds.items():
        sz = band_z[:, u0:u1]
        se = band_e[:, u0:u1]
        sr = band_road[:, u0:u1].astype(bool, copy=False)
        ssw = band_sw[:, u0:u1]

        r_ratio = float(np.mean(sr)) if sr.size > 0 else 0.0
        s_ratio = float(np.mean(ssw)) if ssw.size > 0 else 0.0
        road_ratios[name] = round(r_ratio, 3)
        sw_ratios[name] = round(s_ratio, 3)

        # Rule B: 구역 면적의 28% 이상이 순수 차도이고 인도 비율보다 크면 차도 구역으로 차단
        if not has_crosswalk_ahead and r_ratio >= 0.28 and r_ratio > (s_ratio + 0.10):
            blocked_by_roadway.add(name)

        # 돌출 장애물(|E| > 0.30m) + 차도 픽셀(sr)을 모두 진입 금지 장벽으로 취급
        obs = np.isfinite(sz) & (sz > 0.3) & ((se > 0.30) | (se < -0.35) | (sr & (not has_crosswalk_ahead)))
        if np.sum(obs) >= 30:
            obs_dist = float(np.percentile(sz[obs], 15))
        else:
            obs_dist = 8.0

        walkable = np.isfinite(sz) & (np.abs(se) <= 0.25) & (sz > 0.3) & (~sr | has_crosswalk_ahead)
        if np.sum(walkable) >= 30:
            free_reach = float(np.percentile(sz[walkable], 75))
        else:
            free_reach = min(obs_dist, 1.5)

        eff_clear = round(min(obs_dist, free_reach, 10.0), 2)
        if name in blocked_by_roadway:
            eff_clear = round(min(eff_clear, 0.5), 2)
        clearances[name] = eff_clear

    # 안전한 후보 구역 중 최적 방향 선택 (차도 차단 구역 제외, 중앙 인도가 충분히 열려 있으면 중앙 우선)
    safe_candidates = [s for s in ("center", "left", "right") if s not in blocked_by_roadway]
    best_side = max(safe_candidates, key=clearances.__getitem__, default=None)
    # 중앙 인도 여유가 최고 구역의 88% 이상이면 불필요한 좌/우 사행 대신 안정적인 중앙 인도 유지
    if "center" in safe_candidates and clearances["center"] >= 0.88 * clearances[best_side] and clearances["center"] >= 2.2:
        best_side = "center"

    road_warn_en = ""
    road_warn_ko = ""
    if "right" in blocked_by_roadway and "left" not in blocked_by_roadway:
        road_warn_en = " (do NOT veer right onto the roadway beyond the curb)"
        road_warn_ko = " (오른쪽 연석 너머는 차도이므로 절대 우측으로 내려가지 마세요)"
    elif "left" in blocked_by_roadway and "right" not in blocked_by_roadway:
        road_warn_en = " (do NOT veer left onto the roadway beyond the curb)"
        road_warn_ko = " (왼쪽 연석 너머는 차도이므로 절대 좌측으로 내려가지 마세요)"

    side_ko_map = {"left": "왼쪽 인도", "center": "인도 중앙", "right": "오른쪽 인도"}
    side_en_map = {"left": "left side of the path", "center": "center of the sidewalk", "right": "right side of the path"}

    if best_side is None:
        guidance_en = "No walking direction could be verified. Do not recommend a direction of travel."
        guidance_ko = "보행 가능한 방향을 확인할 수 없습니다. 진행 방향을 권고하지 마세요."
    else:
        guidance_en = f"keep to the {side_en_map[best_side]}{road_warn_en}"
        guidance_ko = f"{side_ko_map[best_side]}을(를) 유지하세요{road_warn_ko}"

    return {
        "clearer_side": best_side,
        "blocked_roadway_sides": sorted(list(blocked_by_roadway)),
        "sector_clearance_m": clearances,
        "road_ratios": road_ratios,
        "guidance_en": guidance_en,
        "guidance_ko": guidance_ko,
    }


def pixel_x_to_clock_and_angle(cx_px: float, width: int, hfov_deg: float = 68.0) -> tuple[str, float]:
    """
    수평 픽셀 중심 좌표를 O&M 표준 5구역 시계 방향 문자열과 시야각 θ(rad)로 변환.

    정규화 x = cx/W - 0.5 (범위 [-0.5, 0.5]) 를 기준으로
    < -0.30: 9시, < -0.10: 10~11시, <= 0.10: 12시, <= 0.30: 1~2시, 그 외: 3시.
    θ 는 가로 화각 ``hfov_deg`` 를 선형 배분한 근사값(오른쪽 +).
    """
    norm_x = (cx_px / max(float(width), 1.0)) - 0.5  # [-0.5, +0.5]
    theta_deg = norm_x * hfov_deg
    theta_rad = float(np.deg2rad(theta_deg))

    if norm_x < -0.30:
        clock = "9 o'clock (left)"
    elif norm_x < -0.10:
        clock = "10-11 o'clock (front-left)"
    elif norm_x <= 0.10:
        clock = "12 o'clock (front)"
    elif norm_x <= 0.30:
        clock = "1-2 o'clock (front-right)"
    else:
        clock = "3 o'clock (right)"
    return clock, theta_rad
