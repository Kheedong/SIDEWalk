#!/usr/bin/env python3
"""
[핵심 모듈 2 — v2] Open-Vocabulary 역할별 탐지·분할(GroundingDINO + SAM) + 깊이(Depth Anything V2)
+ 차도/인도 분리 마스킹 + 돌기 텍스처 기반 점자블록 검출(노란 차선 실선 오탐 억제) + 개인화 보폭 리프팅.

탐지 결과는 세 가지 역할(role)로 나뉜다.
- hazard     : 경로 위험 (계단, 연석, 볼라드, 차량, 보행자 등) → 위험 채널 후보
- affordance : 시각 보조 단서 (손잡이, 점자블록) → 단서 채널 후보
- context    : 차도/인도 영역. 객체로 내보내지 않고 안전 통로 계산에만 쓴다.

진입점은 ``PerceptionPipeline.process_image`` 이며, 결과 딕셔너리는
``scripts/cache_perception.py`` 가 장면 JSON + 마스크 npz 로 캐싱한다.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

from .geometry_3d import (
    backproject_depth_to_xyz,
    compute_safe_corridor,
    dist_to_personalized_steps,
    fit_ground_plane_ransac,
    infer_stair_polarity,
    pixel_x_to_clock_and_angle,
)
from .motion_ttc import estimate_ego_compensated_motion

# GroundingDINO 텍스트 쿼리 ('.' 로 구분된 클래스 목록).
# v2: 차도(road/car lane) 및 인도(sidewalk) 문맥 클래스를 추가해 평평한 차도를 안전 통로로 오인하는 문제를 줄임
DETECTION_QUERY = (
    "stairs . steps . handrail . railing . curb . ramp . bollard . pole . "
    "barrier . crosswalk . vehicle . bicycle . pedestrian . road . car lane . sidewalk ."
)

# GroundingDINO 자유 문자열 라벨(부분 문자열) → 정규화 타입. canonicalize_label 이
# AFFORDANCE → HAZARD → CONTEXT 순서로 매칭한다.
HAZARD_CANONICAL = {
    "stairs": "stairs",
    "staircase": "stairs",
    "steps": "stairs",
    "curb": "curb",
    "ramp": "ramp",
    "bollard": "bollard",
    "pole": "pole",
    "barrier": "barrier",
    "obstacle": "obstacle",
    "crosswalk": "crosswalk",
    "vehicle": "vehicle",
    "bicycle": "bicycle",
    "pedestrian": "pedestrian",
}

AFFORDANCE_CANONICAL = {
    "handrail": "handrail",
    "railing": "handrail",
    "tactile paving": "tactile_paving",
    "tactile": "tactile_paving",
    "braille": "tactile_paving",
}

CONTEXT_CANONICAL = {
    "sidewalk": "sidewalk",
    "car lane": "roadway",
    "road": "roadway",
}


def canonicalize_label(raw_label: str) -> tuple[str | None, str | None]:
    """GroundingDINO 자유 문자열 라벨을 (role, canonical_type)로 매핑."""
    low = raw_label.lower().strip()
    for key, val in AFFORDANCE_CANONICAL.items():
        if key in low:
            return "affordance", val
    # 'crosswalk'가 'walk' 등과 섞이지 않도록 hazard를 context보다 먼저 매칭하되 road/sidewalk 분리
    for key, val in HAZARD_CANONICAL.items():
        if key in low:
            return "hazard", val
    for key, val in CONTEXT_CANONICAL.items():
        if key in low:
            return "context", val
    return None, None


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    """두 xyxy 박스의 IoU."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def nms_detections(dets: list[dict], iou_thr: float = 0.50) -> list[dict]:
    """동일 역할(role)·타입 내 중복 박스를 점수순 NMS로 제거."""
    dets_sorted = sorted(dets, key=lambda d: d["score"], reverse=True)
    kept = []
    for d in dets_sorted:
        if any(
            k["role"] == d["role"] and k["type"] == d["type"] and box_iou(k["box_xyxy"], d["box_xyxy"]) > iou_thr
            for k in kept
        ):
            continue
        kept.append(d)
    return kept


def detect_ground_tactile_strip(
    rgb_np: np.ndarray,
    elev_m: np.ndarray,
    roadway_mask: np.ndarray | None = None,
    stairs_mask: np.ndarray | None = None,
    curb_boxes_xyxy: list[list[float]] | None = None,
) -> np.ndarray | None:
    """
    [v2 고도화] 물리 지면(|E_calib| <= 0.22m) 위에서:
    1) 차도(roadway_mask)·계단(stairs_mask) 및 연석 바깥 차도 측 영역을 원천 제외하고,
    2) 황색 색채 대비 + 최소 폭 조건(가는 차선 실선 배제) + 내부 고주파 돌기 텍스처(Sobel 에지 밀도) 조건을 모두 만족하는
       점자블록(tactile_paving) 후보만 남긴다 (MP_SEL_SUR_009127 의 노란 차선 실선 오탐 사례를 계기로 추가).

    통과는 색·형태·질감 규칙을 만족했다는 뜻이며, 실제 점자블록 존재를 보장하지 않는다.

    Args:
        rgb_np: (H, W, 3) RGB uint8.
        elev_m: (H, W) 지면 대비 고도(m).
        roadway_mask / stairs_mask: 후보에서 제외할 차도·계단 픽셀.
        curb_boxes_xyxy: 연석 박스. 영상 좌/우측 연석의 바깥쪽(차도 측) 픽셀을 제외한다.

    Returns:
        조건을 통과한 연결 성분 중 가장 큰 하나의 (H, W) bool 마스크, 없으면 None.
    """
    h, w = rgb_np.shape[:2]
    ground = np.isfinite(elev_m) & (np.abs(elev_m) <= 0.22)
    ground[: int(0.22 * h), :] = False
    if roadway_mask is not None:
        ground &= ~roadway_mask
    if stairs_mask is not None:
        ground &= ~stairs_mask

    # 연석 바깥쪽(차도 측) 픽셀을 점자블록 후보에서 배제
    if curb_boxes_xyxy:
        u_grid = np.arange(w)[None, :]
        for bx in curb_boxes_xyxy:
            cx = 0.5 * (bx[0] + bx[2])
            if cx >= 0.58 * w:
                ground &= (u_grid < bx[0] + 0.35 * (bx[2] - bx[0]))
            elif cx <= 0.42 * w:
                ground &= (u_grid > bx[2] - 0.35 * (bx[2] - bx[0]))

    if np.sum(ground) < 500:
        return None

    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b_ch = lab[..., 2]
    med_ground_b = float(np.median(b_ch[ground]))

    # 내부 돌기/홈 텍스처 에너지 (매끈한 아스팔트 페인트 차선은 내부 미소 그래디언트가 낮음)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    bright_yellow = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 33) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 90)
    ochre_contrast = (hsv[..., 0] >= 12) & (hsv[..., 0] <= 31) & (hsv[..., 1] >= 60) & ((b_ch - med_ground_b) >= 10.5)
    cand = ground & (bright_yellow | ochre_contrast)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cand_u8 = cv2.morphologyEx((cand.astype(np.uint8) * 255), cv2.MORPH_OPEN, kernel)
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    num_lbl, lbl_im, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    best_mask = None
    best_area = 0
    total_px = float(h * w)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for lbl_id in range(1, num_lbl):
        x, y, bw, bh, area = stats[lbl_id]
        area_ratio = area / total_px
        if not (0.005 <= area_ratio <= 0.22):
            continue

        comp_mask = lbl_im == lbl_id
        # 얇은 차선 페인트 스트립 제거: 최소 평균 두께(area / 대각선 길이) 검사
        diag_len = max(float(np.hypot(bw, bh)), 1.0)
        mean_thickness = float(area) / diag_len
        if mean_thickness < 0.016 * min(h, w):
            continue

        # 경계선 에지를 제외한 순수 내부(eroded) 요철 텍스처 검사
        inner_u8 = cv2.erode(comp_mask.astype(np.uint8) * 255, erode_k)
        inner_mask = inner_u8 > 0
        if np.sum(inner_mask) < 80:
            continue
        inner_tex = float(np.percentile(grad_mag[inner_mask], 70))
        # 실제 점형/선형 점자블록은 타일 줄눈·돌기 음영으로 내부 그래디언트 70분위수가 충분히 높음
        if inner_tex < 14.5:
            continue

        aspect = float(bh) / max(float(bw), 1.0)
        by_ratio = float(np.mean(bright_yellow[comp_mask]))
        if aspect >= 1.20 or by_ratio >= 0.50:
            if area > best_area:
                best_area = area
                best_mask = comp_mask

    return best_mask


def verify_physical_plausibility(
    role: str,
    obj_type: str,
    score: float,
    dist_m: float,
    steps: int,
    elev_median_m: float,
    area_ratio: float,
) -> tuple[bool, str]:
    """
    3D 기하 및 보폭 반경 기반 물리 정합성 검증 필터.

    역할·타입별로 거리, 걸음 수, 지면 대비 높이, 면적의 허용 범위를 검사한다.
    context 역할은 항상 False ("context_layer_only") 이다.

    Returns:
        (is_valid, reason). reason 은 "ok" 또는 거부 사유 문자열(장면 JSON 의 ``filter_reason``).
    """
    if role == "context":
        return False, "context_layer_only"

    if role == "affordance":
        if obj_type == "tactile_paving":
            if abs(elev_median_m) > 0.22:
                return False, f"non_ground_tactile(elev={elev_median_m:.2f}m)"
            if steps > 13 or dist_m > 9.0:
                return False, "too_far_tactile"
            return True, "ok"
        if obj_type == "handrail":
            if score < 0.22:
                return False, "low_conf_handrail"
            if steps > 12 or dist_m > 8.0:
                return False, f"too_far_handrail(steps={steps})"
            if not (-0.9 <= elev_median_m <= 2.4):
                return False, f"implausible_handrail_height(elev={elev_median_m:.2f}m)"
            return True, "ok"

    if obj_type == "stairs":
        if area_ratio < 0.005:
            return False, "tiny_stair_fragment"
        if steps > 20 or dist_m > 15.0:
            return False, "distant_stairs"
        return True, "ok"

    if steps > 18 or dist_m > 12.5:
        return False, "beyond_corridor_horizon"
    return True, "ok"


class PerceptionPipeline:
    """
    GroundingDINO + SAM + DepthAnythingV2-Metric 통합 추론기 (v2).

    세 모델을 한 GPU 에 올려 두고 ``process_image`` 로 한 장면씩 처리한다.

    Args:
        device: torch 디바이스 문자열.
        depth_model_id / dino_model_id / sam_model_id: HuggingFace 모델 ID.
        mount: 기본 카메라 장착 위치 ("head" | "chest"). 걸음 수 환산의 kappa 를 정한다.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        dino_model_id: str = "IDEA-Research/grounding-dino-base",
        sam_model_id: str = "facebook/sam-vit-base",
        mount: str = "head",
    ):
        self.device = device
        self.mount = mount
        print(f"[PerceptionPipeline v2] Loading Depth ({depth_model_id}) on {device}...")
        self.depth_proc = AutoImageProcessor.from_pretrained(depth_model_id)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(depth_model_id).to(device).eval()

        print(f"[PerceptionPipeline v2] Loading GroundingDINO ({dino_model_id}) on {device}...")
        self.dino_proc = AutoProcessor.from_pretrained(dino_model_id)
        self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_model_id).to(device).eval()

        print(f"[PerceptionPipeline v2] Loading SAM ({sam_model_id}) on {device}...")
        self.sam_proc = SamProcessor.from_pretrained(sam_model_id)
        self.sam_model = SamModel.from_pretrained(sam_model_id).to(device).eval()

    @torch.no_grad()
    def predict_metric_depth(self, image: Image.Image) -> np.ndarray:
        """원본 해상도 (H, W) float32 메트릭 깊이(m). 0.2~80m 로 클리핑한다."""
        w, h = image.size
        inputs = self.depth_proc(images=image, return_tensors="pt").to(self.device)
        out = self.depth_model(**inputs)
        pred = out.predicted_depth.unsqueeze(1)
        resized = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
        depth_m = resized.squeeze().cpu().numpy().astype(np.float32)
        return np.clip(depth_m, 0.2, 80.0)

    @torch.no_grad()
    def detect_and_segment(
        self,
        image: Image.Image,
        box_threshold: float = 0.20,
        text_threshold: float = 0.20,
    ) -> list[dict]:
        """
        GroundingDINO 로 박스를 찾고 SAM 으로 박스별 마스크를 만든다.

        hazard/affordance 는 NMS 후 최대 16개, context(차도·인도)는 최대 6개를 유지한다.

        Returns:
            탐지 딕셔너리 목록. 각 항목 키: ``role``, ``type``, ``raw_label``, ``score``,
            ``box_xyxy``, ``mask`` ((H, W) bool), ``sam_iou``.
        """
        w, h = image.size
        inputs = self.dino_proc(images=image, text=DETECTION_QUERY, return_tensors="pt").to(self.device)
        out = self.dino_model(**inputs)
        res = self.dino_proc.post_process_grounded_object_detection(
            out,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(h, w)],
        )[0]

        text_labels = res.get("text_labels", res.get("labels", []))
        raw_dets = []
        for box_t, score_t, raw_lbl in zip(res["boxes"], res["scores"], text_labels):
            role, ctype = canonicalize_label(str(raw_lbl))
            if role is None:
                continue
            box = [float(v) for v in box_t.cpu().tolist()]
            box = [max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])]
            if (box[2] - box[0]) < 8 or (box[3] - box[1]) < 8:
                continue
            raw_dets.append({
                "role": role,
                "type": ctype,
                "raw_label": str(raw_lbl),
                "score": round(float(score_t.item()), 4),
                "box_xyxy": [round(v, 1) for v in box],
            })

        # 위험·어포던스를 우선 보존하고 문맥(road/sidewalk) 마스크도 최대 6개 함께 유지
        fg_dets = nms_detections([d for d in raw_dets if d["role"] != "context"], iou_thr=0.50)[:16]
        ctx_dets = nms_detections([d for d in raw_dets if d["role"] == "context"], iou_thr=0.55)[:6]
        dets = fg_dets + ctx_dets
        if not dets:
            return []

        input_boxes = [[d["box_xyxy"] for d in dets]]
        sam_in = self.sam_proc(image, input_boxes=input_boxes, return_tensors="pt").to(self.device)
        sam_out = self.sam_model(**sam_in)
        masks_post = self.sam_proc.image_processor.post_process_masks(
            sam_out.pred_masks.cpu(),
            sam_in["original_sizes"].cpu(),
            sam_in["reshaped_input_sizes"].cpu(),
        )[0]
        iou_scores = sam_out.iou_scores.cpu()[0]

        for idx, d in enumerate(dets):
            best_m = int(torch.argmax(iou_scores[idx]).item())
            mask_np = masks_post[idx, best_m].numpy().astype(bool)
            d["mask"] = mask_np
            d["sam_iou"] = round(float(iou_scores[idx, best_m].item()), 3)
        return dets

    def process_image(
        self,
        image_path: str,
        prev_image_path: str | None = None,
        dt_sec: float = 0.5,
        mount: str | None = None,
    ) -> dict:
        """
        단일 이미지(+선택적 직전 프레임)로부터 v2 보폭·차도배제·동적TTC·물리검증 결과 반환.

        처리 순서:
        1) 깊이 추정, 탐지·분할 → 차도/인도/횡단보도/계단 마스크와 연석 박스 분리
        2) RANSAC 지면 보정으로 깊이 스케일(alpha)과 고도 맵 계산
        3) 차도 배제 안전 통로 계산, 점자블록 색·질감 검출(검출 시 affordance 로 추가)
        4) (prev_image_path 가 있으면) 머리 흔들림 보정 움직임 추정
        5) 객체별 접촉 거리(마스크 깊이 20분위수), 시계 방향, 걸음 수, 계단 경사, 물리 검증

        Args:
            image_path: 현재 프레임 경로.
            prev_image_path: 직전 프레임 경로. None 이면 움직임은 모두 정지로 둔다.
            dt_sec: 두 프레임 간격(초).
            mount: 이 장면에만 적용할 장착 위치. None 이면 생성자 값.

        Returns:
            장면 딕셔너리:
            - ``objects``: 객체 목록. 키 ``det_index``, ``role``, ``type``, ``score``, ``box_xyxy``,
              ``dist_m``, ``lateral_x_m``, ``steps``, ``step_zone``, ``step_cue_en/ko``,
              ``elev_median_m``, ``clock_dir``, ``theta_rad``, ``area_ratio``,
              ``is_physically_valid``, ``filter_reason``, ``stair_info``, ``motion``, ``mask``.
            - ``naive_objects``: 박스 평균 깊이만 쓴 비교용 목록 (M_naive 모드 입력).
            - ``safe_corridor``: ``compute_safe_corridor`` 결과.
            - ``ground_calibration``: ``fit_ground_plane_ransac`` meta.
            - ``image_path``, ``prev_image_path``, ``mount``, ``ego_compensation``, ``width``, ``height``.
        """
        use_mount = mount or self.mount
        image = Image.open(image_path).convert("RGB")
        rgb_np = np.array(image)
        w, h = image.size

        raw_depth_m = self.predict_metric_depth(image)
        all_dets = self.detect_and_segment(image)

        # 문맥 마스크(차도 vs 인도) 및 위험 마스크 분리
        roadway_raw = np.zeros((h, w), dtype=bool)
        sidewalk_mask = np.zeros((h, w), dtype=bool)
        crosswalk_mask = np.zeros((h, w), dtype=bool)
        stairs_mask = np.zeros((h, w), dtype=bool)
        exclude_mask = np.zeros((h, w), dtype=bool)
        curb_boxes = []

        dets = []
        for d in all_dets:
            if d["role"] == "context":
                if d["type"] == "roadway" and d["score"] >= 0.22:
                    roadway_raw |= d["mask"]
                elif d["type"] == "sidewalk" and d["score"] >= 0.20:
                    sidewalk_mask |= d["mask"]
            else:
                dets.append(d)
                if d["role"] == "hazard":
                    if d["type"] not in ("crosswalk", "curb"):
                        exclude_mask |= d["mask"]
                    if d["type"] == "crosswalk":
                        crosswalk_mask |= d["mask"]
                    elif d["type"] == "stairs":
                        stairs_mask |= d["mask"]
                    elif d["type"] == "curb" and d["score"] >= 0.22:
                        curb_boxes.append(d["box_xyxy"])

        # 순수 차도 = 차도 마스크 중 인도·횡단보도와 겹치지 않는 영역.
        # 정면 하단(세로 45% 아래, 가로 25~75%)의 3% 이상이 횡단보도면 차도 차단 규칙을 끈다.
        roadway_mask = roadway_raw & (~sidewalk_mask) & (~crosswalk_mask)
        has_crosswalk_ahead = bool(np.mean(crosswalk_mask[int(0.45 * h):, int(0.25 * w):int(0.75 * w)]) >= 0.03)

        # 지면 보정: 위험 객체(횡단보도·연석 제외)를 뺀 하단 픽셀로 평면을 맞춘다.
        xyz_raw = backproject_depth_to_xyz(raw_depth_m)
        elev_m, scale_alpha, ransac_meta = fit_ground_plane_ransac(xyz_raw, exclude_mask=exclude_mask)
        raw_cam_h = float(ransac_meta.get("raw_cam_height_m", 1.55))

        depth_m = raw_depth_m / scale_alpha
        xyz_scaled = xyz_raw / scale_alpha
        x_scaled = xyz_scaled[..., 0]

        safe_corridor = compute_safe_corridor(
            depth_m=depth_m,
            elev_m=elev_m,
            roadway_mask=roadway_mask,
            sidewalk_mask=sidewalk_mask,
            curb_boxes_xyxy=curb_boxes,
            has_crosswalk_ahead=has_crosswalk_ahead,
        )

        tactile_mask = detect_ground_tactile_strip(
            rgb_np=rgb_np,
            elev_m=elev_m,
            roadway_mask=roadway_mask,
            stairs_mask=stairs_mask,
            curb_boxes_xyxy=curb_boxes,
        )
        if tactile_mask is not None:
            ys_t, xs_t = np.where(tactile_mask)
            dets.append({
                "role": "affordance",
                "type": "tactile_paving",
                "raw_label": "ground_tactile_strip",
                "score": 0.88,
                "sam_iou": 0.90,
                "box_xyxy": [float(xs_t.min()), float(ys_t.min()), float(xs_t.max()), float(ys_t.max())],
                "mask": tactile_mask,
            })

        motion_info = {"ego_compensation": "single_frame", "dt_sec": 0.0, "per_det": {}}
        if prev_image_path is not None:
            prev_img = Image.open(prev_image_path).convert("RGB")
            prev_depth_m = self.predict_metric_depth(prev_img) / scale_alpha
            motion_info = estimate_ego_compensated_motion(
                prev_rgb=np.array(prev_img),
                curr_rgb=rgb_np,
                prev_depth_m=prev_depth_m,
                curr_depth_m=depth_m,
                detections=dets,
                dt_sec=dt_sec,
            )

        enriched_objects = []
        naive_objects = []
        total_px = float(h * w)

        for idx, d in enumerate(dets):
            mask = d["mask"]
            x1, y1, x2, y2 = [int(round(v)) for v in d["box_xyxy"]]

            box_crop = depth_m[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
            naive_dist = float(np.mean(box_crop)) if box_crop.size > 0 else 5.0
            cx_box = 0.5 * (x1 + x2)
            naive_clock, _ = pixel_x_to_clock_and_angle(cx_box, w)
            naive_objects.append({
                "label": d["type"],
                "role": d["role"],
                "score": d["score"],
                "raw_mean_dist_m": round(naive_dist, 2),
                "clock_dir": naive_clock,
            })

            ys, xs = np.where(mask)
            if ys.size < 20:
                continue
            raw_z_vals = raw_depth_m[ys, xs]
            z_vals = depth_m[ys, xs]
            x_vals = x_scaled[ys, xs]
            e_vals = elev_m[ys, xs]

            # 접촉 거리: 마스크 깊이의 20분위수(가까운 쪽 가장자리). 걸음 수는 원시 스케일 거리와
            # 원시 카메라 높이의 비로 계산해 깊이 스케일 오차를 상쇄한다.
            raw_contact_dist = float(np.percentile(raw_z_vals, 20))
            contact_dist_m = float(np.percentile(z_vals, 20))
            lateral_x_m = float(np.median(x_vals))
            elev_med_m = float(np.median(e_vals))
            cx_mask = float(np.mean(xs))
            clock_dir, theta_rad = pixel_x_to_clock_and_angle(cx_mask, w)
            area_ratio = float(ys.size) / total_px

            step_info = dist_to_personalized_steps(
                raw_dist_m=raw_contact_dist,
                raw_cam_height_m=raw_cam_h,
                mount=use_mount,
            )

            is_valid, reason = verify_physical_plausibility(
                role=d["role"],
                obj_type=d["type"],
                score=d["score"],
                dist_m=contact_dist_m,
                steps=step_info["steps"],
                elev_median_m=elev_med_m,
                area_ratio=area_ratio,
            )

            stair_info = None
            if d["type"] == "stairs":
                stair_info = infer_stair_polarity(mask, depth_m, elev_m)

            m_det = motion_info.get("per_det", {}).get(
                idx, {"v_rad_mps": 0.0, "v_lat_mps": 0.0, "motion_state": "static"}
            )

            enriched_objects.append({
                "det_index": idx,
                "role": d["role"],
                "type": d["type"],
                "score": d["score"],
                "sam_iou": d["sam_iou"],
                "box_xyxy": d["box_xyxy"],
                "dist_m": round(contact_dist_m, 2),
                "lateral_x_m": round(lateral_x_m, 2),
                "steps": step_info["steps"],
                "step_zone": step_info["step_zone"],
                "step_cue_en": step_info["step_cue_en"],
                "step_cue_ko": step_info["step_cue_ko"],
                "elev_median_m": round(elev_med_m, 3),
                "clock_dir": clock_dir,
                "theta_rad": round(theta_rad, 4),
                "area_ratio": round(area_ratio, 4),
                "is_physically_valid": is_valid,
                "filter_reason": reason,
                "stair_info": stair_info,
                "motion": m_det,
                "mask": mask,
            })

        return {
            "image_path": image_path,
            "prev_image_path": prev_image_path,
            "mount": use_mount,
            "ego_compensation": motion_info.get("ego_compensation", "single_frame"),
            "width": w,
            "height": h,
            "ground_calibration": ransac_meta,
            "safe_corridor": safe_corridor,
            "objects": enriched_objects,
            "naive_objects": naive_objects,
        }
