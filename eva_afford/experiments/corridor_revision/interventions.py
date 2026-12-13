"""Input interventions for the fixed English Qwen comparison (K=2, lambda=0)."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from eva.geometry_3d import dist_to_personalized_steps, pixel_x_to_clock_and_angle
from eva.pairing import select_top_k_scene
from eva.prompt_builder import build_vlm_prompt

VARIANTS = ("no_step_fields", "no_corridor_slot", "coarse_cues", "nearest_hazards", "no_path_gate")
GEOMETRY = Path(__file__).resolve().parent / "geometry"
K = 2


def coarse_color_mask(rgb):
    """Largest color component in the lower 78%, using Full's color/morphology parameters."""
    height, width = rgb.shape[:2]
    roi = rgb[int(0.22 * height):]
    hue, saturation, value = cv2.split(cv2.cvtColor(roi, cv2.COLOR_RGB2HSV))
    b_channel = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)[:, :, 2].astype(np.float32)
    yellow = (hue >= 15) & (hue <= 33) & (saturation >= 90) & (value >= 90)
    ochre = (hue >= 12) & (hue <= 31) & (saturation >= 60) & (b_channel - np.median(b_channel) >= 10.5)
    binary = np.zeros((height, width), dtype=np.uint8)
    binary[int(0.22 * height):] = yellow | ochre
    for operation, size in ((cv2.MORPH_OPEN, 7), (cv2.MORPH_CLOSE, 15)):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        binary = cv2.morphologyEx(binary, operation, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    candidates = np.flatnonzero((areas >= 0.005 * height * width) & (areas <= 0.22 * height * width))
    if not candidates.size:
        return None
    largest = candidates[areas[candidates].argmax()]
    return labels == largest + 1


def coarse_cues(scene, masks, dataset):
    # Bypass handrail validity and replace the ground/width/texture-verified tactile proposal.
    # Keep the final distance/slot budget shared with Full.
    cues = [dict(obj) for obj in scene["objects"] if obj["role"] == "affordance" and obj["type"] == "handrail"]
    with Image.open(scene["image_path"]) as img:
        mask = coarse_color_mask(np.asarray(img.convert("RGB")))
    if mask is not None:
        with np.load(GEOMETRY / dataset / (scene["id"] + ".npz")) as geo:
            raw_depth = geo["raw_depth_m"]
        if raw_depth.shape != mask.shape:
            raise ValueError(f"Depth and image shapes differ for {scene['id']}")
        raw_distance = float(np.percentile(raw_depth[mask], 20))
        calibration = scene["ground_calibration"]
        step_info = dist_to_personalized_steps(raw_distance, calibration["raw_cam_height_m"], scene["mount"])
        ys, xs = np.nonzero(mask)
        direction, _ = pixel_x_to_clock_and_angle(xs.mean(), scene["width"])
        index = max((obj["det_index"] for obj in scene["objects"]), default=-1) + 1
        cues.append({
            "role": "affordance",
            "type": "tactile_paving",
            "det_index": index,
            "box_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "clock_dir": direction,
            "dist_m": round(raw_distance / calibration["depth_scale_alpha"], 2),
            **step_info,
        })
        masks = {**masks, index: mask}
    cues = sorted((obj for obj in cues if obj["steps"] <= 11), key=lambda obj: obj["steps"])[:K]
    for i, obj in enumerate(cues, 1):
        obj["tag_id"] = f"A{i}"
    return cues, masks


def nearest_hazards(scene):
    # The All option exposes precisely the valid, in-range Full candidate pool.
    candidates = select_top_k_scene(scene, "all", 0)["selected_hazards"]
    ordered = sorted(candidates, key=lambda obj: (obj["dist_m"], obj["det_index"]))
    first_of_type = []
    others = []
    seen = set()
    for obj in ordered:
        if obj["type"] in seen:
            others.append(obj)
        else:
            seen.add(obj["type"])
            first_of_type.append(obj)
    selected = (first_of_type + others)[:K]
    for i, obj in enumerate(selected, 1):
        obj["tag_id"] = f"H{i}"
    return selected


def without_field(prompt, variant):
    # Only remove instructions that name an omitted field. Preserve requests for the same outputs.
    head, separator, payload = prompt.rpartition("[Verified 3D Scene Grounding]\n")
    if not separator:
        raise ValueError("Unexpected Full prompt format")
    schema = json.loads(payload)
    if variant == "no_step_fields":
        for key in ("path_hazards", "verified_affordances"):
            if isinstance(schema[key], list):
                for obj in schema[key]:
                    obj.pop("proximity", None)
                    obj.pop("stair_slope", None)
        old = 'Use the calibrated step proximity ("proximity") and "safe_sidewalk_corridor" from the JSON'
        new = 'Use "safe_sidewalk_corridor" from the JSON'
        if old not in head:
            raise ValueError("Unrecognized geometry instruction")
        head = head.replace(old, new)
    else:
        del schema["safe_sidewalk_corridor"]
        for old in (' and "safe_sidewalk_corridor" from the JSON', 'follow "safe_sidewalk_corridor" and '):
            if old not in head:
                raise ValueError("Unrecognized corridor instruction")
        head = head.replace(' and "safe_sidewalk_corridor" from the JSON', ' from the JSON')
        head = head.replace('follow "safe_sidewalk_corridor" and ', '')
    return head + separator + json.dumps(schema, ensure_ascii=False, indent=2)


def prepare(variant, scene, masks, dataset):
    """Build an intervention on the corrected Full scene. Every variant uses the Full overlay renderer."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown intervention {variant}")
    paired = select_top_k_scene(scene, K, 0, use_path_gate=variant != "no_path_gate")
    if variant == "coarse_cues":
        cues, masks = coarse_cues(scene, masks, dataset)
        paired["selected_affordances"] = cues
        paired["abstention_guardrail"] = not cues
    elif variant == "nearest_hazards":
        paired["selected_hazards"] = nearest_hazards(scene)
    prompt = build_vlm_prompt("M3_full", scene, paired)
    if variant in ("no_step_fields", "no_corridor_slot"):
        prompt = without_field(prompt, variant)
    if variant == "no_corridor_slot":
        # Mark metadata for the withheld prompt field only after constructing the matched instructions.
        paired["safe_corridor"] = None
    return paired, prompt, masks
