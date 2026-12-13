#!/usr/bin/env python3
"""
Build a stratified high-risk evaluation subset from WAD test_alter.json,
matching WalkStream's official keyframe convention (8.jpg).
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import DATASET_ROOT, PROJECT_ROOT  # noqa: E402

WAD_ROOT = DATASET_ROOT / "wad_dataset"
TEST_ALTER = WAD_ROOT / "test_alter.json"
SRC_DATA = WAD_ROOT / "image_data"
OUT_DIR = PROJECT_ROOT / "data"

HAZARD_PATTERNS = {
    "stairs": r"\b(stairs?|staircase|stairway|escalator)\b",
    "curb_slope": r"\b(curb|slope|ramp|uneven|bump|pothole|threshold|drop[- ]?off)\b",
    "obstacle_pole": r"\b(obstacle|pole|bollard|barrier|barricade|cone|pillar|post|construction)\b",
    "crosswalk": r"\b(crosswalk|zebra crossing|pedestrian crossing)\b",
}

AFFORDANCE_PATTERNS = {
    "handrail": r"\b(handrail|railing|guardrail|banister)\b",
    "tactile": r"\b(tactile|braille|blind path|blind track)\b",
}


def resolve_keyframe(frame_path: str) -> Path | None:
    fdir = SRC_DATA / frame_path.strip("/")
    if not fdir.is_dir():
        return None
    # Official WalkStream convention: 8.jpg (trigger frame)
    for idx in range(8, -1, -1):
        for ext in ("jpg", "jpeg", "png"):
            cand = fdir / f"{idx}.{ext}"
            if cand.exists():
                return cand
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    missing_frames = 0
    cat_counts = collections.Counter()
    tag_counts = collections.Counter()

    with open(TEST_ALTER, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            summary = item.get("summary", "") or ""
            alter = item.get("alter", "") or ""
            combined = f"{summary} {alter}".lower()

            h_tags = [k for k, pat in HAZARD_PATTERNS.items() if re.search(pat, combined)]
            a_tags = [k for k, pat in AFFORDANCE_PATTERNS.items() if re.search(pat, combined)]

            if not h_tags and not a_tags:
                continue

            kf = resolve_keyframe(item.get("frame_path", ""))
            if kf is None:
                missing_frames += 1
                continue

            # Assign mutually exclusive primary category by priority
            if "stairs" in h_tags:
                primary = "stairs"
            elif "curb_slope" in h_tags:
                primary = "curb_slope"
            elif "handrail" in a_tags or "tactile" in a_tags:
                primary = "affordance_rich"
            elif "crosswalk" in h_tags:
                primary = "crosswalk"
            else:
                primary = "obstacle_pole"

            cat_counts[primary] += 1
            for t in h_tags + a_tags:
                tag_counts[t] += 1

            records.append({
                "id": f"wad_test_{idx:04d}",
                "video": item.get("video", ""),
                "frame_path": item.get("frame_path", ""),
                "image_path": str(kf),
                "danger_level": item.get("danger_level", ""),
                "area_type": item.get("area_type", ""),
                "weather_condition": item.get("weather_condition", ""),
                "traffic_flow_rating": item.get("traffic_flow_rating", ""),
                "summary": summary.strip(),
                "alter": alter.strip(),
                "hazard_tags": h_tags,
                "affordance_tags": a_tags,
                "primary_category": primary,
            })

    out_jsonl = OUT_DIR / "wad_hazard_subset.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_selected": len(records),
        "missing_frames_skipped": missing_frames,
        "primary_category_counts": dict(cat_counts),
        "tag_counts": dict(tag_counts),
    }
    with open(OUT_DIR / "wad_hazard_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
