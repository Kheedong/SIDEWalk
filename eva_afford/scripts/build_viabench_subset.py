#!/usr/bin/env python3
"""
VIABench (MCG-NJU/VIABench) 고위험·어포던스 핵심 이벤트 60개 추출 및 개별 비디오 다운로드·프레임 추출기.
전체 69GB를 받지 않고 선택된 약 45~55개 고유 .mp4 파일만 다운로드하여
이벤트 구간 중앙 키프레임(t_mid)과 직전 프레임(t_mid - 0.5s)을 추출합니다.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import subprocess
import cv2
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import PROJECT_ROOT  # noqa: E402

VIABENCH_JSON = PROJECT_ROOT / "data/viabench_meta/proactive_reminder.json"
OUT_DIR = PROJECT_ROOT / "data/viabench_subset"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    raw = json.loads(VIABENCH_JSON.read_text(encoding="utf-8"))

    # 카테고리별 후보 이벤트 수집
    buckets = {
        "stairs": [],       # Staircase Up/Down + Stairs Up/Down
        "handrail_aa": [],  # Active Avoidance 중 handrail/railing 명시
        "blind_path": [],   # Blind Path Recognition
        "obstacle": [],     # Obstacle Alert
    }

    for vid_rel, info in raw.items():
        for ann in info.get("annotations", []):
            task = ann.get("task", "")
            desc = (ann.get("description", "") or "").strip()
            low = desc.lower()
            t_s = float(ann.get("start_time", 0.0))
            t_e = float(ann.get("end_time", t_s + 1.0))
            rec = {
                "video_rel": vid_rel,
                "video_uid": info.get("video_uid", ""),
                "qid": ann.get("qid", 0),
                "task": task,
                "start_time": t_s,
                "end_time": t_e,
                "alter": desc,
            }
            if task in ("Staircase Up/Down", "Stairs Up/Down"):
                buckets["stairs"].append(rec)
            elif task == "Active Avoidance" and ("handrail" in low or "railing" in low):
                buckets["handrail_aa"].append(rec)
            elif task == "Blind Path Recognition":
                buckets["blind_path"].append(rec)
            elif task == "Obstacle Alert":
                buckets["obstacle"].append(rec)

    chosen = (
        rng.sample(buckets["stairs"], min(20, len(buckets["stairs"])))
        + rng.sample(buckets["handrail_aa"], min(15, len(buckets["handrail_aa"])))
        + rng.sample(buckets["blind_path"], min(15, len(buckets["blind_path"])))
        + rng.sample(buckets["obstacle"], min(15, len(buckets["obstacle"])))
    )

    frames_dir = OUT_DIR / "frames"
    vids_cache = OUT_DIR / "videos_hf"
    frames_dir.mkdir(parents=True, exist_ok=True)
    vids_cache.mkdir(parents=True, exist_ok=True)

    unique_vids = sorted({c["video_rel"] for c in chosen})
    print(f"Selected {len(chosen)} events across {len(unique_vids)} unique videos. Downloading videos...")

    local_vid_map = {}
    for vrel in tqdm(unique_vids, desc="HF Download VIABench mp4 (timeout=25s)"):
        dst = vids_cache / vrel.replace("/", "__")
        if dst.exists() and dst.stat().st_size > 100_000:
            local_vid_map[vrel] = str(dst)
            continue
        url = f"https://huggingface.co/datasets/MCG-NJU/VIABench/resolve/main/{vrel}"
        ret = subprocess.run(
            ["curl", "-sL", "--fail", "--max-time", "25", "-o", str(dst), url],
            check=False,
        )
        if ret.returncode == 0 and dst.exists() and dst.stat().st_size > 100_000:
            local_vid_map[vrel] = str(dst)
        else:
            dst.unlink(missing_ok=True)

    final_records = []
    for idx, c in enumerate(chosen):
        lp = local_vid_map.get(c["video_rel"])
        if not lp:
            continue
        cap = cv2.VideoCapture(lp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_frames <= 1:
            cap.release()
            continue

        # 이벤트 시작 직후 구간(start + 35% 지점)에서 트리거 키프레임 추출
        t_key = c["start_time"] + 0.35 * max(0.2, c["end_time"] - c["start_time"])
        f_key = int(min(max(0, round(t_key * fps)), n_frames - 1))
        f_prev = int(max(0, f_key - max(1, round(0.5 * fps))))

        sid = f"viabench_{idx:03d}"
        curr_p = frames_dir / f"{sid}_curr.jpg"
        prev_p = frames_dir / f"{sid}_prev.jpg"

        cap.set(cv2.CAP_PROP_POS_FRAMES, f_prev)
        ok1, fr_prev = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_key)
        ok2, fr_curr = cap.read()
        cap.release()
        if not ok2 or fr_curr is None:
            continue
        cv2.imwrite(str(curr_p), fr_curr)
        if ok1 and fr_prev is not None:
            cv2.imwrite(str(prev_p), fr_prev)

        low = c["alter"].lower()
        h_tags = []
        a_tags = []
        if c["task"] in ("Staircase Up/Down", "Stairs Up/Down") or "stair" in low or "step" in low:
            h_tags.append("stairs")
        if c["task"] == "Obstacle Alert":
            h_tags.append("obstacle_pole")
        if "handrail" in low or "railing" in low:
            a_tags.append("handrail")
        if c["task"] == "Blind Path Recognition" or "blind path" in low or "tactile" in low:
            a_tags.append("tactile")

        final_records.append({
            "id": sid,
            "viabench_task": c["task"],
            "primary_category": c["task"],
            "image_path": str(curr_p),
            "prev_image_path": str(prev_p) if prev_p.exists() else None,
            "alter": c["alter"],
            "summary": f"VIABench {c['task']} ({c['start_time']:.1f}s-{c['end_time']:.1f}s)",
            "hazard_tags": h_tags,
            "affordance_tags": a_tags,
        })

    out_jsonl = OUT_DIR / "viabench_eval.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(final_records)} VIABench samples to {out_jsonl}")


if __name__ == "__main__":
    main()
