#!/usr/bin/env python3
"""
[v2] 1회 사전 지각 추론 및 디스크 캐싱 CLI 스크립트 (멀티 GPU 샤딩 및 mount 지정 지원).
GroundingDINO + SAM + DepthAnythingV2 + 차도배제 safe_corridor + 카메라 높이 보폭(Steps) + 동적 TTC를 캐싱합니다.

출력 구조 (VLM 실행기가 ``--cache_dir`` 로 읽는다):
    <cache_dir>/scenes/<id>.json   객체 목록(마스크 제외), safe_corridor, ground_calibration
    <cache_dir>/masks/<id>.npz     det_<det_index> 키별 (H, W) bool 마스크

사용 예:
    python scripts/cache_perception.py \\
        --dataset data/wad_hazard_150.jsonl --cache_dir cache_v2/wad_150 \\
        --enable_motion --device cuda:0
    # 여러 GPU: --num_shards 4 --shard_idx {0..3} 로 나눠 실행 (같은 cache_dir 공유)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.perception import PerceptionPipeline


def find_prev_frame(img_p: Path) -> Path | None:
    """WAD(8.jpg -> 6.jpg/7.jpg) 등 동일 폴더 내 직전 프레임이 존재하면 자동 탐색.

    파일명이 숫자일 때 2프레임 전, 없으면 1프레임 전을 찾는다. 없으면 None (단일 프레임 처리).
    """
    stem = img_p.stem
    if stem.isdigit():
        idx = int(stem)
        for delta in (2, 1):
            cand = img_p.with_name(f"{idx - delta}{img_p.suffix}")
            if cand.exists():
                return cand
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Input JSONL with id and image_path")
    parser.add_argument("--cache_dir", required=True, help="Output cache directory")
    parser.add_argument("--image_root", default=None, help="Optional root prefix if image_path is relative")
    parser.add_argument("--mount", default="head", choices=["head", "chest"], help="Camera mount height profile")
    parser.add_argument("--enable_motion", action="store_true", help="Also cache 2-frame ego-compensated TTC motion")
    parser.add_argument("--dt_sec", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    masks_dir = cache_dir / "masks"
    scenes_dir = cache_dir / "scenes"
    masks_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)

    with open(args.dataset, "r", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if args.max_samples:
        rows = rows[: args.max_samples]
    if args.num_shards > 1:
        rows = rows[args.shard_idx :: args.num_shards]

    pipe = PerceptionPipeline(device=args.device, mount=args.mount)

    for item in tqdm(rows, desc=f"Caching v2 [shard {args.shard_idx}/{args.num_shards}]"):
        sid = item["id"]
        scene_json_path = scenes_dir / f"{sid}.json"
        mask_npz_path = masks_dir / f"{sid}.npz"
        if not args.overwrite and scene_json_path.exists() and mask_npz_path.exists():
            continue

        img_p = Path(item["image_path"])
        if not img_p.is_absolute() and args.image_root:
            img_p = Path(args.image_root) / img_p

        prev_p = None
        if args.enable_motion:
            if item.get("prev_image_path"):
                cand = Path(item["prev_image_path"])
                if not cand.is_absolute() and args.image_root:
                    cand = Path(args.image_root) / cand
                if cand.exists():
                    prev_p = cand
            else:
                prev_p = find_prev_frame(img_p)

        scene = pipe.process_image(
            str(img_p),
            prev_image_path=str(prev_p) if prev_p else None,
            dt_sec=args.dt_sec,
            mount=args.mount,
        )
        scene["id"] = sid

        mask_dict = {}
        clean_objs = []
        for obj in scene["objects"]:
            o_copy = {k: v for k, v in obj.items() if k != "mask"}
            clean_objs.append(o_copy)
            mask_dict[f"det_{obj['det_index']}"] = obj["mask"]
        scene["objects"] = clean_objs

        np.savez_compressed(mask_npz_path, **mask_dict)
        scene_json_path.write_text(json.dumps(scene, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Done! Cached {len(rows)} v2 scenes under {cache_dir}")


if __name__ == "__main__":
    main()
