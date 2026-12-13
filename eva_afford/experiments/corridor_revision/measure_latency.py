"""Measure uncached, single-worker Qwen inference on 30 paired WAD scenes on GPU 3."""
import csv
import itertools
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from eva.pairing import select_top_k_scene
from eva.perception import PerceptionPipeline
from eva.prompt_builder import build_vlm_prompt, clean_prediction_text
from eva.som_renderer import render_som_overlay
from run_v2_vlm import UnifiedVLMEngine


def measure(scene, mode, perception, engine, overlay):
    torch.cuda.synchronize()
    started = time.perf_counter()
    image = scene["image_path"]
    if mode in ("M3_full", "M_naive"):
        current = perception.process_image(image, prev_image_path=scene["prev_image_path"],
                                           dt_sec=0.5, mount=scene["mount"])
        masks = {obj["det_index"]: obj.pop("mask") for obj in current["objects"]}
        paired = select_top_k_scene(current, top_k="2", dyn_lambda=1.0 if mode == "M3_full" else 0.0)
        prompt = build_vlm_prompt(mode, current, paired, lang="en", dist_unit="steps")
        if mode == "M3_full":
            render_som_overlay(image, paired, masks_by_det_index=masks, out_path=overlay)
            image = overlay
    else:
        prompt = build_vlm_prompt(mode, {}, {}, lang="en", dist_unit="steps")
    torch.cuda.synchronize()
    before_generation = time.perf_counter()
    text, _ = engine.generate(str(image), prompt, max_new_tokens=80)
    clean = clean_prediction_text(text)
    torch.cuda.synchronize()
    finished = time.perf_counter()
    return {
        "id": scene["id"], "mode": mode, "has_previous": bool(scene["prev_image_path"]),
        "perception_and_prompt_s": before_generation - started,
        "mllm_and_cleanup_s": finished - before_generation, "end_to_text_s": finished - started,
        "words": len(clean.split()), "prediction": clean,
    }, current["safe_corridor"] if mode == "M3_full" else None


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or torch.cuda.device_count() != 1:
        raise RuntimeError("Select only physical GPU 3 (CUDA_DEVICE_ORDER=PCI_BUS_ID).")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < 27 * 1024**3:
        raise RuntimeError("The latency benchmark needs at least 27 GiB available at startup.")
    paths = sorted((ROOT / "cache_v2/wad_150/scenes").glob("*.json"))
    assert len(paths) == 150
    chosen = random.Random(42).sample(paths, 31)
    # Cache JSONs supply only IDs, camera mount and paths. Recompute all scene evidence online.
    scenes = [json.loads(p.read_text()) for p in chosen]
    start = time.perf_counter()
    perception = PerceptionPipeline("cuda:0")
    engine = UnifiedVLMEngine("Qwen/Qwen2.5-VL-7B-Instruct")
    torch.cuda.synchronize()
    load_time = time.perf_counter() - start
    rows = []
    references = {}
    for mode, reference in {
        "M0": ROOT / "outputs_v2/qwen25vl7b_m0_wad150.jsonl",
        "M_naive": ROOT / "outputs_v2/qwen25vl7b_m_naive_wad150.jsonl",
        "M3_full": RUN / "outputs/qwen25vl7b_m3_full_k2_lam10_steps_wad150.jsonl",
    }.items():
        references[mode] = {r["id"]: r for r in map(json.loads, reference.read_text().splitlines())}
    with tempfile.TemporaryDirectory() as temporary:
        overlay = Path(temporary) / "overlay.jpg"
        orders = list(itertools.permutations(("M0","M_naive","M3_full")))
        for idx, scene in enumerate(scenes):
            for mode in orders[(idx-1) % len(orders)]:
                row, corridor = measure(scene, mode, perception, engine, overlay)
                if idx:
                    ref = references[mode][row["id"]]
                    row["exact_text_match"] = row["prediction"] == ref["prediction"]
                    row["corridor_match"] = (corridor == ref["safe_corridor"]) if corridor is not None else ""
                    rows.append(row)
            print("Warmup complete" if not idx else f"Measured {idx}/30 scenes.", flush=True)
    with (RUN / "latency_per_scene.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"dataset": "WAD-150", "n_scenes_per_mode": 30, "seed": 42, "warmup_id": scenes[0]["id"],
               "mode_order": "six permutations, each used five times", "n_prev": sum(bool(s["prev_image_path"]) for s in scenes[1:]),
               "load_seconds_excluded": load_time, "gpu": torch.cuda.get_device_name(0),
               "observed_free_gib_before_load": free_bytes/2**30, "total_gib": total_bytes/2**30,
               "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
               "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
               "wall_seconds": time.perf_counter()-start}
    for mode in ("M0","M_naive","M3_full"):
        samples = [r for r in rows if r["mode"] == mode]
        summary[mode] = {"text_matches": sum(r["exact_text_match"] for r in samples)}
        if mode == "M3_full":
            summary[mode]["corridor_matches"] = sum(r["corridor_match"] for r in samples)
        for col in ("perception_and_prompt_s","mllm_and_cleanup_s","end_to_text_s"):
            vals = [r[col] for r in samples]
            summary[mode][col] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)),
                                      p90=float(np.percentile(vals,90)))
    (RUN / "latency_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
