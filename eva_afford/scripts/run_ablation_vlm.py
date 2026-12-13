#!/usr/bin/env python3
"""
[v1 / legacy — v2 는 run_v2_vlm.py 사용]
캐싱된 2D/3D 지각 결과를 읽어 Ablation 모드(M0~M3_full) 및 Top-K(1, 2, 3, all) 실험을 수행하는 통합 VLM 실행기.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from qwen_vl_utils import process_vision_info
from rouge_score import rouge_scorer
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.pairing import select_top_k_scene
from eva.prompt_builder import ABLATION_MODES, build_vlm_prompt, use_visual_som
from eva.som_renderer import render_som_overlay
from scripts.run_baseline_vlm import analyze_text_signals, load_vlm


def load_cached_scene(cache_dir: Path, sid: str) -> tuple[dict, dict[int, np.ndarray]]:
    scene_path = cache_dir / "scenes" / f"{sid}.json"
    mask_path = cache_dir / "masks" / f"{sid}.npz"
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    masks = {}
    if mask_path.exists():
        with np.load(mask_path) as data:
            for k in data.files:
                det_idx = int(k.split("_", 1)[1])
                masks[det_idx] = data[k].astype(bool)
    return scene, masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", required=True, choices=list(ABLATION_MODES))
    parser.add_argument("--top_k", default="2", help="1, 2, 3, or all")
    parser.add_argument("--dyn_lambda", type=float, default=0.0, help="0.0 for Ours-Static, >0 (e.g. 0.5, 1.0) for Ours-Dynamic TTC ablation")
    parser.add_argument("--lang", default="en", choices=["en", "ko"])
    parser.add_argument("--image_root", default=None)
    parser.add_argument("--som_save_dir", default=None, help="Optional dir to persist SoM overlay images")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    with open(args.dataset, "r", encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    if args.max_samples:
        samples = samples[: args.max_samples]

    model, processor = load_vlm(args.model, args.device)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    results = []
    lat_sum = wc_sum = r1_sum = rL_sum = 0.0
    n_ref = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        for item in tqdm(samples, desc=f"{args.mode} (K={args.top_k})"):
            sid = item["id"]
            orig_img = Path(item["image_path"])
            if not orig_img.is_absolute() and args.image_root:
                orig_img = Path(args.image_root) / orig_img

            if args.mode in ("M0", "M0_cot"):
                scene_raw, masks = {}, {}
                paired = {}
            else:
                scene_raw, masks = load_cached_scene(cache_dir, sid)
                paired = select_top_k_scene(scene_raw, top_k=args.top_k, dyn_lambda=args.dyn_lambda)

            prompt_text = build_vlm_prompt(args.mode, scene_raw, paired, lang=args.lang)

            if use_visual_som(args.mode):
                som_dst = (
                    Path(args.som_save_dir) / f"{sid}_{args.mode}_k{args.top_k}.jpg"
                    if args.som_save_dir
                    else Path(tmp_dir) / f"{sid}.jpg"
                )
                render_som_overlay(str(orig_img), paired, masks_by_det_index=masks, out_path=som_dst)
                feed_img = som_dst
            else:
                feed_img = orig_img

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"file://{feed_img}"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(args.device)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
            pred = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

            ref = item.get("alter", "") or ""
            r_scores = None
            if ref:
                sc = scorer.score(ref, pred)
                r_scores = {
                    "rouge1": round(sc["rouge1"].fmeasure, 4),
                    "rougeL": round(sc["rougeL"].fmeasure, 4),
                }
                r1_sum += sc["rouge1"].fmeasure
                rL_sum += sc["rougeL"].fmeasure
                n_ref += 1

            sig = analyze_text_signals(pred)
            lat_sum += latency_ms
            wc_sum += sig["word_count"]

            results.append({
                "id": sid,
                "mode": args.mode,
                "top_k": str(args.top_k),
                "primary_category": item.get("primary_category", ""),
                "hazard_tags": item.get("hazard_tags", []),
                "affordance_tags": item.get("affordance_tags", []),
                "image_path": str(orig_img),
                "reference_alter": ref,
                "prediction": pred,
                "latency_ms": round(latency_ms, 1),
                "signals": sig,
                "rouge": r_scores,
                "abstention_guardrail": paired.get("abstention_guardrail") if paired else None,
            })

    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(len(results), 1)
    stair_recs = [r for r in results if "stairs" in r["hazard_tags"]]
    handrail_gt = [r for r in results if "handrail" in r["affordance_tags"]]
    no_handrail_gt = [r for r in results if "handrail" not in r["affordance_tags"]]

    summary = {
        "model": args.model,
        "mode": args.mode,
        "top_k": str(args.top_k),
        "num_samples": len(results),
        "avg_latency_ms": round(lat_sum / n, 1),
        "avg_word_count": round(wc_sum / n, 2),
        "rouge1": round(r1_sum / max(n_ref, 1), 4),
        "rougeL": round(rL_sum / max(n_ref, 1), 4),
        "signal_rates": {
            "mentions_distance": round(sum(r["signals"]["distance_m"] for r in results) / n, 4),
            "mentions_direction": round(sum(r["signals"]["direction"] for r in results) / n, 4),
            "stairs_recall": round(
                sum(r["signals"]["stairs"] for r in stair_recs) / max(len(stair_recs), 1), 4
            ),
            "stairs_polarity_stated": round(
                sum(r["signals"]["ascending"] or r["signals"]["descending"] for r in stair_recs)
                / max(len(stair_recs), 1),
                4,
            ),
            "handrail_gt_recall": round(
                sum(r["signals"]["handrail"] for r in handrail_gt) / max(len(handrail_gt), 1), 4
            ),
            "non_handrail_hallucination_proxy": round(
                sum(r["signals"]["handrail"] for r in no_handrail_gt) / max(len(no_handrail_gt), 1), 4
            ),
        },
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
