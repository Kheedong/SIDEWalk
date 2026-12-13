#!/usr/bin/env python3
"""
[v1 / legacy — v2 는 run_v2_vlm.py --mode M0 / walkstream_official 사용]
Unified inference script for Stage 1 baselines (M0):
- Qwen2.5-VL-7B-Instruct (Zero-shot Raw RGB)
- WalkStream official GRPO checkpoint (Qwen2-VL-2B)
Saves per-sample predictions, latency, word counts, and summary metrics.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from rouge_score import rouge_scorer
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)

PROMPTS = {
    "actionable_zero_shot": (
        "You are an assistive navigation AI for a blind pedestrian wearing smart glasses. "
        "Given this first-person image, provide a concise, actionable safety guidance in 1-2 short sentences (under 30 words). "
        "Include: (1) the most critical hazard ahead (if stairs, specify ascending or descending), "
        "(2) approximate distance in meters and clock direction (e.g., 12 o'clock, 2 o'clock), and "
        "(3) any usable safety affordance (e.g., handrail side, tactile paving, or safe bypass side). "
        "Only report features clearly visible in the image."
    ),
    "walkstream_official": (
        "Given the input image, generate a clear and concise navigation prompt for visually impaired individuals. "
        "The prompt should: 1. Identify key elements in the environment (e.g., obstacles, landmarks, pedestrians, vehicles). "
        "2. Use clear directional terms (e.g., left, right, front, or clock directions like 1 o'clock). "
        "3. Provide specific details about objects (e.g., shape, size, material, distance). "
        "4. Include action suggestions (e.g., avoid, move forward, turn left). "
        "5. Prioritize safety and clarity. Output Prompt:"
    ),
}

HAZARD_LEXICON = {
    "stairs": r"\b(stairs?|staircase|stairway|steps?|escalator)\b",
    "ascending": r"\b(ascending|going up|upward|upstairs|up the stairs)\b",
    "descending": r"\b(descending|going down|downward|downstairs|down the stairs)\b",
    "handrail": r"\b(handrail|railing|guardrail|banister)\b",
    "tactile": r"\b(tactile|braille|blind path|guide block)\b",
    "distance_m": r"\b\d+(\.\d+)?\s*(m|meter|meters|metre|metres|step|steps|feet|ft)\b",
    "direction": r"\b(left|right|ahead|front|center|\d{1,2}\s*o'?clock)\b",
}


def load_vlm(model_name_or_path: str, device: str):
    cfg = AutoConfig.from_pretrained(model_name_or_path)
    model_type = getattr(cfg, "model_type", "")
    if "qwen2_5_vl" in model_type:
        cls = Qwen2_5_VLForConditionalGeneration
    else:
        cls = Qwen2VLForConditionalGeneration
    print(f"Loading {model_name_or_path} ({cls.__name__}) on {device} ...")
    model = cls.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        model_name_or_path,
        min_pixels=256 * 28 * 28,
        max_pixels=768 * 28 * 28,
    )
    return model, processor


def analyze_text_signals(text: str) -> dict:
    low = text.lower()
    signals = {k: bool(re.search(pat, low)) for k, pat in HAZARD_LEXICON.items()}
    signals["word_count"] = len(text.split())
    return signals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF repo id or local checkpoint path")
    parser.add_argument("--dataset", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output predictions JSONL path")
    parser.add_argument("--prompt_key", default="actionable_zero_shot", choices=list(PROMPTS.keys()))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.dataset, "r", encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    if args.max_samples:
        samples = samples[: args.max_samples]

    model, processor = load_vlm(args.model, args.device)
    prompt_text = PROMPTS[args.prompt_key]
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    results = []
    rouge1_sum = rouge2_sum = rougeL_sum = 0.0
    lat_sum = wc_sum = 0.0
    n_ref = 0

    for item in tqdm(samples, desc=f"Infer {Path(args.model).name}"):
        img_path = item["image_path"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{img_path}"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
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
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
        pred = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        ref = item.get("alter", "") or ""
        r_scores = None
        if ref:
            s = scorer.score(ref, pred)
            r_scores = {
                "rouge1": round(s["rouge1"].fmeasure, 4),
                "rouge2": round(s["rouge2"].fmeasure, 4),
                "rougeL": round(s["rougeL"].fmeasure, 4),
            }
            rouge1_sum += s["rouge1"].fmeasure
            rouge2_sum += s["rouge2"].fmeasure
            rougeL_sum += s["rougeL"].fmeasure
            n_ref += 1

        sig = analyze_text_signals(pred)
        lat_sum += latency_ms
        wc_sum += sig["word_count"]

        rec = {
            "id": item["id"],
            "primary_category": item.get("primary_category", ""),
            "hazard_tags": item.get("hazard_tags", []),
            "affordance_tags": item.get("affordance_tags", []),
            "image_path": img_path,
            "summary": item.get("summary", ""),
            "reference_alter": ref,
            "prediction": pred,
            "latency_ms": round(latency_ms, 1),
            "signals": sig,
            "rouge": r_scores,
        }
        results.append(rec)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(len(results), 1)
    # Compute quick category-level signal rates
    stair_recs = [r for r in results if "stairs" in r["hazard_tags"]]
    handrail_gt_recs = [r for r in results if "handrail" in r["affordance_tags"]]
    no_handrail_gt_recs = [r for r in results if "handrail" not in r["affordance_tags"]]

    summary = {
        "model": args.model,
        "prompt_key": args.prompt_key,
        "num_samples": len(results),
        "avg_latency_ms": round(lat_sum / n, 1),
        "avg_word_count": round(wc_sum / n, 2),
        "rouge1": round(rouge1_sum / max(n_ref, 1), 4),
        "rouge2": round(rouge2_sum / max(n_ref, 1), 4),
        "rougeL": round(rougeL_sum / max(n_ref, 1), 4),
        "signal_rates": {
            "mentions_distance": round(sum(r["signals"]["distance_m"] for r in results) / n, 4),
            "mentions_direction": round(sum(r["signals"]["direction"] for r in results) / n, 4),
            "mentions_handrail_overall": round(sum(r["signals"]["handrail"] for r in results) / n, 4),
            "stairs_subset_n": len(stair_recs),
            "stairs_mentions_stairs_recall": round(
                sum(r["signals"]["stairs"] for r in stair_recs) / max(len(stair_recs), 1), 4
            ),
            "stairs_mentions_up_or_down": round(
                sum(r["signals"]["ascending"] or r["signals"]["descending"] for r in stair_recs)
                / max(len(stair_recs), 1),
                4,
            ),
            "handrail_gt_n": len(handrail_gt_recs),
            "handrail_gt_recall": round(
                sum(r["signals"]["handrail"] for r in handrail_gt_recs) / max(len(handrail_gt_recs), 1),
                4,
            ),
            "non_handrail_mentions_handrail_rate": round(
                sum(r["signals"]["handrail"] for r in no_handrail_gt_recs)
                / max(len(no_handrail_gt_recs), 1),
                4,
            ),
        },
    }
    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
