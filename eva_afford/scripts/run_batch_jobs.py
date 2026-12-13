#!/usr/bin/env python3
"""
[v1 / legacy — v2 는 run_v2_batch.py 사용]
단일 VLM 1회 로드 후 복수의 실험 설정(JSON job list)을 연속 실행하는 고속 배치 러너.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from rouge_score import rouge_scorer
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.pairing import select_top_k_scene
from eva.prompt_builder import build_vlm_prompt, use_visual_som
from eva.som_renderer import render_som_overlay
from scripts.run_ablation_vlm import load_cached_scene
from scripts.run_baseline_vlm import analyze_text_signals, load_vlm


def run_one_job(job: dict, model, processor, device: str):
    dataset_p = Path(job["dataset"])
    cache_dir = Path(job["cache_dir"]) if job.get("cache_dir") else None
    out_path = Path(job["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = job["mode"]
    top_k = job.get("top_k", "2")
    dyn_lambda = float(job.get("dyn_lambda", 0.0))
    lang = job.get("lang", "en")
    som_save_dir = job.get("som_save_dir")
    max_new_tokens = int(job.get("max_new_tokens", 80))

    samples = [json.loads(l) for l in open(dataset_p, encoding="utf-8") if l.strip()]
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    results = []
    lat_sum = wc_sum = r1_sum = rL_sum = 0.0
    n_ref = 0

    desc = f"{out_path.stem}"
    with tempfile.TemporaryDirectory() as tmp_dir:
        for item in tqdm(samples, desc=desc):
            sid = item["id"]
            orig_img = Path(item["image_path"])

            if mode in ("M0", "M0_cot"):
                scene_raw, masks, paired = {}, {}, {}
            else:
                scene_raw, masks = load_cached_scene(cache_dir, sid)
                paired = select_top_k_scene(scene_raw, top_k=top_k, dyn_lambda=dyn_lambda)

            prompt_text = build_vlm_prompt(mode, scene_raw, paired, lang=lang)

            if use_visual_som(mode):
                som_dst = (
                    Path(som_save_dir) / f"{sid}.jpg"
                    if som_save_dir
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
            ).to(device)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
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
                "mode": mode,
                "top_k": str(top_k),
                "dyn_lambda": dyn_lambda,
                "lang": lang,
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
    summary = {
        "job": out_path.stem,
        "mode": mode,
        "top_k": str(top_k),
        "dyn_lambda": dyn_lambda,
        "lang": lang,
        "num_samples": len(results),
        "avg_latency_ms": round(lat_sum / n, 1),
        "avg_word_count": round(wc_sum / n, 2),
        "rouge1": round(r1_sum / max(n_ref, 1), 4) if n_ref else None,
        "rougeL": round(rL_sum / max(n_ref, 1), 4) if n_ref else None,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Completed:", json.dumps(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--jobs_json", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    model, processor = load_vlm(args.model, args.device)
    for job in jobs:
        run_one_job(job, model, processor, args.device)


if __name__ == "__main__":
    main()
