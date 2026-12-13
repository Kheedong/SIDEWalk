#!/usr/bin/env python3
"""
[v2 상용 프론티어 VLM Zero-shot (M0) 병렬 추론기]
ThreadPoolExecutor 병렬 호출(--workers, 기본 10) + 하드 예산 상한(--max_budget_usd, 기본 $15) + 자동 재시도 지원.
모델은 --api_model (기본 gpt-6.2-astra). API 호출은 ``run_dual_judge.ExternalAPIJudge`` 를 재사용한다.
세 평가셋 결과를 ``outputs_v2/<out_prefix>_{wad150,viabench49,kor120_en}.jsonl`` 로 저장한다.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path

from rouge_score import rouge_scorer
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import PROJECT_ROOT
from eva.prompt_builder import build_vlm_prompt, clean_prediction_text
from scripts.run_dual_judge import ExternalAPIJudge


def run_benchmark(judge_cli: ExternalAPIJudge, ds_path: Path, out_path: Path, workers: int = 10):
    if out_path.exists():
        rows_existing = [l for l in open(out_path, encoding="utf-8") if l.strip()]
        rows_target = [l for l in open(ds_path, encoding="utf-8") if l.strip()]
        if len(rows_existing) >= len(rows_target):
            print(f"Already completed: {out_path} ({len(rows_existing)} rows)")
            return

    rows = [json.loads(l) for l in open(ds_path, encoding="utf-8") if l.strip()]
    prompt_text = build_vlm_prompt("M0", {}, {}, lang="en", dist_unit="steps")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    mtag = (
        "GPT-6.2-Astra" if "gpt-6.2-astra" in str(judge_cli.model_id)
        else ("GPT-6.2-Sol" if "gpt-6.2-sol" in str(judge_cli.model_id) else f"API-{judge_cli.model_id}")
    )
    lock = threading.Lock()

    def infer_one(idx_item: tuple[int, dict]) -> tuple[int, dict]:
        idx, item = idx_item
        with lock:
            if judge_cli.spent_usd >= judge_cli.max_budget_usd:
                raise RuntimeError(f"Budget cap reached (${judge_cli.spent_usd:.2f})")

        img_p = item["image_path"]
        b64 = judge_cli.encode_image_b64(img_p)
        t0 = time.perf_counter()

        raw_pred = ""
        for attempt in range(5):
            try:
                resp = judge_cli.client.chat.completions.create(
                    model=judge_cli.model_id,
                    reasoning_effort="low",
                    max_completion_tokens=300,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
                                {"type": "text", "text": prompt_text},
                            ],
                        }
                    ],
                )
                u = getattr(resp, "usage", None)
                if u:
                    with lock:
                        judge_cli.spent_usd += (u.prompt_tokens * 5.0 + u.completion_tokens * 20.0) / 1e6
                raw_pred = (resp.choices[0].message.content or "").strip()
                break
            except Exception as exc:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred = clean_prediction_text(raw_pred)
        ref = item.get("alter", "") or ""
        r_scores = None
        if ref:
            sc = scorer.score(ref, pred)
            r_scores = {
                "rouge1": round(sc["rouge1"].fmeasure, 4),
                "rouge2": round(sc["rouge2"].fmeasure, 4),
                "rougeL": round(sc["rougeL"].fmeasure, 4),
            }

        return idx, {
            "id": item["id"],
            "model_tag": mtag,
            "model": judge_cli.model_id,
            "mode": "M0",
            "top_k": "-",
            "dyn_lambda": 0.0,
            "dist_unit": "steps",
            "lang": "en",
            "primary_category": item.get("primary_category", ""),
            "hazard_tags": item.get("hazard_tags", []),
            "affordance_tags": item.get("affordance_tags", []),
            "image_path": img_p,
            "reference_alter": ref,
            "prediction": pred,
            "raw_prediction": raw_pred,
            "latency_ms": round(latency_ms, 1),
            "word_count": len(pred.split()),
            "rouge": r_scores,
            "safe_corridor": None,
            "abstention_guardrail": None,
        }

    ordered = [None] * len(rows)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(infer_one, (i, r)) for i, r in enumerate(rows)]
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc=f"{mtag}:M0 -> {out_path.stem}"):
            i, rec = fut.result()
            ordered[i] = rec

    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")
    print(f"Saved {len(ordered)} -> {out_path} (cumul spend est ~${judge_cli.spent_usd:.3f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_model", default="gpt-6.2-astra")
    parser.add_argument("--out_prefix", default=None, help="e.g. api_astra_m0")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max_budget_usd", type=float, default=15.0)
    args = parser.parse_args()

    cli = ExternalAPIJudge(max_budget_usd=args.max_budget_usd, model_override=args.api_model)
    if not cli.available:
        raise RuntimeError("No API key found.")

    slug = args.out_prefix or ("api_astra_m0" if "astra" in str(cli.model_id) else "api_frontier_m0")
    base = PROJECT_ROOT
    out = base / "outputs_v2"
    run_benchmark(cli, base / "data/wad_hazard_150.jsonl", out / f"{slug}_wad150.jsonl", workers=args.workers)
    run_benchmark(cli, base / "data/viabench_subset/viabench_eval.jsonl", out / f"{slug}_viabench49.jsonl", workers=args.workers)
    run_benchmark(cli, base / "data/kor_eval_120.jsonl", out / f"{slug}_kor120_en.jsonl", workers=args.workers)


if __name__ == "__main__":
    main()
