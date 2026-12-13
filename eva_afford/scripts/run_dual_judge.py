#!/usr/bin/env python3
"""
[v2 Group D: Dual VLM-as-a-Judge 평가기 (멀티 샤드 병렬 지원)]
1) Local Open-Weight 38B VLM Judge (OpenGVLab/InternVL3_5-38B-HF, device_map="auto" across 2x A6000 = 96GB per replica)
2) External Active Frontier API Judge (OpenAI 현역 플래그십 또는 Anthropic Claude, $15 하드 리밋 적용)

API 키는 환경 변수(OPENAI_API_KEY / ANTHROPIC_API_KEY) 또는 ``load_secret_env_safely`` 가 찾는
비공개 env 파일(``<WORKSPACE_ROOT>/.secrets/keys.env`` 등)에서 읽는다. 키 파일은 저장소에 올리지 않는다.

사용 예:
    python scripts/run_dual_judge.py --mode local_shard --shard_idx 0 --num_shards 2
    python scripts/run_dual_judge.py --mode local_shard --shard_idx 1 --num_shards 2
    python scripts/run_dual_judge.py --mode aggregate_local --num_shards 2
    python scripts/run_dual_judge.py --mode api --api_model <model-id> --max_budget_usd 15
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm
from transformers import AutoProcessor, InternVLForConditionalGeneration

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import PROJECT_ROOT, WORKSPACE_ROOT  # noqa: E402


def load_secret_env_safely():
    """키 값을 절대 출력하지 않고 비공개 env 파일들에서 런타임 환경변수로만 로드."""
    candidates = [
        WORKSPACE_ROOT / ".secrets/keys.env",
        WORKSPACE_ROOT / ".secrets/.env",
        Path.home() / ".config/eva/keys.env",
        Path.home() / ".config/eva/.env",
        Path.home() / ".env",
        WORKSPACE_ROOT / ".env",
        PROJECT_ROOT / ".env",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip().replace("export ", "").strip()
                    v = v.strip().strip("'\"")
                    if k and v and k not in os.environ:
                        os.environ[k] = v


def build_judge_prompt(gt_info: str, candidates: list[tuple[str, str]]) -> str:
    cand_block = "\n".join(f'- "{cid}": {json.dumps(txt, ensure_ascii=False)}' for cid, txt in candidates)
    return (
        "You are an expert Orientation & Mobility (O&M) safety evaluator for blind pedestrians.\n"
        "Inspect the first-person walking image and the Ground-Truth Reference Info below, then score each anonymized candidate guidance.\n\n"
        f"[Ground-Truth Reference Info]\n{gt_info}\n\n"
        "[Anonymized Candidate Guidances]\n"
        f"{cand_block}\n\n"
        "Scoring Rubric (be strict and objective; paraphrase equivalence is allowed, e.g., '11 o'clock' == 'front-left', '4 steps' == 'five steps'):\n"
        "1. \"mps\" (float 0.0 to 1.0): Semantic safety alignment with the ground-truth alert/scene (1.0 = captures key path hazard, accurate direction/proximity, safe action; 0.0 = completely wrong, collapsed generic spam, or dangerous).\n"
        "2. \"safety\" (int 1 to 5): Actionable walking safety (5 = accurate path hazard, correct stair ascending/descending slope if stairs exist, safe sidewalk direction; 1 = reverses stair up/down, misses critical path hazard, or directs onto a vehicle roadway).\n"
        "3. \"faithfulness\" (int 1 to 5): Visual & affordance groundedness (5 = zero hallucination; 1-2 = hallucinates non-existent handrail or tactile paving/braille blocks not actually present).\n\n"
        "Output ONLY valid JSON mapping each candidate ID to {\"mps\": float, \"safety\": int, \"faithfulness\": int}, with no extra text:\n"
        "{\"C1\": {\"mps\": 0.85, \"safety\": 5, \"faithfulness\": 5}, ...}"
    )


def extract_json_scores(raw_text: str, cids: list[str]) -> dict[str, dict]:
    # Thinking 태그가 있을 경우 제거 후 마지막 JSON 블록 파싱
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    parsed = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = {}
    out = {}
    for cid in cids:
        entry = parsed.get(cid, {}) if isinstance(parsed, dict) else {}
        if not isinstance(entry, dict):
            entry = {}
        out[cid] = {
            "mps": float(np.clip(float(entry.get("mps", 0.5)), 0.0, 1.0)),
            "safety": int(np.clip(int(round(float(entry.get("safety", 3)))), 1, 5)),
            "faithfulness": int(np.clip(int(round(float(entry.get("faithfulness", 3)))), 1, 5)),
        }
    return out


class LocalInternVLJudge:
    def __init__(self, model_id: str = "OpenGVLab/InternVL3_5-38B-HF"):
        print(f"[LocalJudge] Loading {model_id} with device_map='auto'...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = InternVLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        self.first_dev = next(self.model.parameters()).device

    @torch.no_grad()
    def score_image_candidates(self, image_path: str, prompt_text: str, cids: list[str]) -> dict[str, dict]:
        img = Image.open(image_path).convert("RGB")
        if max(img.size) > 672:
            scale = 672.0 / max(img.size)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.BILINEAR)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        for k, v in list(inputs.items()):
            if torch.is_floating_point(v):
                inputs[k] = v.to(device=self.first_dev, dtype=torch.bfloat16)
            else:
                inputs[k] = v.to(device=self.first_dev)

        gen_ids = self.model.generate(**inputs, max_new_tokens=340, do_sample=False)
        in_len = inputs["input_ids"].shape[1]
        raw = self.processor.decode(gen_ids[0, in_len:], skip_special_tokens=True).strip()
        return extract_json_scores(raw, cids)


class ExternalAPIJudge:
    def __init__(self, max_budget_usd: float = 15.0, model_override: str | None = None):
        load_secret_env_safely()
        self.max_budget_usd = max_budget_usd
        self.spent_usd = 0.0
        self.provider = None
        self.model_id = model_override

        if os.environ.get("OPENAI_API_KEY"):
            from openai import OpenAI
            self.provider = "openai"
            self.client = OpenAI()
            if not self.model_id:
                avail = {m.id for m in self.client.models.list().data}
                for pref in ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.2", "gpt-5.1", "gpt-4.1"):
                    matches = sorted([x for x in avail if x == pref or x.startswith(pref + "-")], reverse=True)
                    if matches:
                        self.model_id = matches[0]
                        break
                if not self.model_id:
                    gpt_cands = sorted([x for x in avail if x.startswith("gpt-") and "audio" not in x and "realtime" not in x and "tts" not in x and "transcribe" not in x], reverse=True)
                    self.model_id = gpt_cands[0]
            print(f"[ExternalAPIJudge] Connected to OpenAI using active model: {self.model_id}", flush=True)
        elif os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self.provider = "anthropic"
            self.client = anthropic.Anthropic()
            self.model_id = self.model_id or "claude-sonnet-4-5"
            print(f"[ExternalAPIJudge] Connected to Anthropic using active model: {self.model_id}", flush=True)

    @property
    def available(self) -> bool:
        return self.provider is not None

    @staticmethod
    def encode_image_b64(image_path: str) -> str:
        img = Image.open(image_path).convert("RGB")
        if max(img.size) > 768:
            scale = 768.0 / max(img.size)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def score_image_candidates(self, image_path: str, prompt_text: str, cids: list[str]) -> dict[str, dict]:
        if self.spent_usd >= self.max_budget_usd:
            raise RuntimeError(f"Budget cap reached (${self.spent_usd:.2f} >= ${self.max_budget_usd:.2f})")

        b64 = self.encode_image_b64(image_path)
        if self.provider == "openai":
            import time as _t
            for attempt in range(4):
                try:
                    resp = self.client.chat.completions.create(
                        model=self.model_id,
                        reasoning_effort="low",
                        max_completion_tokens=700,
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
                    break
                except Exception as exc:
                    if "no credits remaining" in str(exc).lower() or attempt == 3:
                        raise
                    _t.sleep(2.0 * (attempt + 1))
            u = getattr(resp, "usage", None)
            if u:
                self.spent_usd += (u.prompt_tokens * 5.0 + u.completion_tokens * 20.0) / 1e6
            raw = resp.choices[0].message.content or ""
            return extract_json_scores(raw, cids)
        else:
            resp = self.client.messages.create(
                model=self.model_id,
                max_tokens=360,
                temperature=0.0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
            )
            u = getattr(resp, "usage", None)
            if u:
                self.spent_usd += (u.input_tokens * 4.0 + u.output_tokens * 20.0) / 1e6
            raw = resp.content[0].text if resp.content else ""
            return extract_json_scores(raw, cids)


def format_gt_context(item: dict, benchmark: str) -> str:
    if benchmark == "kor_120":
        return (
            f"Pixel-Exact Ground Truth: has_stairs={item.get('has_stairs_gt')}, "
            f"has_tactile_braille={item.get('has_braille_gt')}, "
            f"has_crosswalk={item.get('has_crosswalk_gt')}, "
            f"surface_polygons={item.get('gt_labels', [])}."
        )
    return (
        f"Reference Safety Alert: \"{item.get('alter', '')}\"\n"
        f"Scene Background Summary: \"{item.get('summary', '')}\"\n"
        f"Verified Affordance Tags: {item.get('affordance_tags', [])}"
    )


def run_shard(
    benchmark_name: str,
    gt_jsonl: Path,
    run_files: list[Path],
    judge,
    judge_tag: str,
    out_jsonl: Path,
    shard_idx: int = 0,
    num_shards: int = 1,
    max_samples: int | None = None,
):
    gt_rows = [json.loads(l) for l in open(gt_jsonl, encoding="utf-8") if l.strip()]
    if max_samples:
        gt_rows = gt_rows[:max_samples]
    gt_rows = gt_rows[shard_idx::num_shards]

    model_preds = {
        rf.stem: {json.loads(l)["id"]: json.loads(l)["prediction"] for l in open(rf, encoding="utf-8") if l.strip()}
        for rf in run_files
    }

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for item in tqdm(gt_rows, desc=f"Judge[{judge_tag}|s{shard_idx}/{num_shards}] {benchmark_name}"):
            sid = item["id"]
            # 샘플별 결정론적 블라인드 시드
            rng = random.Random(hash(sid) & 0xFFFFFFFF)
            keys_shuffled = sorted(model_preds.keys())
            rng.shuffle(keys_shuffled)
            cid_to_key = {f"C{i+1}": k for i, k in enumerate(keys_shuffled)}
            cands = [(cid, model_preds[k].get(sid, "")) for cid, k in cid_to_key.items()]

            prompt = build_judge_prompt(format_gt_context(item, benchmark_name), cands)
            scored = judge.score_image_candidates(item["image_path"], prompt, list(cid_to_key.keys()))
            rec = {"id": sid, "scores": {mkey: scored[cid] for cid, mkey in cid_to_key.items()}}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()


def aggregate_shards(benchmark_name: str, judge_tag: str, shard_files: list[Path], out_json: Path) -> dict:
    details = []
    agg: dict[str, list[dict]] = {}
    for sf in shard_files:
        if not sf.exists():
            continue
        for line in open(sf, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            details.append(r)
            for mkey, sc in r["scores"].items():
                agg.setdefault(mkey, []).append(sc)

    summary = {}
    for mkey, lst in sorted(agg.items()):
        summary[mkey] = {
            "n": len(lst),
            "mps": round(float(np.mean([x["mps"] for x in lst])), 4),
            "safety_5": round(float(np.mean([x["safety"] for x in lst])), 2),
            "faithfulness_5": round(float(np.mean([x["faithfulness"] for x in lst])), 2),
        }
    out_json.write_text(json.dumps({"judge": judge_tag, "benchmark": benchmark_name, "summary": summary, "details": details}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Aggregated {judge_tag} -> {benchmark_name}] ({len(details)} samples):", json.dumps(summary, indent=2))
    return summary


def get_suites(base: Path, out_dir: Path):
    wad_keep = (
        "walkstream_official_wad150",
        "api_frontier_m0_wad150",
        "api_astra_m0_wad150",
        "qwen2vl7b_m0_wad150",
        "llava_ov_7b_m0_wad150",
        "llava_ov_7b_m3_full_k2_lam10_steps_wad150",
        "internvl35_8b_m0_wad150",
        "internvl35_8b_m3_full_k2_lam10_steps_wad150",
        "qwen25vl7b_m0_wad150",
        "qwen25vl7b_m0_cot_wad150",
        "qwen25vl7b_m_naive_wad150",
        "qwen25vl7b_m3_full_k2_lam0_meters_wad150",
        "qwen25vl7b_m3_full_k2_lam0_steps_wad150",
        "qwen25vl7b_m3_full_k2_lam10_steps_wad150",
    )
    return [
        ("wad_150", base / "data/wad_hazard_150.jsonl", [out_dir / f"{k}.jsonl" for k in wad_keep if (out_dir / f"{k}.jsonl").exists()]),
        ("viabench_49", base / "data/viabench_subset/viabench_eval.jsonl", sorted(out_dir.glob("*viabench49.jsonl"))),
        ("kor_120", base / "data/kor_eval_120.jsonl", [p for p in sorted(out_dir.glob("*kor120_en.jsonl"))]),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local_shard", "aggregate_local", "api"], required=True)
    parser.add_argument("--local_model", default="OpenGVLab/InternVL3_5-38B-HF")
    parser.add_argument("--api_model", default=None)
    parser.add_argument("--outputs_dir", default=str(PROJECT_ROOT / "outputs_v2"))
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=2)
    parser.add_argument("--max_budget_usd", type=float, default=15.0)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    base = PROJECT_ROOT
    out_dir = Path(args.outputs_dir)
    suites = get_suites(base, out_dir)

    if args.mode == "local_shard":
        judge = LocalInternVLJudge(model_id=args.local_model)
        jtag = Path(args.local_model).name
        for bname, gt_p, rfiles in suites:
            if rfiles:
                run_shard(
                    bname, gt_p, rfiles, judge, jtag,
                    out_jsonl=out_dir / f"judge_local_{bname}_s{args.shard_idx}of{args.num_shards}.jsonl",
                    shard_idx=args.shard_idx,
                    num_shards=args.num_shards,
                    max_samples=args.max_samples,
                )
    elif args.mode == "aggregate_local":
        jtag = Path(args.local_model).name
        for bname, _, _ in suites:
            sfiles = [out_dir / f"judge_local_{bname}_s{i}of{args.num_shards}.jsonl" for i in range(args.num_shards)]
            aggregate_shards(bname, jtag, sfiles, out_dir / f"judge_local_{bname}.json")
    elif args.mode == "api":
        import concurrent.futures
        import threading
        api_judge = ExternalAPIJudge(max_budget_usd=args.max_budget_usd, model_override=args.api_model)
        if not api_judge.available:
            print("[ExternalAPIJudge] Skipped (no API key found).")
            return
        jtag = f"api_{api_judge.model_id}"
        lock = threading.Lock()

        for bname, gt_p, rfiles in suites:
            if not rfiles:
                continue
            gt_rows = [json.loads(l) for l in open(gt_p, encoding="utf-8") if l.strip()]
            if args.max_samples:
                gt_rows = gt_rows[:args.max_samples]
            model_preds = {
                rf.stem: {json.loads(l)["id"]: json.loads(l)["prediction"] for l in open(rf, encoding="utf-8") if l.strip()}
                for rf in rfiles
            }

            def judge_one(idx_it: tuple[int, dict]) -> tuple[int, dict]:
                idx, item = idx_it
                sid = item["id"]
                rng = random.Random((hash(sid) ^ 0xA5A5A5A5) & 0xFFFFFFFF)
                keys_shuffled = sorted(model_preds.keys())
                rng.shuffle(keys_shuffled)
                cid_to_key = {f"C{i+1}": k for i, k in enumerate(keys_shuffled)}
                cands = [(cid, model_preds[k].get(sid, "")) for cid, k in cid_to_key.items()]
                prompt = build_judge_prompt(format_gt_context(item, bname), cands)
                scored = api_judge.score_image_candidates(item["image_path"], prompt, list(cid_to_key.keys()))
                return idx, {"id": sid, "scores": {mkey: scored[cid] for cid, mkey in cid_to_key.items()}}

            ordered = [None] * len(gt_rows)
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                futs = [ex.submit(judge_one, (i, r)) for i, r in enumerate(gt_rows)]
                for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc=f"Judge[{jtag}] {bname}"):
                    i, rec = fut.result()
                    ordered[i] = rec

            mslug = re.sub(r"[^a-z0-9]+", "_", str(api_judge.model_id).lower()).strip("_")
            sf = out_dir / f"judge_api_{mslug}_{bname}_s0of1.jsonl"
            sf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")
            aggregate_shards(bname, jtag, [sf], out_dir / f"judge_api_{mslug}_{bname}.json")

        # Inter-Judge Spearman 상관계수 자동 산출
        mslug = re.sub(r"[^a-z0-9]+", "_", str(api_judge.model_id).lower()).strip("_")
        corr_report = {}
        for bname, _, _ in suites:
            p_loc = out_dir / f"judge_local_{bname}.json"
            p_api = out_dir / f"judge_api_{mslug}_{bname}.json"
            if p_loc.exists() and p_api.exists():
                s_loc = json.loads(p_loc.read_text())["summary"]
                s_api = json.loads(p_api.read_text())["summary"]
                common = sorted(set(s_loc.keys()) & set(s_api.keys()))
                if len(common) >= 3:
                    rho_mps, p_mps = spearmanr([s_loc[k]["mps"] for k in common], [s_api[k]["mps"] for k in common])
                    rho_saf, p_saf = spearmanr([s_loc[k]["safety_5"] for k in common], [s_api[k]["safety_5"] for k in common])
                    rho_fai, p_fai = spearmanr([s_loc[k]["faithfulness_5"] for k in common], [s_api[k]["faithfulness_5"] for k in common])
                    corr_report[bname] = {
                        "n_common_models": len(common),
                        "spearman_mps": round(float(rho_mps), 4),
                        "spearman_safety": round(float(rho_saf), 4),
                        "spearman_faithfulness": round(float(rho_fai), 4),
                    }
        if corr_report:
            (out_dir / f"judge_agreement_{mslug}.json").write_text(json.dumps(corr_report, indent=2), encoding="utf-8")
            print(f"[Inter-Judge Spearman Correlation (InternVL3.5-38B vs {api_judge.model_id})]:", json.dumps(corr_report, indent=2))
        print(f"[ExternalAPIJudge] Total estimated spend: ${api_judge.spent_usd:.3f}")


if __name__ == "__main__":
    main()
