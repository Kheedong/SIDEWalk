#!/usr/bin/env python3
"""
[v2] 다중 SOTA 백본(Qwen2.5-VL-7B, InternVL3-8B-hf, LLaVA-OneVision-7B, MiniCPM-V-2.6, WalkStream)
및 전체 Ablation 모드(M0 ~ M3_full, dist_unit=steps/meters, Top-K, dyn_lambda, lang=en/ko) 통합 추론기.

한 번 실행 = (백본 1개) × (모드 1개) × (데이터셋 1개). 결과는 장면당 한 줄 JSONL 이며
``prediction`` (내부 태그 제거본, walkstream_official 모드는 원문 그대로), ``raw_prediction``, ``latency_ms``, ``rouge`` (참조 안내문이 있을 때),
``safe_corridor``, ``abstention_guardrail`` 등을 담는다. 디코딩은 greedy, 기본 최대 80토큰.

사용 예:
    # 사진 단독 (zero-shot)
    python scripts/run_v2_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --mode M0 \\
        --dataset data/wad_hazard_150.jsonl --output outputs_v2/qwen25vl7b_m0_wad150.jsonl
    # 제안 방법 (Full): 지각 캐시 필요
    python scripts/run_v2_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --mode M3_full \\
        --top_k 2 --dyn_lambda 1.0 --dist_unit steps \\
        --dataset data/wad_hazard_150.jsonl --cache_dir cache_v2/wad_150 \\
        --output outputs_v2/qwen25vl7b_m3_full_k2_lam10_steps_wad150.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rouge_score import rouge_scorer
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    InternVLForConditionalGeneration,
    LlavaOnevisionForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)
from qwen_vl_utils import process_vision_info

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.pairing import select_top_k_scene
from eva.prompt_builder import ABLATION_MODES, build_vlm_prompt, clean_prediction_text, use_visual_som
from eva.som_renderer import render_som_overlay

WALKSTREAM_PROMPT = (
    "Given the input image, generate a clear and concise navigation prompt for visually impaired individuals. "
    "The prompt should: 1. Identify key elements in the environment (e.g., obstacles, landmarks, pedestrians, vehicles). "
    "2. Use clear directional terms (e.g., left, right, front, or clock directions like 1 o'clock). "
    "3. Provide specific details about objects (e.g., shape, size, material, distance). "
    "4. Include action suggestions (e.g., avoid, move forward, turn left). "
    "5. Prioritize safety and clarity. Output Prompt:"
)


def load_cached_scene(cache_dir: Path, sid: str) -> tuple[dict, dict[int, np.ndarray]]:
    """``cache_perception.py`` 가 만든 장면 JSON 과 {det_index: bool 마스크} 를 읽는다."""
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


class UnifiedVLMEngine:
    """
    다양한 아키텍처의 VLM을 단일 인터페이스로 추론하는 래퍼.

    ``model_id`` 문자열로 계열을 고른다: "minicpm" → MiniCPM-V, "internvl" → InternVL-HF,
    "llava-onevision" → LLaVA-OneVision, 그 외 → Qwen2-VL / Qwen2.5-VL (config 의 model_type 으로 구분).
    WalkStream 체크포인트(Qwen2-VL 기반)도 로컬 경로로 넘기면 Qwen 경로로 로드된다.
    """

    def __init__(self, model_id: str, device: str = "cuda:0"):
        self.model_id = model_id
        self.device = device
        low = model_id.lower()

        if "minicpm" in low:
            self.family = "minicpm"
            print(f"[UnifiedVLMEngine] Loading MiniCPM-V ({model_id}) on {device}...")
            self.model = AutoModel.from_pretrained(
                model_id,
                trust_remote_code=True,
                attn_implementation="sdpa",
                torch_dtype=torch.bfloat16,
            ).eval().to(device)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self.processor = None
        elif "internvl" in low:
            self.family = "internvl_hf"
            print(f"[UnifiedVLMEngine] Loading InternVL-HF ({model_id}) on {device}...")
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = InternVLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map={"": device},
            ).eval()
        elif "llava-onevision" in low or "llava_onevision" in low:
            self.family = "llava_ov"
            print(f"[UnifiedVLMEngine] Loading LLaVA-OneVision ({model_id}) on {device}...")
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map={"": device},
            ).eval()
        else:
            cfg = AutoConfig.from_pretrained(model_id)
            mtype = getattr(cfg, "model_type", "")
            self.family = "qwen_vl"
            cls = Qwen2_5_VLForConditionalGeneration if "qwen2_5_vl" in mtype else Qwen2VLForConditionalGeneration
            print(f"[UnifiedVLMEngine] Loading {cls.__name__} ({model_id}) on {device}...")
            self.model = cls.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map={"": device},
            ).eval()
            self.processor = AutoProcessor.from_pretrained(
                model_id,
                min_pixels=256 * 28 * 28,
                max_pixels=768 * 28 * 28,
            )

    @torch.no_grad()
    def generate(self, image_path: str, prompt_text: str, max_new_tokens: int = 80) -> tuple[str, float]:
        """영상 1장 + 프롬프트로 greedy 생성. (생성문, 지연 ms) 를 돌려준다. 지연에 모델 로드는 포함하지 않는다."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if self.family == "minicpm":
            img = Image.open(image_path).convert("RGB")
            msgs = [{"role": "user", "content": [img, prompt_text]}]
            out = self.model.chat(
                image=None,
                msgs=msgs,
                tokenizer=self.tokenizer,
                sampling=False,
                max_new_tokens=max_new_tokens,
            )
            pred = str(out).strip()
        elif self.family in ("internvl_hf", "llava_ov"):
            img = Image.open(image_path).convert("RGB")
            # 과도한 해상도로 인한 OOM/지연 방지 (최대 변 896px 리사이즈)
            if max(img.size) > 896:
                scale = 896.0 / max(img.size)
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
            ).to(self.device, dtype=torch.bfloat16 if self.family == "internvl_hf" else None)
            # input_ids/attention_mask는 정수 텐서 유지
            for k, v in list(inputs.items()):
                if torch.is_floating_point(v):
                    inputs[k] = v.to(device=self.device, dtype=torch.bfloat16)
                else:
                    inputs[k] = v.to(device=self.device)
            gen_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            in_len = inputs["input_ids"].shape[1]
            pred = self.processor.decode(gen_ids[0, in_len:], skip_special_tokens=True).strip()
        else:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"file://{image_path}"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            gen_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
            pred = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return pred, latency_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--model_tag", default=None, help="Short human-readable model label in output records")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", default="M3_full", choices=list(ABLATION_MODES) + ["walkstream_official"])
    parser.add_argument("--top_k", default="2")
    parser.add_argument("--dyn_lambda", type=float, default=0.0)
    parser.add_argument("--dist_unit", default="steps", choices=["steps", "meters"])
    parser.add_argument("--lang", default="en", choices=["en", "ko"])
    parser.add_argument("--image_root", default=None)
    parser.add_argument("--som_save_dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    with open(args.dataset, "r", encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    if args.max_samples:
        samples = samples[: args.max_samples]

    engine = UnifiedVLMEngine(args.model, device=args.device)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    mtag = args.model_tag or Path(args.model).name

    results = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for item in tqdm(samples, desc=f"{mtag}:{args.mode}"):
            sid = item["id"]
            orig_img = Path(item["image_path"])
            if not orig_img.is_absolute() and args.image_root:
                orig_img = Path(args.image_root) / orig_img

            if args.mode == "walkstream_official":
                scene_raw, masks, paired = {}, {}, {}
                prompt_text = WALKSTREAM_PROMPT
                feed_img = orig_img
            elif args.mode in ("M0", "M0_cot"):
                scene_raw, masks, paired = {}, {}, {}
                prompt_text = build_vlm_prompt(args.mode, scene_raw, paired, lang=args.lang, dist_unit=args.dist_unit)
                feed_img = orig_img
            else:
                assert cache_dir is not None, "--cache_dir is required for grounded modes"
                scene_raw, masks = load_cached_scene(cache_dir, sid)
                paired = select_top_k_scene(scene_raw, top_k=args.top_k, dyn_lambda=args.dyn_lambda)
                prompt_text = build_vlm_prompt(args.mode, scene_raw, paired, lang=args.lang, dist_unit=args.dist_unit)
                if use_visual_som(args.mode):
                    if args.som_save_dir:
                        Path(args.som_save_dir).mkdir(parents=True, exist_ok=True)
                        som_dst = Path(args.som_save_dir) / f"{sid}_{args.mode}_k{args.top_k}.jpg"
                    else:
                        som_dst = Path(tmp_dir) / f"{sid}.jpg"
                    render_som_overlay(str(orig_img), paired, masks_by_det_index=masks, out_path=som_dst)
                    feed_img = som_dst
                else:
                    feed_img = orig_img

            raw_pred, latency_ms = engine.generate(str(feed_img), prompt_text, max_new_tokens=args.max_new_tokens)
            pred = raw_pred if args.mode == "walkstream_official" else clean_prediction_text(raw_pred)

            ref = item.get("alter", "") or item.get("reference_alter", "") or ""
            r_scores = None
            if ref:
                clean_for_r = clean_prediction_text(pred)
                sc = scorer.score(ref, clean_for_r)
                r_scores = {
                    "rouge1": round(sc["rouge1"].fmeasure, 4),
                    "rouge2": round(sc["rouge2"].fmeasure, 4),
                    "rougeL": round(sc["rougeL"].fmeasure, 4),
                }

            results.append({
                "id": sid,
                "model_tag": mtag,
                "model": args.model,
                "mode": args.mode,
                "top_k": str(args.top_k),
                "dyn_lambda": args.dyn_lambda,
                "dist_unit": args.dist_unit,
                "lang": args.lang,
                "primary_category": item.get("primary_category", ""),
                "hazard_tags": item.get("hazard_tags", []),
                "affordance_tags": item.get("affordance_tags", []),
                "image_path": str(orig_img),
                "reference_alter": ref,
                "prediction": pred,
                "raw_prediction": raw_pred,
                "latency_ms": round(latency_ms, 1),
                "word_count": len(pred.split()),
                "rouge": r_scores,
                "safe_corridor": paired.get("safe_corridor") if paired else None,
                "abstention_guardrail": paired.get("abstention_guardrail") if paired else None,
            })

    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(results)} predictions -> {out_path}")


if __name__ == "__main__":
    main()
