#!/usr/bin/env python3
"""
[v2 병렬 배치 오케스트레이터]
GPU 4, 5, 6, 7번에 각 2개씩 총 8개 동시 실행 슬롯을 운용하여:
- Stage A: 이미 로컬 캐시된 Qwen2.5-VL-7B & WalkStream 전체 실험(21개 잡) 즉시 병렬 실행
  (동시에 백그라운드 스레드에서 InternVL3.5-8B, LLaVA-OneVision-7B, Qwen2-VL-7B 가중치 고속 사전 다운로드)
- Stage B: 다종 SOTA 백본(InternVL3.5-8B, LLaVA-OneVision-7B, Qwen2-VL-7B) M0 & +Ours Plug-and-Play 실험(15개 잡) 병렬 실행

각 잡은 ``run_v2_vlm.py`` 를 별도 프로세스로 실행하며, 결과 행 수가 기대치 이상인 잡은 건너뛴다(재시작 가능).
환경 변수:
- ``EVA_PYTHON``     : 잡 실행에 쓸 파이썬 (기본값: 현재 인터프리터)
- ``EVA_GPUS``       : 쉼표로 구분한 GPU 번호. GPU 마다 2개 슬롯을 연다 (기본값: 4,5,6,7)
- ``WALKSTREAM_CKPT``: WalkStream GRPO 체크포인트 경로
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import PROJECT_ROOT, WORKSPACE_ROOT  # noqa: E402

PY = os.environ.get("EVA_PYTHON", sys.executable)
BASE = PROJECT_ROOT
OUT = BASE / "outputs_v2"
FIG = BASE / "figures_v2"
WALKSTREAM_CKPT = os.environ.get("WALKSTREAM_CKPT", str(WORKSPACE_ROOT / "walkvlm/WalkStream/src/checkpoint"))

DS_WAD = (str(BASE / "data/wad_hazard_150.jsonl"), str(BASE / "cache_v2/wad_150"), 150)
DS_VIA = (str(BASE / "data/viabench_subset/viabench_eval.jsonl"), str(BASE / "cache_v2/viabench_49"), 49)
DS_KOR = (str(BASE / "data/kor_eval_120.jsonl"), str(BASE / "cache_v2/kor_120"), 120)

# 4 GPUs x 2 slots per GPU = 8 concurrent VLM workers (~34GB / 48GB per A6000)
GPU_SLOTS = os.environ.get("EVA_GPUS", "4,5,6,7").split(",") * 2


def is_done(out_file: Path, expected_n: int) -> bool:
    if not out_file.exists():
        return False
    try:
        n = sum(1 for l in open(out_file, encoding="utf-8") if l.strip())
        return n >= expected_n
    except Exception:
        return False


def build_job(
    name: str,
    model: str,
    model_tag: str,
    ds_tuple: tuple[str, str, int],
    mode: str,
    top_k: str = "2",
    dyn_lambda: float = 0.0,
    dist_unit: str = "steps",
    lang: str = "en",
    som_dir: str | None = None,
) -> dict:
    ds_path, cache_dir, exp_n = ds_tuple
    out_file = OUT / f"{name}.jsonl"
    cmd = [
        PY, str(BASE / "scripts/run_v2_vlm.py"),
        "--model", model,
        "--model_tag", model_tag,
        "--dataset", ds_path,
        "--cache_dir", cache_dir,
        "--output", str(out_file),
        "--mode", mode,
        "--top_k", top_k,
        "--dyn_lambda", str(dyn_lambda),
        "--dist_unit", dist_unit,
        "--lang", lang,
        "--device", "cuda:0",
    ]
    if som_dir:
        cmd.extend(["--som_save_dir", som_dir])
    return {"name": name, "cmd": cmd, "out_file": out_file, "expected_n": exp_n}


def run_pool(jobs: list[dict], stage_label: str):
    OUT.mkdir(parents=True, exist_ok=True)
    LOG_DIR = OUT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    pending = [j for j in jobs if not is_done(j["out_file"], j["expected_n"])]
    print(f"[{stage_label}] {len(pending)}/{len(jobs)} jobs to run ({len(jobs) - len(pending)} already done).")
    if not pending:
        return

    q: queue.Queue[dict] = queue.Queue()
    for j in pending:
        q.put(j)

    failures = []
    lock = threading.Lock()

    def worker(slot_id: int, gpu_id: str):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            log_p = LOG_DIR / f"{job['name']}.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env["TOKENIZERS_PARALLELISM"] = "false"
            with lock:
                print(f"  -> [START slot={slot_id} GPU={gpu_id}] {job['name']}", flush=True)
            with open(log_p, "w", encoding="utf-8") as lf:
                proc = subprocess.run(job["cmd"], env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            with lock:
                if proc.returncode == 0 and is_done(job["out_file"], job["expected_n"]):
                    print(f"  <- [DONE  slot={slot_id} GPU={gpu_id} {dt:.1f}s] {job['name']}", flush=True)
                else:
                    print(f"  !! [FAIL  slot={slot_id} GPU={gpu_id} rc={proc.returncode}] {job['name']} (see {log_p})", flush=True)
                    failures.append(job["name"])
            q.task_done()

    threads = [threading.Thread(target=worker, args=( idx, gid )) for idx, gid in enumerate(GPU_SLOTS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if failures:
        raise RuntimeError(f"[{stage_label}] Failed jobs: {failures}")


def prefetch_models(repos: list[str]):
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    for r in repos:
        t0 = time.time()
        print(f"[Prefetch] Downloading {r}...", flush=True)
        snapshot_download(repo_id=r)
        print(f"[Prefetch] Ready: {r} ({time.time() - t0:.1f}s)", flush=True)


def main():
    QWEN25 = "Qwen/Qwen2.5-VL-7B-Instruct"
    INTERNVL35 = "OpenGVLab/InternVL3_5-8B-HF"
    LLAVA_OV = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
    QWEN2 = "Qwen/Qwen2-VL-7B-Instruct"

    stage_a_jobs = [
        # 1) WalkStream Official GRPO across ALL 3 benchmarks
        build_job("walkstream_official_wad150", WALKSTREAM_CKPT, "WalkStream-GRPO-2B", DS_WAD, "walkstream_official"),
        build_job("walkstream_official_viabench49", WALKSTREAM_CKPT, "WalkStream-GRPO-2B", DS_VIA, "walkstream_official"),
        build_job("walkstream_official_kor120_en", WALKSTREAM_CKPT, "WalkStream-GRPO-2B", DS_KOR, "walkstream_official"),

        # 2) Qwen2.5-VL-7B Component & Unit Ablations on WAD-150
        build_job("qwen25vl7b_m0_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M0"),
        build_job("qwen25vl7b_m0_cot_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M0_cot"),
        build_job("qwen25vl7b_m_naive_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M_naive"),
        build_job("qwen25vl7b_m1_depth_k2_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M1_depth", "2", 0.0, "steps"),
        build_job("qwen25vl7b_m2_afford_k2_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M2_afford", "2", 0.0, "steps"),
        build_job("qwen25vl7b_m3_som_k2_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_som", "2", 0.0, "steps"),
        build_job("qwen25vl7b_m3_text_k2_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_text", "2", 0.0, "steps"),
        build_job("qwen25vl7b_m3_full_k2_lam0_meters_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_full", "2", 0.0, "meters"),
        build_job("qwen25vl7b_m3_full_k2_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_full", "2", 0.0, "steps", som_dir=str(FIG / "som_wad150")),

        # 3) Top-K & Dynamic Lambda Ablations on WAD-150
        build_job("qwen25vl7b_m3_full_k1_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_full", "1", 0.0, "steps"),
        build_job("qwen25vl7b_m3_full_k3_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_full", "3", 0.0, "steps"),
        build_job("qwen25vl7b_m3_full_kall_lam0_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_full", "all", 0.0, "steps"),
        build_job("qwen25vl7b_m3_full_k2_lam05_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_full", "2", 0.5, "steps"),
        build_job("qwen25vl7b_m3_full_k2_lam10_steps_wad150", QWEN25, "Qwen2.5-VL-7B", DS_WAD, "M3_full", "2", 1.0, "steps"),

        # 4) Qwen2.5-VL-7B on VIABench-49 & KOR-120 (EN + KO)
        build_job("qwen25vl7b_m0_viabench49", QWEN25, "Qwen2.5-VL-7B", DS_VIA, "M0"),
        build_job("qwen25vl7b_m3_full_k2_lam0_steps_viabench49", QWEN25, "Qwen2.5-VL-7B", DS_VIA, "M3_full", "2", 0.0, "steps", som_dir=str(FIG / "som_viabench49")),
        build_job("qwen25vl7b_m3_full_k2_lam05_steps_viabench49", QWEN25, "Qwen2.5-VL-7B", DS_VIA, "M3_full", "2", 0.5, "steps"),
        build_job("qwen25vl7b_m0_kor120_en", QWEN25, "Qwen2.5-VL-7B", DS_KOR, "M0"),
        build_job("qwen25vl7b_m_naive_kor120_en", QWEN25, "Qwen2.5-VL-7B", DS_KOR, "M_naive"),
        build_job("qwen25vl7b_m3_full_k2_lam0_steps_kor120_en", QWEN25, "Qwen2.5-VL-7B", DS_KOR, "M3_full", "2", 0.0, "steps", som_dir=str(FIG / "som_kor120")),
        build_job("qwen25vl7b_m3_full_k2_lam0_steps_kor120_ko", QWEN25, "Qwen2.5-VL-7B", DS_KOR, "M3_full", "2", 0.0, "steps", lang="ko"),
    ]

    stage_b_jobs = [
        # 5) InternVL3.5-8B (Zero-shot M0 vs +Ours Plug-and-Play across ALL 3 benchmarks!)
        build_job("internvl35_8b_m0_wad150", INTERNVL35, "InternVL3.5-8B", DS_WAD, "M0"),
        build_job("internvl35_8b_m3_full_k2_lam10_steps_wad150", INTERNVL35, "InternVL3.5-8B", DS_WAD, "M3_full", "2", 1.0, "steps"),
        build_job("internvl35_8b_m0_viabench49", INTERNVL35, "InternVL3.5-8B", DS_VIA, "M0"),
        build_job("internvl35_8b_m3_full_k2_lam05_steps_viabench49", INTERNVL35, "InternVL3.5-8B", DS_VIA, "M3_full", "2", 0.5, "steps"),
        build_job("internvl35_8b_m0_kor120_en", INTERNVL35, "InternVL3.5-8B", DS_KOR, "M0"),
        build_job("internvl35_8b_m3_full_k2_lam0_steps_kor120_en", INTERNVL35, "InternVL3.5-8B", DS_KOR, "M3_full", "2", 0.0, "steps"),

        # 6) LLaVA-OneVision-7B (Zero-shot M0 vs +Ours Plug-and-Play across ALL 3 benchmarks!)
        build_job("llava_ov_7b_m0_wad150", LLAVA_OV, "LLaVA-OneVision-7B", DS_WAD, "M0"),
        build_job("llava_ov_7b_m3_full_k2_lam10_steps_wad150", LLAVA_OV, "LLaVA-OneVision-7B", DS_WAD, "M3_full", "2", 1.0, "steps"),
        build_job("llava_ov_7b_m0_viabench49", LLAVA_OV, "LLaVA-OneVision-7B", DS_VIA, "M0"),
        build_job("llava_ov_7b_m3_full_k2_lam05_steps_viabench49", LLAVA_OV, "LLaVA-OneVision-7B", DS_VIA, "M3_full", "2", 0.5, "steps"),
        build_job("llava_ov_7b_m0_kor120_en", LLAVA_OV, "LLaVA-OneVision-7B", DS_KOR, "M0"),
        build_job("llava_ov_7b_m3_full_k2_lam0_steps_kor120_en", LLAVA_OV, "LLaVA-OneVision-7B", DS_KOR, "M3_full", "2", 0.0, "steps"),

        # 7) Qwen2-VL-7B (WalkVLM 7B base family M0 across ALL 3 benchmarks!)
        build_job("qwen2vl7b_m0_wad150", QWEN2, "Qwen2-VL-7B", DS_WAD, "M0"),
        build_job("qwen2vl7b_m0_viabench49", QWEN2, "Qwen2-VL-7B", DS_VIA, "M0"),
        build_job("qwen2vl7b_m0_kor120_en", QWEN2, "Qwen2-VL-7B", DS_KOR, "M0"),
    ]

    # 백그라운드로 Stage B 모델 프리페치 병행!
    pf_thread = threading.Thread(target=prefetch_models, args=([INTERNVL35, LLAVA_OV, QWEN2],))
    pf_thread.start()

    run_pool(stage_a_jobs, "Stage-A (Qwen2.5-VL-7B + WalkStream, 24 jobs)")
    pf_thread.join()
    run_pool(stage_b_jobs, "Stage-B (InternVL3.5-8B + LLaVA-OneVision-7B + Qwen2-VL-7B, 15 jobs)")
    print("ALL 39 V2 INFERENCE JOBS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
