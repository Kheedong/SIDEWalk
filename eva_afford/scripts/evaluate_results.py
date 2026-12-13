#!/usr/bin/env python3
"""
[v1 / legacy] 전체 실험(WAD-150 주 Ablation, Top-K, 동적 λ, KOR-120 픽셀 GT, VIABench-49) 통합 정량 평가 및 마크다운 리포트 생성기.
v1 결과(``outputs/``)용이다. v2 결과 평가는 ``evaluate_v2_all.py`` 를 사용한다.
"""
import glob
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import PROJECT_ROOT  # noqa: E402

STAIRS_PAT = r"(stairs?|staircase|steps?|계단|육교)"
UP_DOWN_PAT = r"(ascending|descending|going up|going down|upward|downward|up the stairs|down the stairs|step up|step down|오르막|내리막|올라|내려)"
BRAILLE_PAT = r"(tactile|braille|blind path|guide block|점자\s*블록|유도\s*블록)"
HANDRAIL_PAT = r"(handrail|railing|guardrail|banister|손잡이|난간)"
DIST_PAT = r"(\d+(\.\d+)?\s*(m|meter|meters|미터|걸음|step|steps))"


def has_pat(text: str, pat: str) -> bool:
    return bool(re.search(pat, text.lower()))


def eval_wad_or_via(jsonl_path: Path) -> dict:
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    n = max(len(rows), 1)
    stair_gt = [r for r in rows if "stairs" in r.get("hazard_tags", [])]
    hr_gt = [r for r in rows if "handrail" in r.get("affordance_tags", [])]
    tac_gt = [r for r in rows if "tactile" in r.get("affordance_tags", [])]
    no_hr_gt = [r for r in rows if "handrail" not in r.get("affordance_tags", [])]
    no_tac_gt = [r for r in rows if "tactile" not in r.get("affordance_tags", [])]

    r1 = sum((r.get("rouge") or {}).get("rouge1", 0.0) for r in rows) / n
    rL = sum((r.get("rouge") or {}).get("rougeL", 0.0) for r in rows) / n
    wc = sum(len(r["prediction"].split()) for r in rows) / n
    lat = sum(r["latency_ms"] for r in rows) / n

    st_rec = 100.0 * sum(has_pat(r["prediction"], STAIRS_PAT) for r in stair_gt) / max(len(stair_gt), 1)
    st_pol = 100.0 * sum(has_pat(r["prediction"], UP_DOWN_PAT) for r in stair_gt) / max(len(stair_gt), 1)
    hr_rec = 100.0 * sum(has_pat(r["prediction"], HANDRAIL_PAT) for r in hr_gt) / max(len(hr_gt), 1)
    tac_rec = 100.0 * sum(has_pat(r["prediction"], BRAILLE_PAT) for r in tac_gt) / max(len(tac_gt), 1) if tac_gt else None
    hr_hal = 100.0 * sum(has_pat(r["prediction"], HANDRAIL_PAT) for r in no_hr_gt) / max(len(no_hr_gt), 1)
    tac_hal = 100.0 * sum(has_pat(r["prediction"], BRAILLE_PAT) for r in no_tac_gt) / max(len(no_tac_gt), 1)
    comb_ahr = 100.0 * sum(
        (has_pat(r["prediction"], HANDRAIL_PAT) and "handrail" not in r.get("affordance_tags", []))
        or (has_pat(r["prediction"], BRAILLE_PAT) and "tactile" not in r.get("affordance_tags", []))
        for r in rows
    ) / n

    return {
        "file": jsonl_path.name,
        "mode": rows[0].get("mode", "M0"),
        "top_k": str(rows[0].get("top_k", "-")),
        "dyn_lambda": rows[0].get("dyn_lambda", 0.0),
        "n": len(rows),
        "words": round(wc, 1),
        "latency_ms": round(lat, 1),
        "rouge1": round(r1, 4),
        "rougeL": round(rL, 4),
        "stairs_rec": round(st_rec, 1),
        "stairs_pol": round(st_pol, 1),
        "hr_rec": round(hr_rec, 1),
        "tac_rec": round(tac_rec, 1) if tac_rec is not None else None,
        "hr_ahr": round(hr_hal, 1),
        "tac_ahr": round(tac_hal, 1),
        "overall_ahr": round(comb_ahr, 1),
        "dist_pct": round(100.0 * sum(has_pat(r["prediction"], DIST_PAT) for r in rows) / n, 1),
    }


def eval_kor(jsonl_path: Path, gt_map: dict[str, dict]) -> dict:
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    n = max(len(rows), 1)
    stairs_pos = [r for r in rows if gt_map[r["id"]]["has_stairs_gt"]]
    stairs_neg = [r for r in rows if not gt_map[r["id"]]["has_stairs_gt"]]
    braille_pos = [r for r in rows if gt_map[r["id"]]["has_braille_gt"]]
    braille_neg = [r for r in rows if not gt_map[r["id"]]["has_braille_gt"]]
    strict_neg = [r for r in rows if gt_map[r["id"]]["primary_category"] == "kor_negative_no_afford"]

    return {
        "file": jsonl_path.name,
        "mode": rows[0].get("mode", "M0"),
        "lang": rows[0].get("lang", "en"),
        "n": len(rows),
        "words": round(sum(len(r["prediction"].split()) for r in rows) / n, 1),
        "stairs_rec": round(100.0 * sum(has_pat(r["prediction"], STAIRS_PAT) for r in stairs_pos) / max(len(stairs_pos), 1), 1),
        "stairs_pol": round(100.0 * sum(has_pat(r["prediction"], UP_DOWN_PAT) for r in stairs_pos) / max(len(stairs_pos), 1), 1),
        "stairs_fp": round(100.0 * sum(has_pat(r["prediction"], STAIRS_PAT) for r in stairs_neg) / max(len(stairs_neg), 1), 1),
        "braille_rec": round(100.0 * sum(has_pat(r["prediction"], BRAILLE_PAT) for r in braille_pos) / max(len(braille_pos), 1), 1),
        "braille_ahr": round(100.0 * sum(has_pat(r["prediction"], BRAILLE_PAT) for r in braille_neg) / max(len(braille_neg), 1), 1),
        "strict_neg_ahr": round(
            100.0 * sum(has_pat(r["prediction"], BRAILLE_PAT) or has_pat(r["prediction"], HANDRAIL_PAT) for r in strict_neg)
            / max(len(strict_neg), 1),
            1,
        ),
        "dist_pct": round(100.0 * sum(has_pat(r["prediction"], DIST_PAT) for r in rows) / n, 1),
    }


def main():
    base = PROJECT_ROOT
    out_dir = base / "outputs"
    gt_kor = {json.loads(l)["id"]: json.loads(l) for l in open(base / "data/kor_eval_120.jsonl", encoding="utf-8") if l.strip()}

    wad_res = [eval_wad_or_via(Path(p)) for p in sorted(glob.glob(str(out_dir / "*wad150.jsonl")))]
    via_res = [eval_wad_or_via(Path(p)) for p in sorted(glob.glob(str(out_dir / "*viabench49.jsonl")))]
    kor_res = [eval_kor(Path(p), gt_kor) for p in sorted(glob.glob(str(out_dir / "*kor120*.jsonl")))]

    report = {"wad_150": wad_res, "viabench_49": via_res, "kor_120": kor_res}
    (out_dir / "unified_metrics_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
