"""Audit evidence changes with frozen interventions, then join annotations for candidate diagnostics."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from eva.pairing import select_top_k_scene
from interventions import prepare

DATASETS = {
    "wad_150": ROOT / "data/wad_hazard_150.jsonl",
    "viabench_49": ROOT / "data/viabench_subset/viabench_eval.jsonl",
    "kor_120": ROOT / "data/kor_eval_120.jsonl",
}


def selection_change(first, second):
    if set(first) != set(second):
        return "membership"
    if first != second:
        return "order_only"
    return "unchanged"


def annotations(row, dataset):
    if dataset == "kor_120":
        # KOR has no independent handrail presence annotations.
        return {"tactile_paving": bool(row["has_braille_gt"])}
    tags = set(row["affordance_tags"])
    return {"handrail": "handrail" in tags, "tactile_paving": "tactile" in tags}


def main():
    evidence_rows = []
    metric_rows = []
    for dataset, gt_file in DATASETS.items():
        gt = {r["id"]: r for r in map(json.loads, gt_file.read_text().splitlines())}
        scenes = HERE / "cache" / dataset / "scenes"
        if {p.stem for p in scenes.glob("*.json")} != set(gt):
            raise ValueError(f"Incomplete corrected cache for {dataset}")
        counts = Counter()
        for sid in gt:
            scene = json.loads((scenes / f"{sid}.json").read_text())
            full = select_top_k_scene(scene, 2, 0)
            coarse, _, _ = prepare("coarse_cues", scene, {}, dataset)
            nearest, _, _ = prepare("nearest_hazards", scene, {}, dataset)
            full_hazards = [h["det_index"] for h in full["selected_hazards"]]
            nearest_order = [h["det_index"] for h in nearest["selected_hazards"]]
            no_gate, _, _ = prepare("no_path_gate", scene, {}, dataset)
            no_gate_order = [h["det_index"] for h in no_gate["selected_hazards"]]
            labels = annotations(gt[sid], dataset)
            row = {"dataset": dataset, "id": sid, "nearest_change": selection_change(full_hazards, nearest_order),
                   "no_gate_change": selection_change(full_hazards, no_gate_order),
                   "no_gate_hazards": no_gate_order,
                   "full_hazards": full_hazards, "nearest_hazards": nearest_order,
                   "cue_labels": labels}
            for name, paired in (("full", full), ("coarse", coarse)):
                cues = paired["selected_affordances"]
                kinds = {cue["type"] for cue in cues}
                row[name + "_cues"] = [{k:cue[k] for k in ("type","steps","clock_dir","box_xyxy")} for cue in cues]
                for kind, positive in labels.items():
                    hit = kind in kinds
                    outcome = ("tp" if hit else "fn") if positive else ("fp" if hit else "tn")
                    counts[name, kind, outcome] += 1
            evidence_rows.append(row)
        for kind in annotations(next(iter(gt.values())), dataset):
            for name in ("full","coarse"):
                values = {k:counts[name, kind, k] for k in ("tp","fp","fn","tn")}
                assert sum(values.values()) == len(gt)
                metric_rows.append({"dataset": dataset, "cue": kind, "input": name, **values})
    (HERE/"intervention_evidence.jsonl").write_text("".join(json.dumps(row)+"\n" for row in evidence_rows))
    with (HERE/"candidate_exposure.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(metric_rows[0]))
        w.writeheader()
        w.writerows(metric_rows)


if __name__ == "__main__":
    main()
