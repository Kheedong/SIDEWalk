"""Score saved predictions. No model inference or external API calls."""
import argparse
import csv
import json
import sys
from pathlib import Path

from rouge_score.rouge_scorer import RougeScorer

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_v2_all as ev

SOURCES = {
    "wad150": ROOT / "data/wad_hazard_150.jsonl",
    "viabench49": ROOT / "data/viabench_subset/viabench_eval.jsonl",
    "kor120": ROOT / "data/kor_eval_120.jsonl",
}
CUES = {"handrail": ev.HANDRAIL_PAT, "tactile": ev.TACTILE_PAT}


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    indexed = {r["id"]: r for r in records}
    if len(indexed) != len(records):
        raise ValueError(f"Duplicate scene ID in {path}")
    return indexed


def write_csv(path, records):
    fields = dict.fromkeys(key for row in records for key in row)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def count_row(ds, truth, output):
    prediction = output["prediction"]
    mentions = {cue for cue, pat in CUES.items() if ev.has_positive_mention(prediction, pat)}
    if ds == "kor120":
        labelled = {"tactile"} if truth["has_braille_gt"] else set()
        mentions &= {"tactile"}
    else:
        labelled = set(truth["affordance_tags"]) & CUES.keys()
    entry = {
        "prediction": prediction, "matched": mentions & labelled,
        "unsupported": bool(mentions - labelled), "labels": labelled, "mentions": mentions,
    }
    if ds != "kor120":
        events = []
        mentioned_hazards = set()
        ignored_extras = 0
        for hazard, pattern in ev.HAZARD_SLOTS.items():
            stairs = hazard == "stairs"
            ref = ev.has_positive_mention(truth["alter"], pattern, stairs)
            pred = ev.has_positive_mention(prediction, pattern, stairs)
            supported = hazard in truth.get("hazard_tags", []) or ev.has_positive_mention(
                truth.get("summary", ""), pattern, stairs
            )
            if pred:
                mentioned_hazards.add(hazard)
            ignored_extras += bool(not ref and pred and supported)
            events.append((int(ref and pred), int(not ref and pred and not supported), int(ref and not pred)))
        entry["hazards"] = tuple(map(sum, zip(*events)))
        entry["mentioned_hazards"] = mentioned_hazards
        entry["ignored_extras"] = ignored_extras
    return entry


def benchmark(path):
    for dataset in SOURCES:
        if path.stem.endswith((f"_{dataset}", f"_{dataset}_en", f"_{dataset}_ko")):
            return dataset
    return None


def paired_counts(ds, base, alt):
    gains = losses = resolved = introduced = text_changes = 0
    for sid, a in base.items():
        b = alt[sid]
        gains += len(b["matched"] - a["matched"])
        losses += len(a["matched"] - b["matched"])
        resolved += a["unsupported"] and not b["unsupported"]
        introduced += b["unsupported"] and not a["unsupported"]
        text_changes += a["prediction"] != b["prediction"]
    return {"n": len(base), "output_text_changed": text_changes, "labelled_hits_gained": gains,
            "labelled_hits_lost": losses, "unsupported_resolved": resolved,
            "unsupported_introduced": introduced}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-only", action="store_true")
    parser.add_argument("--legacy", action="store_true",
                        help="Reconstruct the original cue-negation rule for all available outputs.")
    args = parser.parse_args()
    legacy = args.legacy or args.historical_only
    if legacy:
        ev.has_positive_mention = ev.has_positive_mention_legacy
    gt = {ds: read_rows(path) for ds, path in SOURCES.items()}
    road = ev.build_kor_roadway_gt(SOURCES["kor120"], ROOT.parent / "dataset/korean_pedestrian_dataset")
    assert sum(bool(s) for s in road.values()) == 5
    rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    groups = [("original", ROOT / "outputs_v2")]
    if not args.historical_only:
        groups.append(("revision", RUN / "outputs"))
    metrics = []
    stored = {}
    for version, directory in groups:
        for path in sorted(directory.glob("*.jsonl")):
            ds = benchmark(path)
            if ds is None:
                continue
            predictions = read_rows(path)
            if predictions.keys() != gt[ds].keys():
                raise ValueError(f"Incomplete or mismatched {ds} IDs in {path}")
            by_scene = {sid: count_row(ds, truth, predictions[sid]) for sid, truth in gt[ds].items()}
            stored[version, path.name] = by_scene
            row = {"version": version, "dataset": ds, "file": path.name, "n": len(by_scene),
                   "cue_scoring": "legacy" if legacy else "corrected_negation"}
            if ds == "kor120":
                row.update(ev.evaluate_kor_file(path, gt[ds], road))
                row["tactile_negative_n"] = sum(not truth["has_braille_gt"] for truth in gt[ds].values())
                row["road_errors"] = sum(
                    any(ev.advises_direction(predictions[sid]["prediction"], side) for side in sides)
                    for sid, sides in road.items()
                )
                row["no_cue_n"] = sum(r["primary_category"] == "kor_negative_no_afford" for r in gt[ds].values())
                row["no_cue_errors"] = round(row["strict_neg_ahr"] * row["no_cue_n"] / 100)
            else:
                row.update(ev.evaluate_wad_or_via_file(path, gt[ds], None, rouge))
                row.pop("clip_kw_density")  # Optional neural metric was not evaluated.
                # Recover the original Table 2 P/R even when a different cue type was predicted.
                predicted = sum(bool(r["mentions"]) for r in by_scene.values())
                positive = sum(bool(r["labels"]) for r in by_scene.values())
                both = sum(bool(r["mentions"]) and bool(r["labels"]) for r in by_scene.values())
                row.update(aff_prec=round(100*both/max(predicted, 1), 1),
                           aff_rec=round(100*both/max(positive, 1), 1),
                           aff_f1=round(200*both/max(predicted+positive, 1), 1))
                tp, fp, fn = map(sum, zip(*(r["hazards"] for r in by_scene.values())))
                extras = sum(r["ignored_extras"] for r in by_scene.values())
                row.update(reference_only_hazard_f1=round(200*tp / max(2*tp+fp+extras+fn, 1), 1),
                           supported_extra_mentions=extras,
                           hazards_per_output=round(sum(len(r["mentioned_hazards"]) for r in by_scene.values())/len(by_scene), 2),
                           pedestrian_or_vehicle_mentions=sum(bool(r["mentioned_hazards"] & {"pedestrian","vehicle"})
                                                              for r in by_scene.values()))
                row.update(hazard_tp=tp, hazard_fp=fp, hazard_fn=fn)
                assert round(200*tp / max(2*tp+fp+fn, 1), 1) == row["path_hazard_f1"]
            row["cue_type_hits"] = sum(len(r["matched"]) for r in by_scene.values())
            row["cue_type_labels"] = sum(len(r["labels"]) for r in by_scene.values())
            row["unsupported_scenes"] = sum(r["unsupported"] for r in by_scene.values())
            for cue in CUES:
                if ds != "kor120" or cue == "tactile":
                    row[f"{cue}_hits"] = sum(cue in r["matched"] for r in by_scene.values())
                    row[f"{cue}_labels"] = sum(cue in r["labels"] for r in by_scene.values())
            metrics.append(row)

    pairs = []
    for row in metrics:
        if row["version"] != "revision":
            continue
        ds, name = row["dataset"], row["file"]
        alt = stored["revision", name]
        static_name = f"qwen25vl7b_m3_full_k2_lam0_steps_{ds}" + ("_en" if ds == "kor120" else "") + ".jsonl"
        comparators = []
        if ("original", name) in stored:
            comparators.append(("original", name))
        family = next((model for model in ("qwen25vl7b", "llava_ov_7b", "internvl35_8b")
                       if name.startswith(model + "_")), None)
        suffix = ds + ("_en" if ds == "kor120" else "") + ".jsonl"
        main_lambda = {"wad150": "10", "viabench49": "05", "kor120": "0"}[ds]
        if family and name == f"{family}_m3_full_k2_lam{main_lambda}_steps_{suffix}":
            comparators.append(("original", f"{family}_m0_{suffix}"))
            simple = f"{family}_m_naive_{suffix}"
            simple_source = ("revision", simple) if ("revision", simple) in stored else ("original", simple)
            if simple_source in stored:
                comparators.append(simple_source)
        if name.startswith("qwen25vl7b_") and name != static_name and ("revision", static_name) in stored:
            comparators.append(("revision", static_name))
        for ref in dict.fromkeys(comparators):
            pairs.append({"dataset": ds, "from_version": ref[0], "from_file": ref[1],
                          "to_file": name, **paired_counts(ds, stored[ref], alt)})
    metric_path = "historical_metrics.csv" if args.historical_only else ("legacy_metrics.csv" if legacy else "metrics.csv")
    write_csv(RUN / metric_path, metrics)
    if pairs:
        write_csv(RUN / ("legacy_paired_changes.csv" if legacy else "paired_changes.csv"), pairs)
    print(f"{len(metrics)} configurations, {len(pairs)} paired comparisons")


if __name__ == "__main__":
    main()
