"""Compare released and corrected cue scoring on all complete saved predictions."""
from pathlib import Path

import score_revision as scores

RUN = Path(__file__).resolve().parent
BENCHMARKS = {name: scores.read_rows(path) for name, path in scores.SOURCES.items()}


def cue_stats(predicted, truth):
    return {
        "unsupported": int(bool(predicted - truth)),
        "type_hits": len(predicted & truth),
        "any_cue_pred": int(bool(predicted)),
        "any_cue_match": int(bool(predicted and truth)),
    }


def main():
    summaries, changes = [], []
    for source, directory in (("original", scores.ROOT / "outputs_v2"), ("revision", RUN / "outputs")):
        for path in sorted(directory.glob("*.jsonl")):
            ds = scores.benchmark(path)
            if ds is None:
                continue
            truth = BENCHMARKS[ds]
            predictions = scores.read_rows(path)
            if predictions.keys() != truth.keys():
                raise ValueError(f"IDs do not match {ds} in {path}")
            summary = {"version": source, "dataset": ds, "file": path.name, "n": len(truth),
                       "any_cue_truth": 0, "type_labels": 0, "rows_changed": 0,
                       "all_cue_rows_changed": 0}
            for sid, item in predictions.items():
                text = item["prediction"]
                entry = {"version": source, "dataset": ds, "file": path.name, "id": sid}
                if ds == "kor120":
                    labels = {"tactile"} if truth[sid]["has_braille_gt"] else set()
                else:
                    labels = set(truth[sid]["affordance_tags"]) & scores.CUES.keys()
                summary["any_cue_truth"] += bool(labels)
                summary["type_labels"] += len(labels)
                for name, scorer in (("legacy", scores.ev.has_positive_mention_legacy),
                                     ("corrected", scores.ev.has_positive_mention)):
                    all_predicted = {cue for cue, pattern in scores.CUES.items() if scorer(text, pattern)}
                    predicted = all_predicted & {"tactile"} if ds == "kor120" else all_predicted
                    entry[name] = ",".join(sorted(predicted))
                    entry[name + "_both_cues"] = ",".join(sorted(all_predicted))
                    for key, value in cue_stats(predicted, labels).items():
                        field = f"{name}_{key}"
                        summary[field] = summary.get(field, 0) + value
                if entry["legacy"] != entry["corrected"]:
                    summary["rows_changed"] += 1
                if entry["legacy_both_cues"] != entry["corrected_both_cues"]:
                    summary["all_cue_rows_changed"] += 1
                    changes.append(dict(entry, truth=",".join(sorted(labels)), prediction=text))
            for name in ("legacy", "corrected"):
                match = summary[f"{name}_any_cue_match"]
                pred = summary[f"{name}_any_cue_pred"]
                summary[f"{name}_any_cue_precision"] = round(100 * match / max(1, pred), 1)
                summary[f"{name}_any_cue_recall"] = round(100 * match / max(1, summary["any_cue_truth"]), 1)
            summaries.append(summary)
    scores.write_csv(RUN / "negation_scores.csv", summaries)
    scores.write_csv(RUN / "negation_changes.csv", changes)
    print(f"{len(summaries)} complete output files. {len(changes)} changed scene-condition rows.")


if __name__ == "__main__":
    main()
