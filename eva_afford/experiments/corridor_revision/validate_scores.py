"""Cross-check legacy score recovery and the scope of the corrected cue matcher."""
import csv
import json
from collections import Counter
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
VIDEO = ("path_hazard_f1", "true_stair_pol_acc", "stair_f1", "overall_ahr", "hr_rec", "hr_ahr",
         "tac_ahr", "aff_prec", "aff_rec", "aff_f1", "dyn_hazard_rec", "rougeL")
KOR = ("stair_f1", "braille_rec", "braille_ahr", "strict_neg_ahr", "roadway_misdir_rate")
INVARIANTS = ("n", "hazard_tp","hazard_fp","hazard_fn","path_hazard_f1","stair_f1","true_stair_pol_acc",
              "road_errors","dyn_hazard_rec","reference_only_hazard_f1","supported_extra_mentions")


def read(name):
    with (RUN / name).open() as stream:
        return {(r["version"],r["file"]):r for r in csv.DictReader(stream)}


def main():
    new = read("metrics.csv")
    old = read("legacy_metrics.csv")
    assert old.keys() == new.keys()
    original = json.loads((ROOT / "outputs_v2/v2_unified_all_metrics.json").read_text())
    original = {r["file"]:r for rows in original.values() for r in rows}
    baseline_names = {name for ver,name in old if ver=="original"}
    assert baseline_names == original.keys()
    recovered = 0
    checked = 0
    changes = Counter()
    for key, row in old.items():
        if row["version"] == "original":
            other = original[row["file"]]
            for col in (KOR if row["dataset"]=="kor120" else VIDEO):
                assert float(row[col])==other[col], (row["file"],col,row[col],other[col])
                recovered += 1
        for col in INVARIANTS:
            if row[col]:
                assert row[col]==new[key][col], (key,col)
                checked += 1
        if any(row[f]!=new[key][f] for f in ("cue_type_hits","unsupported_scenes")):
            changes[row["dataset"]]+=1
    report = dict(matching_legacy_output_files=len(baseline_names),matching_legacy_metric_cells=recovered,
                  before_after_configurations=len(new),unchanged_noncue_cells=checked,
                  configurations_with_changed_headline_cue_count=dict(changes))
    (RUN / "score_validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
