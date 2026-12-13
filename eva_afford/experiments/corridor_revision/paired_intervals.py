"""Descriptive paired Full−List intervals for the two subsets with verified video IDs."""
import csv
import json
import random
import re
from collections import defaultdict

import numpy as np

from make_tables import DATASETS, MODELS, dataset_mode
from score_revision import RUN, ROOT, SOURCES, count_row, read_rows


def video_ids(ds, truth):
    if ds == "wad150":
        groups = {}
        for sid, row in truth.items():
            matches = re.findall(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", row["video"])
            if len(matches) != 1:
                raise ValueError(f"Unrecognized WAD video name {row['video']}")
            groups[sid] = matches[0]
        return groups

    # Reconstruct the seed-42 sample in build_viabench_subset.py. Only include the
    # 49 events in the released manifest and verify their exact tasks and reference text.
    metadata = json.loads((ROOT / "data/viabench_meta/proactive_reminder.json").read_text())
    buckets = [[], [], [], []]
    for video, info in metadata.items():
        for ann in info.get("annotations", []):
            task = ann.get("task", "")
            description = (ann.get("description") or "").strip()
            if task in ("Staircase Up/Down", "Stairs Up/Down"):
                bucket = 0
            elif task == "Active Avoidance" and ("handrail" in description.lower() or "railing" in description.lower()):
                bucket = 1
            elif task == "Blind Path Recognition":
                bucket = 2
            elif task == "Obstacle Alert":
                bucket = 3
            else:
                continue
            buckets[bucket].append((video,task,description))
    rng = random.Random(42)
    chosen = [r for bucket, n in zip(buckets, (20,15,15,15)) for r in rng.sample(bucket, min(n, len(bucket)))]
    groups = {}
    for sid, r in truth.items():
        video, task, text = chosen[int(sid.rsplit("_",1)[1])]
        if (task,text) != (r["viabench_task"],r["alter"]):
            raise ValueError(f"Unmatched event {sid}")
        groups[sid] = video
    return groups


def per_cluster_counts(path, ds, truth, groups):
    predictions = read_rows(path)
    assert predictions.keys() == truth.keys()
    totals = defaultdict(lambda: np.zeros(7, dtype=int))
    for sid, row in truth.items():
        entry = count_row(ds,row,predictions[sid])
        totals[groups[sid]] += (*entry["hazards"], entry["unsupported"], 1, len(entry["matched"]), len(entry["labels"]))
    return np.asarray([totals[g] for g in sorted(totals)])


def scores(counts):
    tp, fp, fn, errors, n, hits, labels = counts.T
    return np.stack([200*tp/(2*tp+fp+fn), 100*errors/n, 100*hits/labels],axis=-1)


def main():
    n_repeats = 10000
    seed = 20261211
    records = []
    for ds in DATASETS[:2]:
        truth = read_rows(SOURCES[ds])
        groups = video_ids(ds, truth)
        m = len(set(groups.values()))
        assert m == {"wad150":100, "viabench49":39}[ds]
        idxs = np.random.default_rng(seed).integers(0,m,size=(n_repeats,m))
        for label, model in MODELS.items():
            full = RUN / "outputs" / f"{model}_{dataset_mode(ds)}_{ds}.jsonl"
            single = f"{model}_m_naive_{ds}.jsonl"
            simple = ROOT / "outputs_v2" / single
            if not simple.is_file():
                simple = RUN / "outputs" / single
            a,b = [per_cluster_counts(path, ds, truth, groups) for path in (full,simple)]
            point = (scores(a.sum(axis=0)) - scores(b.sum(axis=0)))
            draws = scores(a[idxs].sum(axis=1)) - scores(b[idxs].sum(axis=1))
            lower,upper = np.percentile(draws,[2.5,97.5],axis=0)
            for j,metric in enumerate(("hazard_F1","unsupported_scene_pct","cue_type_recall_pct")):
                records.append(dict(dataset=ds,model=label,metric=metric,contrast="corrected Full - List",
                                    scenes=len(truth),source_videos=m,resamples=n_repeats,seed=seed,
                                    difference=round(point[j],2),p025=round(lower[j],2),p975=round(upper[j],2)))
    with (RUN / "paired_video_intervals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
