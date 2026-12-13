#!/usr/bin/env python3
"""
[v1 / legacy]
Compare Stage 1 baselines (Qwen2.5-VL-7B Zero-shot vs. WalkStream Official GRPO)
and extract representative failure & hallucination cases for Paper Fig. 1.
"""
import argparse
import json
from pathlib import Path


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_summary(jsonl_path: Path):
    sp = jsonl_path.with_suffix(".summary.json")
    return json.loads(sp.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--walkstream", required=True)
    parser.add_argument("--out_md", required=True)
    args = parser.parse_args()

    q_path = Path(args.qwen)
    w_path = Path(args.walkstream)
    q_rows = {r["id"]: r for r in load_jsonl(q_path)}
    w_rows = {r["id"]: r for r in load_jsonl(w_path)}
    q_sum = load_summary(q_path)
    w_sum = load_summary(w_path)

    lines = [
        "# Stage 1 Baseline Analysis (WAD-150 High-Risk Subset)",
        "",
        "## 1. Quantitative Comparison",
        "",
        "| Metric | Qwen2.5-VL-7B (Zero-shot, M0) | WalkStream (Official GRPO) |",
        "|---|---:|---:|",
        f"| Samples | {q_sum['num_samples']} | {w_sum['num_samples']} |",
        f"| Avg Latency (ms) | {q_sum['avg_latency_ms']} | {w_sum['avg_latency_ms']} |",
        f"| Avg Word Count | {q_sum['avg_word_count']} | {w_sum['avg_word_count']} |",
        f"| ROUGE-1 | {q_sum['rouge1']:.4f} | {w_sum['rouge1']:.4f} |",
        f"| ROUGE-L | {q_sum['rougeL']:.4f} | {w_sum['rougeL']:.4f} |",
        f"| Mentions Distance (%) | {q_sum['signal_rates']['mentions_distance']*100:.1f}% | {w_sum['signal_rates']['mentions_distance']*100:.1f}% |",
        f"| Mentions Direction (%) | {q_sum['signal_rates']['mentions_direction']*100:.1f}% | {w_sum['signal_rates']['mentions_direction']*100:.1f}% |",
        f"| Stairs Recall (n={q_sum['signal_rates']['stairs_subset_n']}) | {q_sum['signal_rates']['stairs_mentions_stairs_recall']*100:.1f}% | {w_sum['signal_rates']['stairs_mentions_stairs_recall']*100:.1f}% |",
        f"| Stairs Polarity Stated (Up/Down) | {q_sum['signal_rates']['stairs_mentions_up_or_down']*100:.1f}% | {w_sum['signal_rates']['stairs_mentions_up_or_down']*100:.1f}% |",
        f"| Handrail Recall on GT Handrail (n={q_sum['signal_rates']['handrail_gt_n']}) | {q_sum['signal_rates']['handrail_gt_recall']*100:.1f}% | {w_sum['signal_rates']['handrail_gt_recall']*100:.1f}% |",
        f"| Handrail Mention on Non-GT Scenes | {q_sum['signal_rates']['non_handrail_mentions_handrail_rate']*100:.1f}% | {w_sum['signal_rates']['non_handrail_mentions_handrail_rate']*100:.1f}% |",
        "",
    ]

    # Collect categorized failure cases
    missed_stairs = []
    missed_handrail = []
    potential_halluc_handrail = []
    stair_up_down_samples = []

    for rid, qr in q_rows.items():
        wr = w_rows.get(rid)
        if not wr:
            continue
        if "stairs" in qr["hazard_tags"]:
            if not qr["signals"]["stairs"] or not wr["signals"]["stairs"]:
                missed_stairs.append((qr, wr))
            if qr["signals"]["ascending"] or qr["signals"]["descending"]:
                stair_up_down_samples.append((qr, wr))
        if "handrail" in qr["affordance_tags"]:
            if not qr["signals"]["handrail"] or not wr["signals"]["handrail"]:
                missed_handrail.append((qr, wr))
        else:
            if qr["signals"]["handrail"]:
                potential_halluc_handrail.append((qr, wr))

    def fmt_section(title, pairs, limit=6):
        lines.append(f"## {title} (showing up to {limit} of {len(pairs)})")
        lines.append("")
        for qr, wr in pairs[:limit]:
            lines.extend([
                f"### `{qr['id']}` (`{qr['primary_category']}`, tags={qr['hazard_tags']+qr['affordance_tags']})",
                f"- **Image:** `{qr['image_path']}`",
                f"- **GT Summary:** {qr['summary'][:260]}",
                f"- **GT Alert:** {qr['reference_alter']}",
                f"- **Qwen2.5-VL-7B (M0):** {qr['prediction']}",
                f"- **WalkStream (Official):** {wr['prediction']}",
                "",
            ])

    fmt_section("2. Missed Stairs (Hazard Failure)", missed_stairs, 6)
    fmt_section("3. Affordance Blindness (Missed Handrail / Railing)", missed_handrail, 6)
    fmt_section("4. Potential Handrail Hallucination (Not in GT)", potential_halluc_handrail, 6)
    fmt_section("5. Stair Direction Samples (Verify Up vs. Down Visually)", stair_up_down_samples, 6)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md}")
    print(
        f"Counts -> missed_stairs={len(missed_stairs)}, "
        f"missed_handrail={len(missed_handrail)}, "
        f"potential_halluc_handrail={len(potential_halluc_handrail)}, "
        f"stair_up_down_samples={len(stair_up_down_samples)}"
    )


if __name__ == "__main__":
    main()
