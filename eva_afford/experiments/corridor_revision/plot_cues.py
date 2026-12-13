"""Create the KOR-120 cue-stage figure from the saved input audit and output scores."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RUN = Path(__file__).resolve().parent
ARMS = {"coarse": ("Coarse candidates", "qwen25vl7b_coarse_cues_kor120_en.jsonl", "#a04b16", "s"),
        "full": ("Verified candidates", "qwen25vl7b_m3_full_k2_lam0_steps_kor120_en.jsonl", "#196871", "o")}


def main():
    with (RUN / "candidate_exposure.csv").open() as stream:
        slots = {row["input"]: row for row in csv.DictReader(stream)
                 if row["dataset"] == "kor_120" and row["cue"] == "tactile_paving"}
    with (RUN / "metrics.csv").open() as stream:
        outputs = {r["file"]: r for r in csv.DictReader(stream) if r["version"] == "revision"}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75), sharey=True)
    for axis, (label, denom, slot_field, output_field) in zip(axes, [
        ("Tactile paving annotated", 37, "tp", "cue_type_hits"),
        ("Tactile paving unannotated", 83, "fp", "unsupported_scenes"),
    ]):
        for arm, (_, filename, color, marker) in ARMS.items():
            before = int(slots[arm][slot_field])
            after = int(outputs[filename][output_field])
            assert 0 <= before <= denom and 0 <= after <= denom
            y = [100*before/denom, 100*after/denom]
            axis.plot([0, 1], y, color=color, linewidth=2.3, marker=marker, markersize=6)
            for x, val, n in zip((0, 1), y, (before, after)):
                offset = (0, 9 if arm == "coarse" else -13)
                axis.annotate(f"{n}/{denom}", (x, val), xytext=offset, textcoords="offset points",
                              ha="center", color=color, fontsize=9)
        axis.set_title(label, fontsize=11)
        axis.set_xticks([0,1], ["Present in slots", "Mentioned in text"])
        axis.set_xlim(-.26,1.26)
        axis.set_ylim(-7,65)
        axis.set_yticks([0,20,40,60])
        axis.grid(axis="y", linewidth=.5, alpha=.3)
        axis.spines[["top","right"]].set_visible(False)
        axis.tick_params(axis="both", length=0, pad=4, labelsize=9)
    axes[0].set_ylabel("Scenes (%)", fontsize=9)
    legend = [Line2D([],[],color=color,marker=marker,label=title,lw=2.1) for title,_,color,marker in ARMS.values()]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.09,right=.98,bottom=.24,top=.86,wspace=.19)
    dest = RUN/"tactile_slots_and_mentions.pdf"
    fig.savefig(dest, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


if __name__ == "__main__":
    main()
