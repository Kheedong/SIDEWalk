"""Build display tables from ID-checked scores; reject missing new comparisons."""
import csv
from pathlib import Path

RUN = Path(__file__).resolve().parent
MODELS = {"LLaVA-OV": "llava_ov_7b", "InternVL3.5": "internvl35_8b", "Qwen2.5-VL": "qwen25vl7b"}
DATASETS = ("wad150", "viabench49", "kor120")
LABEL = {"wad150": "WAD-150", "viabench49": "VIABench-49", "kor120": "KOR-120"}
REFERENCE = dict(zip(DATASETS, ("1.0", "0.5", "0")))
ARMS = {"Full ($\\lambda=0$)": "m3_full_k2_lam0_steps", "No step/slope fields": "no_step_fields",
        "No corridor slot": "no_corridor_slot", "Coarse cue candidates": "coarse_cues",
        "Nearest-first hazards": "nearest_hazards", "No path gate": "no_path_gate"}


def score(source, ds, model, mode):
    filename = f"{model}_{mode}_{ds}" + ("_en" if ds == "kor120" else "") + ".jsonl"
    return SCORES[source, filename]


def triple(row):
    if row["dataset"] == "kor120":
        return [row["stair_f1"], row["unsupported_scenes"] + "/" + row["tactile_negative_n"],
                row["cue_type_hits"] + "/" + row["cue_type_labels"]]
    return [row["path_hazard_f1"], row["unsupported_scenes"] + "/" + row["n"],
            row["cue_type_hits"] + "/" + row["cue_type_labels"]]


def cells(rows):
    return "\n".join(" & ".join(line) + r" \\" for line in rows)


def markdown(header, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"]*len(header), *rows])


def dataset_mode(ds):
    return "m3_full_k2_lam" + {"wad150": "10", "viabench49": "05", "kor120": "0"}[ds] + "_steps"


def snapshot(model, ds, setting):
    if setting == "Zero-shot":
        return score("original", ds, model, "m0")
    if setting == "List":
        existing = model == "qwen25vl7b" and ds in ("wad150", "kor120")
        return score("original" if existing else "revision", ds, model, "m_naive")
    return score("revision", ds, model, dataset_mode(ds))


def render_tables():
    paper_main = []
    paper_kor = []
    report = ["# 수정 후 결과표", "",
              "오언급과 적중은 분자/분모로 표기한다. WAD·VIA의 위험 F1은 0–100점이다. "
              "KOR에서는 계단 F1, 음성 83장 중 점자블록을 언급한 장면, 양성 37장 중 언급한 장면을 순서대로 적었다. "
              "WAD·VIA의 단서 적중 단위는 장면·종류 쌍이다. 모든 행에 교정된 부정어 규칙을 사용했다. "
              "전체 점수는 metrics.csv, 옛 부정어 규칙으로 같은 출력을 채점한 점수는 legacy_metrics.csv에 있다.", ""]
    for ds in DATASETS:
        rows = []
        for model_name, model in MODELS.items():
            for setting in ("Zero-shot", "List", "Full"):
                r = snapshot(model, ds, setting)
                rows.append([model_name, setting, *triple(r)])
        report.extend([f"## {LABEL[ds]} 백본별 비교", "", markdown(["백본", "설정", "F1", "오언급", "적중"], rows), ""])
    for model_name, model in MODELS.items():
        for index, setting in enumerate(("Zero-shot", "List", "Full")):
            title = [model_name if index == 0 else "", setting]
            a, b, c = [snapshot(model, ds, setting) for ds in DATASETS]
            paper_main.append(title + triple(a) + triple(b))
            paper_kor.append(title + triple(c))
    arms = []
    for title, arm in ARMS.items():
        line = [title]
        for ds in DATASETS:
            line.extend(triple(score("revision", ds, "qwen25vl7b", arm)))
        arms.append(line)
    report.extend(["## Qwen 입력 비교", "", "모든 조건에서 K=2, λ=0, 영어를 사용했다.", "",
                   markdown(["설정"] + [f"{LABEL[ds]} {metric}" for ds in DATASETS for metric in ("F1", "오언급", "적중")], arms), ""])
    correction_rows = []
    for ds in DATASETS:
        for label, model in MODELS.items():
            before, after = [score(v, ds, model, dataset_mode(ds)) for v in ("original", "revision")]
            correction_rows.append([LABEL[ds], label, *[f"{x} → {y}" for x,y in zip(triple(before), triple(after))]])
    report.extend(["## Full 주 설정의 통로 수정 전후", "",
                   "생성문을 채점하는 규칙은 양쪽이 같다. 화살표는 통로 코드 교정 전후의 변화를 나타낸다.", "",
                   markdown(["데이터셋", "백본", "F1", "오언급", "적중"], correction_rows), ""])
    (RUN / "results_tables_ko.md").write_text("\n".join(report))
    return {"main": cells(paper_main), "kor": cells(paper_kor), "ablation": cells(arms)}


if __name__ == "__main__":
    with (RUN / "metrics.csv").open() as stream:
        SCORES = {(r["version"], r["file"]):r for r in csv.DictReader(stream)}
    tables = render_tables()
    # Output only the tabular bodies; headings & captions live with the manuscript.
    for name, body in tables.items():
        print(f"\n[{name}]\n{body}")
