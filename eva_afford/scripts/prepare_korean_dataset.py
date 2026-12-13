#!/usr/bin/env python3
"""
Flatten, clean, extract, and index downloaded AI-Hub Korean pedestrian datasets
into <WORKSPACE_ROOT>/korean_pedestrian_dataset.

평가 스크립트(``evaluate_v2_all.py``)와 ``kor_eval_120.jsonl`` 은 이 결과를
``<WORKSPACE_ROOT>/dataset/korean_pedestrian_dataset`` 위치에서 읽는다 (생성 후 ``dataset/`` 아래로 이동).
"""
import collections
import glob
import json
import os
import shutil
import xml.etree.ElementTree as ET
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import WORKSPACE_ROOT  # noqa: E402

AIHUB_ROOT = WORKSPACE_ROOT / "aihub_data"
OUT_ROOT = WORKSPACE_ROOT / "korean_pedestrian_dataset"


def find_single(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern, recursive=True))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 match for {pattern}, got {len(matches)}: {matches}")
    return Path(matches[0])


def extract_surface_189(zip_path: Path, out_dir: Path):
    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    xml_dir = out_dir / "annotations_xml"
    for d in (img_dir, mask_dir, xml_dir):
        d.mkdir(parents=True, exist_ok=True)

    counts = {"jpg": 0, "png": 0, "xml": 0}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = os.path.basename(info.filename)
            low = fname.lower()
            if low.endswith(".jpg"):
                dst = img_dir / fname
                counts["jpg"] += 1
            elif low.endswith(".png"):
                dst = mask_dir / fname
                counts["png"] += 1
            elif low.endswith(".xml"):
                dst = xml_dir / fname
                counts["xml"] += 1
            else:
                continue
            with zf.open(info) as src, open(dst, "wb") as f_out:
                shutil.copyfileobj(src, f_out)

    print(f"[189 outdoor_sidewalk_surface] Extracted: {counts}")

    # Parse XML annotations to build per-image metadata
    records = []
    class_counter = collections.Counter()
    for xml_file in sorted(xml_dir.glob("*.xml")):
        tree = ET.parse(xml_file)
        root = tree.getroot()
        for img_el in root.findall("image"):
            img_name = img_el.attrib.get("name", "")
            width = int(img_el.attrib.get("width", 0))
            height = int(img_el.attrib.get("height", 0))
            labels = set()
            for poly in img_el.findall("polygon"):
                lbl = poly.attrib.get("label", "").strip()
                attr_val = ""
                for attr in poly.findall("attribute"):
                    if attr.text and attr.text.strip():
                        attr_val = attr.text.strip()
                        break
                tag = f"{lbl}:{attr_val}" if attr_val else lbl
                if tag:
                    labels.add(tag)

            for tag in labels:
                class_counter[tag] += 1

            img_path = img_dir / img_name
            mask_name = Path(img_name).stem + ".png"
            mask_path = mask_dir / mask_name
            if not img_path.exists():
                continue

            labels_sorted = sorted(labels)
            rec = {
                "id": f"kor189_{Path(img_name).stem}",
                "source": "aihub_189_surface_masking",
                "subset": "outdoor_sidewalk_surface",
                "image_path": str(img_path.relative_to(OUT_ROOT)),
                "mask_path": str(mask_path.relative_to(OUT_ROOT)) if mask_path.exists() else None,
                "label_path": str(xml_file.relative_to(OUT_ROOT)),
                "width": width,
                "height": height,
                "labels": labels_sorted,
                "has_stairs": any("stairs" in t for t in labels_sorted),
                "has_braille": any("braille_guide_blocks" in t for t in labels_sorted),
                "has_crosswalk": any("crosswalk" in t for t in labels_sorted),
                "has_caution_zone": any(t.startswith("caution_zone") for t in labels_sorted),
                "has_damaged": any("damaged" in t or "repair_zone" in t for t in labels_sorted),
            }
            records.append(rec)

    print(f"[189 outdoor_sidewalk_surface] Indexed {len(records)} images. Top labels:")
    for k, v in class_counter.most_common(25):
        print(f"    {k}: {v}")
    return records, dict(class_counter)


def extract_stairs_159(img_zip: Path, lbl_zip: Path, out_dir: Path):
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    img_files = []
    with zipfile.ZipFile(img_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = os.path.basename(info.filename)
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                dst = img_dir / fname
                with zf.open(info) as src, open(dst, "wb") as f_out:
                    shutil.copyfileobj(src, f_out)
                img_files.append(dst)

    lbl_map = {}
    with zipfile.ZipFile(lbl_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = os.path.basename(info.filename)
            if fname.lower().endswith(".json"):
                dst = lbl_dir / fname
                with zf.open(info) as src, open(dst, "wb") as f_out:
                    shutil.copyfileobj(src, f_out)
                stem = Path(fname).stem  # e.g., Average_stature__in__stairs__00009
                lbl_map[stem] = dst

    print(f"[159 indoor_stairs] Extracted {len(img_files)} images, {len(lbl_map)} label JSONs")

    records = []
    for img_path in sorted(img_files):
        # Filename: Average_stature__in__stairs__00009__scene00001.png
        stem = img_path.stem
        seq_id = stem.rsplit("__scene", 1)[0]
        lbl_path = lbl_map.get(seq_id)
        records.append({
            "id": f"kor159_stairs_{stem}",
            "source": "aihub_159_egocentric_walking",
            "subset": "indoor_stairs",
            "sequence_id": seq_id,
            "image_path": str(img_path.relative_to(OUT_ROOT)),
            "mask_path": None,
            "label_path": str(lbl_path.relative_to(OUT_ROOT)) if lbl_path else None,
            "labels": ["indoor_stairs", "egocentric_165cm"],
            "has_stairs": True,
            "has_braille": False,
            "has_crosswalk": False,
            "has_caution_zone": True,
            "has_damaged": False,
        })
    return records


def extract_bridge_159(img_zip: Path, lbl_zip: Path, out_dir: Path):
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    img_files = []
    with zipfile.ZipFile(img_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            orig = os.path.basename(info.filename)
            if orig.lower().endswith((".jpg", ".jpeg", ".png")):
                # Normalize spaces to underscores for clean CLI handling
                clean_name = orig.replace(" ", "_")
                dst = img_dir / clean_name
                with zf.open(info) as src, open(dst, "wb") as f_out:
                    shutil.copyfileobj(src, f_out)
                img_files.append((orig, dst))

    lbl_dst = lbl_dir / "pedestrian_bridge_daytime.json"
    obj_by_file = {}
    with zipfile.ZipFile(lbl_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if info.filename.lower().endswith(".json"):
                raw_json = json.loads(zf.read(info).decode("utf-8", errors="ignore"))
                # Normalize filenames inside JSON to match clean_name
                cleaned_json = {}
                for k, v in raw_json.items():
                    orig_fn = v.get("filename", "")
                    clean_fn = orig_fn.replace(" ", "_")
                    v["filename"] = clean_fn
                    cleaned_json[clean_fn] = v
                    objs = sorted({
                        reg.get("region_attributes", {}).get("object", "").strip()
                        for reg in v.get("regions", {}).values()
                        if reg.get("region_attributes", {}).get("object", "").strip()
                    })
                    obj_by_file[clean_fn] = objs
                with open(lbl_dst, "w", encoding="utf-8") as f_out:
                    json.dump(cleaned_json, f_out, ensure_ascii=False, indent=2)

    print(f"[159 outdoor_pedestrian_bridge] Extracted {len(img_files)} images, 1 cleaned label JSON")

    records = []
    for _, img_path in sorted(img_files, key=lambda x: x[1].name):
        objs = obj_by_file.get(img_path.name, [])
        labels = sorted(set(["pedestrian_bridge", "egocentric_165cm"] + objs))
        records.append({
            "id": f"kor159_bridge_{img_path.stem}",
            "source": "aihub_159_egocentric_walking",
            "subset": "outdoor_pedestrian_bridge",
            "image_path": str(img_path.relative_to(OUT_ROOT)),
            "mask_path": None,
            "label_path": str(lbl_dst.relative_to(OUT_ROOT)),
            "labels": labels,
            "has_stairs": any("stair" in t.lower() for t in labels),
            "has_braille": any("braille" in t.lower() or "tactile" in t.lower() for t in labels),
            "has_crosswalk": any("crosswalk" in t.lower() for t in labels),
            "has_caution_zone": True,
            "has_damaged": False,
        })
    return records


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    surface_zip = find_single(str(AIHUB_ROOT / "aihub_189" / "**" / "Surface_1.zip"))
    stairs_img_zip = find_single(str(AIHUB_ROOT / "aihub_159" / "**" / "*원천*" / "**" / "stairs.zip"))
    stairs_lbl_zip = find_single(str(AIHUB_ROOT / "aihub_159" / "**" / "*라벨*" / "**" / "stairs.zip"))
    bridge_img_zip = find_single(str(AIHUB_ROOT / "aihub_159" / "**" / "*원천*" / "**" / "Pedestrian_bridge.zip"))
    bridge_lbl_zip = find_single(str(AIHUB_ROOT / "aihub_159" / "**" / "*라벨*" / "**" / "Pedestrian_bridge.zip"))

    rec_189, surface_stats = extract_surface_189(surface_zip, OUT_ROOT / "outdoor_sidewalk_surface")
    rec_159_stairs = extract_stairs_159(stairs_img_zip, stairs_lbl_zip, OUT_ROOT / "indoor_stairs")
    rec_159_bridge = extract_bridge_159(bridge_img_zip, bridge_lbl_zip, OUT_ROOT / "outdoor_pedestrian_bridge")

    all_records = rec_189 + rec_159_stairs + rec_159_bridge
    index_path = OUT_ROOT / "metadata_index.jsonl"
    with open(index_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_images": len(all_records),
        "subsets": {
            "outdoor_sidewalk_surface": len(rec_189),
            "indoor_stairs": len(rec_159_stairs),
            "outdoor_pedestrian_bridge": len(rec_159_bridge),
        },
        "high_risk_flags": {
            "has_stairs": sum(1 for r in all_records if r["has_stairs"]),
            "has_braille": sum(1 for r in all_records if r["has_braille"]),
            "has_crosswalk": sum(1 for r in all_records if r["has_crosswalk"]),
            "has_caution_zone": sum(1 for r in all_records if r["has_caution_zone"]),
            "has_damaged": sum(1 for r in all_records if r["has_damaged"]),
        },
        "surface_189_label_counts": surface_stats,
    }
    with open(OUT_ROOT / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== DONE! Summary ===")
    print(json.dumps(summary["subsets"], indent=2))
    print(json.dumps(summary["high_risk_flags"], indent=2))


if __name__ == "__main__":
    main()
