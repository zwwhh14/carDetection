"""Create a deterministic 10,000-image processed dataset from dataset/raw."""

from __future__ import annotations

import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
OUT = ROOT / "dataset" / "processed_reduced"
BDD_CLASSES = {"car": 0, "bus": 1, "truck": 2, "motor": 3, "bike": 4}
DETRAC_CLASSES = {"car": 0, "bus": 1, "van": 2, "others": 3}
RANDOM_SEED = 20261229


def link_image(source: Path, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    with Image.open(source) as image:
        image.verify()
    with Image.open(source) as image:
        return image.size


def write_yolo(path: Path, boxes: list[tuple[int, float, float, float, float]], width: int, height: int) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    invalid = 0
    for class_id, raw_x1, raw_y1, raw_x2, raw_y2 in boxes:
        x1 = max(0.0, min(float(width), raw_x1))
        y1 = max(0.0, min(float(height), raw_y1))
        x2 = max(0.0, min(float(width), raw_x2))
        y2 = max(0.0, min(float(height), raw_y2))
        if x2 <= x1 or y2 <= y1:
            invalid += 1
            continue
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines), invalid


def select_with_coverage(records: list, class_names: list[str], get_classes, target: int, seed: int) -> list:
    rng = random.Random(seed)
    selected = []
    selected_ids = set()
    for class_name in class_names:
        for index, record in enumerate(records):
            if index not in selected_ids and class_name in get_classes(record):
                selected.append(record)
                selected_ids.add(index)
                break
    remaining = [record for index, record in enumerate(records) if index not in selected_ids]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, target - len(selected))])
    return selected[:target]


def prepare_root(classes: dict[str, int]) -> None:
    root = OUT
    root.mkdir(parents=True, exist_ok=True)
    ordered = [name for name, _ in sorted(classes.items(), key=lambda item: item[1])]
    (root / "classes.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")
    yaml = "path: .\ntrain: images/train\nval: images/val\nnames:\n"
    yaml += "\n".join(f"  {i}: {name}" for i, name in enumerate(ordered)) + "\n"
    (root / "dataset.yaml").write_text(yaml, encoding="utf-8")


def process_bdd_split(split: str, target: int, metadata: list[dict]) -> dict:
    source_root = RAW / "BDD100K" / "extracted"
    label_path = source_root / "bdd100k_labels_release" / "bdd100k" / "labels" / f"bdd100k_labels_images_{split}.json"
    image_root = source_root / "images" / "100k" / split
    records = json.loads(label_path.read_text(encoding="utf-8"))
    index = {p.name: p for p in image_root.rglob("*.jpg")}

    def classes(record):
        return {label.get("category") for label in record.get("labels", []) if "box2d" in label}

    selected = select_with_coverage(records, list(BDD_CLASSES), classes, target, RANDOM_SEED + len(split))
    counts = Counter()
    invalid = 0
    for record in selected:
        source = index[record["name"]]
        destination = OUT / "BDD100K" / "images" / split / source.name
        width, height = link_image(source, destination)
        boxes = []
        for label in record.get("labels", []):
            category = label.get("category")
            box = label.get("box2d")
            if category not in BDD_CLASSES or box is None:
                continue
            counts[category] += 1
            boxes.append((BDD_CLASSES[category], box["x1"], box["y1"], box["x2"], box["y2"]))
        written, dropped = write_yolo(OUT / "BDD100K" / "labels" / split / f"{source.stem}.txt", boxes, width, height)
        invalid += dropped
        metadata.append({"dataset": "BDD100K", "split": split, "image": str(destination.relative_to(OUT)), "source": str(source.relative_to(RAW)), "width": width, "height": height, "boxes": written})
    return {"dataset": "BDD100K", "split": split, "images": len(selected), "boxes": dict(counts), "invalid_boxes": invalid}


def read_detrac_frames(xml_dir: str) -> list[dict]:
    root = RAW / "UA-DETRAC" / "extracted"
    frames = []
    for xml_path in sorted((root / xml_dir).glob("*.xml")):
        sequence_id = xml_path.stem
        sequence_root = root / "DETRAC-Images" / sequence_id
        xml_root = ET.parse(xml_path).getroot()
        sequence_attribute = xml_root.find("sequence_attribute")
        sequence_meta = dict(sequence_attribute.attrib) if sequence_attribute is not None else {}
        for frame in xml_root.findall("frame"):
            image_name = f"img{int(frame.attrib['num']):05d}.jpg"
            source = sequence_root / image_name
            if source.exists():
                frames.append({"sequence_id": sequence_id, "image_name": image_name, "source": source, "frame": frame, "sequence_meta": sequence_meta})
    return frames


def process_detrac_split(split: str, xml_dir: str, target: int, metadata: list[dict]) -> dict:
    frames = read_detrac_frames(xml_dir)

    def classes(item):
        return {a.attrib.get("vehicle_type", "others") for a in item["frame"].findall("./target_list/target/attribute")}

    selected = select_with_coverage(frames, list(DETRAC_CLASSES), classes, target, RANDOM_SEED + len(split) + 10)
    counts = Counter()
    invalid = 0
    for item in selected:
        source = item["source"]
        sequence_id = item["sequence_id"]
        image_name = item["image_name"]
        destination_name = f"{sequence_id}_{image_name}"
        destination = OUT / "UA-DETRAC" / "images" / split / destination_name
        width, height = link_image(source, destination)
        boxes = []
        targets = []
        for target_node in item["frame"].findall("./target_list/target"):
            box = target_node.find("box")
            attribute = target_node.find("attribute")
            category = attribute.attrib.get("vehicle_type", "others") if attribute is not None else "others"
            if category not in DETRAC_CLASSES or box is None:
                continue
            left = float(box.attrib["left"])
            top = float(box.attrib["top"])
            width_box = float(box.attrib["width"])
            height_box = float(box.attrib["height"])
            counts[category] += 1
            boxes.append((DETRAC_CLASSES[category], left, top, left + width_box, top + height_box))
            targets.append({"class": category, "track_id": target_node.attrib.get("id")})
        label_name = Path(destination_name).stem + ".txt"
        written, dropped = write_yolo(OUT / "UA-DETRAC" / "labels" / split / label_name, boxes, width, height)
        invalid += dropped
        metadata.append({"dataset": "UA-DETRAC", "split": split, "sequence_id": sequence_id, "frame": int(item["frame"].attrib["num"]), "image": str(destination.relative_to(OUT)), "source": str(source.relative_to(RAW)), "width": width, "height": height, "boxes": written, "sequence_attributes": item["sequence_meta"], "targets": targets})
    return {"dataset": "UA-DETRAC", "split": split, "images": len(selected), "boxes": dict(counts), "invalid_boxes": invalid}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "BDD100K").mkdir(parents=True)
    (OUT / "UA-DETRAC").mkdir(parents=True)
    prepare_root( BDD_CLASSES )
    metadata = []
    summary = [
        process_bdd_split("train", 4000, metadata),
        process_bdd_split("val", 1000, metadata),
        process_detrac_split("train", "DETRAC-Train-Annotations-XML", 4000, metadata),
        process_detrac_split("val", "DETRAC-Test-Annotations-XML", 1000, metadata),
    ]
    for dataset, classes in [("BDD100K", BDD_CLASSES), ("UA-DETRAC", DETRAC_CLASSES)]:
        root = OUT / dataset
        ordered = [name for name, _ in sorted(classes.items(), key=lambda item: item[1])]
        (root / "classes.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")
        yaml = "path: .\ntrain: images/train\nval: images/val\nnames:\n" + "\n".join(f"  {i}: {name}" for i, name in enumerate(ordered)) + "\n"
        (root / "dataset.yaml").write_text(yaml, encoding="utf-8")
    with (OUT / "metadata.jsonl").open("w", encoding="utf-8") as handle:
        for record in metadata:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
