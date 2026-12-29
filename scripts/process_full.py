"""Create the full processed datasets without duplicating raw image bytes.

Images in processed/images are same-volume hard links to raw images. Labels,
metadata and configuration files are generated independently.
"""

from __future__ import annotations

import json
import os
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
OUT = ROOT / "dataset" / "processed"
BDD_CLASSES = {"car": 0, "bus": 1, "truck": 2, "motor": 3, "bike": 4}
DETRAC_CLASSES = {"car": 0, "bus": 1, "van": 2, "others": 3}


def link_image(source: Path, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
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


def write_classes(root: Path, classes: dict[str, int]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    ordered = [name for name, _ in sorted(classes.items(), key=lambda item: item[1])]
    (root / "classes.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")
    yaml = "path: .\ntrain: images/train\nval: images/val\nnames:\n"
    yaml += "\n".join(f"  {index}: {name}" for index, name in enumerate(ordered)) + "\n"
    (root / "dataset.yaml").write_text(yaml, encoding="utf-8")


def process_bdd(split: str, metadata: list[dict]) -> dict:
    dataset_root = RAW / "BDD100K" / "extracted"
    label_path = dataset_root / "bdd100k_labels_release" / "bdd100k" / "labels" / f"bdd100k_labels_images_{split}.json"
    image_root = dataset_root / "images" / "100k" / split
    output_root = OUT / "BDD100K"
    image_index = {path.name: path for path in image_root.rglob("*.jpg")}
    records = json.loads(label_path.read_text(encoding="utf-8"))
    counts = Counter()
    missing = 0
    invalid = 0
    linked = 0
    for record in records:
        source = image_index.get(record["name"])
        if source is None:
            missing += 1
            continue
        destination = output_root / "images" / split / source.name
        width, height = link_image(source, destination)
        boxes = []
        for label in record.get("labels", []):
            category = label.get("category")
            box = label.get("box2d")
            if category not in BDD_CLASSES or box is None:
                continue
            counts[category] += 1
            boxes.append((BDD_CLASSES[category], box["x1"], box["y1"], box["x2"], box["y2"]))
        written, dropped = write_yolo(output_root / "labels" / split / f"{source.stem}.txt", boxes, width, height)
        invalid += dropped
        metadata.append({"dataset": "BDD100K", "split": split, "image": str(destination.relative_to(OUT)), "source": str(source.relative_to(RAW)), "width": width, "height": height, "boxes": written})
        linked += 1
    return {"dataset": "BDD100K", "split": split, "images": linked, "missing_images": missing, "boxes": dict(counts), "invalid_boxes": invalid}


def process_detrac_xml(xml_dir_name: str, split: str, metadata: list[dict]) -> dict:
    dataset_root = RAW / "UA-DETRAC" / "extracted"
    xml_root = dataset_root / xml_dir_name
    image_root = dataset_root / "DETRAC-Images"
    output_root = OUT / "UA-DETRAC"
    counts = Counter()
    missing = 0
    invalid = 0
    linked = 0
    for xml_path in sorted(xml_root.glob("*.xml")):
        sequence_id = xml_path.stem
        sequence_root = image_root / sequence_id
        root = ET.parse(xml_path).getroot()
        sequence_attribute = root.find("sequence_attribute")
        sequence_meta = dict(sequence_attribute.attrib) if sequence_attribute is not None else {}
        for frame in root.findall("frame"):
            image_name = f"img{int(frame.attrib['num']):05d}.jpg"
            source = sequence_root / image_name
            if not source.exists():
                missing += 1
                continue
            destination = output_root / "images" / split / f"{sequence_id}_{image_name}"
            width, height = link_image(source, destination)
            boxes = []
            target_meta = []
            for target in frame.findall("./target_list/target"):
                box = target.find("box")
                attribute = target.find("attribute")
                vehicle_type = attribute.attrib.get("vehicle_type", "others") if attribute is not None else "others"
                if vehicle_type not in DETRAC_CLASSES or box is None:
                    continue
                left = float(box.attrib["left"])
                top = float(box.attrib["top"])
                box_width = float(box.attrib["width"])
                box_height = float(box.attrib["height"])
                counts[vehicle_type] += 1
                boxes.append((DETRAC_CLASSES[vehicle_type], left, top, left + box_width, top + box_height))
                target_meta.append({"class": vehicle_type, "track_id": target.attrib.get("id")})
            written, dropped = write_yolo(output_root / "labels" / split / f"{sequence_id}_{Path(image_name).stem}.txt", boxes, width, height)
            invalid += dropped
            metadata.append({"dataset": "UA-DETRAC", "split": split, "sequence_id": sequence_id, "frame": int(frame.attrib["num"]), "image": str(destination.relative_to(OUT)), "source": str(source.relative_to(RAW)), "width": width, "height": height, "boxes": written, "sequence_attributes": sequence_meta, "targets": target_meta})
            linked += 1
    return {"dataset": "UA-DETRAC", "split": split, "images": linked, "missing_images": missing, "boxes": dict(counts), "invalid_boxes": invalid}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "BDD100K").mkdir(parents=True)
    (OUT / "UA-DETRAC").mkdir(parents=True)
    write_classes(OUT / "BDD100K", BDD_CLASSES)
    write_classes(OUT / "UA-DETRAC", DETRAC_CLASSES)
    metadata: list[dict] = []
    summary = [
        process_bdd("train", metadata),
        process_bdd("val", metadata),
        process_detrac_xml("DETRAC-Train-Annotations-XML", "train", metadata),
        process_detrac_xml("DETRAC-Test-Annotations-XML", "val", metadata),
    ]
    with (OUT / "metadata.jsonl").open("w", encoding="utf-8") as handle:
        for record in metadata:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
