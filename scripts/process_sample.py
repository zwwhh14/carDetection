"""Convert small BDD100K and UA-DETRAC samples to YOLO labels.

The script reads the existing extracted data and writes only to
dataset/processed/sample. It does not modify raw images or annotations.
"""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

from PIL import Image
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
OUT = DATASET / "processed" / "sample"

BDD_CLASSES = {"car": 0, "bus": 1, "truck": 2, "motor": 3, "bike": 4}
DETRAC_CLASSES = {"car": 0, "bus": 1, "van": 2, "others": 3}


def write_yolo(path: Path, boxes: Iterable[tuple[int, float, float, float, float]], width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for class_id, x1, y1, x2, y2 in boxes:
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        x2 = max(0.0, min(float(width), x2))
        y2 = max(0.0, min(float(height), y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def copy_image(source: Path, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image.verify()
    shutil.copy2(source, destination)
    with Image.open(source) as image:
        return image.size


def process_bdd(limit: int = 50) -> dict:
    label_path = DATASET / "BDD100K/extracted/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json"
    image_root = DATASET / "BDD100K/extracted/images/100k/train"
    output_root = OUT / "BDD100K" / "train"
    records = json.loads(label_path.read_text(encoding="utf-8"))
    image_index = {path.name: path for path in image_root.rglob("*.jpg")}
    metadata = []
    selected = 0
    for record in records:
        relevant = [label for label in record.get("labels", []) if label.get("category") in BDD_CLASSES and "box2d" in label]
        source = image_index.get(record["name"])
        if source is None or not relevant:
            continue
        destination = output_root / "images" / source.name
        width, height = copy_image(source, destination)
        boxes = []
        for label in relevant:
            box = label["box2d"]
            boxes.append((BDD_CLASSES[label["category"]], box["x1"], box["y1"], box["x2"], box["y2"]))
        write_yolo(output_root / "labels" / f"{source.stem}.txt", boxes, width, height)
        metadata.append({"dataset": "BDD100K", "image": str(destination.relative_to(OUT)), "split": "train", "classes": list(BDD_CLASSES), "width": width, "height": height, "boxes": len(boxes)})
        selected += 1
        if selected >= limit:
            break
    return {"dataset": "BDD100K", "images": selected, "metadata": metadata}


def process_detrac_xml(limit: int = 50) -> dict:
    xml_path = DATASET / "UA-DETRAC/extracted/DETRAC-Train-Annotations-XML/MVI_20011.xml"
    image_root = DATASET / "UA-DETRAC/extracted/DETRAC-Images/MVI_20011"
    output_root = OUT / "UA-DETRAC" / "train"
    root = ET.parse(xml_path).getroot()
    selected = 0
    metadata = []
    frames = root.findall("frame")
    selected_frames = frames[:limit]
    represented = {
        attribute.attrib.get("vehicle_type")
        for frame in selected_frames
        for attribute in frame.findall("./target_list/target/attribute")
    }
    for frame in frames[limit:]:
        if represented >= set(DETRAC_CLASSES):
            break
        frame_types = {
            attribute.attrib.get("vehicle_type")
            for attribute in frame.findall("./target_list/target/attribute")
        }
        if frame_types - represented:
            selected_frames.append(frame)
            represented.update(frame_types)
    for frame in selected_frames:
        image_name = f"img{int(frame.attrib['num']):05d}.jpg"
        source = image_root / image_name
        if not source.exists():
            continue
        width, height = copy_image(source, output_root / "images" / image_name)
        boxes = []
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
            boxes.append((DETRAC_CLASSES[vehicle_type], left, top, left + box_width, top + box_height))
        write_yolo(output_root / "labels" / f"{source.stem}.txt", boxes, width, height)
        metadata.append({"dataset": "UA-DETRAC", "annotation_source": "XML", "sequence_id": "MVI_20011", "image": str((output_root / "images" / image_name).relative_to(OUT)), "split": "train", "classes": list(DETRAC_CLASSES), "width": width, "height": height, "boxes": len(boxes)})
        selected += 1
    return {"dataset": "UA-DETRAC", "images": selected, "metadata": metadata}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    results = [process_bdd(), process_detrac_xml()]
    metadata_path = OUT / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as handle:
        for result in results:
            for record in result["metadata"]:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = [{key: value for key, value in result.items() if key != "metadata"} for result in results]
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "BDD100K" / "classes.txt").write_text("\n".join(BDD_CLASSES) + "\n", encoding="utf-8")
    (OUT / "UA-DETRAC" / "classes.txt").write_text("\n".join(DETRAC_CLASSES) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
