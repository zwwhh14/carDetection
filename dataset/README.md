# Dataset layout

```text
dataset/
├─ raw/
│  ├─ BDD100K/       # Original archives and extracted source files
│  └─ UA-DETRAC/     # Original archives and extracted source files
└─ processed/
   ├─ BDD100K/       # YOLO labels, split image links, classes.txt, dataset.yaml
   ├─ UA-DETRAC/     # YOLO labels, split image links, classes.txt, dataset.yaml
   ├─ metadata.jsonl
   └─ summary.json
```

The current processed dataset contains 10,000 images, split evenly between the two datasets. Each dataset has 4,000 train images, 500 val images, and 500 test images. Processed images are hard links to the corresponding raw images on this Windows volume. This keeps the expected train/val/test directory layout without storing a second physical copy. Do not edit or overwrite processed image paths because they refer to the raw file contents.

Both datasets now use the same seven-class ID table. BDD100K has labels 0-4, while UA-DETRAC uses labels 0, 1, 5, and 6.

```text
0 car
1 bus
2 truck
3 motor
4 bike
5 van
6 others
```

The processed UA-DETRAC split uses the official train XML sequences for `train` and official test XML sequences as `val`. Keep this distinction in reports because UA-DETRAC does not provide a separate validation set in these downloaded files.

To regenerate the 10,000-image conversion, run `python scripts/create_reduced_dataset.py` from the repository root. The script writes `dataset/processed_reduced`, which can replace `dataset/processed` after validation. The complete conversion script remains `python scripts/process_full.py`.
