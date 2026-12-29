# BDD100K 与 UA-DETRAC 数据处理报告

## 1. 处理目标

本项目面向智能辅助驾驶车辆检测和“智慧大屏”展示，要求支持车辆类型统计、多数据集比较、实时检测和多个算法的指标比较。数据处理阶段统一输出 YOLO 目标检测标签，同时保留数据集来源、序列、天气和目标属性等元数据，便于后续统计和评估。

## 2. 原始数据

原始数据统一放在 `dataset/raw`，包括下载压缩包和解压后的官方文件。

### BDD100K

原始图片共 80,000 张，包含 70,000 张 train 图片和 10,000 张 val 图片。检测 JSON 记录分别为 69,863 条和 10,000 条。原始检测框类别有 10 类。

### UA-DETRAC

原始图片共 140,131 张，按视频序列组织。训练 XML 包含 60 个序列和 82,085 帧，测试 XML 包含 40 个序列和 56,167 帧。XML 车型类别为 `car`、`bus`、`van` 和 `others`。MAT 文件保留在 raw 中，当前检测标签以 XML 为准。

## 3. 最终类别方案

两个数据集保留各自确定的原生类别表，类别 ID 不跨数据集复用。

BDD100K：

```text
0 car
1 bus
2 truck
3 motor
4 bike
```

UA-DETRAC：

```text
0 car
1 bus
2 van
3 others
```

BDD100K 的 `person`、`rider`、`traffic light`、`traffic sign` 和 `train` 等类别不进入当前车辆检测训练。`train` 仍存在于原始标注中，但数量很少且不属于典型道路车辆目标。

## 4. 处理流程

1. 将原始压缩包和解压文件归档到 `dataset/raw`，原始内容不修改。
2. 扫描图片并验证 JPEG 是否可以正常解码。
3. BDD100K 使用 JSON 中的 `box2d`，UA-DETRAC 使用训练和测试 XML 中的 `box` 与 `vehicle_type`。
4. 将 BDD100K 的 `x1/y1/x2/y2` 和 UA-DETRAC 的 `left/top/width/height` 转换为统一的 `xyxy`。
5. 裁剪超出图像边界的坐标，丢弃零面积或反向边界框。
6. 输出 YOLO 归一化格式标签。
7. UA-DETRAC 按视频序列划分，训练 XML 序列进入 `train`，测试 XML 序列进入 `val`，避免相邻视频帧随机泄漏到不同划分。
8. 生成 `metadata.jsonl`，记录数据集、划分、序列、帧号、图片尺寸、框数量、车型和序列属性。
9. 生成每个数据集独立的 `classes.txt`、`dataset.yaml` 和汇总文件。

处理脚本是 `scripts/process_full.py`。

## 5. 清洗前后对比

### BDD100K

| 划分 | 清洗前图片 | 清洗后图片 | 清洗前框 | 保留框 | 过滤框 | 无效框 |
|---|---:|---:|---:|---:|---:|---:|
| train | 70,000 | 69,863 | 1,286,871 | 765,066 | 521,805 | 0 |
| val | 10,000 | 10,000 | 185,526 | 109,807 | 75,719 | 0 |

BDD100K train 中有 137 张图片没有对应的 JSON 记录，因此没有进入监督训练数据。保留类别的框数量如下。

| 类别 | train | val |
|---|---:|---:|
| car | 713,211 | 102,506 |
| bus | 11,672 | 1,597 |
| truck | 29,971 | 4,245 |
| motor | 3,002 | 452 |
| bike | 7,210 | 1,007 |

### UA-DETRAC

| 划分 | 清洗前图片 | 清洗后图片 | 清洗前框 | 保留框 | 无效框 |
|---|---:|---:|---:|---:|---:|
| train | 82,085* | 82,085 | 598,281 | 598,281 | 0 |
| val | 56,167* | 56,167 | 675,774 | 675,774 | 0 |

`*` UA-DETRAC 的清洗前划分按 XML 中有标注的帧统计。压缩包中的图片总数为 140,131，XML 标注覆盖 138,252 帧，剩余图片没有进入当前有监督检测数据。

| 类别 | train | val |
|---|---:|---:|
| car | 503,853 | 548,555 |
| bus | 33,651 | 71,785 |
| van | 57,051 | 38,519 |
| others | 3,726 | 16,915 |

## 6. 输出目录

```text
dataset/
├─ raw/
│  ├─ BDD100K/
│  └─ UA-DETRAC/
└─ processed/
   ├─ BDD100K/
   │  ├─ images/{train,val}/
   │  ├─ labels/{train,val}/
   │  ├─ classes.txt
   │  └─ dataset.yaml
   ├─ UA-DETRAC/
   │  ├─ images/{train,val}/
   │  ├─ labels/{train,val}/
   │  ├─ classes.txt
   │  └─ dataset.yaml
   ├─ metadata.jsonl
   └─ summary.json
```

处理后的图片在本地使用同卷硬链接指向 `dataset/raw`，所以 `processed/images` 有完整训练目录结构，但没有保存第二份物理图片内容。上传到 GitHub 时，Git 会按文件路径创建独立对象，硬链接不会减少远端存储量。

## 7. 后续评估注意事项

两个数据集的类别体系不同，跨数据集比较时应分别报告各自原生类别指标。共同的 `car` 和 `bus` 可以做直接比较，BDD100K 的 `truck/motor/bike` 与 UA-DETRAC 的 `van/others` 应单独统计，不能互相强行映射。UA-DETRAC 的 `val` 来源是官方 test XML 序列，报告模型结果时应注明这一点。

## 8. 当前 10,000 张精简版本

为了便于仓库协作和模型试验，当前 `dataset/processed` 已替换为 10,000 张的可复现抽样版本。两个数据集各占 5,000 张，并保持 4,000 train、1,000 val 的比例。抽样随机种子为 `20261229`，每个数据集的全部类别都会被强制覆盖。

| 数据集 | 划分 | 图片数 | 框数 | 类别框统计 |
|---|---|---:|---:|---|
| BDD100K | train | 4,000 | 43,703 | car 40,720，bus 667，truck 1,684，motor 179，bike 453 |
| BDD100K | val | 1,000 | 11,233 | car 10,415，bus 193，truck 449，motor 50，bike 126 |
| UA-DETRAC | train | 4,000 | 28,663 | car 24,196，bus 1,603，van 2,679，others 185 |
| UA-DETRAC | val | 1,000 | 12,094 | car 9,862，bus 1,303，van 658，others 271 |

精简版本总计 10,000 张图片和 95,693 个边界框，所有框均通过边界和归一化检查。生成脚本是 `scripts/create_reduced_dataset.py`。

## 9. 统一类别 ID 和测试集

后续训练统一使用 7 个类别 ID：

```text
0 car
1 bus
2 truck
3 motor
4 bike
5 van
6 others
```

BDD100K 使用其中的 0~4，UA-DETRAC 使用 `car=0`、`bus=1`、`van=5`、`others=6`。没有出现在某个数据集中的类别不会生成伪造框。

原来的每个数据集 1,000 张 val 图片已固定随机拆分为 500 张 val 和 500 张 test。当前每个数据集的最终划分均为 4,000 train、500 val、500 test，总计 10,000 张。UA-DETRAC 的 train 仍来自训练 XML，val/test 均来自官方 test XML 序列。
