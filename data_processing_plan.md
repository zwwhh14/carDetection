# BDD100K 与 UA-DETRAC 数据处理方案

完整转换已按 `dataset/README.md` 中的最终类别方案执行。处理结果位于 `dataset/processed`，原始文件归档于 `dataset/raw`。BDD100K 和 UA-DETRAC 使用独立类别 ID。UA-DETRAC 的官方 test XML 当前映射为 processed 的 `val` split，报告中需保留这一来源说明。

## 当前数据结构

### BDD100K

本地数据位于 `dataset/BDD100K/extracted`。

- `images/100k/train`：70,000 张训练图片，目录下仍保留 `trainA`、`trainB`、`testA`、`testB` 等原始内部目录。它们全部属于训练集，不是新的类别划分。
- `images/100k/val`：10,000 张验证图片。
- `bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json`：训练标注。
- `bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json`：验证标注。
- `bdd100k_seg`：分割标注，当前车辆检测任务暂不使用。

BDD100K 的检测框使用 `x1, y1, x2, y2`，图片尺寸通常为 1280×720。一个 JSON 记录包含图片属性和多个目标，目标类别包括 `car`、`bus`、`truck`、`person` 等。

### UA-DETRAC

本地压缩包位于 `dataset/UA-DETRAC`，图片和标注已解压到 `dataset/UA-DETRAC/extracted`。

- `DETRAC-Images/MVI_xxxxx/imgxxxxx.jpg`：按视频序列组织的约 14 万张图片，图片通常为 960×540。
- `DETRAC-Train-Annotations-MAT/*.mat`：训练序列标注。`gtInfo` 中提供 `X`、`Y`、`W`、`H` 和 `frameNums`，每列对应一个目标轨迹在各帧中的框。
- `DETRAC-Train-Annotations-XML/*.xml`：训练序列的车型标注。你后来补充的这个目录包含 60 个序列，提供 `car`、`van`、`bus`、`others`。
- `DETRAC-Test-Annotations-XML/*.xml`：测试序列标注。XML 提供框、`vehicle_type`、天气、摄像机状态、遮挡和截断等属性。
- `DETRAC-Test-Annotations-MAT/*.mat`：测试序列的 MAT 版本。
- `DETRAC-Test-Det.zip` 和 `DETRAC-Test-Tra.zip`：官方 MATLAB/C++ 评估程序，当前不参与训练数据转换。

## 处理目标

第一阶段统一为目标检测数据，输出 YOLO 标签和 COCO 风格元数据。大屏统计、横向比较和算法评估都从统一元数据生成，不直接读取原始标注。

建议的处理目录如下：

```text
dataset/
├─ BDD100K/                 # 原始压缩包和原始解压数据，保持不修改
├─ UA-DETRAC/               # 原始压缩包和原始解压数据，保持不修改
└─ processed/
   ├─ sample/               # 小批次验证结果
   └─ unified/              # 后续完整转换结果
      ├─ images/{train,val,test}/
      ├─ labels/{train,val,test}/
      ├─ metadata.jsonl
      ├─ classes.txt
      └─ dataset.yaml
```

## 类别盘点和保留策略

BDD100K 并不只有三类。带检测框的原生类别共有 10 类：

```text
car, bus, truck, person, rider, bike, motor,
traffic light, traffic sign, train
```

BDD100K 训练集框数量为 `car 713211`、`truck 29971`、`bus 11672`，其余类别是行人、两轮车、交通设施和火车。验证集也包含同一组类别。

UA-DETRAC 训练 XML 和测试 XML 的原生车型共有 4 类：

```text
car, van, bus, others
```

训练 XML 的目标实例数量为 `car 503853`、`van 57051`、`bus 33651`、`others 3726`。测试 XML 为 `car 548555`、`bus 71785`、`van 38519`、`others 16915`。UA-DETRAC 的 MAT 只有框和轨迹，没有车型，后续应以 XML 车型标注为准。

为了完成两个数据集之间公平的横向比较，第一版统一检测类别定为两个数据集的车型交集：

```text
0 car
1 bus
2 truck
```

这里的“三类”是跨数据集比较的共同类别，不代表 BDD100K 只有三类。BDD100K 保留 `car`、`bus`、`truck`，过滤 `person`、`rider`、`bike`、`motor`、`traffic light`、`traffic sign` 和 `train`。UA-DETRAC 保留 `car`、`bus`，把 `truck` 设为缺失类别，过滤 `van` 和 `others`。这样做的结果是两个数据集都能用同一类别表评估，但 UA-DETRAC 的 `truck` 类没有正样本，不能单独报告 UA-DETRAC 的 truck 召回率。

如果项目希望完整利用 UA-DETRAC 的车型信息，可以另建一个 UA-DETRAC 原生四类版本 `car/bus/van/others`，但它不能和 BDD100K 的三类车辆结果直接作为同一类别指标比较。`van` 也不应直接并入 `car`，除非在报告中明确写出合并规则。

需要特别处理 UA-DETRAC 训练 MAT。现在已经有训练 XML，因此不再需要把 MAT 中所有目标武断标成 `car`。完整转换时使用训练 XML 的车型和框作为监督标注，MAT 只作为轨迹或运动信息的补充来源。

## 清洗和转换步骤

1. 扫描图片并检查 JPEG 是否能正常解码。
2. 以文件名或序列名加帧号匹配图片和标注。
3. 检查边界框是否有非有限值、负宽高、越界和零面积。
4. 将越界框裁剪到图片范围，记录修正数量。
5. 过滤第一阶段不使用的类别，并记录过滤数量。
6. 将 BDD100K 的 `x1/y1/x2/y2` 和 UA-DETRAC 的 `left/top/width/height` 或 MAT 框统一转换为 `xyxy`，再写成 YOLO 归一化格式。
7. 按视频序列划分 UA-DETRAC，禁止把同一序列的相邻帧随机分到训练和验证，避免视频帧泄漏。
8. 生成 `metadata.jsonl`，至少保留 `dataset`、`sequence_id`、`image`、`split`、`width`、`height`、`class_name`、`bbox`、`weather`、`occlusion` 和 `truncation`。
9. 统计每个数据集、划分和类别的图片数、目标数和框面积分布。
10. 随机可视化若干张图片，人工确认框的位置和类别。

## 当前小批次验证

小批次处理脚本会生成：

- BDD100K：20 张训练图片，只保留 `car/bus/truck`。
- UA-DETRAC 训练 MAT：20 帧，暂用单类 `vehicle`，仅验证 MAT 到 YOLO 的框转换。正式数据不使用这个临时单类结果。
- UA-DETRAC 测试 XML：20 帧，保留 XML 中的车型，验证车型映射和属性读取。

小批次只用于验证路径、标注解析和可视化，不作为正式训练集。训练 XML 已补齐，下一批次应改为使用 UA-DETRAC 训练 XML，并按共同三类 `car/bus/truck` 输出正式样本。
## Final class decision (2026-12-29)

The current sample conversion uses separate native class maps. BDD100K keeps `car`, `bus`, `truck`, `motor`, and `bike`. UA-DETRAC keeps `car`, `bus`, `van`, and `others`. The sample uses BDD100K training JSON and UA-DETRAC training XML. The old temporary MAT-only sample has been removed.
