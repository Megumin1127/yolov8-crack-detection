# YOLOv8 建筑裂缝检测（最小可复现实验）

本项目在公开的 building-cracks 建筑裂缝目标检测数据集上，对 COCO 预训练的 YOLOv8n 进行 30 个 epoch 的微调，并将最终权重导出为 ONNX；另外在验证集上做了一个白盒 FGSM/PGD 输入扰动的入门评估。目标是把训练、评估、导出和对抗评估流程如实跑通并可复现，不追求 SOTA，也不用于工程部署。

详细中文步骤记录：[docs/learning-log.md](docs/learning-log.md)

## 结果摘要

主评估协议：固定 640×640 输入，`rect=False`，其余使用 Ultralytics 验证默认阈值。数据只有 1 个类别：`crack`。

| 数据集 | 图片数 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| 验证集 | 433 | 0.979 | 0.966 | 0.986 | 0.569 |
| 测试集 | 211 | 0.970 | 0.931 | 0.971 | 0.519 |

- 模型：YOLOv8n（COCO 预训练）→ 在裂缝数据上微调 30 个 epoch。
- PyTorch 权重：`runs/detect/crack_v8n_e30/weights/best.pt`（不纳入 Git）。
- ONNX 模型：`runs/detect/crack_v8n_e30/weights/best.onnx`（opset 12，输入 640×640，不纳入 Git）。
- 同协议验证集下 ONNX 与 PyTorch 结果一致：P=0.979、R=0.966、mAP50=0.986、mAP50-95=0.569。

> 评估协议说明：Ultralytics 对 `.pt` 的验证默认使用 `rect=True`，在本实验的 `imgsz=640` 下实际批形状会变成 672×672（640 内容加填充），得到另一组更高的指标（验证集 mAP50-95=0.689；测试集=0.691）。它对非 PyTorch 格式强制 `rect=False`，因此与上表的固定 640×640 主协议不是同一设置。两组数字不能混用；详见学习记录 4.1–4.4。ONNX 验证在 CPUExecutionProvider 上完成，GPU 加速速度未评估。

## 示例结果

![测试集单张示例：模型预测一个 crack 框，置信度约 0.84](docs/images/demo_prediction.jpg)

- 图片来源：测试集 `crack-1183-_jpg.rf.ce57a1383cf6070ad9add3a442f6091a.jpg`；
- 使用最终 `best.pt`，`imgsz=640`、`conf=0.25`、`iou=0.7` 预测，得到 1 个 `crack` 框，置信度约 0.845（图中显示 0.84）；
- **这是挑选出的单张定性示例，不能代表整体性能**；整体指标见上方结果表。
- 数据许可与署名见下节（CC BY 4.0）。

## 数据集与许可

- 数据集：Crack Detection Dataset v2（建筑裂缝），作者 António Raimundo。
- 原始页面：https://universe.roboflow.com/antonio-raimundo/crack-detection-y5kyg/dataset/2
- 实际下载镜像：https://hf-mirror.com/datasets/lipi17/building-cracks
- 许可：**CC BY 4.0**。原始标注为 COCO 格式，本项目已转换为 YOLO 格式，并将 valid 目录重命名为 val；未修改图像内容。若复用数据，请保留作者、来源、许可与修改说明。
- 数据范围：建筑裂缝，不等同于所有混凝土结构或真实工程现场。

## 目录结构

```text
.
├─ README.md
├─ requirements.txt
├─ docs/
│  ├─ learning-log.md
│  └─ images/
│     └─ demo_prediction.jpg
├─ scripts/
│  ├─ coco_to_yolo.py
│  ├─ check_yolo_labels.py
│  ├─ fgsm_yolo.py
│  └─ pgd_yolo.py
├─ datasets/          # 不纳入 Git：下载、转换后的数据
└─ runs/              # 不纳入 Git：训练、验证和导出的产物
```

## 环境

本机实际验证环境：

| 项目 | 版本 / 配置 |
|---|---|
| 操作系统 | Windows 11 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB |
| 显卡驱动 | 621.40（CUDA UMD 13.5） |
| 环境 | conda 25.11.0，环境名 `yolo-crack` |
| Python | 3.12.16 |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| ultralytics | 8.4.251 |
| ONNX 相关 | onnx 1.24.0、onnxruntime-gpu 1.26.0、onnxslim 0.1.101 |

依赖版本见 `requirements.txt`。该环境只在上述 Windows + NVIDIA 配置上实际验证过，其他系统或纯 CPU 环境未验证。

## 复现步骤

以下命令在 Windows 的 **Anaconda Prompt** 中、仓库根目录执行。本机仓库路径为 `E:\yolo-crack`。

> 路径说明：Ultralytics 会把相对 `project` 路径解析到自身的 runs 目录下。为复现本记录，下面的 `project` 使用本机绝对路径 `E:/yolo-crack/...`；如果你把仓库克隆到了别的位置，请把 `project` 换成本机的绝对路径（或删去它，使用默认的 `runs/detect`，并相应调整产物路径）。

### 1. 创建并检查环境

```text
conda create -n yolo-crack python=3.12 -y
conda activate yolo-crack
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

应看到 `2.7.1+cu128 True NVIDIA GeForce RTX 4060 Laptop GPU`（或你实际 GPU 名称）。

### 2. 准备数据

在浏览器中下载三个原始 zip 到 `datasets\raw\`：

- https://hf-mirror.com/datasets/lipi17/building-cracks/resolve/main/data/train.zip
- https://hf-mirror.com/datasets/lipi17/building-cracks/resolve/main/data/valid.zip
- https://hf-mirror.com/datasets/lipi17/building-cracks/resolve/main/data/test.zip

然后在仓库根目录执行：

```text
python -m zipfile -e datasets\raw\train.zip datasets\coco\train
python -m zipfile -e datasets\raw\valid.zip datasets\coco\valid
python -m zipfile -e datasets\raw\test.zip datasets\coco\test
python scripts\coco_to_yolo.py
python scripts\check_yolo_labels.py
```

`coco_to_yolo.py` 会把 COCO 标注转换为 YOLO 标签，生成 `datasets\crack_yolo\data.yaml`；`data.yaml` 中的数据集根路径是本机绝对路径，移动仓库后请重新运行该脚本。校验脚本的最后应得到三个 `bad 0`，图片/标签/框数为 1490 / 433 / 211。

### 3. 放置预训练权重

在浏览器下载官方 COCO 预训练权重，放到仓库根目录并命名为 `yolov8n.pt`：

```text
https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt
```

本机用 Python 自动下载 GitHub 时遇到 SSL 证书校验失败，因此改为浏览器手动下载同一官方文件，没有关闭 SSL 校验。

### 4. 训练

可先做 3 个 epoch 的冒烟测试：

```text
yolo detect train data=datasets/crack_yolo/data.yaml model=yolov8n.pt epochs=3 imgsz=640 batch=8 device=0 workers=2 seed=0 project=E:/yolo-crack/runs/detect name=crack_v8n_e3
```

正式训练：

```text
yolo detect train data=datasets/crack_yolo/data.yaml model=yolov8n.pt epochs=30 imgsz=640 batch=8 device=0 workers=2 seed=0 patience=10 project=E:/yolo-crack/runs/detect name=crack_v8n_e30
```

结果保存到 `runs\detect\crack_v8n_e30\`；其中 `weights\best.pt` 是按验证集表现保存的最佳权重，`results.csv` 是逐 epoch 的训练/验证记录。相同配置在不同硬件或 GPU 非确定性下可能有轻微数值波动。

### 5. 导出 ONNX

```text
yolo export model=runs/detect/crack_v8n_e30/weights/best.pt format=onnx imgsz=640 opset=12 simplify=True device=0
```

产物为 `runs\detect\crack_v8n_e30\weights\best.onnx`。输入 `(1, 3, 640, 640)`，输出 `(1, 5, 8400)` 的原始检测张量；5 = 4 个框参数 + 1 个类别分数，8400 = 80² + 40² + 20²。后处理（置信度筛选与 NMS）由推理框架完成。

### 6. 评估（固定 640×640，`rect=False`）

复现主表验证集结果（PyTorch）：

```text
yolo detect val model=runs/detect/crack_v8n_e30/weights/best.pt data=datasets/crack_yolo/data.yaml split=val imgsz=640 batch=8 device=cpu workers=2 rect=False project=E:/yolo-crack/runs/eval name=pt_val_rect_false
```

复现主表测试集结果（ONNX，CPU）：

```text
yolo val task=detect model=runs/detect/crack_v8n_e30/weights/best.onnx data=datasets/crack_yolo/data.yaml split=test imgsz=640 batch=8 device=cpu workers=2 rect=False project=E:/yolo-crack/runs/eval name=onnx_test_e30_fixed640
```

注意：对 `.pt` 调用 `yolo val` 时 Ultralytics 默认 `rect=True`，分数会不同；本表的主协议是上面显式指定的固定 640×640。不要把默认 `rect=True` 的 0.689 / 0.691 与本表 0.569 / 0.519 混在一起。

## 对抗样本初步评估（白盒，仅验证集）

在同一个 433 张验证集、同一个固定 640×640（`rect=False`）协议下，直接对 YOLO 的检测损失（box + cls + dfl，权重取自训练参数）求输入图像的梯度，做无目标白盒攻击。模型权重和真实标签都不变，只改输入图像；`ε` 是 L∞ 扰动上限（例如 `2/255` = 每个像素通道最多改 2 个灰度级）。实现使用 PyTorch autograd 手写，没有改用 CIFAR-10 分类替代。

| 攻击条件（验证集 433 张） | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 干净图 | 0.979 | 0.966 | 0.986 | 0.569 |
| FGSM，ε=0.5/255 | 0.879 | 0.882 | 0.869 | 0.338 |
| FGSM，ε=1/255 | 0.835 | 0.841 | 0.820 | 0.293 |
| FGSM，ε=2/255 | 0.788 | 0.797 | 0.766 | 0.256 |
| FGSM，ε=4/255 | 0.763 | 0.781 | 0.750 | 0.247 |
| FGSM，ε=8/255 | 0.783 | 0.790 | 0.776 | 0.255 |
| PGD，ε=2/255（α=0.5/255，10 步） | 0.0943 | 0.115 | 0.028 | 0.00389 |

- FGSM 用一个输入梯度符号步将检测损失变大；`ε=2/255` 时 mAP50-95 从 0.569 降到 0.256。ε 总体越大性能越差；4→8 的小幅回升是单步攻击在该数据上的非单调波动，不改变结论。
- PGD 在同一 `ε` 预算内重复 10 步小步更新并投影回扰动范围；同样 `ε=2/255` 时 mAP50-95 降到 0.00389，明显强于 FGSM。这不是 `ε` 变大，而是优化更充分。
- 结果仅为**白盒、无目标、L∞ 输入扰动**的初步评估。没有对抗训练或防御，没有做黑盒/迁移、JPEG 压缩、缩放或物理世界测试；不能据此声称模型“具备对抗鲁棒性”或“已被全面攻破”。
- 可复现脚本：[scripts/fgsm_yolo.py](scripts/fgsm_yolo.py)、[scripts/pgd_yolo.py](scripts/pgd_yolo.py)。对抗数据生成在 `runs/adversarial/`（不纳入 Git）。示例：

```text
python scripts\fgsm_yolo.py --eps255 2 --out runs/adversarial/fgsm_e2
python scripts\pgd_yolo.py --eps255 2 --alpha255 0.5 --steps 10 --out runs/adversarial/pgd_e2_s10
```

## 限制

- 仅在同一个公开数据集的内部划分上评估，没有外部数据或真实工程现场验证。
- 只检测一个类别 `crack` 的矩形框，不测裂缝宽度、深度或结构安全。
- 指标受评估设置影响，报告时必须注明 `imgsz` 和 `rect`。
- ONNX 运行时验证使用 CPU；GPU/ONNX 的部署速度、吞吐量以及量化精度未评估。
- 对抗评估仅限验证集上的白盒 FGSM/PGD 入门实验，没有防御、对抗训练或真实场景鲁棒性结论。

## 引用

```text
António Raimundo. Crack Detection Dataset (v2). Roboflow Universe, 2023.
https://universe.roboflow.com/antonio-raimundo/crack-detection-y5kyg
License: CC BY 4.0.
```
