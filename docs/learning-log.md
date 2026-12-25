# YOLOv8 混凝土裂缝检测项目：全流程步骤与学习记录

> 实验日期：2026-12-21  
> 文档整理日期：2026-12-25  
> 项目目录：`E:\yolo-crack`  
> 当前状态：阶段 0–5 已完成（阶段 5 是验证集上的白盒 FGSM/PGD 入门评估，不是完整对抗鲁棒性证明）。
>
> **主评估协议（2026-12-25 确定）：** 固定 640×640 输入、`rect=False`，其余沿用 Ultralytics 验证默认设置。此前默认 `rect=True` 得到的较高指标保留为辅助记录（见 4.1、4.3），不与主协议混用。

## 0. 先看结论

这个项目要跑通的最小闭环是：

**准备环境 → 用预训练模型跑通一张图 → 整理带框的裂缝数据 → 微调 YOLOv8n → 在留出数据上评估。**

| 阶段 | 做了什么 | 当前结论 |
|---|---|---|
| 0 环境 | 建 conda 虚拟环境，安装 PyTorch 和 ultralytics | GPU 环境可用 |
| 1 预训练推理 | 用 COCO 预训练的 `yolov8n.pt` 推理 `bus.jpg` | 单图推理链路跑通；此时还不认识“裂缝” |
| 2 数据 | 下载建筑裂缝数据集，把 COCO 标注转成 YOLO 标注并校验 | 2134 张图，全部有合法标签 |
| 3 微调 | 先跑 3 轮冒烟，再正式跑 30 轮 | 训练完成，保存了 `best.pt`；随后在验证集/测试集评估（见阶段 4） |
| 4 评估与交付 | 测试集评估、ONNX、Git/README | 已完成：主协议验证/测试、ONNX 一致性、README、GitHub 推送 |
| 5 对抗评估 | 白盒 FGSM/PGD 入门（验证集） | 已有 ε 与指标变化；白盒示例，不是鲁棒性保证 |

### 当前主成绩单：固定 640×640（`rect=False`）

**验证集（433 张，用于训练中选模型）**——用 `rect=False` 的 PyTorch 验证实测，且与 ONNX 完全一致：

| 指标 | 验证集 |
|---|---:|
| Precision（P） | 0.979 |
| Recall（R） | 0.966 |
| mAP50 | 0.986 |
| mAP50-95 | 0.569 |

**测试集（211 张，训练与选模型均未使用）**——用导出的 `best.onnx`、固定 640×640（`rect=False`）实测：

| 指标 | 测试集 |
|---|---:|
| Precision（P） | 0.970 |
| Recall（R） | 0.931 |
| mAP50 | 0.971 |
| mAP50-95 | 0.519 |

测试集比验证集：P -0.009、R -0.035、mAP50 -0.015、mAP50-95 -0.050。测试集略低，存在一定泛化差距，但没有断崖式下降；这仍只是同一个数据集的内部划分，不能代表外部真实工程数据。**主报告使用这张表。**

**补充记录（非主协议）：** Ultralytics 默认 `rect=True` 的验证设置会把这些 640×640 图变成 672×672（加填充）。在该默认设置下，`best.pt` 验证集为 P=0.97435、R=0.96518、mAP50=0.99223、mAP50-95=0.68916；首次测试集评估为 P=0.942、R=0.931、mAP50=0.978、mAP50-95=0.691。这两组数字是真实的，但不能和固定 640×640 主协议的结果混在同一张排名表里；详见 4.1—4.3。

当前最终权重与导出：`E:\yolo-crack\runs\detect\crack_v8n_e30\weights\best.pt`；ONNX 为同目录下的 `best.onnx`（opset 12、输入 640×640）。在相同验证协议下，ONNX 的验证集指标与 PyTorch 完全一致。

**现在可以准确地说：**

> 在本项目 433 张验证集与 211 张测试集图片上，使用固定 640×640（`rect=False`）的 Ultralytics 验证设置，基于 COCO 预训练的 YOLOv8n 经 30 个 epoch 微调后，对 `crack` 类的验证集结果为 P=0.979、R=0.966、mAP50=0.986、mAP50-95=0.569；测试集结果为 P=0.970、R=0.931、mAP50=0.971、mAP50-95=0.519。同协议下 ONNX 验证结果与 PyTorch 一致。外部数据、真实工程现场与部署性能尚未验证。

**现在还不能说：**

- 不能把内部测试集的数字外推为其他工程、其他拍摄条件下的泛化性能；
- 不能说模型已经能用于工程验收、测量裂缝宽度或结构安全判断；
- 不能给出真实场景速度、SOTA 或对抗鲁棒性结论（FGSM/PGD 尚未开始）；
- 不能把阶段 1 的 6.8 ms 当成裂缝检测模型的综合速度；
- 不能把默认 `rect=True` 的验证/测试数字与固定 640×640 主协议数字混用。

另外，所用数据源叫 **building-cracks（建筑裂缝）**。它是否覆盖了足够多的混凝土结构、表面类型与拍摄条件，还需要在 README 里如实说明范围，不能直接等同于全部混凝土工程场景。

---

## 1. 环境与当前产物

### 1.1 环境快照

| 项目 | 实际值 |
|---|---|
| 操作系统 | Windows 11（`yolo checks` 报告 `Windows-11-10.0.26300-SP0`） |
| CPU | 12th Gen Intel Core i7-12650H，16 个逻辑 CPU |
| 内存 | 15.73 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB 显存 |
| 显卡驱动 | NVIDIA-SMI / KMD 621.40；CUDA UMD 13.5 |
| 包管理 | Anaconda / conda 25.11.0 |
| 虚拟环境 | `yolo-crack`，位置 `D:\anaconda\envs\yolo-crack` |
| Python | 3.12.16（虚拟环境中） |
| PyTorch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| ultralytics | 8.4.251 |
| `yolo checks` 报告的 CUDA 运行时 | 12.8 |

**专业说法：** 这是 Windows 11 + Conda 虚拟环境 + PyTorch CUDA 构建 + Ultralytics YOLOv8。  
**通俗解释：** 我们给这个项目单独准备了一个“工具箱”，装上会调用 NVIDIA 显卡的 PyTorch，再装上 YOLO 的工具包。

几个容易混的点：

- `nvidia-smi` 里的 **CUDA UMD Version 13.5** 表示显卡驱动支持到的 CUDA 上限，不是“已经单独装了 CUDA 13.5”。
- `torch` 版本里的 **+cu128** 表示这份 PyTorch 是 CUDA 12.8 构建；PyTorch 的 Windows 预编译包会带上自己需要的 CUDA 运行库，所以不需要另外安装 CUDA Toolkit。
- `CUDA available: True` 只说明 PyTorch 能调用到 GPU，**不说明模型已经训练好，更不说明检测效果好**。

### 1.2 现在磁盘上有什么

```text
E:\yolo-crack\
├─ yolov8n.pt                         # 下载的 COCO 预训练权重
├─ bus.jpg                            # 阶段 1 的示例图片
├─ scripts\
│  ├─ coco_to_yolo.py                 # COCO JSON → YOLO 标签的转换脚本
│  └─ check_yolo_labels.py            # 标签格式检查脚本
├─ datasets\
│  ├─ raw\{train,valid,test}.zip      # 官方原始压缩包
│  ├─ coco\{train,valid,test}\        # 解压后的 COCO 格式数据（图片 + _annotations.coco.json）
│  └─ crack_yolo\
│     ├─ images\{train,val,test}\     # 1490 / 433 / 211 张图
│     ├─ labels\{train,val,test}\     # 同样数量的 .txt 标签
│     └─ data.yaml                    # Ultralytics 读取的数据集配置
└─ runs\
   ├─ detect\
   │  ├─ predict\bus.jpg              # 阶段 1 的预训练推理标注图
   │  ├─ crack_v8n_e3\                # 3 轮冒烟训练
   │  └─ crack_v8n_e30\               # 30 轮正式训练
   │     ├─ weights\best.pt           # 验证集表现最好的权重
   │     ├─ weights\last.pt           # 最后一轮保存的权重
   │     ├─ weights\best.onnx         # 导出的 ONNX 模型（opset 12，640×640）
   │     ├─ results.csv               # 每个 epoch 的损失和验证指标
   │     └─ 曲线图、混淆矩阵等
   └─ eval\
      └─ test_e30\                    # 测试集最终评估：曲线、混淆矩阵、预测对比图等
```

当前还没有：

- ONNX 的运行时验证结果（文件已经导出）；
- Git 仓库、README、requirements.txt；
- 任何 FGSM/PGD 结果。

---

## 2. 分阶段操作记录

### 阶段 0：环境检查与安装

#### 0.1 先确认终端和 conda

**做了什么**

- 在普通“命令提示符（CMD）”里运行 `python --version`，看到 `Python 3.12.10`。
- 在同一个 CMD 里运行 `conda --version`，出现：

```text
'conda' 不是内部或外部命令，也不是可运行的程序
或批处理文件。
```

- 改从开始菜单打开 **Anaconda Prompt**，再运行 `conda --version`，得到 `conda 25.11.0`。

**专业说法：** 当前 shell 的 PATH 中找不到 `conda` 可执行文件；Anaconda Prompt 启动时会完成 conda 的环境初始化。  
**通俗解释：** 电脑里有 conda，但普通 CMD 那扇“门”不知道它在哪；Anaconda Prompt 那扇门知道。  
**结论：** 本项目所有与 conda、PyTorch、YOLO 有关的命令都在 **Anaconda Prompt** 里执行。

#### 0.2 创建并进入虚拟环境

实际使用的命令：

```text
conda create -n yolo-crack python=3.12 -y
conda activate yolo-crack
python --version
```

**实际结果**

- 环境位置：`D:\anaconda\envs\yolo-crack`
- 激活后提示符前出现 `(yolo-crack)`
- 环境内 Python：`Python 3.12.16`

**专业说法：** 创建了一个名为 `yolo-crack` 的 conda 虚拟环境，里面有独立的 Python 3.12 解释器和后续 pip 包目录。  
**通俗解释：** 给这个项目单独准备一个工具箱，以后装的东西不会弄乱 base 环境。

**小插曲：** 有一次把 `conda activate yolo-crack` 粘贴成了重复的一段，出现 `ArgumentError: activate does not accept more than one argument`。这是粘贴重复造成的，第一次激活失败但环境没有损坏；重新只输入一次就成功了。  
**注意：** 出现“有新版本 conda 26.11.0”的提示只是更新提醒，当时没有必要升级 conda。

#### 0.3 检查 NVIDIA 显卡驱动

实际命令：

```text
nvidia-smi
```

**实际结果（关键部分）**

```text
NVIDIA-SMI 621.40        KMD Version: 621.40        CUDA UMD Version: 13.5
0  NVIDIA GeForce RTX 4060 ...  WDDM    8188MiB
```

当时桌面程序占用了约 1437 MiB 显存，这不妨碍后面用 GPU 训练小模型。

**专业说法：** 驱动正常工作，CUDA 用户态驱动（CUDA UMD）版本为 13.5，GPU 可用显存 8188 MiB。  
**通俗解释：** 系统已经能同时认到这块 4060 显卡和它的驱动，为 PyTorch 使用 GPU 打好了底座。  
**边界：** 这一步只是看驱动，不是安装 CUDA Toolkit，也不是验证 PyTorch 或训练。

#### 0.4 安装支持 GPU 的 PyTorch

实际安装命令：

```text
python -m pip install --timeout 300 torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

实际验证命令：

```text
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

**实际输出**

```text
torch: 2.7.1+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

**专业说法：** 固定版本安装了 CUDA 12.8 构建的 PyTorch 和与之匹配的 torchvision；`torch.cuda.is_available()` 返回真，CUDA 设备为 RTX 4060 Laptop GPU。  
**通俗解释：** 检查通过：PyTorch 能看见并调用 4060；`cu128` 这份包里已经带了 CUDA 运行库，不需要另外下载 CUDA Toolkit。  
**不能推出：** 还不能说明模型训练成功或准确率高。

#### 0.5 安装 ultralytics 并做环境自检

实际命令：

```text
python -m pip install ultralytics
yolo checks
```

**实际输出（关键部分）**

```text
Ultralytics 8.4.251  Python-3.12.16 torch-2.7.1+cu128 CUDA:0 (NVIDIA GeForce RTX 4060 Laptop GPU, 8188MiB)
Setup complete (16 CPUs, 15.7 GB RAM, 196.5/220.9 GB disk)
```

`yolo checks` 还列出了 Python 3.12.16、torch 2.7.1+cu128、torchvision 0.22.1+cu128，以及对应的安装路径 `D:\anaconda\envs\yolo-crack\Lib\site-packages\ultralytics`。

**专业说法：** Ultralytics 的 YOLO 命令行工具和模型接口可在该虚拟环境中使用，并识别到 CUDA 设备。  
**通俗解释：** 工具箱装齐了：模型框架、GPU 版本 PyTorch 和 YOLO 命令行都能用了。  
**阶段 0 结论：** 通过。

---

### 阶段 1：用预训练 YOLOv8n 跑通单图推理

#### 1.1 第一次自动下载权重失败

最开始尝试的是一条“自动下载模型 + 自动下载示例图”的命令：

```text
yolo predict model=yolov8n.pt source="https://ultralytics.com/images/bus.jpg" device=0
```

它连续尝试了 3 次下载 GitHub 上的权重，最后报错的核心是：

```text
SSLCertVerificationError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate
```

**专业说法：** Python 通过 HTTPS 请求 GitHub 资源时，在 TLS 证书校验阶段失败；程序自动重试后抛出 `ConnectionError`。  
**通俗解释：** 不是模型或显卡坏了，而是“去下载文件时证书没认过”。只凭这条日志还不能确定是网络环境、代理还是本机证书库的哪一层导致。  
**处理原则：** **不关闭 SSL 证书校验**，改用浏览器人工下载同一份官方文件，再从本地路径推理。

实际做法：

1. 在浏览器中打开报错信息里的官方地址，下载 `yolov8n.pt`，放到 `E:\yolo-crack\`；
2. 下载官方 `https://ultralytics.com/images/bus.jpg`，也放进 `E:\yolo-crack\`；
3. 用本地文件运行推理。

#### 1.2 本地文件推理成功

实际命令：

```text
yolo predict model="E:\yolo-crack\yolov8n.pt" source="E:\yolo-crack\bus.jpg" device=0
```

**实际输出（关键部分）**

```text
Ultralytics 8.4.251  Python-3.12.16 torch-2.7.1+cu128 CUDA:0 (NVIDIA GeForce RTX 4060 Laptop GPU, 8188MiB)
YOLOv8n summary (fused): 72 layers, 3,151,904 parameters, 0 gradients, 8.7 GFLOPs

image 1/1 E:\yolo-crack\bus.jpg: 640x480 4 persons, 1 bus, 1 stop sign, 6.8ms
Speed: 58.3ms preprocess, 6.8ms inference, 16.1ms postprocess per image at shape (1, 3, 640, 480)
Results saved to E:\yolo-crack\runs\detect\predict
```

推理后的标注图：`E:\yolo-crack\runs\detect\predict\bus.jpg`

**专业说法：** `yolov8n.pt` 是在 COCO 80 类上训练的预训练检测权重；模型输出检测框、类别和置信度。  
**通俗解释：** 这个模型像一个“一般物体识别新手”，认识人、公交车、停车牌等，但 COCO 里没有“裂缝”这一类，所以不能直接准确检测裂缝。阶段 1 只是验证“图片 → 模型 → 框和类别 → 保存结果”的流程。

**关于 6.8ms：** 这是这一次、在 RTX 4060 Laptop 上、`bus.jpg` 这张图的模型推理部分耗时，不含完整的数据加载、预处理/后处理全局流程、训练、评估或生产服务开销。它不是裂缝模型的性能结论，也不能用来和论文速度直接比较。

**阶段 1 结论：** 预训练单图推理链路跑通；不代表会检测裂缝。

---

### 阶段 2：获取并整理裂缝数据集

#### 2.1 数据源：从 Roboflow 切换到 Hugging Face 镜像

最初在 Roboflow Universe 找到一个候选（`ta-8behn/crack-detection-ypnwo`，页面显示 Object Detection、2944 images、CC BY 4.0），但注册时持续发生网络错误，没有完成下载，也没有使用该数据。

最终使用的数据：

| 项目 | 内容 |
|---|---|
| 数据集 | **Crack Detection Dataset v2**（建筑裂缝） |
| 原始作者/来源 | António Raimundo，Roboflow Universe |
| 实际下载位置 | Hugging Face 数据集 `lipi17/building-cracks` 的镜像 `hf-mirror.com` |
| 任务 | Object Detection（目标检测，矩形框标注） |
| 类别 | 1 类：`crack` |
| 总图片数 | 2134 张 |
| 原始划分 | train 1490 / valid 433 / test 211 |
| 许可证 | **CC BY 4.0** |
| 原始标注格式 | COCO JSON（每张图片对应标注文件） |
| 数据描述中的预处理 | 图片经 Roboflow 自动定向、缩放到 640×640；无在线数据增强 |

**专业说法：** 这是一个单类别目标检测数据集，采用公开的 CC BY 4.0 许可，原始划分和标注均为 Roboflow 导出格式。  
**通俗解释：** 我们换了一个不用 Roboflow 登录、能从 Hugging Face 镜像直接下载的公开数据集；里面有 2134 张建筑裂缝图，每张都有人画好了框。  
**许可提醒：** 如果公开仓库或报告里使用这份数据，必须按 CC BY 4.0 署名、注明来源并说明是否修改了标注格式（本项目改了格式）。不能声称数据是自己采集的。

#### 2.2 下载原始压缩包

三个直链分别对应训练、验证、测试原始压缩包：

```text
https://hf-mirror.com/datasets/lipi17/building-cracks/resolve/main/data/train.zip
https://hf-mirror.com/datasets/lipi17/building-cracks/resolve/main/data/valid.zip
https://hf-mirror.com/datasets/lipi17/building-cracks/resolve/main/data/test.zip
```

保存到 `E:\yolo-crack\datasets\raw\`，之后用 `dir` 核对的实际结果是：

```text
train.zip    47,558,349 字节
valid.zip    13,390,910 字节
test.zip      6,617,386 字节
合计         67,566,645 字节
```

**专业说法：** 下载文件后对长度进行完整性核对。  
**通俗解释：** 文件大小和镜像列出的一致，说明三个包没有明显缺块或下成错误页面。

#### 2.3 解压并查看 COCO 标注

实际解压命令：

```text
python -m zipfile -e E:\yolo-crack\datasets\raw\train.zip E:\yolo-crack\datasets\coco\train
python -m zipfile -e E:\yolo-crack\datasets\raw\valid.zip E:\yolo-crack\datasets\coco\valid
python -m zipfile -e E:\yolo-crack\datasets\raw\test.zip E:\yolo-crack\datasets\coco\test
```

训练集标注文件位置：`E:\yolo-crack\datasets\coco\train\_annotations.coco.json`

读取后看到的实际内容（节选）：

```text
images: 1490
annotations: 1490
categories: [{'id': 0, 'name': 'crack', 'supercategory': 'soil'}]

first image:
{'id': 0, 'license': 1, 'file_name': 'crack-1067-_jpg.rf.001ff986592994fda791fee8c5a4cd7a.jpg',
 'height': 640, 'width': 640, 'date_captured': '2023-02-10T15:51:15+00:00'}

first annotation:
{'id': 0, 'image_id': 0, 'category_id': 0, 'bbox': [112, 0, 326.5, 637],
 'area': 207980.5, 'segmentation': [], 'iscrowd': 0}
```

**专业说法：**

- `images` 记录每张图片的文件名、宽高和图片 id；
- `annotations` 用 `image_id` 把框关联回图片，用 `category_id` 关联到类别；
- COCO 的 `bbox` 是 `[x_min, y_min, width, height]`，单位为像素，`(x_min, y_min)` 是框的左上角；
- `categories` 中的 `supercategory: 'soil'` 是原数据集附带的元信息，本项目只使用 `id: 0` 和 `name: 'crack'`。

**通俗解释：**

- 这像一张“图像清单 + 每张图上的框清单 + 类别清单”；
- 第一个框从图片左边 112 像素、顶部 0 像素开始，宽 326.5、高 637 像素；
- **COCO 标签本身还不是 YOLO 训练标签**，必须转换。

#### 2.4 弄懂 COCO → YOLO 的坐标转换

COCO 的 `bbox = [x_min, y_min, width, height]` 是像素坐标；YOLO 对每个框写一行：

```text
class_id cx cy w h
```

其中 `cx/cy` 是框的中心点，且四个数都除以图片宽高，落在 0–1 之间：

```text
cx = (x_min + width / 2) / W
cy = (y_min + height / 2) / H
w  = width / W
h  = height / H
```

用第一个框 `[112, 0, 326.5, 637]` 和图片尺寸 `W=640, H=640` 计算：

```text
cx = (112 + 326.5 / 2) / 640 = 0.430078125
cy = (0 + 637 / 2) / 640     = 0.49765625
w  = 326.5 / 640             = 0.51015625
h  = 637 / 640               = 0.9953125
```

因为是唯一的类别，类别编号为 `0`。保留 6 位小数后，实际写入的标签是：

```text
0 0.430078 0.497656 0.510156 0.995313
```

**专业说法：** 将绝对像素坐标转换为归一化的中心坐标，消除图片分辨率对坐标数值的影响。  
**通俗解释：** 不只说“框在哪个像素”，而是说“框的中心在图片宽度的 43%、高度的 49.8% 的位置，宽约占图片的一半，高几乎占满整张图”。以后图片换分辨率也能对应得上。

#### 2.5 写转换脚本并生成 YOLO 数据集

实际脚本：`E:\yolo-crack\scripts\coco_to_yolo.py`

脚本主要做这些事：

1. 按 `train → train`、`valid → val`、`test → test` 处理三个切分；
2. 读取对应目录下的 `_annotations.coco.json`；
3. 把原始 `category_id` 映射成从 0 开始的 YOLO 类别编号，并检查三个切分里的类别是否一致；
4. 按 `image_id` 把标注分组到每张图片；
5. 把图片复制到 `datasets\crack_yolo\images\<split>\`；
6. 把边界裁剪到图片内部，跳过宽或高为 0 的退化框，再把中心坐标和宽高归一化；
7. 为每张图片写一个同名的 `.txt` 标签到 `datasets\crack_yolo\labels\<split>\`；
8. 生成 `data.yaml`。

实际运行：

```text
cd /d E:\yolo-crack
python scripts\coco_to_yolo.py
```

**实际输出**

```text
train->train: images=1490, labels=1490, boxes=1490, skipped=0
valid->val: images=433, labels=433, boxes=433, skipped=0
test->test: images=211, labels=211, boxes=211, skipped=0
classes: ['crack']
wrote: E:\yolo-crack\datasets\crack_yolo\data.yaml
```

生成的 `data.yaml` 实际内容：

```yaml
path: E:/yolo-crack/datasets/crack_yolo
train: images/train
val: images/val
test: images/test
nc: 1
names: ["crack"]
```

**专业说法：** 数据集采用 Ultralytics 的标准检测目录结构；`data.yaml` 声明数据集根目录、三个图像目录、类别数 `nc=1` 和类别名。  
**通俗解释：** 现在 YOLO 知道了三件事：训练图在哪、验证图在哪、只有“crack”这一种框。`valid` 被重命名为更常见的 `val`。

**注意：** `path:` 写的是绝对路径 `E:/yolo-crack/datasets/crack_yolo`。如果以后把项目挪到别的位置，要重新生成或修改这个路径。

#### 2.6 标签格式校验

实际检查脚本：`E:\yolo-crack\scripts\check_yolo_labels.py`

它逐个读取 `.txt` 标签，检查：

- 每行是否恰好 5 列：`类别 cx cy w h`；
- 类别是否为 `0`（本数据唯一的 `crack`）；
- 四个数是否在 0–1 之间，宽高是否大于 0；
- 框的四条边经过反算后有没有跑出图片范围（允许 0.0001 的容差）。

运行结果：

```text
train boxes 1490 bad 0
  range 0.0797 1.0
val boxes 433 bad 0
  range 0.1199 1.0
test boxes 211 bad 0
  range 0.1 1.0
```

同时确认：每个 split 的图片数 = 标签文件数 = 框数；每个标签文件都恰好写了一行，说明当前数据中每张图有 1 个标注框。抽查的第一个训练标签与手算完全一致：

```text
sample: crack-1067-_jpg.rf.001ff986592994fda791fee8c5a4cd7a.txt
0 0.430078 0.497656 0.510156 0.995313
```

**专业说法：** 对转换后的检测标签做结构、类别和坐标合法性校验。  
**通俗解释：** 检查所有标签是不是 5 列、有没有写错类别、坐标有没有超出 0–1，结果没有发现坏样本。

**整理文档时补充的核验（2026-12-25）：** 对全部 2134 张图片计算 SHA-256，哈希去重后仍是 2134 个，没有发现完全相同的图片跨 split 重复。**未做**近重复、相似帧或图像来源层面的泄漏审查，因此报告里不要把“无精确重复”夸大成“完全没有数据泄漏”。

**阶段 2 结论：** 通过。图片数量、标签数量、YOLO 格式和数值范围都已实际核对。

---

### 阶段 3：微调 YOLOv8n

#### 3.1 先做 3 个 epoch 的冒烟训练

实际命令：

```text
yolo detect train data="E:/yolo-crack/datasets/crack_yolo/data.yaml" model="E:/yolo-crack/yolov8n.pt" epochs=3 imgsz=640 batch=8 device=0 workers=2 seed=0 project="E:/yolo-crack/runs/detect" name=crack_v8n_e3
```

**专业说法：** 从 COCO 预训练的 YOLOv8n 权重开始做迁移学习；由于新数据集只有 1 类，模型会在加载时把 80 类检测头替换成 1 类检测头。  
**通俗解释：** 用一个已经会看图的模型当起点，把最后“给物体分类的那一层”改成只要判断 `crack`，再用我们的裂缝图继续教它。日志里的

```text
Overriding model.yaml nc=80 with nc=1
```

就是“把 80 类改成 1 类”，是正常现象。

**实际结果（来自 `crack_v8n_e3\results.csv`）**

| epoch | P | R | mAP50 | mAP50-95 | val/box_loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.60021 | 0.66282 | 0.5596 | 0.20611 | 1.91574 |
| 2 | 0.88863 | 0.71868 | 0.82857 | 0.39827 | 1.83359 |
| 3 | 0.82190 | 0.90593 | 0.87470 | 0.46280 | 1.38989 |

- 训练耗时输出：`3 epochs completed in 0.018 hours`（约 65 秒）
- 训练结束后对 `best.pt` 的控制台验证输出：`433 images / 433 instances, P=0.823, R=0.905, mAP50=0.876, mAP50-95=0.464`
- 保存了 `weights\best.pt` 和 `weights\last.pt`（当时各 6,501,674 字节）

**注意：** `results.csv` 的 epoch 3 是训练过程中的验证指标，控制台最后那次是对 `best.pt` 的再次验证，所以小数末位会有极小差别；引用时要注明来源，不能混为两个不同实验结果。3 轮只是冒烟测试，**不是最终成绩**。

#### 3.2 正式训练 30 个 epoch

实际命令：

```text
cd /d E:\yolo-crack
yolo detect train data="E:/yolo-crack/datasets/crack_yolo/data.yaml" model="E:/yolo-crack/yolov8n.pt" epochs=30 imgsz=640 batch=8 device=0 workers=2 seed=0 patience=10 project="E:/yolo-crack/runs/detect" name=crack_v8n_e30
```

**训练配置（来自保存的 `args.yaml`）**

| 参数 | 值 | 通俗解释 |
|---|---|---|
| `epochs` | 30 | 最多看训练集 30 遍 |
| `patience` | 10 | 验证指标连续 10 轮没提升就早停；本次没有早停 |
| `imgsz` | 640 | 输入图片边长 |
| `batch` | 8 | 每次一起处理 8 张图；受 8GB 显存限制的安全选择 |
| `device` | 0 | 用第一块 NVIDIA GPU |
| `workers` | 2 | 数据加载子进程数 |
| `seed` | 0 | 随机种子，尽量便于复现 |
| `pretrained` | true | 从 COCO 预训练权重开始 |
| `optimizer` | auto | 让 Ultralytics 自动选择优化器 |
| `lr0` / `lrf` | 0.01 / 0.01 | 初始学习率 / 末期学习率比例 |
| `amp` | true | 自动混合精度，节省显存、加速 |
| `plots` | true | 生成曲线和混淆矩阵等图 |

训练时其余数据增强等设置在未显式修改时采用 Ultralytics 默认值。验证集和测试集不做训练时的数据增强。

**实际结果**

- 30 个 epoch 全部完成，没有触发早停；
- `time` 列最后为 1091.01 秒，约 18.2 分钟；
- 保存：
  - `E:\yolo-crack\runs\detect\crack_v8n_e30\weights\best.pt`
  - `E:\yolo-crack\runs\detect\crack_v8n_e30\weights\last.pt`
  - 两者各 6,505,130 字节；**文件大小相同不代表文件内容相同**，本次 SHA-256 不同。
- 训练指标、验证指标和曲线均保存在 `E:\yolo-crack\runs\detect\crack_v8n_e30\`。

**几个关键 epoch 的验证集指标**

| epoch | P | R | mAP50 | mAP50-95 | val/box_loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4831 | 0.5427 | 0.4838 | 0.1694 | 1.9013 |
| 10 | 0.7639 | 0.8218 | 0.8650 | 0.4754 | 1.3950 |
| 20 | 0.9228 | 0.9122 | 0.9633 | 0.6028 | 1.2679 |
| 30 | **0.9744** | **0.9652** | **0.9922** | **0.6892** | **1.0727** |

完整的 30 轮验证结果见文末附录 A。

**`best.pt` 是怎么选的？**

- Ultralytics 在每个 epoch 后在**验证集**上评估，并按验证集 fitness（检测任务通常综合 mAP50 和 mAP50-95，主要看更严格的 mAP50-95）保存最佳权重。
- 这完全不同于拿测试集挑模型。测试集被保留下来，只用于最终一次性评估。
- 本次 `results.csv` 中第 30 轮验证指标最高，训练到此结束；虽然没有早停，但最后几轮的提升已经变小。**不能说它已经完全收敛，也不能说再加 epoch 一定更好。**

#### 3.3 过拟合判断

**专业说法：** 过拟合指模型在训练集上表现很好，但在未见过的验证集上变差；常见信号是训练损失继续下降而验证损失回升、验证集 mAP 停滞或下降。  
**通俗解释：** 就是把练习题背下来了，但模拟考试越来越差。

从 30 轮实际记录看：

- `train/box_loss` 从 1.31717 降到 0.93984；
- `val/box_loss` 从 1.9013 降到 1.0727；
- 验证集 mAP50 从 0.48377 升到 0.99223，mAP50-95 从 0.16935 升到 0.68916；
- 中间有几次小波动（如第 12→13 轮 mAP 下降，之后又回升），但整体没有出现“训练继续变好、验证持续变差”的典型过拟合形态；
- 最高验证指标出现在最后一轮，说明模型可能还没有完全收敛，但继续加训练轮数的收益递减，本项目按最小闭环停在 30 轮。

**结论：** 目前没有观察到明显过拟合。2026-12-25 的测试集结果与验证集接近（见 4.1），但仍只代表同一数据集内部划分，不能等同于外部泛化性能。

---

### 阶段 4：评估与工程化（进行中）

#### 4.1 首次测试集评估（默认 `rect=True`，辅助记录）

第一次运行评估命令前，在窗口里遇到：

```text
'yolo' 不是内部或外部命令，也不是可运行的程序
或批处理文件。
```

当时没有在 `(yolo-crack)` 环境里；重新打开 Anaconda Prompt 并执行 `conda activate yolo-crack`，确认 `where yolo` 指向 `D:\anaconda\envs\yolo-crack\Scripts\yolo.exe` 后恢复正常。没有重装任何包。

**实际命令**

```text
cd /d E:\yolo-crack
yolo detect val model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.pt" data="E:/yolo-crack/datasets/crack_yolo/data.yaml" split=test imgsz=640 batch=8 device=0 workers=2 project="E:/yolo-crack/runs/eval" name=test_e30
```

**实际结果**

- 使用最终 `best.pt`：`Ultralytics 8.4.251`、`torch 2.7.1+cu128 CUDA:0`、`NVIDIA GeForce RTX 4060 Laptop GPU, 8188MiB`；
- 模型摘要：73 layers，3,132,707 parameters，8.6 GFLOPs；
- 扫描 `...\labels\test`：**211 images**；结果表 `all` 一行是 **211 images / 211 instances**（确认是测试集，不是 433 张验证集）；
- 测试集 `all`：**P=0.942，R=0.931，mAP50=0.978，mAP50-95=0.691**（控制台保留 3 位小数）；
- 本次验证模式的耗时：2.2 ms preprocess、5.8 ms inference、0.0 ms loss、2.5 ms postprocess / image（仅本次评估的 GPU 计时，不是生产端到端速度）；
- `Results saved to E:\yolo-crack\runs\eval\test_e30`，目录中有 12 个文件，包括 PR/F1/P/R 曲线、混淆矩阵、`val_batch*_labels.jpg` 和 `val_batch*_pred.jpg`。

日志前缀写 `val:` 是因为 Ultralytics 使用验证模式；真正使用的是 `split=test`，扫描目录为 `labels\test`，图片数为 211，结果目录为 `test_e30`，所以这是**测试集评估**。

**验证集与测试集对比**

| 指标 | 验证集（第 30 轮） | 测试集（控制台） | 差值/说明 |
|---|---:|---:|---|
| P | 0.97435 | 0.942 | 略低 0.032 |
| R | 0.96518 | 0.931 | 略低 0.034 |
| mAP50 | 0.99223 | 0.978 | 略低 0.014 |
| mAP50-95 | 0.68916 | 0.691 | 基本持平（约 +0.002） |

**当时的解读：** 测试集指标比验证集略低，但差距有限，没有出现显著的泛化崩坏。后来在 ONNX 核对时发现本轮用的是默认 `rect=True`（批形状 672×672）；统一主协议后，最终测试记录见 4.4。本轮数字仅作为辅助对照保留，不与主协议混用。

#### 4.2 ONNX 导出（2026-12-25 已完成；运行时核对见 4.3）

**实际命令**

```text
cd /d E:\yolo-crack
yolo export model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.pt" format=onnx imgsz=640 opset=12 simplify=True device=0
```

**实际结果**

- 从最终 `best.pt` 导出，模型摘要仍是 73 layers、3,132,707 parameters、8.6 GFLOPs；
- PyTorch 侧输入形状 `(1, 3, 640, 640)`，输出形状 `(1, 5, 8400)`；
- Ultralytics 检测到缺少 ONNX 导出依赖后自动安装：`onnx 1.24.0`、`onnxruntime-gpu 1.26.0`、`onnxslim 0.1.101`、`protobuf 7.37.1` 及若干 CUDA 12.9 运行库；安装耗时约 87.5 秒后导出成功；
- 日志曾提示 `Restart runtime or rerun command for updates to take effect`。这是新装包需要新进程才能被导入的提醒；导出命令本身已成功，后续新开命令会使用新安装的包；
- `ONNX: starting export with onnx 1.24.0 opset 12...`
- `ONNX: slimming with onnxslim 0.1.101...`
- `ONNX: export success 90.3s, saved as 'E:\yolo-crack\runs\detect\crack_v8n_e30\weights\best.onnx' (12.2 MB)`
- `dir` 确认：`best.onnx` 为 12,773,071 字节；`best.pt` 和 `last.pt` 仍各为 6,505,130 字节；
- 本次没有修改、替换或重训原 PyTorch 权重。

**形状怎么看**

- 输入 `(1, 3, 640, 640)`：1 张图、3 个 RGB 通道、640×640 像素；
- 输出 `(1, 5, 8400)`：YOLOv8 在 3 个特征尺度上共产生 8400 个候选位置（80² + 40² + 20² = 8400），每个位置 5 个数（4 个框参数 + 1 个 `crack` 类别分数）；
- 这是**未经过 NMS 的原始检测张量**。实际框筛选与 NMS 由 Ultralytics 推理封装/后处理完成，不等于“8400 个裂缝”。

#### 4.3 ONNX 对比中的关键发现：评估协议 `rect` 必须一致（2026-12-25 诊断）

第一次对比使用两份默认命令：

```text
yolo detect val model="...\best.pt" data="...\data.yaml" split=val imgsz=640 batch=8 device=cpu
yolo val task=detect model="...\best.onnx" data="...\data.yaml" split=val imgsz=640 batch=8 device=cpu
```

实际得到：

| 模型 / 验证设置 | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| PyTorch `best.pt`，默认设置 | 0.972 | 0.963 | 0.992 | 0.689 |
| ONNX `best.onnx`，默认设置 | 0.979 | 0.966 | 0.986 | **0.569** |

前三项看起来接近，但 **mAP50-95 从 0.689 降到 0.569（差 0.120）**，不是可以忽略的末位误差。最初“两者接近”的判断不准确。

**进一步排查（同机、验证集 433 张）**

- 把 ONNX 用 opset 12/17/18、`simplify=True/False` 重新导出，ONNX 的验证结果仍是 `0.979 / 0.966 / 0.986 / 0.569`（本诊断中重导出的文件只放在临时目录，没有覆盖交付的 `best.onnx`）；
- 用 **同一个 PyTorch `best.pt`**，把验证参数改成 `rect=False`，结果变为：

```text
all  433  433  0.979  0.966  0.986  0.569
```

与 ONNX 完全一致。因此指标差异来自**验证时的预处理/输入形状设置**，不是 ONNX 转换导致模型变差。

- 原因：Ultralytics 对 `.pt` 的 `Model.val()` 默认使用 `rect=True`；对非 PyTorch 模型（含 ONNX）的验证器会强制 `rect=False`。
- 本数据集图片都是 640×640。`imgsz=640, rect=True` 时，验证批形状实际是 **672×672**（图片仍是 640 内容，外加 16 像素填充）；`rect=False` 时是 **640×640**。同一个权重在不同有效输入布局下，mAP50-95 的数值可以明显不同。
- 另外，用 `YOLO.predict` 对全部 433 张验证图逐图对比（`conf=0.001, iou=0.7`），PyTorch 与 ONNX 输出的框坐标和置信度在容差内完全一致，没有发现预测不一致的图片；这进一步支持“导出数值等价”。

**结论：**

1. ONNX 导出在相同预处理（`rect=False`，固定 640×640）下与 PyTorch 模型等价；
2. 之前默认验证得到的 `0.689` 验证集 mAP50-95 和测试集 `0.691` 是在 `rect=True` 设置下得到的；不能拿它们直接和 ONNX 默认验证的 `0.569` 比较；
3. 后续 README/简历中的指标必须写清评估设置（至少写 `imgsz` 与 `rect`）。**已确定主协议为固定的 640×640（`rect=False`）**：它与导出 ONNX 的静态输入一致，也避免了默认 `rect=True` 下验证批变成 672×672 的隐式差异。`rect=True` 下的 0.689 / 0.691 只作为“Ultralytics 默认验证设置”的补充记录，不与主协议混用。

**已确认（2026-12-25 用户复跑）：** 用同一 PyTorch `best.pt` 加 `rect=False` 验证，得到：

```text
433  433  0.979  0.966  0.986  0.569
```

与 ONNX 完全一致。至此确认：ONNX 导出与 PyTorch 在相同预处理下等价，差异来自验证协议。

#### 4.4 主协议下的测试集补测（2026-12-25 已完成，指标冻结）

实际命令：

```text
yolo val task=detect model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.onnx" data="E:/yolo-crack/datasets/crack_yolo/data.yaml" split=test imgsz=640 batch=8 device=cpu workers=2 rect=False project="E:/yolo-crack/runs/eval" name=onnx_test_e30_fixed640
```

**实际结果行：**

```text
211  211  0.97  0.931  0.971  0.519
```

结果保存到 `E:\yolo-crack\runs\eval\onnx_test_e30_fixed640`。测试集 211 张、211 个实例，确认 `split=test` 生效。

**主协议下验证集 vs 测试集：**

| 指标 | 验证集（433，rect=False） | 测试集（211，rect=False） | 差值（测试−验证） |
|---|---:|---:|---:|
| P | 0.979 | 0.970 | -0.009 |
| R | 0.966 | 0.931 | -0.035 |
| mAP50 | 0.986 | 0.971 | -0.015 |
| mAP50-95 | 0.569 | 0.519 | -0.050 |

**解读：** 测试集指标比验证集略低，存在一定泛化差距，但仍在同一量级，没有出现断崖式下滑；测试集也没有被用于调参。主协议评估以这张表为准，测试结果不再用于调整模型。仍须提醒：这只是同一数据集内部划分上的表现，不能外推到真实工程或其他拍摄条件。

注意：将主协议从默认 `rect=True` 改为固定 640×640 是根据验证集上的 ONNX 对比发现的，不是根据测试集挑选一个更好看的分数；在固定协议下测试结果实际上更低（mAP50-95 .519），我们如实保留。

#### 4.5 Git 仓库初始化与忽略规则（2026-12-25）

- 在 `E:\yolo-crack\.gitignore` 写入忽略规则：忽略 `datasets/`、`runs/`、`*.pt`、`*.pth`、`*.onnx`、`*.engine`、`*.torchscript`、`bus.jpg`、Python 缓存和编辑器目录等；
- 执行 `git init -b main` 时提示 `warning: re-init: ignored --initial-branch=main`，因为目录里已经有 Git 元数据；检查确认当前分支是 `main`、还没有任何提交，这条提示无害；
- `git status --short` 只显示 `?? .gitignore` 和 `?? scripts/`；
- `git check-ignore -v datasets/crack_yolo/data.yaml runs/detect/crack_v8n_e30/weights/best.pt yolov8n.pt bus.jpg` 显示这些路径都命中忽略规则。

含义：数据集（约 196 MB）、运行结果（约 54 MB）、权重和 ONNX（约 12.8 MB 等）不进入普通 Git 历史；源代码、说明和可复现实验记录会被提交。此时尚未 `git add` 或 `git commit`。

#### 4.6 README 与 requirements.txt（2026-12-25）

- 将学习记录复制到仓库 `docs/learning-log.md`，并在 README 中以相对链接引用；
- README 第一版写入主结果、数据集与 CC BY 4.0 许可、目录结构、实验环境、复现步骤、训练/导出/评估命令和限制；主表采用固定 640×640（`rect=False`）协议；
- 从聊天窗口复制 Markdown 模板到记事本时曾出现 `\#`、`\-`、`\*` 等转义字符和多余空行，导致 README 无法正常渲染；随后重写为干净 Markdown，保留用户填写的 8 个正确指标；
- 新建 `requirements.txt`，写入 PyTorch cu128 索引与实测版本：torch 2.7.1+cu128、torchvision 0.22.1+cu128、ultralytics 8.4.251、onnx 1.24.0、onnxruntime-gpu 1.26.0、onnxslim 0.1.101；`pip install --dry-run -r requirements.txt` 解析通过；
- 此时 `git status --short` 显示：`.gitignore`、`README.md`、`docs/`、`requirements.txt`、`scripts/` 为未跟踪文件；未出现数据集、`runs/`、权重或 ONNX。

#### 4.7 首次提交与最终模型演示（2026-12-25）

- 使用公开的 GitHub handle `Megumin1127` 与 GitHub noreply 邮箱作为提交作者，未使用私人邮箱；
- 暂存 6 个文本文件：`.gitignore`、`README.md`、`docs/learning-log.md`、`requirements.txt`、`scripts/check_yolo_labels.py`、`scripts/coco_to_yolo.py`；没有数据、权重或运行产物；
- 第一次提交：`629a85a`（`main` 的 root commit），提交信息为 `feat: initialize reproducible YOLOv8 crack detection project`，6 files changed、1320 insertions；`git status --short` 为空；
- 从测试集取 `crack-1183-_jpg.rf.ce57a1383cf6070ad9add3a442f6091a.jpg`，用最终 `best.pt` 在 `imgsz=640, conf=0.25, iou=0.7` 下预测：1 个 `crack` 框，置信度约 0.845（图上显示 `crack 0.84`），框覆盖画面中的斜向裂缝；
- 说明：命令行中相对路径 `project=docs/images` 被 Ultralytics 解析到了 `runs/detect/docs/images/demo/`；随后将标注图复制到 `docs/images/demo_prediction.jpg`，并在 README 的“示例结果”中引用。**这是一张挑选出的定性示例图，不代表整体性能**；
- 第二次提交：`95f3024`，提交信息 `docs: add demo prediction example`，变更 3 个文件（README、学习记录、示例图）。

#### 4.8 GitHub 远程仓库（2026-12-25）

- GitHub 用户名：`Megumin1127`；仓库：<https://github.com/Megumin1127/yolov8-crack-detection>（Public）；
- 本地添加远程 `origin` 后，`git push -u origin main` 成功，远程分支 `main` 跟踪 `origin/main`；
- 首次推送的 `main` 与远程一致为 `95f3024`；随后又提交并推送了只更新学习记录的 `d4f508e`（`docs: record GitHub publication`），当前本地与远程 `refs/heads/main` 都是 `d4f508e`，`git status --short` 为空；
- 仓库中只有源代码、README、`docs/learning-log.md`、示例图和 `requirements.txt` 等小文本/小图文件；数据、权重、ONNX 和 `runs/` 继续不进入 Git。

**阶段 4 剩余待办**

- [ ] 可选：查看混淆矩阵和错误样例，补充固定的误差分析；
- [x] 导出 ONNX 文件（opset 12，输入 640×640）；
- [x] 复现并确认 `rect=False` 的 PyTorch 验证结果与 ONNX 一致；
- [x] 在固定 640×640（`rect=False`）主协议下补测测试集；
- [x] 统一主评估协议与指标表（待写入 README）；
- [x] 初始化 Git 仓库并配置 `.gitignore`；
- [x] 编写 `requirements.txt`、README 和仓库内 docs；
- [x] 配置 Git 身份并完成首次提交；
- [x] 用最终 `best.pt` 对一张测试图做定性演示并保存标注图；
- [x] 把示例图与文档更新纳入第二次提交；
- [x] 创建 GitHub 远程仓库并推送 `main`；
- [x] 把后续步骤继续补进本文档。

### 阶段 5：FGSM/PGD 对抗样本入门（已完成）

> **范围声明：** 本阶段只做了验证集上的**白盒、无目标、L∞ 像素扰动**入门实验；没有做防御或对抗训练，也没有做黑盒/迁移攻击、JPEG 压缩、缩放或物理世界测试。下面的数字是“该模型在该威胁模型下的表现”，不能写成“模型具备或完全不具备对抗鲁棒性”的全面结论。

#### 5.1 先弄懂 FGSM/L∞

- **对抗样本**：在输入图片上做很小扰动，让模型输出变差，而不改变模型权重。
- **FGSM（Fast Gradient Sign Method）**：只根据损失对输入像素的梯度方向，走一步：

```text
δ = ε · sign(∇ₓ L(f(x), y))
x_adv = clip(x + δ, 0, 1)
```

  - `x`：归一化到 0—1 的输入图片；`y`：真实标签；
  - `∇ₓL`：检测损失对输入像素的梯度；
  - `ε`：L∞ 扰动上限。`ε=2/255` 表示每个像素通道最多改变 2 个灰度级；
  - 这里的 `clip` 是为了让像素仍在 0—1 范围内。
- **PGD**：多步版。每步走 `α` 后把结果投影回 `|δ|∞ ≤ ε` 的范围内；它多次在新位置重新求梯度，通常比一步 FGSM 更强。
- **白盒**：攻击者知道模型结构和权重，能计算梯度。**黑盒**（只能查询输出）不在本次实验范围。
- 我们直接对 YOLO 的检测损失（box + cls + dfl 加权）对输入求梯度，没有改用 CIFAR-10 分类替代。没有使用 `torchattacks` 库，因为该类库主要面向分类 logits；这里采用 PyTorch 自动微分的等价手写实现。

**小纠错：** 最初回答 `ε=4/255` 是 1 个灰度级，实际是 **4 个灰度级**；`1/255` 才是 1 个灰度级。之后已纠正。

#### 5.2 FGSM：ε 与验证集指标

脚本：`scripts/fgsm_yolo.py`。对验证集 433 张图逐批计算 YOLO 检测损失，只让输入图片 `x` 参与求梯度，冻结模型参数；`x_adv` 保存为 PNG，后接同一固定 640×640（`rect=False`）验证协议。先跑 `ε=2/255`：

```text
python scripts\fgsm_yolo.py --eps255 2 --out runs/adversarial/fgsm_e2
```

实际验证结果：

| 条件（验证集 433 张） | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 干净图 | 0.979 | 0.966 | 0.986 | 0.569 |
| FGSM ε=2/255 | 0.788 | 0.797 | 0.766 | 0.256 |

`ε=2/255` 使 mAP50-95 从 0.569 降到 0.256（绝对降 0.313，约 55%），说明“很小但精心计算的输入扰动”就能显著破坏模型检测结果。

同一脚本还测试了不同 ε（全部为验证集 433 张、同协议）：

| 条件 | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 干净图 | 0.979 | 0.966 | 0.986 | 0.569 |
| FGSM ε=0.5/255 | 0.879 | 0.882 | 0.869 | 0.338 |
| FGSM ε=1/255 | 0.835 | 0.841 | 0.820 | 0.293 |
| FGSM ε=2/255 | 0.788 | 0.797 | 0.766 | 0.256 |
| FGSM ε=4/255 | 0.763 | 0.781 | 0.750 | 0.247 |
| FGSM ε=8/255 | 0.783 | 0.790 | 0.776 | 0.255 |

总体是 ε 越大性能越差；4→8 出现小幅回升，属于单步梯度攻击在具体数据上的非单调波动，不改变“攻击明显破坏性能”的结论，也不宜过度解读。

#### 5.3 PGD：同 ε 下更强

脚本：`scripts/pgd_yolo.py`。与 FGSM 用同一个检测损失和同一 ε；设置 `ε=2/255`、步长 `α=0.5/255`、10 步，从干净图开始做确定性多步优化；每步后投影回 `|δ|∞ ≤ ε` 和 `[0,1]`。运行：

```text
python scripts\pgd_yolo.py --eps255 2 --alpha255 0.5 --steps 10 --out runs/adversarial/pgd_e2_s10
```

实际验证结果：

| 条件（验证集 433 张） | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 干净图 | 0.979 | 0.966 | 0.986 | 0.569 |
| FGSM ε=2/255（1 步） | 0.788 | 0.797 | 0.766 | 0.256 |
| PGD ε=2/255（α=0.5/255，10 步） | 0.0943 | 0.115 | 0.028 | 0.00389 |

同样 ε 预算下，PGD 把 mAP50-95 从 0.256 进一步压到 0.00389（几乎归零），说明重复多步并在每步投影回 ε 范围可以找到更强的对抗扰动。**强度不是来自更大的 ε**，而是来自更充分地优化同一个 ε 范围内的扰动。

#### 5.4 边界、复现和分析

- 所有对抗实验都在**验证集**，测试集没有参与；
- 这是**白盒、无目标**攻击。自然图像/真实相机流程里的 JPEG 压缩、缩放、图像采集、物理补丁等未测试；
- 没有做对抗训练或任何防御，不能把结果解读为“YOLO 天生不安全”或“没有防御方法”；
- 本次没有使用 `torchattacks` 或 CIFAR-10 替代，而是对 YOLO 检测损失直接做 PyTorch 梯度攻击；
- 可复现命令见第 5.9 节；对抗数据集保存在 `runs\adversarial\`（不纳入 Git）。

---

## 3. 问题与排错记录

| 现象 | 专业解释 | 通俗解释 / 处理 |
|---|---|---|
| CMD 里 `conda --version` 报“不是内部或外部命令” | 当前 shell 的 PATH 找不到 conda 入口 | 改用 Anaconda Prompt；不要在 CMD 里硬试 |
| `conda activate ...` 报 `ArgumentError: activate does not accept more than one argument` | 单条命令被重复粘贴成两个参数 | 重新只输入一次；环境没有损坏 |
| 看到 conda 有新版本 26.11.0 的提示 | 只是更新通知，不是阻断错误 | 当时忽略，不花时间升级 |
| 下载 `yolov8n.pt` 报 `SSLCertVerificationError` | Python HTTPS 证书校验未通过 | 浏览器手动下载官方权重与图片到项目目录，再用本地路径推理；不关闭 SSL 校验 |
| Roboflow 注册时网络错误 | 注册/验证流程未完成 | 不使用该来源；改用 Hugging Face 镜像的公开数据集，无需登录 |
| 训练日志出现 `Overriding model.yaml nc=80 with nc=1` | 用 1 类数据加载 80 类预训练模型时替换了检测头 | 正常现象，不是错误 |
| `best.pt` 和 `last.pt` 都是 6.5 MB 左右 | 同一次训练的权重文件大小相同 | 不要用文件大小判断是否同一个；本次两者的 SHA-256 不同。最终评估用 `best.pt` |
| 3 轮 `results.csv` 末轮 mAP 和控制台最终验证略有差异 | 不是同一个评估记录：前者是训练中验证，后者是对 `best.pt` 的再次验证 | 引用时写清来源；不能混成同一个数字 |

本次**没有发生** CUDA out of memory、训练崩溃、标签丢失等错误，也没有因此调整 batch 或学习率。

---

## 4. 术语双解与指标

| 术语 | 专业含义 | 通俗解释 |
|---|---|---|
| 目标检测 Object Detection | 在图像中定位目标并给出类别，一般输出边界框、类别和置信度 | 不仅回答“有没有裂缝”，还要画出“在哪里” |
| YOLOv8n | Ultralytics YOLOv8 系列中的 nano 小模型，参数少、速度快 | 适合先跑通流程的轻量版本，不追求最强精度 |
| 预训练权重 | 在另一个大数据集（这里是 COCO）上训练好的模型参数 | 先让模型学会一般的看图能力，再拿来改做裂缝任务 |
| 微调 Fine-tuning | 在预训练权重基础上，用目标任务数据继续训练 | 不从零教模型，而是接着原有基础培训 |
| 检测头 `nc` | 输出类别数和边界框预测的最后一层模块；`nc` 是类别数 | 原来要分 80 类，现在改成只分 1 类 `crack` |
| 虚拟环境 | 独立的 Python 解释器及包安装目录 | 这个项目专用工具箱，避免弄乱其他项目 |
| CUDA / cu128 | NVIDIA 的 GPU 并行计算平台；`+cu128` 是 CUDA 12.8 构建版本 | 让 PyTorch 把计算交给 NVIDIA 显卡的“驱动层之外”的软件栈 |
| COCO 格式 | 用 JSON 保存 `images`、`annotations`、`categories`；框为像素坐标 `[x_min,y_min,w,h]` | 原始数据集的一种标注清单格式，不能直接喂给 YOLO |
| YOLO 标签 | 每个图片对应一个 `.txt`，每行 `类别 cx cy w h`，坐标归一化到 0–1 | YOLO 专用的简单标签，直接写“框的中心在哪、占多大” |
| 边界框 bbox | Bounding box，矩形检测框 | 包住目标的矩形 |
| IoU | 预测框与真实框的交集面积 / 并集面积 | 两个框重合得有多好；阈值越高要求越严 |
| Precision（P） | 在预测为正的目标中，真正例所占比例 | 模型说“这里有裂缝”的框里，有多少是真对的 |
| Recall（R） | 在所有真实正目标中，被模型找到的比例 | 真的裂缝里，被模型找到了多少 |
| mAP50 | IoU 阈值取 0.5 时，各类平均精度（AP）的均值 | 对框位置要求相对宽松的“综合得分” |
| mAP50-95 | IoU 从 0.50 到 0.95、步长 0.05 的多个阈值下 mAP 的平均 | 更严格地考核框的贴合度，通常比 mAP50 低 |
| loss（损失） | 衡量预测和标注差异的优化目标；常见有框回归、分类等分项 | 模型的“扣分”；训练就是尽量降低扣分 |
| epoch | 模型完整看过一次训练集 | 相当于“把训练题从头到尾做一遍” |
| overfitting（过拟合） | 训练集表现好但验证/测试变差，泛化能力下降 | 把习题答案背下来了，但没真正学会 |
| best.pt / last.pt | Ultralytics 保存的最佳验证表现权重 / 最后一轮权重 | 选“月考最好那次的笔记” / “最后一次的笔记” |
| 数据泄漏 | 测试或验证信息以不该有的方式进入了训练/调参过程 | 相当于考前无意看到了真题答案，使成绩虚高 |
| 对抗样本 | 对输入加入精心设计的微小扰动，使模型输出发生错误的样本 | 图片只改了一点点，人看着没大变化，模型却容易看错 |
| FGSM | Fast Gradient Sign Method：沿损失对输入的梯度符号走一步 | 看“往哪个方向改像素最容易让模型出错”，每个像素改到允许上限 |
| PGD | Projected Gradient Descent：多步梯度的对抗攻击，每步后投影回 ε 球内 | 不是只撞一下，而是每步调整、再限制扰动不超上限，通常更强 |
| L∞ 范数 / ε | 所有像素通道中最大改变量的上界 | 每个通道最多改几个灰度级；如 ε=2/255 就是最多改 2 级 |
| 白盒攻击 / 黑盒攻击 | 白盒知道模型结构与权重并能求梯度；黑盒仅能查询输入输出 | 白盒像“看得到参考答案和出题规律”，黑盒只能反复问模型 |

### 现在可以对外怎么说

建议采用下面这种精确、可核查的表述：

> 本项目基于公开的建筑裂缝目标检测数据集，将 COCO 标注转换为 YOLO 格式，基于 COCO 预训练 YOLOv8n 进行了 30 个 epoch 的微调。在固定 640×640（`rect=False`）的评估协议下，模型对 `crack` 类的 433 张验证集结果为 Precision 0.979、Recall 0.966、mAP50 0.986、mAP50-95 0.569；211 张测试集结果为 Precision 0.970、Recall 0.931、mAP50 0.971、mAP50-95 0.519。同协议下导出的 ONNX 模型与 PyTorch 验证结果一致。外部数据与真实工程现场尚未验证，暂不能作为工程部署依据；引用指标时必须注明评估协议。

> 在同一验证集上，我们还做了白盒 FGSM/PGD 输入扰动入门评估：ε=2/255 时，FGSM 把 mAP50-95 从 0.569 降到 0.256，10 步 PGD 进一步降到 0.00389。该结果只说明本模型在**白盒、无目标、L∞ 限制**下容易受到攻击，没有做防御或外部真实场景测试。

避免写成“mAP 99% 的混凝土裂缝检测系统”“已达到工程应用”“能测裂缝宽度”“具备对抗鲁棒性”或“模型已全面被攻破”等没有证据的结论。

### 自查题

1. **模型现在输入什么、输出什么？**  
   输入一张图片（训练时统一按 640×640 处理）；输出若干个检测框，每个框带类别 `crack` 和置信度。
2. **为什么 mAP50 通常高于 mAP50-95？**  
   mAP50 只要求在 IoU 0.5 下算匹配，mAP50-95 把多个更严格的阈值都平均进去，所以后者通常更低。
3. **为什么不能用测试集选 best.pt？**  
   因为一旦用测试集调参或选模型，测试集就泄露进了开发过程，不能再当作独立的最终评估。
4. **`Overriding model.yaml nc=80 with nc=1` 是什么意思？**  
   用原本 80 类的预训练模型时，把分类输出层替换成 1 类（`crack`）的检测头。
5. **什么现象提示过拟合？**  
   训练损失持续下降，但验证损失开始上升、验证集 mAP 停止提升或下降。
6. **FGSM 和 PGD 都限制 `ε=2/255`，为什么 PGD 更强？**  
   PGD 不是只走一步，而是在同一个 ε 范围内反复计算当前点的梯度并小步更新、投影，能更充分地增大检测损失。
7. **同 ε 下 PGD 的 mAP50-95 更低，是否说明 ε 变大了？**  
   不是。ε 都是 2/255；差别来自优化步数和算法，不是扰动预算变大。
8. **白盒攻击成功，能否直接推出黑盒也能攻破？**  
   不能。白盒攻击者知道模型权重并可使用梯度；黑盒只能查询输出，威胁模型不同，需要另行实验。

---

## 5. 可复现命令清单

> 假设环境、数据压缩包和两个脚本都已就位。命令在 Anaconda Prompt 中执行；所有数字来自实际运行记录。

### 5.1 从零建环境（当时做法）

```text
conda create -n yolo-crack python=3.12 -y
conda activate yolo-crack
python -m pip install --timeout 300 torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ultralytics
yolo checks
```

### 5.2 准备数据

手动用浏览器下载三个原始 zip 到 `E:\yolo-crack\datasets\raw\`（见 2.2 的链接），然后：

```text
python -m zipfile -e E:\yolo-crack\datasets\raw\train.zip E:\yolo-crack\datasets\coco\train
python -m zipfile -e E:\yolo-crack\datasets\raw\valid.zip E:\yolo-crack\datasets\coco\valid
python -m zipfile -e E:\yolo-crack\datasets\raw\test.zip E:\yolo-crack\datasets\coco\test
cd /d E:\yolo-crack
python scripts\coco_to_yolo.py
python scripts\check_yolo_labels.py
```

### 5.3 训练

3 轮冒烟：

```text
yolo detect train data="E:/yolo-crack/datasets/crack_yolo/data.yaml" model="E:/yolo-crack/yolov8n.pt" epochs=3 imgsz=640 batch=8 device=0 workers=2 seed=0 project="E:/yolo-crack/runs/detect" name=crack_v8n_e3
```

30 轮正式训练：

```text
yolo detect train data="E:/yolo-crack/datasets/crack_yolo/data.yaml" model="E:/yolo-crack/yolov8n.pt" epochs=30 imgsz=640 batch=8 device=0 workers=2 seed=0 patience=10 project="E:/yolo-crack/runs/detect" name=crack_v8n_e30
```

### 5.4 查看训练产物

```text
dir E:\yolo-crack\runs\detect\crack_v8n_e30\weights
type E:\yolo-crack\runs\detect\crack_v8n_e30\results.csv
```

### 5.5 预训练单图推理（阶段 1 的检查，不是裂缝评估）

```text
yolo predict model="E:\yolo-crack\yolov8n.pt" source="E:\yolo-crack\bus.jpg" device=0
```

### 5.6 首次测试集评估（默认 `rect=True`，辅助记录）

```text
cd /d E:\yolo-crack
yolo detect val model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.pt" data="E:/yolo-crack/datasets/crack_yolo/data.yaml" split=test imgsz=640 batch=8 device=0 workers=2 project="E:/yolo-crack/runs/eval" name=test_e30
```

### 5.7 导出 ONNX（2026-12-25 已执行）

```text
cd /d E:\yolo-crack
yolo export model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.pt" format=onnx imgsz=640 opset=12 simplify=True device=0
```

### 5.8 主协议（固定 640×640）最终测试评估（2026-12-25 已执行）

```text
cd /d E:\yolo-crack
yolo val task=detect model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.onnx" data="E:/yolo-crack/datasets/crack_yolo/data.yaml" split=test imgsz=640 batch=8 device=cpu workers=2 rect=False project="E:/yolo-crack/runs/eval" name=onnx_test_e30_fixed640
```

### 5.9 对抗样本评估（白盒，验证集；2026-12-25 已执行）

FGSM（ε=2/255）：

```text
cd /d E:\yolo-crack
python scripts\fgsm_yolo.py --eps255 2 --out runs/adversarial/fgsm_e2
yolo detect val model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.pt" data="E:/yolo-crack/runs/adversarial/fgsm_e2/data.yaml" split=val imgsz=640 batch=8 device=0 workers=2 rect=False project="E:/yolo-crack/runs/adversarial" name="fgsm_val_e2"
```

把 `--eps255` 替换为 `0.5 / 1 / 4 / 8`（并为 `--out` 用不同目录名）可复现 ε 扫描。

PGD（ε=2/255，α=0.5/255，10 步）：

```text
python scripts\pgd_yolo.py --eps255 2 --alpha255 0.5 --steps 10 --out runs/adversarial/pgd_e2_s10
yolo detect val model="E:/yolo-crack/runs/detect/crack_v8n_e30/weights/best.pt" data="E:/yolo-crack/runs/adversarial/pgd_e2_s10/data.yaml" split=val imgsz=640 batch=8 device=0 workers=2 rect=False project="E:/yolo-crack/runs/adversarial" name="pgd_val_e2_s10"
```

---

## 6. 数据来源、许可与引用

- **数据集名称：** Crack Detection Dataset v2（建筑裂缝）
- **作者：** António Raimundo
- **原始页面：** https://universe.roboflow.com/antonio-raimundo/crack-detection-y5kyg/dataset/2
- **实际下载镜像：** https://hf-mirror.com/datasets/lipi17/building-cracks
- **许可：** CC BY 4.0
- **本项目修改：** 将 COCO 标注转换并整理成 YOLO 格式，保留原数据划分，重命名 valid 目录为 val；没有修改图像内容。
- **引用（来自数据集 README）：**

```text
António Raimundo. Crack Detection Dataset (v2). Roboflow Universe, 2023.
https://universe.roboflow.com/antonio-raimundo/crack-detection-y5kyg
License: CC BY 4.0.
```

如果以后把项目公开到 GitHub：需要在 README 中保留作者、来源、许可和“标注格式被修改”的说明；不要把原始数据集图片当作自己原创的素材。图片和权重是否放进 Git 仓库，需要按体积与许可另行决定，目前还没有做。

---

## 附录 A：正式训练 30 轮的验证指标全表

来源：`E:\yolo-crack\runs\detect\crack_v8n_e30\results.csv`；数值四舍五入到 4 位小数。全部都是**验证集**结果，不是测试集。

| epoch | P | R | mAP50 | mAP50-95 | val/box_loss | val/cls_loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4831 | 0.5427 | 0.4838 | 0.1694 | 1.9013 | 2.5171 |
| 2 | 0.4734 | 0.6236 | 0.5476 | 0.2082 | 1.8031 | 1.8672 |
| 3 | 0.5284 | 0.7452 | 0.5987 | 0.2203 | 1.7570 | 1.7060 |
| 4 | 0.7380 | 0.7740 | 0.8092 | 0.3686 | 1.5687 | 1.6929 |
| 5 | 0.7825 | 0.6815 | 0.7836 | 0.3488 | 1.5591 | 1.7368 |
| 6 | 0.7262 | 0.8271 | 0.7750 | 0.3375 | 1.6061 | 1.3958 |
| 7 | 0.7626 | 0.7945 | 0.8491 | 0.3938 | 1.5716 | 1.3123 |
| 8 | 0.8112 | 0.8732 | 0.8825 | 0.4391 | 1.4169 | 1.3306 |
| 9 | 0.7594 | 0.8526 | 0.8556 | 0.4293 | 1.5176 | 1.2403 |
| 10 | 0.7639 | 0.8218 | 0.8650 | 0.4754 | 1.3950 | 1.1873 |
| 11 | 0.8760 | 0.8614 | 0.9164 | 0.4930 | 1.4070 | 1.1704 |
| 12 | 0.8748 | 0.9053 | 0.9392 | 0.5022 | 1.4562 | 1.0717 |
| 13 | 0.8178 | 0.9018 | 0.9182 | 0.4498 | 1.5837 | 1.0384 |
| 14 | 0.9365 | 0.8938 | 0.9542 | 0.5317 | 1.2998 | 1.0116 |
| 15 | 0.9120 | 0.9238 | 0.9576 | 0.5767 | 1.3491 | 0.9648 |
| 16 | 0.9139 | 0.9122 | 0.9468 | 0.5136 | 1.4779 | 0.9711 |
| 17 | 0.9289 | 0.8961 | 0.9488 | 0.5619 | 1.2776 | 0.9622 |
| 18 | 0.8975 | 0.9238 | 0.9526 | 0.5656 | 1.3605 | 0.9663 |
| 19 | 0.9108 | 0.9201 | 0.9515 | 0.5756 | 1.3043 | 0.9184 |
| 20 | 0.9228 | 0.9122 | 0.9633 | 0.6028 | 1.2679 | 0.8241 |
| 21 | 0.9528 | 0.9318 | 0.9742 | 0.6049 | 1.2202 | 0.8378 |
| 22 | 0.9496 | 0.9584 | 0.9781 | 0.6121 | 1.2449 | 0.7724 |
| 23 | 0.9458 | 0.9353 | 0.9760 | 0.6510 | 1.1591 | 0.7340 |
| 24 | 0.9609 | 0.9654 | 0.9871 | 0.6556 | 1.1753 | 0.7130 |
| 25 | 0.9566 | 0.9674 | 0.9852 | 0.6556 | 1.1248 | 0.6904 |
| 26 | 0.9677 | 0.9680 | 0.9809 | 0.6641 | 1.1438 | 0.6841 |
| 27 | 0.9634 | 0.9715 | 0.9808 | 0.6730 | 1.1290 | 0.6595 |
| 28 | 0.9588 | 0.9746 | 0.9903 | 0.6801 | 1.1161 | 0.6723 |
| 29 | 0.9587 | 0.9700 | 0.9907 | 0.6866 | 1.0835 | 0.6437 |
| 30 | 0.9744 | 0.9652 | 0.9922 | 0.6892 | 1.0727 | 0.6339 |

## 附录 B：当前最重要的路径速查

```text
项目根目录：           E:\yolo-crack
虚拟环境：             D:\anaconda\envs\yolo-crack
最终候选权重：         E:\yolo-crack\runs\detect\crack_v8n_e30\weights\best.pt
完整指标 CSV：         E:\yolo-crack\runs\detect\crack_v8n_e30\results.csv
训练曲线与混淆矩阵：   E:\yolo-crack\runs\detect\crack_v8n_e30\
YOLO 数据配置：        E:\yolo-crack\datasets\crack_yolo\data.yaml
转换脚本：             E:\yolo-crack\scripts\coco_to_yolo.py
标签检查脚本：         E:\yolo-crack\scripts\check_yolo_labels.py
阶段 1 预训练结果图：  E:\yolo-crack\runs\detect\predict\bus.jpg
```
