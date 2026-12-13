# 车牌检测与识别系统

基于 **YOLOv5s + OCRNet + PyQt5** 的中文车牌检测与识别系统。支持单张图片、视频逐帧识别、多车牌同时识别，以及蓝牌/绿牌类型判断。

> A Chinese license plate detection & recognition system built with YOLOv5s, OCRNet (CTC) and PyQt5.

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.8%2B-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-v7.0-00BFFF)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15-41CD52?logo=qt&logoColor=white)

## 效果展示

单张图片：

<p align="center">
  <img src="samples/test_image.jpg" width="320" alt="输入图片">
  <img src="samples/demo_result.jpg" width="320" alt="识别结果">
</p>

多车牌识别（4 张蓝牌 + 1 张绿牌）：

<p align="center">
  <img src="samples/demo_plates.jpg" width="420" alt="多车牌识别">
</p>

PyQt5 界面：

![界面截图](docs/ui_screenshot.png)

## 功能特性

- **车牌检测**：YOLOv5s 单类检测器，输出车牌位置与置信度
- **车牌识别**：OCRNet（ResNet18 + Self-Attention + CTC），端到端识别车牌号码
- **多车牌**：一张图片中可同时检测并识别多个车牌
- **图片 / 视频**：支持选择本地图片或 MP4/MKV 视频逐帧识别
- **可视化界面**：PyQt5 界面展示识别区域、结果表格、类别与置信度
- **完整训练流程**：数据预处理、YOLOv5 训练、OCR 训练与评估脚本齐全

## 系统流程

```mermaid
flowchart LR
    A[图片 / 视频帧] --> B[YOLOv5s 车牌检测]
    B --> C[车牌区域裁剪]
    C --> D[OCRNet + CTC 解码]
    D --> E[车牌号码 / 颜色]
    E --> F[绘制检测框与文字]
    E --> G[PyQt5 结果表格]
```

## 模型与指标

| 模块 | 模型 | 数据 | 指标 |
| --- | --- | --- | --- |
| 检测 | YOLOv5s，640×640，1 类 | CCPD2020 绿牌 `det/val`（1001 张） | mAP@0.5 **0.9948**，Precision 0.997，Recall 0.9955 |
| 识别 | OCRNet，输入 144×48，70 类字符 | CCPD2020 绿牌 `lpr_val`（678 张） | 整牌完全匹配率 **60.18%** |

- 检测指标来自 `exp19` 的 10 epoch 训练结果，原始数据与曲线已整理到 [docs/metrics/](docs/metrics/)。
- OCR 指标为“整牌完全一致”的比例；车牌裁剪分辨率低、模糊、遮挡时会拉低该指标。
- 字符集共 70 类：空白符 + 31 个省级简称 + 警/学/港/澳 + 24 个字母（不含 I、O）+ 10 个数字。

<details>
<summary>训练曲线与 PR / F1 / 混淆矩阵</summary>

![训练曲线](docs/metrics/results.png)
![PR 曲线](docs/metrics/PR_curve.png)
![F1 曲线](docs/metrics/F1_curve.png)

</details>

## 数据集

项目使用 **CCPD2020 绿色新能源车牌子集**，数据集体积较大，未上传到仓库，默认放在：

```text
data/CCPD2020/ccpd_green/
├── det/
│   ├── images/{train,val,test}   # 5769 / 1001 / 5006 张
│   └── labels/{train,val,test}   # YOLO 格式标签
├── lpr_train/                    # OCR 训练裁剪图 1913 张
├── lpr_val/                      # OCR 验证裁剪图 678 张
└── lpr_test/                     # OCR 测试裁剪图
```

`data/` 已在 `.gitignore` 中排除。可通过环境变量 `CCPD_ROOT` 指定其他位置：

```bash
# Windows
set CCPD_ROOT=D:\datasets\CCPD2020\ccpd_green

# Linux / macOS
export CCPD_ROOT=/data/CCPD2020/ccpd_green
```

CCPD 数据集获取方式与使用条款请参考官方仓库：<https://github.com/detectRecog/CCPD>

## 环境安装

要求 Python 3.9+。本项目在 Python 3.9.7、PyTorch 1.12.1、CUDA 11.3 环境下测试通过。

```bash
conda create -n license-plate python=3.9 -y
conda activate license-plate

# 如需 GPU，请先按 https://pytorch.org 安装对应 CUDA 版本的 PyTorch
pip install -r requirements.txt
```

## 模型权重（Git LFS）

仓库内的模型权重通过 **Git LFS** 管理：

| 文件 | 大小 | 说明 |
| --- | --- | --- |
| `weights/plate_detect_best.pt` | 约 14 MB | YOLOv5s 车牌检测权重 |
| `weights/ocr_net2.pth` | 约 78 MB | OCRNet 车牌识别权重 |

克隆仓库时请确保已安装 Git LFS：

```bash
git lfs install
git clone <your-repo-url>
cd License_Detection
git lfs pull
```

如果直接下载 GitHub 的 ZIP 包，LFS 文件只会是文本指针，无法直接使用；请使用 `git clone`，或从 Releases 下载权重。

## 快速开始

### 图形界面

```bash
python ui_test.py
```

- 点击 **图片识别** 选择 JPG/PNG 图片，或点击 **视频识别** 选择 MP4/MKV 视频
- 视频播放时按 `q` 退出，按空格暂停
- 界面会显示识别区域、车牌号码、类型、耗时与置信度

### 命令行单图识别

```bash
python predict.py --source samples/test_image.jpg --output runs/predict/result.jpg
```

输出示例：

```text
皖ADC5992	Green	conf=0.9445
结果已保存: runs\predict\result.jpg
```

`predict.py` 会自动使用 GPU（若可用），否则回退到 CPU。

## 训练

> 以下命令均需在项目根目录执行，`yolov5/car.yaml` 中的相对路径才能正确解析。
>
> YOLOv5 源码使用了 `yolov5.` 绝对导入，请使用 `python -m yolov5.train` / `python -m yolov5.val` 运行，而不是 `python yolov5/train.py`。

### 1. 数据预处理

```bash
# 根据 CCPD 文件名生成 YOLO 标签
python preprocess.py

# 从检测图片中裁剪车牌，生成 OCR 训练/验证集
python pre.py --split train
python pre.py --split val
python pre.py --split test
```

### 2. 训练 YOLOv5 检测器

```bash
python -m yolov5.train \
  --img 640 \
  --batch 16 \
  --epochs 100 \
  --data yolov5/car.yaml \
  --weights yolov5s.pt
```

如果本地没有 `yolov5s.pt`，YOLOv5 会自动从 Ultralytics 下载。训练结果默认保存在 `yolov5/runs/train/exp*/`，将其中的 `weights/best.pt` 复制为 `weights/plate_detect_best.pt` 即可供推理使用。

### 3. 训练 OCRNet

```bash
python ocr_train.py
```

训练脚本读取 `lpr_train`，并把权重保存到 `weights/ocr_net2.pth`。如需使用 `fake_chs_lp` 合成车牌数据，可将 `ocr_train.py` 中的数据集替换为 `utils_1.dataset.OcrDataSet`。

### 4. 评估

```bash
# OCR 整牌准确率
python ocr_test.py

# YOLOv5 验证集指标
python -m yolov5.val --data yolov5/car.yaml --weights weights/plate_detect_best.pt --img 640
```

## 项目结构

```text
License_Detection/
├── ui_test.py              # PyQt5 界面入口
├── predict.py              # 命令行单图识别
├── kenshutsu.py            # YOLOv5 检测与结果绘制
├── read_plate.py           # 车牌裁剪 → OCR
├── ocr_explorer.py         # OCRNet 推理
├── ocr_config.py           # 字符集、设备与权重路径
├── models_1/
│   └── ocr_net2.py         # OCRNet 模型定义
├── ccpd_dataset.py         # CCPD OCR 训练集加载
├── ocr_train.py            # OCR 训练
├── ocr_test.py             # OCR 评估
├── pre.py                  # CCPD 图片 → 车牌裁剪
├── preprocess.py           # CCPD 文件名 → YOLO 标签
├── utils_1/                # 数据增强、合成数据
├── fake_chs_lp/            # 合成中文车牌（BSD-3-Clause）
├── yolov5/                 # vendored YOLOv5 v7.0（AGPL-3.0）
├── weights/                # 训练好的模型权重（Git LFS）
├── samples/                # 示例图片与识别结果
├── docs/                   # 界面截图、训练曲线
├── data/                   # CCPD 数据集（本地，gitignored）
├── requirements.txt
└── README.md
```

## 实现说明

- **检测**：将图片等比缩放/填充到 640×640（灰色背景），YOLOv5s 推理后按原图尺寸映射检测框；置信度阈值 0.25，NMS IoU 0.45。
- **识别**：从原图裁剪车牌区域，转换为与训练一致的通道顺序，缩放到 144×48；OCRNet 输出序列后做 CTC 贪心解码，并去除重复字符与空白符。
- **颜色判断**：车牌号长度为 8 判定为新能源绿牌，长度为 7 判定为蓝牌。
- **中文字体**：检测结果使用 `simsun.ttc` / `msyh.ttc` 绘制；Windows 会自动查找系统字体。Linux/macOS 请安装中文字体，或通过环境变量 `LP_FONT` 指定字体文件：
  ```bash
  export LP_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
  ```

## 已知限制

- 检测模型基于 CCPD2020 **绿色车牌**子集训练，蓝色车牌的泛化能力取决于拍摄场景；示例图中的蓝牌为近距离正拍，效果较好。
- OCR 在 678 张 `lpr_val` 裁剪图上的整牌完全匹配率约为 60.18%，低分辨率、模糊或遮挡会明显影响结果。
- 视频识别每 3 帧处理一帧，CPU 环境下速度较慢；GPU 可显著提升帧率。
- 本项目面向学习与研究，未针对生产环境的并发、容错和隐私保护做专门设计。

## 许可证与致谢

- **YOLOv5**：AGPL-3.0，源码位于 `yolov5/`，许可证保留在 `yolov5/LICENSE`。本仓库包含 YOLOv5 源码，分发时需遵守 AGPL-3.0；如需开源发布，建议在根目录补充相应的 `LICENSE` 文件。
- **fake_chs_lp**：BSD-3-Clause，Copyright (c) 2019 RangerUFO，许可证见 `fake_chs_lp/LICENSE`；其 `res/` 下的字体图片资源仅用于合成车牌训练，请同时遵循资源原作者的许可。
- **PyQt5**：GPLv3 / 商业双许可，分发程序时请遵守其许可条款。
- **CCPD 数据集**：版权归数据集作者所有，使用前请阅读其官方说明。
- 感谢 Ultralytics YOLOv5、RangerUFO/fake_chs_lp 与 CCPD 数据集作者。

## 免责声明

本项目仅用于学习、课程设计与研究用途，不得用于任何违法或侵犯他人隐私的场景。车牌信息属于个人敏感信息，请遵守当地法律法规。
