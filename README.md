# Video Glitch Detector

基于计算机视觉和深度学习的视频花屏检测工具，支持检测多种花屏类型。

## 支持的花屏类型

- **块状伪影/马赛克** - 画面出现块状失真
- **噪点爆发** - 画面出现大量噪点
- **色彩异常/偏色** - 画面颜色失真
- **帧冻结/跳帧** - 画面卡顿或重复

## 技术方案

- **统计检测** (`main_v2.py`) - 基于像素统计 + 帧间差异，无需GPU
- **AI检测** (`main.py`) - 基于ResNet18特征提取
- **模型推理** (`detect_ai.py`) - 基于MobileNetV3分类器

## 安装

```bash
pip install -r video_glitch_detector/requirements.txt
```

## 使用

### 视频检测

```bash
# 统计版本（无需GPU）
python video_glitch_detector/main_v2.py --input video.mp4 --output output/

# AI版本（需要训练好的模型）
python video_glitch_detector/detect_ai.py --input video.mp4 --model models/best_model.pth
```

### 截图检测

```bash
# 检测截图目录
python video_glitch_detector/main_v2.py --input-dir ./screenshots --output ./output --baseline 5
```

参数说明：
- `--input-dir, -d` - 图片目录路径
- `--output, -o` - 输出目录（默认 output）
- `--threshold, -t` - 异常阈值（默认 2.0）
- `--baseline` - 基线帧数（默认 5）

## 生成测试数据

```bash
# 生成测试视频
python video_glitch_detector/generate_test_video_v2.py

# 生成训练数据集
python video_glitch_detector/generate_dataset.py --output dataset --num 1000
```

## 训练模型

```bash
python video_glitch_detector/train_model.py --data dataset/ --output models/ --epochs 10
```

## 输出

检测结果保存在 `output/report.json`：

```json
{
  "total_frames": 300,
  "glitch_count": 2,
  "glitches": [
    {"frame_id": 150, "timestamp": 5.0, "confidence": 0.85, "type": "glitch"}
  ]
}
```

花屏截图保存在 `output/glitches/` 目录。

## 项目结构

```
video_glitch_detector/
├── main.py              # ResNet18检测入口
├── main_v2.py           # 统计检测入口
├── detect_ai.py         # AI推理入口
├── train_model.py       # 模型训练
├── generate_dataset.py  # 数据集生成
├── generate_test_video*.py  # 测试视频生成
├── requirements.txt     # 依赖
└── output/              # 检测输出
```

## Tech Stack

- Python 3.10+
- opencv-python
- numpy
- torch / torchvision
