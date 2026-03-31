# 视频花屏AI检测工具设计文档

## 概述

基于轻量级AI模型的实时视频花屏检测工具，适用于录屏/采集卡场景，支持AMD显卡加速。

## 需求总结

- **场景**：录屏/采集卡实时视频流，AMD显卡运行环境
- **目标**：运行时检测花屏，检测到时自动截图保存
- **方案**：MobileNetV3 轻量模型 + 迁移学习
- **改进目标**：提高花屏检测准确率

## 技术架构

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  采集卡/录屏  │ ──▶ │  帧获取模块  │ ──▶ │  AI检测模型  │ ──▶ │  截图保存    │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           │                   │
                           │            MobileNetV3-Small +
                           │            时序融合层(3帧)
```

## 模块设计

### 1. 帧获取模块 (`capture.py`)

- 使用 OpenCV VideoCapture 读取视频源
- 支持本地视频文件和屏幕录制
- AMD加速：优先使用 OpenCL 后端
- 输出：实时帧队列

### 2. AI检测模型 (`model.py`)

- **Backbone**: MobileNetV3-Small（预训练 ImageNet 权重）
- **输入**: 连续3帧图像，尺寸 224x224
- **时序融合**: 3帧分别通过共享权重的 backbone，拼接特征后分类
- **输出**: 二分类（正常/花屏）+ 置信度

```
输入(3, 224, 224) → Shared Backbone × 3 → Concat(1536) → FC(128) → Output(2)
```

### 3. 时序校验模块 (`detector.py`)

- 滑动窗口：连续 3 帧检测为花屏才触发
- 置信度阈值：默认 0.7
- 避免偶发误检

### 4. 截图保存模块 (`saver.py`)

- 触发时保存：当前帧 + 前2帧 + 后2帧（共5帧）
- 保存格式：PNG
- 目录结构：`output/glitches/glitch_{timestamp}_{type}.png`

## 文件结构

```
video_glitch_detector/
├── main.py              # 主入口
├── capture.py           # 帧获取模块
├── model.py             # AI检测模型
├── detector.py          # 主检测器（含时序校验）
├── saver.py             # 截图保存模块
├── output/
│   └── glitches/        # 花屏截图输出
├── requirements.txt
└── README.md
```

## AMD显卡加速

方案A（推荐）：ONNX Runtime + DirectML
- 转ONNX后用 DirectML 执行
- 支持 AMD GPU 加速

方案B：OpenCV + OpenCL
- 帧获取和预处理使用 OpenCL 后端

## 输出

- `output/glitches/` - 花屏帧截图（PNG格式）
- `output/report.json` - 检测报告

### report.json 格式

```json
{
  "video_path": "xxx",
  "total_frames": 1000,
  "glitches": [
    {
      "frame_id": 150,
      "timestamp": 5.0,
      "type": "glitch",
      "confidence": 0.85
    }
  ]
}
```

## 依赖

- opencv-python >= 4.8
- numpy >= 1.24
- torch >= 2.0 (训练用)
- onnxruntime-directml >= 1.15 (AMD加速)
- torchvision >= 0.15 (模型权重)

## 使用方式

```bash
# 实时检测本地视频
python main.py --input video.mp4 --output output/

# 实时检测屏幕录制
python main.py --screen --output output/

# 带置信度阈值
python main.py --input video.mp4 --output output/ --threshold 0.8
```

## 后续扩展

- 微调支持：提供微调脚本，支持用户用自己数据训练
- 更多花屏类型：扩展输出支持 block/noise/color/freeze 分类
