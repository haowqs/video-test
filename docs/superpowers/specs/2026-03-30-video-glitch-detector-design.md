# 视频花屏检测工具设计文档

## 概述

基于视频自适应异常检测的方案，检测本地视频文件中的花屏现象（块状伪影、噪点爆发、色彩异常、帧冻结）。

## 检测策略

### 核心原理：相对异常检测

不采用固定阈值，而是基于视频自身的统计分布建立基线，检测偏离基线的异常帧。

### 算法流程

1. **基线建立**：取视频前 30 帧计算质量分布（均值/标准差）
2. **滑动窗口检测**：后续每帧与基线对比，计算偏离分数
3. **异常判决**：偏离超过 2σ 触发检测，需连续 3 帧异常才确认

### 花屏类型检测

| 类型 | 检测指标 | 判决条件 |
|------|----------|----------|
| 块状伪影 | 局部方差熵 | 偏离 > 2σ |
| 噪点爆发 | 帧间像素差异率 | 差异突增 3 倍 |
| 色彩异常 | RGB 通道比例 | 任一通道偏离 > 2σ |
| 帧冻结 | SSIM 相似度 | SSIM < 0.85 连续 3 帧 |

## 程序结构

```
video_glitch_detector/
├── main.py              # 入口
├── detector.py          # 主检测器
├── analyzers/
│   ├── base.py          # 基类
│   ├── block.py         # 块状伪影分析器
│   ├── noise.py         # 噪点爆发分析器
│   ├── color.py         # 色彩异常分析器
│   └── freeze.py        # 帧冻结分析器
├── output/
│   └── glitches/        # 花屏截图输出
├── requirements.txt
└── README.md
```

## 输出

- `output/glitches/` - 花屏帧截图（PNG格式）
- `output/report.json` - 检测报告

### report.json 格式

```json
{
  "video_path": "xxx.mp4",
  "total_frames": 1000,
  "glitches": [
    {
      "frame_id": 150,
      "timestamp": 5.0,
      "type": "block",
      "confidence": 0.85
    }
  ]
}
```

## 依赖

- opencv-python >= 4.8
- numpy >= 1.24
- scikit-image >= 0.21

## 使用方式

```bash
python main.py --input video.mp4 --output output/
```
