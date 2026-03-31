# Video Glitch Detector

基于视频自适应异常检测的花屏检测工具。

## 支持的花屏类型

- 块状伪影/马赛克
- 噪点爆发
- 色彩异常/偏色
- 帧冻结/跳帧

## 安装

```bash
cd video_glitch_detector
pip install -r requirements.txt
```

## 使用

```bash
python video_glitch_detector/main.py -i video.mp4 -o output -s 20 -t 5
```

## 参数

- `-i, --input`: 输入视频路径（必需）
- `-o, --output`: 输出目录（默认 output）
- `-s, --samples`: 采样帧数（默认 20）
- `-t, --threshold`: 异常帧阈值（默认 5）

## 输出

- `output/glitches/` - 花屏帧截图
- 检测结果：20帧中≥5帧异常则判定为花屏视频

## 技术栈

- Python 3.14+
- opencv-python >= 4.8.0
- numpy >= 1.24.0
- scikit-image >= 0.21.0
