# 视频花屏检测工具实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现一个基于视频自适应异常检测的花屏检测工具，支持检测块状伪影、噪点爆发、色彩异常、帧冻结四种花屏类型。

**Architecture:** 采用分析器模式，将四种花屏检测逻辑解耦为独立分析器，主检测器负责帧迭代和协调。

**Tech Stack:** Python 3.10+, opencv-python, numpy, scikit-image

---

## File Structure

```
video_glitch_detector/
├── main.py              # 入口
├── detector.py          # 主检测器
├── analyzers/
│   ├── __init__.py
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

---

## Task 1: 项目初始化

**Files:**
- Create: `video_glitch_detector/requirements.txt`
- Create: `video_glitch_detector/main.py`
- Create: `video_glitch_detector/detector.py`
- Create: `video_glitch_detector/analyzers/__init__.py`
- Create: `video_glitch_detector/analyzers/base.py`
- Create: `video_glitch_detector/analyzers/block.py`
- Create: `video_glitch_detector/analyzers/noise.py`
- Create: `video_glitch_detector/analyzers/color.py`
- Create: `video_glitch_detector/analyzers/freeze.py`
- Create: `video_glitch_detector/output/glitches/.gitkeep`

- [ ] **Step 1: 创建 requirements.txt**

```
opencv-python>=4.8.0
numpy>=1.24.0
scikit-image>=0.21.0
```

- [ ] **Step 2: 创建目录结构和空文件**

创建 `video_glitch_detector/` 目录及所有子目录和文件

- [ ] **Step 3: 提交**

```bash
git init
git add .
git commit -m "feat: initialize video glitch detector project"
```

---

## Task 2: 实现基类 `analyzers/base.py`

**Files:**
- Modify: `video_glitch_detector/analyzers/base.py`

- [ ] **Step 1: 编写基类代码**

```python
from abc import ABC, abstractmethod
import numpy as np

class BaseAnalyzer(ABC):
    def __init__(self, name: str):
        self.name = name
        self.baseline_mean = None
        self.baseline_std = None
        self.baseline_frames = []

    def set_baseline(self, frames: list):
        """基于前N帧建立基线"""
        self.baseline_frames = frames
        self.baseline_mean = np.mean(frames, axis=0)
        self.baseline_std = np.std(frames, axis=0) + 1e-6

    def is_anomaly(self, frame: np.ndarray, threshold: float = 2.0) -> tuple[bool, float]:
        """检测是否异常，返回 (是否异常, 置信度)"""
        score = self.compute_score(frame)
        deviation = abs(score - self.baseline_mean) / self.baseline_std
        return deviation > threshold, min(deviation / threshold, 1.0)

    @abstractmethod
    def compute_score(self, frame: np.ndarray) -> float:
        """计算质量分数"""
        pass
```

- [ ] **Step 2: 验证基类可导入**

```python
from analyzers.base import BaseAnalyzer
print("BaseAnalyzer imported successfully")
```

- [ ] **Step 3: 提交**

```bash
git add analyzers/base.py
git commit -m "feat: add BaseAnalyzer abstract class"
```

---

## Task 3: 实现块状伪影分析器 `analyzers/block.py`

**Files:**
- Modify: `video_glitch_detector/analyzers/block.py`

- [ ] **Step 1: 编写块状伪影分析器**

```python
import numpy as np
from scipy import ndimage
from .base import BaseAnalyzer

class BlockAnalyzer(BaseAnalyzer):
    def __init__(self):
        super().__init__("block")

    def compute_score(self, frame: np.ndarray) -> float:
        gray = np.mean(frame, axis=2).astype(np.uint8)
        variance_map = ndimage.generic_filter(gray, np.var, size=8, mode='reflect')
        return np.mean(variance_map)

    def detect(self, frame: np.ndarray) -> tuple[bool, float]:
        if self.baseline_mean is None:
            return False, 0.0
        return self.is_anomaly(frame, threshold=2.5)
```

- [ ] **Step 2: 验证实现**

```python
import numpy as np
from analyzers.block import BlockAnalyzer
analyzer = BlockAnalyzer()
frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
score = analyzer.compute_score(frame)
print(f"Block score: {score:.2f}")
```

- [ ] **Step 3: 提交**

```bash
git add analyzers/block.py
git commit -m "feat: add BlockAnalyzer for mosaic detection"
```

---

## Task 4: 实现噪点爆发分析器 `analyzers/noise.py`

**Files:**
- Modify: `video_glitch_detector/analyzers/noise.py`

- [ ] **Step 1: 编写噪点爆发分析器**

```python
import numpy as np
from .base import BaseAnalyzer

class NoiseAnalyzer(BaseAnalyzer):
    def __init__(self):
        super().__init__("noise")
        self.prev_frame = None

    def compute_score(self, frame: np.ndarray) -> float:
        if self.prev_frame is None:
            self.prev_frame = frame.copy()
            return 0.0
        diff = np.abs(frame.astype(np.int16) - self.prev_frame.astype(np.int16))
        self.prev_frame = frame.copy()
        return np.mean(diff)

    def set_baseline(self, frames: list):
        super().set_baseline(frames)
        if frames:
            self.prev_frame = frames[-1].copy()

    def detect(self, frame: np.ndarray) -> tuple[bool, float]:
        if self.baseline_mean is None:
            return False, 0.0
        score = self.compute_score(frame)
        if self.baseline_mean == 0:
            return score > 10, 0.5
        ratio = score / self.baseline_mean
        return ratio > 3.0, min(ratio / 3.0, 1.0)
```

- [ ] **Step 2: 验证实现**

```python
import numpy as np
from analyzers.noise import NoiseAnalyzer
analyzer = NoiseAnalyzer()
frame1 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
frame2 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
score1 = analyzer.compute_score(frame1)
score2 = analyzer.compute_score(frame2)
print(f"Noise scores: {score1:.2f}, {score2:.2f}")
```

- [ ] **Step 3: 提交**

```bash
git add analyzers/noise.py
git commit -m "feat: add NoiseAnalyzer for noise burst detection"
```

---

## Task 5: 实现色彩异常分析器 `analyzers/color.py`

**Files:**
- Modify: `video_glitch_detector/analyzers/color.py`

- [ ] **Step 1: 编写色彩异常分析器**

```python
import numpy as np
from .base import BaseAnalyzer

class ColorAnalyzer(BaseAnalyzer):
    def __init__(self):
        super().__init__("color")

    def compute_score(self, frame: np.ndarray) -> float:
        r, g, b = frame[:,:,0], frame[:,:,1], frame[:,:,2]
        total = r.astype(np.float32) + g.astype(np.float32) + b.astype(np.float32) + 1e-6
        rg_ratio = np.mean(r / total)
        bg_ratio = np.mean(b / total)
        return rg_ratio + bg_ratio

    def detect(self, frame: np.ndarray) -> tuple[bool, float]:
        if self.baseline_mean is None:
            return False, 0.0
        score = self.compute_score(frame)
        deviation = abs(score - self.baseline_mean) / self.baseline_std
        return deviation > 2.0, min(deviation / 2.0, 1.0)
```

- [ ] **Step 2: 验证实现**

```python
import numpy as np
from analyzers.color import ColorAnalyzer
analyzer = ColorAnalyzer()
normal = np.full((480, 640, 3), 128, dtype=np.uint8)
green_tint = np.array([0, 200, 0], dtype=np.uint8)
green_frame = np.full((480, 640, 3), green_tint, dtype=np.uint8)
score1 = analyzer.compute_score(normal)
score2 = analyzer.compute_score(green_frame)
print(f"Color scores: normal={score1:.2f}, green tint={score2:.2f}")
```

- [ ] **Step 3: 提交**

```bash
git add analyzers/color.py
git commit -m "feat: add ColorAnalyzer for color aberration detection"
```

---

## Task 6: 实现帧冻结分析器 `analyzers/freeze.py`

**Files:**
- Modify: `video_glitch_detector/analyzers/freeze.py`

- [ ] **Step 1: 编写帧冻结分析器**

```python
import numpy as np
from skimage.metrics import structural_similarity
from .base import BaseAnalyzer

class FreezeAnalyzer(BaseAnalyzer):
    def __init__(self):
        super().__init__("freeze")
        self.prev_frame = None

    def compute_score(self, frame: np.ndarray) -> float:
        if self.prev_frame is None:
            self.prev_frame = frame.copy()
            return 1.0
        score = structural_similarity(frame, self.prev_frame, channel_axis=2)
        self.prev_frame = frame.copy()
        return score

    def set_baseline(self, frames: list):
        super().set_baseline(frames)
        if frames:
            self.prev_frame = frames[-1].copy()

    def detect(self, frame: np.ndarray) -> tuple[bool, float]:
        if self.baseline_mean is None:
            return False, 0.0
        ssim = self.compute_score(frame)
        if ssim >= 0.85:
            return False, 0.0
        confidence = (0.85 - ssim) / 0.85
        return True, min(confidence, 1.0)
```

- [ ] **Step 2: 验证实现**

```python
import numpy as np
from analyzers.freeze import FreezeAnalyzer
analyzer = FreezeAnalyzer()
frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
score1 = analyzer.compute_score(frame)
score2 = analyzer.compute_score(frame)
print(f"Freeze scores: {score1:.2f}, {score2:.2f}")
```

- [ ] **Step 3: 提交**

```bash
git add analyzers/freeze.py
git commit -m "feat: add FreezeAnalyzer for frame freeze detection"
```

---

## Task 7: 实现主检测器 `detector.py`

**Files:**
- Modify: `video_glitch_detector/detector.py`

- [ ] **Step 1: 编写主检测器**

```python
import cv2
import json
import os
from pathlib import Path
from .analyzers.block import BlockAnalyzer
from .analyzers.noise import NoiseAnalyzer
from .analyzers.color import ColorAnalyzer
from .analyzers.freeze import FreezeAnalyzer

class GlitchDetector:
    def __init__(self, video_path: str, output_dir: str = "output"):
        self.video_path = video_path
        self.output_dir = Path(output_dir)
        self.glitch_dir = self.output_dir / "glitches"
        self.glitch_dir.mkdir(parents=True, exist_ok=True)
        
        self.analyzers = [
            BlockAnalyzer(),
            NoiseAnalyzer(),
            ColorAnalyzer(),
            FreezeAnalyzer(),
        ]
        self.glitches = []
        self.frame_count = 0
        self.fps = 0

    def _build_baseline(self, cap: cv2.VideoCapture) -> list:
        frames = []
        for _ in range(30):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return frames

    def _should_confirm(self, consecutive: int) -> bool:
        return consecutive >= 3

    def detect(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")

        self.fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        baseline_frames = self._build_baseline(cap)
        for analyzer in self.analyzers:
            analyzer.set_baseline(baseline_frames)

        consecutive_counts = {a.name: 0 for a in self.analyzers}
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            frame_glitch_types = []

            for analyzer in self.analyzers:
                is_glitch, confidence = analyzer.detect(frame)
                if is_glitch:
                    consecutive_counts[analyzer.name] += 1
                    if self._should_confirm(consecutive_counts[analyzer.name]):
                        frame_glitch_types.append({
                            "type": analyzer.name,
                            "confidence": confidence
                        })
                else:
                    consecutive_counts[analyzer.name] = 0

            if frame_glitch_types:
                timestamp = (self.frame_count - 1) / self.fps
                glitch_type = max(frame_glitch_types, key=lambda x: x["confidence"])
                self.glitches.append({
                    "frame_id": self.frame_count - 1,
                    "timestamp": round(timestamp, 2),
                    "type": glitch_type["type"],
                    "confidence": round(glitch_type["confidence"], 2)
                })
                self._save_glitch_frame(frame, self.frame_count - 1)

        cap.release()
        return self.glitches

    def _save_glitch_frame(self, frame, frame_id):
        filename = f"glitch_{frame_id:06d}.png"
        cv2.imwrite(str(self.glitch_dir / filename), frame)

    def save_report(self, report_path: str = None):
        if report_path is None:
            report_path = self.output_dir / "report.json"
        
        report = {
            "video_path": self.video_path,
            "total_frames": self.frame_count,
            "fps": self.fps,
            "glitch_count": len(self.glitches),
            "glitches": self.glitches
        }
        
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report_path
```

- [ ] **Step 2: 验证实现**

```python
from detector import GlitchDetector
print("GlitchDetector imported successfully")
```

- [ ] **Step 3: 提交**

```bash
git add detector.py
git commit -m "feat: add GlitchDetector main detector class"
```

---

## Task 8: 实现入口 `main.py`

**Files:**
- Modify: `video_glitch_detector/main.py`

- [ ] **Step 1: 编写入口文件**

```python
import argparse
import sys
from detector import GlitchDetector

def main():
    parser = argparse.ArgumentParser(description="视频花屏检测工具")
    parser.add_argument("--input", "-i", required=True, help="输入视频路径")
    parser.add_argument("--output", "-o", default="output", help="输出目录")
    args = parser.parse_args()

    print(f"开始检测视频: {args.input}")
    detector = GlitchDetector(args.input, args.output)
    glitches = detector.detect()
    
    report_path = detector.save_report()
    
    print(f"检测完成，发现 {len(glitches)} 处花屏")
    print(f"报告已保存: {report_path}")
    
    for g in glitches[:10]:
        print(f"  帧 {g['frame_id']} @ {g['timestamp']}s - {g['type']} (置信度: {g['confidence']})")
    
    if len(glitches) > 10:
        print(f"  ... 还有 {len(glitches) - 10} 处花屏")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证程序可以运行（--help）**

```bash
cd video_glitch_detector && python main.py --help
```

- [ ] **Step 3: 提交**

```bash
git add main.py
git commit -m "feat: add CLI entry point"
```

---

## Task 9: 创建 README.md

**Files:**
- Create: `video_glitch_detector/README.md`

- [ ] **Step 1: 编写 README**

```markdown
# Video Glitch Detector

基于视频自适应异常检测的花屏检测工具。

## 支持的花屏类型

- 块状伪影/马赛克
- 噪点爆发
- 色彩异常/偏色
- 帧冻结/跳帧

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
python main.py --input video.mp4 --output output/
```

## 输出

- `output/glitches/` - 花屏帧截图
- `output/report.json` - 检测报告
```

- [ ] **Step 2: 提交**

```bash
git add README.md
git commit -m "docs: add README"
```

---

## Plan Self-Review

1. **Spec coverage:** ✓
   - 块状伪影检测 → Task 3
   - 噪点爆发检测 → Task 4
   - 色彩异常检测 → Task 5
   - 帧冻结检测 → Task 6
   - 主检测器协调 → Task 7
   - CLI入口 → Task 8
   - 输出report.json和截图 → Task 7

2. **Placeholder scan:** ✓ 无placeholder

3. **Type consistency:** ✓
   - BaseAnalyzer.is_anomaly() 返回 tuple[bool, float]
   - 各Analyzer.detect() 返回 tuple[bool, float]
   - GlitchDetector._should_confirm() 返回 bool

---

**Plan complete.** Two execution options:

1. **Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

2. **Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
