# AGENTS.md - Video Glitch Detector

> Agentic coding guidelines for this repository

## Project Overview

Python-based video glitch detection tool using computer vision and deep learning.
Supports detection of: block artifacts, noise bursts, color aberrations, and frame freezes.

**Tech Stack:** Python 3.10+, opencv-python, numpy, torch, torchvision

**Main Entry Points:**
- `video_glitch_detector/main.py` - ResNet18-based detection
- `video_glitch_detector/main_v2.py` - Statistical pixel-based detection
- `video_glitch_detector/detect_ai.py` - MobileNetV3 inference
- `video_glitch_detector/train_model.py` - Model training

---

## Build/Lint/Test Commands

### Dependencies

```bash
pip install -r video_glitch_detector/requirements.txt
```

### Run Detection

```bash
# Statistical version (no GPU required)
python video_glitch_detector/main_v2.py --input video.mp4 --output output/

# AI version (requires trained model)
python video_glitch_detector/detect_ai.py --input video.mp4 --model models/best_model.pth

# Full pipeline with ResNet18
python video_glitch_detector/main.py --input video.mp4 --output output/
```

### Generate Test Data

```bash
# Generate test video with glitch effects
python video_glitch_detector/generate_test_video_v2.py

# Generate training dataset
python video_glitch_detector/generate_dataset.py --output dataset --num 1000
```

### Train Model

```bash
python video_glitch_detector/train_model.py --data dataset/ --output models/ --epochs 10
```

### Run Single Test

Since no pytest framework is configured, test individual modules by importing:

```bash
python -c "from video_glitch_detector.main_v2 import GlitchDetector, compute_frame_quality; print('OK')"
```

---

## Code Style Guidelines

### General

- Shebang: `#!/usr/bin/env python3` at top of executable scripts
- UTF-8 encoding: `# -*- coding: utf-8 -*-` or rely on Python 3 default
- Docstrings: Use Chinese for user-facing docs, English for internal comments when clarity demands

### Imports (per PEP 8)

```python
# Standard library
import argparse
import json
import time
from pathlib import Path

# Third-party
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Local imports (if package structure exists)
# from .analyzers import BaseAnalyzer
```

### Type Hints

Use type hints for function parameters and return values:

```python
def detect_frame(self, frame: np.ndarray) -> tuple[bool, float]:
    ...

def save_glitch(self, frame: np.ndarray, frame_id: int, confidence: float) -> Path:
    ...
```

### Naming Conventions

| Element | Convention | Example |
|---------|------------|---------|
| Classes | CamelCase | `GlitchDetector`, `FeatureExtractor` |
| Functions/variables | snake_case | `compute_frame_quality`, `glitch_count` |
| Constants | UPPER_SNAKE | `MAX_FRAME_COUNT = 1000` |
| Private members | _prefix | `self._baseline_mean` |
| Type variables | CamelCase | `T = TypeVar('T')` |

### File Structure

```
video_glitch_detector/
├── main.py              # Entry point
├── main_v2.py           # Statistical detection
├── detect_ai.py         # AI inference
├── train_model.py       # Training script
├── generate_dataset.py  # Dataset generation
├── generate_test_video*.py  # Test video generation
├── requirements.txt     # Dependencies
└── output/              # Generated output
```

### Error Handling

Use specific exceptions and graceful degradation:

```python
# Good: specific exception with context
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise ValueError(f"Cannot open video: {video_path}")

# Good: defensive checks with defaults
confidence = min(normalized / self.threshold, 1.0)

# Avoid: bare except, catch specific exceptions
try:
    result = risky_operation()
except FileNotFoundError:
    handle_missing()
```

### Class Structure

```python
class GlitchDetector:
    def __init__(
        self,
        baseline_frames: int = 30,
        threshold: float = 2.5,
        output_dir: str = "output",
    ):
        self.baseline_frames = baseline_frames
        self.threshold = threshold
        self.output_dir = Path(output_dir)  # Convert to Path early
        ...

    def detect_video(self, video_path: Path) -> dict:
        ...
        return report

    def _private_method(self):  # Internal methods prefixed
        ...
```

### NumPy Array Handling

```python
# Use explicit dtypes when creating arrays
frame = np.zeros((height, width, 3), dtype=np.uint8)

# Avoid mutation of input arrays
processed = frame.copy()

# Use broadcasting over loops when possible
normalized = (frame - mean) / (std + 1e-6)
```

### PyTorch Patterns

```python
class GlitchClassifier(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.backbone = models.mobilenet_v3_small(weights=None)
        ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

# Use @torch.no_grad() for inference
@torch.no_grad()
def predict(self, frame):
    ...
```

### CLI Argument Parser Pattern

```python
def main():
    parser = argparse.ArgumentParser(description="描述")
    parser.add_argument("--input", "-i", required=True, help="输入路径")
    parser.add_argument("--output", "-o", default="output", help="输出目录")
    parser.add_argument("--threshold", "-t", type=float, default=2.5, help="阈值")
    args = parser.parse_args()

    detector = GlitchDetector(...)
    report = detector.detect_video(args.input)

if __name__ == "__main__":
    main()
```

---

## Development Notes

- **No formal test framework** - verify by importing and calling functions directly
- **GPU optional** - use `device = "cuda" if torch.cuda.is_available() else "cpu"`
- **Output structure:** `output/glitches/` for screenshots, `output/report.json` for detection results
- **Frame iteration:** Always check `cap.isOpened()` before reading frames
- **Path handling:** Use `Path` from pathlib, convert with `str()` when passing to cv2/imwrite

---

## Common Tasks

### Add new analyzer type

1. Create `analyzers/{name}.py` with `BaseAnalyzer` subclass
2. Implement `compute_score()` and `detect()` methods
3. Register in `GlitchDetector.__init__`

### Add new glitch effect

1. Add function in `generate_dataset.py` or `generate_test_video_v2.py`
2. Follow naming: `create_{type}_glitch(frame) -> frame`
3. Include in the glitch_funcs list

### Debug detection

```python
# Enable progress output
detector.detect_video(video_path, progress=True)

# Check report structure
import json
with open("output/report.json") as f:
    report = json.load(f)
```
