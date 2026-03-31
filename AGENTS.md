# AGENTS.md - Video Glitch Detector

> Guidelines for agentic coding assistants working in this repository.

## Project Overview

Python-based video glitch detection tool using adaptive anomaly detection.
Detects: block artifacts, noise bursts, color aberrations, frame freezes.

**Tech Stack:** Python 3.14+, opencv-python>=4.8.0, numpy>=1.24.0, scikit-image>=0.21.0

**Location:** `video_glitch_detector/`

---

## Build & Run Commands

### Installation
```bash
cd video_glitch_detector
pip install -r requirements.txt
```

### Run Detection
```bash
python video_glitch_detector/main.py --input video.mp4 --output output/
python video_glitch_detector/main.py -i video.mp4 -o output/ -t 30
```

### Linting (ruff)
```bash
ruff check video_glitch_detector/
ruff check video_glitch_detector/analyzers/base.py  # single file
```

### Format Code
```bash
ruff format video_glitch_detector/
```

### Run Tests
```bash
# No tests exist yet - see Testing section below
pytest video_glitch_detector/           # when tests added
pytest video_glitch_detector/tests/     # when tests added
```

---

## Code Style Guidelines

### General

- **Language:** Python (Chinese comments in codebase)
- **Line length:** 88 characters (ruff default)
- **Indentation:** 4 spaces

### Imports

- Standard library first, third-party second, local third
- Use absolute imports from package root: `from analyzers.base import BaseAnalyzer`
- Group by: stdlib → third-party (cv2, np) → local
- Sort within groups with `ruff --select I`

```python
# Correct
import cv2
import numpy as np
from pathlib import Path

from analyzers.base import BaseAnalyzer
```

### Naming Conventions

| Type | Convention | Example |
|------|------------|---------|
| Classes | PascalCase | `GlitchDetector`, `BaseAnalyzer` |
| Functions/methods | snake_case | `compute_score`, `detect_glitch` |
| Variables | snake_case | `prev_frame`, `diff_threshold` |
| Constants | SCREAMING_SNAKE | `MAX_FRAME_DIFF` |
| Private members | _leading_underscore | `_build_baseline` |

### Type Hints

- Use type hints for all function signatures
- Common return types:
  - Detection: `tuple[bool, float]` (is_anomaly, confidence)
  - Score computation: `float`
  - Handler methods: `None`

```python
def detect(self, frame: np.ndarray) -> tuple[bool, float]:
    ...

def compute_score(self, frame: np.ndarray) -> float:
    ...
```

### Error Handling

- Use specific exceptions: `ValueError`, `RuntimeError`
- Raise with descriptive messages including context

```python
# Correct
if not cap.isOpened():
    raise ValueError(f"Cannot open video: {self.video_path}")

# Avoid bare assertions
```

### File Structure

```
video_glitch_detector/
├── main.py              # CLI entry point
├── detector.py          # Main GlitchDetector class
├── analyzers/
│   ├── __init__.py
│   ├── base.py          # Abstract BaseAnalyzer
│   ├── block.py         # Block artifact analyzer
│   ├── noise.py         # Noise burst analyzer
│   ├── color.py         # Color aberration analyzer
│   └── freeze.py        # Frame freeze analyzer
└── requirements.txt
```

### Class Patterns

**BaseAnalyzer (abstract):**
```python
class BaseAnalyzer(ABC):
    def __init__(self, name: str):
        self.name = name
        self.baseline_mean = None
        self.baseline_std = None
        self.baseline_frames = []

    def set_baseline(self, frames: list) -> None:
        """Set baseline from initial frames."""
        ...

    def is_anomaly(self, frame: np.ndarray, threshold: float = 2.0) -> tuple[bool, float]:
        """Returns (is_anomaly, confidence)."""
        ...

    @abstractmethod
    def compute_score(self, frame: np.ndarray) -> float:
        """Calculate quality score."""
        pass
```

**Concrete Analyzers:**
- Inherit from `BaseAnalyzer` when using baseline comparison
- Implement `compute_score()` returning a float
- Implement `detect()` returning `tuple[bool, float]`
- Handle `None` baseline gracefully

### NumPy/Scikit-image Conventions

- Use `np.ndarray` type hints
- Prefer `np.float32` for intermediate calculations to avoid overflow
- Use `axis=2` for channel operations on RGB frames
- Use `np.absdiff()` or `np.abs()` for differences
- Guard division by zero with `+ 1e-6`

```python
# Frame difference
diff = cv2.absdiff(prev_frame, frame)
mean_diff = diff.mean()

# Color ratio with guard
total = r.astype(np.float32) + g.astype(np.float32) + b.astype(np.float32) + 1e-6
ratio = np.mean(r / total)
```

### Testing Conventions (when added)

- Place tests in `video_glitch_detector/tests/`
- Test file naming: `test_<module>.py`
- Use `pytest` framework
- Test individual analyzers in isolation with synthetic frames

```python
import numpy as np
import pytest
from analyzers.block import BlockAnalyzer

def test_block_analyzer_returns_score():
    analyzer = BlockAnalyzer()
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    score = analyzer.compute_score(frame)
    assert isinstance(score, float)
    assert score >= 0
```

---

## Git Workflow

- **Commit messages:** Use conventional commits (`feat:`, `fix:`, `docs:`)
- **Branch naming:** `feature/`, `fix/`, `refactor/`
- **DO NOT** commit: `.venv/`, `__pycache__/`, `*.pyc`, `test_videos/`
- **DO NOT** commit generated outputs: `test_output*/`, `output/`

---

## Key Implementation Notes

1. **Analyzer Pattern:** Each analyzer is independent, detecting one glitch type
2. **Baseline Establishment:** First 30 frames establish normal video statistics
3. **Confidence Calculation:** Normalized deviation from baseline (0.0 to 1.0)
4. **Frame Comparison:** Uses `prev_frame` for inter-frame analysis (noise, freeze)
5. **OpenCV Video:** Use `cv2.VideoCapture`, check `isOpened()` before reading

---

## Common Tasks

### Add a new analyzer
1. Create `analyzers/<name>.py` extending `BaseAnalyzer`
2. Implement `compute_score()` and optionally override `detect()`
3. Import in `detector.py` and add to `self.analyzers` list
4. Update `report.json` format if adding new glitch type

### Test a specific component
```bash
# Verify imports work
python -c "from video_glitch_detector.analyzers import BlockAnalyzer; print('OK')"

# Run a specific test (when tests exist)
pytest video_glitch_detector/tests/test_block.py -v
```

### Run detection on a video
```bash
python video_glitch_detector/main.py -i test_videos/sample.mp4 -o test_output
```
