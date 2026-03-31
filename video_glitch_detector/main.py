#!/usr/bin/env python3
"""
极简视频花屏检测工具
使用预训练ResNet18特征提取 + 统计异常检测
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms


class FeatureExtractor:
    def __init__(self, device="cpu"):
        self.device = device
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model.fc = nn.Identity()
        self.model.eval()
        self.model.to(device)

        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    @torch.no_grad()
    def extract(self, frame):
        tensor = self.transform(frame).unsqueeze(0).to(self.device)
        features = self.model(tensor)
        return features.cpu().numpy().flatten()


class GlitchDetector:
    def __init__(
        self,
        baseline_frames: int = 30,
        threshold: float = 2.5,
        min_consecutive: int = 2,
        skip_frames: int = 5,
        device: str = "cpu",
        output_dir: str = "output",
    ):
        self.baseline_frames = baseline_frames
        self.threshold = threshold
        self.min_consecutive = min_consecutive
        self.skip_frames = skip_frames
        self.output_dir = Path(output_dir)
        self.glitch_dir = self.output_dir / "glitches"
        self.glitch_dir.mkdir(parents=True, exist_ok=True)

        self.extractor = FeatureExtractor(device)
        self.baseline_mean = None
        self.baseline_std = None
        self.consecutive_count = 0
        self.glitches = []

    def _preprocess(self, frame):
        resized = cv2.resize(frame, (224, 224))
        return resized

    def _compute_distance(self, features):
        if self.baseline_mean is None:
            return 0.0
        return np.linalg.norm(features - self.baseline_mean)

    def _update_baseline(self, features):
        if self.baseline_mean is None:
            self.baseline_mean = features
            self.baseline_std = np.zeros_like(features)
        else:
            n = len(self.glitches) + 1
            self.baseline_mean = (self.baseline_mean * (n - 1) + features) / n
            self.baseline_std = np.sqrt(
                (
                    (self.baseline_std**2) * (n - 1)
                    + (features - self.baseline_mean) ** 2
                )
                / n
            )

    def detect_frame(self, frame):
        processed = self._preprocess(frame)
        features = self.extractor.extract(processed)

        if len(self.glitches) < self.baseline_frames:
            self._update_baseline(features)
            return False, 0.0

        distance = self._compute_distance(features)

        if self.baseline_std is not None and np.any(self.baseline_std > 0):
            normalized = distance / (np.linalg.norm(self.baseline_std) + 1e-6)
        else:
            normalized = distance

        if normalized > self.threshold:
            self.consecutive_count += 1
        else:
            self.consecutive_count = 0

        is_glitch = self.consecutive_count >= self.min_consecutive
        confidence = min(normalized / self.threshold, 1.0)

        return is_glitch, confidence

    def save_glitch(self, frame, frame_id, confidence, prefix=""):
        filename = f"{prefix}glitch_{frame_id:06d}_{confidence:.2f}.png"
        filepath = self.glitch_dir / filename
        cv2.imwrite(str(filepath), frame)
        return filepath

    def detect_video(self, video_path, progress=True):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frame_id = 0
        saved_frames = []
        recent_frames = []

        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % self.skip_frames != 0:
                frame_id += 1
                continue

            recent_frames.append((frame_id, frame.copy()))
            if len(recent_frames) > 5:
                recent_frames.pop(0)

            is_glitch, confidence = self.detect_frame(frame)

            if is_glitch:
                glitch_info = {
                    "frame_id": frame_id,
                    "timestamp": frame_id / fps if fps > 0 else 0,
                    "confidence": round(confidence, 2),
                    "type": "glitch",
                }
                self.glitches.append(glitch_info)

                for fid, frm in recent_frames:
                    path = self.save_glitch(frm, fid, confidence)
                    saved_frames.append(str(path))

                if progress:
                    print(
                        f"[{frame_id}/{total_frames}] Glitch detected! conf={confidence:.2f}"
                    )

            frame_id += 1

        cap.release()

        elapsed = time.time() - start_time

        report = {
            "video_path": str(video_path),
            "total_frames": total_frames,
            "processed_frames": frame_id,
            "glitch_count": len(self.glitches),
            "glitches": self.glitches,
            "elapsed_time": round(elapsed, 2),
            "fps_processed": round(frame_id / elapsed, 2) if elapsed > 0 else 0,
        }

        report_path = self.output_dir / "report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return report


def main():
    parser = argparse.ArgumentParser(description="极简视频花屏检测工具")
    parser.add_argument("--input", "-i", required=True, help="输入视频路径")
    parser.add_argument("--output", "-o", default="output", help="输出目录")
    parser.add_argument(
        "--threshold", "-t", type=float, default=2.5, help="异常阈值 (default: 2.5)"
    )
    parser.add_argument(
        "--baseline", type=int, default=30, help="基线帧数 (default: 30)"
    )
    parser.add_argument(
        "--min-consecutive", type=int, default=2, help="最小连续异常帧 (default: 2)"
    )
    parser.add_argument("--skip", type=int, default=5, help="跳帧数 (default: 5)")
    parser.add_argument("--device", default="cpu", help="推理设备 (cpu/cuda)")
    args = parser.parse_args()

    print(f"=== 极简视频花屏检测工具 ===")
    print(f"输入: {args.input}")
    print(f"输出: {args.output}")
    print(f"阈值: {args.threshold}")
    print(f"基线帧: {args.baseline}")
    print(f"设备: {args.device}")
    print()

    detector = GlitchDetector(
        baseline_frames=args.baseline,
        threshold=args.threshold,
        min_consecutive=args.min_consecutive,
        skip_frames=args.skip,
        device=args.device,
        output_dir=args.output,
    )

    report = detector.detect_video(args.input)

    print()
    print(f"=== 检测完成 ===")
    print(f"总帧数: {report['total_frames']}")
    print(f"处理帧数: {report['processed_frames']}")
    print(f"花屏数量: {report['glitch_count']}")
    print(f"耗时: {report['elapsed_time']}s")
    print(f"处理速度: {report['fps_processed']} fps")
    print(f"报告已保存: {args.output}/report.json")


if __name__ == "__main__":
    main()
