#!/usr/bin/env python3
"""
花屏检测推理
使用训练好的MobileNetV3模型检测视频中的花屏
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class GlitchClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = models.mobilenet_v3_small(weights=None)
        in_features = 576
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


class AIGlitchDetector:
    def __init__(
        self,
        model_path,
        device=None,
        confidence_threshold=0.7,
        skip_frames=5,
        output_dir="output",
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = GlitchClassifier().to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.confidence_threshold = confidence_threshold
        self.skip_frames = skip_frames
        self.output_dir = Path(output_dir)
        self.glitch_dir = self.output_dir / "glitches"
        self.glitch_dir.mkdir(parents=True, exist_ok=True)

        self.glitches = []

    @torch.no_grad()
    def predict(self, frame):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        outputs = self.model(tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = probs.max(1)

        is_glitch = (
            predicted.item() == 1 and confidence.item() >= self.confidence_threshold
        )
        return is_glitch, confidence.item()

    def save_glitch(self, frame, frame_id, confidence):
        filename = f"glitch_{frame_id:06d}_{confidence:.2f}.png"
        filepath = self.glitch_dir / filename
        cv2.imwrite(str(filepath), frame)

    def detect_video(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_id = 0
        consecutive_glitch = 0
        recent_frames = []

        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % self.skip_frames != 0:
                frame_id += 1
                continue

            is_glitch, confidence = self.predict(frame)

            recent_frames.append((frame_id, frame.copy(), is_glitch, confidence))
            if len(recent_frames) > 5:
                recent_frames.pop(0)

            if is_glitch:
                consecutive_glitch += 1
            else:
                consecutive_glitch = 0

            if consecutive_glitch >= 2:
                glitch_info = {
                    "frame_id": frame_id,
                    "timestamp": frame_id / fps if fps > 0 else 0,
                    "confidence": round(confidence, 2),
                    "type": "glitch",
                }
                self.glitches.append(glitch_info)

                for fid, frm, _, conf in recent_frames:
                    self.save_glitch(frm, fid, conf)

                print(
                    f"[{frame_id}/{total_frames}] Glitch detected! conf={confidence:.2f}"
                )
                consecutive_glitch = 0
                recent_frames.clear()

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
    parser = argparse.ArgumentParser(description="花屏检测推理")
    parser.add_argument("--input", "-i", required=True, help="输入视频路径")
    parser.add_argument("--model", "-m", required=True, help="模型路径")
    parser.add_argument("--output", "-o", default="output", help="输出目录")
    parser.add_argument("--threshold", "-t", type=float, default=0.7, help="置信度阈值")
    parser.add_argument("--skip", type=int, default=5, help="跳帧数")
    parser.add_argument("--device", default=None, help="推理设备")
    args = parser.parse_args()

    print("=== 花屏检测 AI 版本 ===")
    print(f"输入: {args.input}")
    print(f"模型: {args.model}")
    print(f"输出: {args.output}")
    print(f"置信度阈值: {args.threshold}")
    print()

    detector = AIGlitchDetector(
        model_path=args.model,
        device=args.device,
        confidence_threshold=args.threshold,
        skip_frames=args.skip,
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
