#!/usr/bin/env python3
"""
极简视频花屏检测工具 v2
基于像素统计 + 帧间差异检测
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def compute_frame_quality(frame):
    """计算帧质量指标"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    h, w = gray.shape
    block_size = 8
    block_vars = []
    for i in range(0, h - block_size + 1, block_size):
        for j in range(0, w - block_size + 1, block_size):
            block = gray[i : i + block_size, j : j + block_size]
            block_vars.append(np.var(block))

    block_var_mean = np.mean(block_vars)
    block_var_std = np.std(block_vars)

    return {
        "laplacian": laplacian_var,
        "block_var_mean": block_var_mean,
        "block_var_std": block_var_std,
    }


def detect_glitch_by_stats(current_stats, baseline_stats, threshold=2.0):
    """基于统计异常检测花屏"""
    if baseline_stats is None:
        return False, 0.0

    scores = []

    lap_ratio = current_stats["laplacian"] / (baseline_stats["laplacian"] + 1e-6)
    scores.append(lap_ratio)

    block_diff = abs(current_stats["block_var_mean"] - baseline_stats["block_var_mean"])
    block_diff /= baseline_stats["block_var_std"] + 1e-6
    scores.append(block_diff)

    anomaly_score = np.mean(scores)

    return anomaly_score > threshold, anomaly_score


def detect_glitch_by_diff(current_frame, prev_frame, threshold=30):
    """基于帧间差异检测花屏"""
    if prev_frame is None:
        return False, 0.0

    gray_curr = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(gray_curr, gray_prev)
    mean_diff = np.mean(diff)

    return mean_diff > threshold, mean_diff


class GlitchDetector:
    def __init__(
        self,
        baseline_frames: int = 30,
        threshold: float = 2.0,
        min_consecutive: int = 2,
        skip_frames: int = 5,
        output_dir: str = "output",
    ):
        self.baseline_frames = baseline_frames
        self.threshold = threshold
        self.min_consecutive = min_consecutive
        self.skip_frames = skip_frames
        self.output_dir = Path(output_dir)
        self.glitch_dir = self.output_dir / "glitches"
        self.glitch_dir.mkdir(parents=True, exist_ok=True)

        self.baseline_stats = None
        self.baseline_stats_list = []
        self.consecutive_count = 0
        self.glitches = []
        self.prev_frame = None

    def save_glitch(self, frame, frame_id, confidence, prefix=""):
        filename = f"{prefix}glitch_{frame_id:06d}_{confidence:.2f}.png"
        filepath = self.glitch_dir / filename
        cv2.imwrite(str(filepath), frame)
        return filepath

    def set_baseline_from_frames(self, frames: list):
        """从帧列表设置基线"""
        self.baseline_stats_list = [compute_frame_quality(f) for f in frames]
        self.baseline_stats = {
            "laplacian": np.mean([s["laplacian"] for s in self.baseline_stats_list]),
            "block_var_mean": np.mean(
                [s["block_var_mean"] for s in self.baseline_stats_list]
            ),
            "block_var_std": np.mean(
                [s["block_var_std"] for s in self.baseline_stats_list]
            ),
        }

    def detect_frame(self, frame, prev_frame=None):
        """检测单帧是否花屏"""
        current_stats = compute_frame_quality(frame)

        is_glitch1, score1 = detect_glitch_by_stats(
            current_stats, self.baseline_stats, self.threshold
        )
        is_glitch2, score2 = detect_glitch_by_diff(frame, prev_frame, threshold=30)

        is_glitch = is_glitch1 or (score2 > 30)
        confidence = max(score1, score2 / 100.0)

        return is_glitch, confidence, current_stats

    def detect_video(self, video_path, progress=True):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_id = 0
        baseline_collected = False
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

            current_stats = compute_frame_quality(frame)

            if not baseline_collected:
                self.baseline_stats_list.append(current_stats)
                if len(self.baseline_stats_list) >= self.baseline_frames:
                    self.baseline_stats = {
                        "laplacian": np.mean(
                            [s["laplacian"] for s in self.baseline_stats_list]
                        ),
                        "block_var_mean": np.mean(
                            [s["block_var_mean"] for s in self.baseline_stats_list]
                        ),
                        "block_var_std": np.mean(
                            [s["block_var_std"] for s in self.baseline_stats_list]
                        ),
                    }
                    baseline_collected = True
                frame_id += 1
                self.prev_frame = frame.copy()
                continue

            is_glitch1, score1 = detect_glitch_by_stats(
                current_stats, self.baseline_stats, self.threshold
            )
            is_glitch2, score2 = detect_glitch_by_diff(
                frame, self.prev_frame, threshold=30
            )

            is_glitch = is_glitch1 or (score2 > 30)
            confidence = max(score1, score2 / 100.0)

            recent_frames.append((frame_id, frame.copy()))
            if len(recent_frames) > 5:
                recent_frames.pop(0)

            if is_glitch:
                self.consecutive_count += 1
            else:
                self.consecutive_count = 0

            if self.consecutive_count >= self.min_consecutive:
                glitch_info = {
                    "frame_id": frame_id,
                    "timestamp": frame_id / fps if fps > 0 else 0,
                    "confidence": round(min(confidence, 1.0), 2),
                    "type": "glitch",
                }
                self.glitches.append(glitch_info)

                for fid, frm in recent_frames:
                    self.save_glitch(frm, fid, confidence)

                if progress:
                    print(
                        f"[{frame_id}/{total_frames}] Glitch! score1={score1:.2f} score2={score2:.2f}"
                    )

            self.prev_frame = frame.copy()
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

    def detect_screenshots(self, image_dir, progress=True):
        """检测图片目录中的截图是否花屏"""
        image_dir = Path(image_dir)

        if not image_dir.exists():
            raise ValueError(f"目录不存在: {image_dir}")

        image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
        image_paths = sorted(
            [p for p in image_dir.iterdir() if p.suffix.lower() in image_extensions]
        )

        if len(image_paths) == 0:
            raise ValueError(f"目录中没有图片文件: {image_dir}")

        if len(image_paths) < self.baseline_frames:
            raise ValueError(
                f"图片数量 ({len(image_paths)}) 必须 >= 基线帧数 ({self.baseline_frames})"
            )

        start_time = time.time()

        frames = []
        for path in image_paths:
            frame = cv2.imread(str(path))
            if frame is not None:
                frames.append((path.stem, frame))

        baseline_frames = frames[: self.baseline_frames]
        self.set_baseline_from_frames([f[1] for f in baseline_frames])

        prev_frame = None
        for i, (name, frame) in enumerate(frames):
            is_glitch, confidence, _ = self.detect_frame(frame, prev_frame)

            if is_glitch:
                glitch_info = {
                    "frame_id": i,
                    "frame_name": name,
                    "confidence": round(min(confidence, 1.0), 2),
                    "type": "glitch",
                }
                self.glitches.append(glitch_info)

                filename = f"glitch_{i:06d}_{confidence:.2f}.png"
                cv2.imwrite(str(self.glitch_dir / filename), frame)

                if progress:
                    print(
                        f"[{i}/{len(frames)}] 花屏检测! conf={confidence:.2f} - {name}"
                    )

            prev_frame = frame

        elapsed = time.time() - start_time

        report = {
            "source_type": "screenshots",
            "image_dir": str(image_dir),
            "total_frames": len(frames),
            "glitch_count": len(self.glitches),
            "glitches": self.glitches,
            "elapsed_time": round(elapsed, 2),
        }

        report_path = self.output_dir / "report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return report


def main():
    parser = argparse.ArgumentParser(description="极简视频花屏检测工具 v2")
    parser.add_argument("--input", "-i", help="输入视频路径")
    parser.add_argument("--input-dir", "-d", help="输入图片目录")
    parser.add_argument("--output", "-o", default="output", help="输出目录")
    parser.add_argument(
        "--threshold", "-t", type=float, default=2.0, help="异常阈值 (default: 2.0)"
    )
    parser.add_argument("--baseline", type=int, default=5, help="基线帧数 (default: 5)")
    args = parser.parse_args()

    if not args.input and not args.input_dir:
        parser.error("必须指定 --input (视频) 或 --input-dir (图片目录)")

    detector = GlitchDetector(
        baseline_frames=args.baseline,
        threshold=args.threshold,
        output_dir=args.output,
    )

    if args.input_dir:
        print(f"=== 截图花屏检测 ===")
        print(f"输入目录: {args.input_dir}")
        print(f"输出目录: {args.output}")
        print(f"阈值: {args.threshold}")
        print(f"基线帧数: {args.baseline}")
        print()

        report = detector.detect_screenshots(args.input_dir)

        print()
        print(f"=== 检测完成 ===")
        print(f"总截图数: {report['total_frames']}")
        print(f"花屏数量: {report['glitch_count']}")
        print(f"耗时: {report['elapsed_time']}s")
        print(f"报告已保存: {args.output}/report.json")
    else:
        print(f"=== 极简视频花屏检测工具 v2 ===")
        print(f"输入: {args.input}")
        print(f"输出: {args.output}")
        print(f"阈值: {args.threshold}")
        print(f"基线帧: {args.baseline}")
        print()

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
