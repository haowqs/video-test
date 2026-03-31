#!/usr/bin/env python3
"""
生成测试视频：包含正常片段和花屏撕裂效果
"""

import cv2
import numpy as np
from pathlib import Path


def create_normal_frame(width=640, height=480):
    """创建正常帧"""
    frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    cv2.putText(
        frame, "NORMAL", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3
    )
    return frame


def create_tearing_glitch(frame, intensity=0.3):
    """创建撕裂花屏效果"""
    h, w = frame.shape[:2]
    glitched = frame.copy()

    num_tears = int(h * intensity)
    for _ in range(num_tears):
        y = np.random.randint(0, h)
        shift = np.random.randint(-w // 4, w // 4)
        row = glitched[y].copy()
        glitched[y] = np.roll(row, shift)

    return glitched


def create_block_glitch(frame, intensity=0.2):
    """创建块状伪影效果"""
    glitched = frame.copy()
    h, w = frame.shape[:2]

    num_blocks = int(h * w * intensity / 1000)
    for _ in range(num_blocks):
        x = np.random.randint(0, w - 20)
        y = np.random.randint(0, h - 20)
        bw = np.random.randint(10, 50)
        bh = np.random.randint(10, 50)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        cv2.rectangle(glitched, (x, y), (x + bw, y + bh), color, -1)

    return glitched


def create_noise_glitch(frame, intensity=0.4):
    """创建噪点爆发效果"""
    glitched = frame.copy()
    mask = np.random.random(frame.shape[:2]) < intensity
    noise = np.random.randint(0, 255, frame.shape, dtype=np.uint8)
    glitched[mask] = noise[mask]
    return glitched


def create_color_glitch(frame):
    """创建色彩异常效果"""
    h, w = frame.shape[:2]

    shift = np.random.randint(-20, 20)
    if shift > 0:
        glitched = frame.copy()
        glitched[:, shift:] = frame[:, :-shift]
    else:
        glitched = frame.copy()
        glitched[:, :shift] = frame[:, -shift:]

    channels = cv2.split(glitched)
    order = list(np.random.permutation([0, 1, 2]))
    glitched = cv2.merge([channels[order[0]], channels[order[1]], channels[order[2]]])

    return glitched


def generate_test_video(output_path, duration=10, fps=30):
    """生成测试视频"""
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    total_frames = duration * fps

    glitch_types = [
        ("tearing", create_tearing_glitch),
        ("block", create_block_glitch),
        ("noise", create_noise_glitch),
        ("color", create_color_glitch),
    ]

    for i in range(total_frames):
        if i < total_frames * 0.2:
            frame = create_normal_frame(width, height)
        elif i < total_frames * 0.25:
            glitch_type, glitch_func = glitch_types[0]
            normal = create_normal_frame(width, height)
            frame = glitch_func(normal)
            cv2.putText(
                frame,
                f"GLITCH: {glitch_type.upper()}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )
        elif i < total_frames * 0.45:
            frame = create_normal_frame(width, height)
        elif i < total_frames * 0.5:
            glitch_type, glitch_func = glitch_types[1]
            normal = create_normal_frame(width, height)
            frame = glitch_func(normal)
            cv2.putText(
                frame,
                f"GLITCH: {glitch_type.upper()}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )
        elif i < total_frames * 0.7:
            frame = create_normal_frame(width, height)
        elif i < total_frames * 0.75:
            glitch_type, glitch_func = glitch_types[2]
            normal = create_normal_frame(width, height)
            frame = glitch_func(normal)
            cv2.putText(
                frame,
                f"GLITCH: {glitch_type.upper()}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )
        elif i < total_frames * 0.9:
            frame = create_normal_frame(width, height)
        else:
            glitch_type, glitch_func = glitch_types[3]
            normal = create_normal_frame(width, height)
            frame = glitch_func(normal)
            cv2.putText(
                frame,
                f"GLITCH: {glitch_type.upper()}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )

        cv2.putText(
            frame,
            f"Frame: {i}",
            (400, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
        )
        writer.write(frame)

    writer.release()
    print(f"测试视频已生成: {output_path}")


if __name__ == "__main__":
    output_dir = Path(__file__).parent / "test_videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_test_video(output_dir / "test_glitch.mp4", duration=10, fps=30)
