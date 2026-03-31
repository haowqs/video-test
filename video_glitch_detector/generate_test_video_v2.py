#!/usr/bin/env python3
"""
生成测试视频：正常画面 + 花屏撕裂效果
"""

import cv2
import numpy as np
from pathlib import Path


def create_normal_frame(width=640, height=480, frame_num=0):
    """创建正常帧 - 平滑渐变画面"""
    x = np.linspace(0, 255, width)
    y = np.linspace(0, 255, height)
    xx, yy = np.meshgrid(x, y)

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    t = (xx + yy + frame_num * 2) * 0.05

    frame[:, :, 0] = (127 + 127 * np.sin(t * 1.0)).astype(np.uint8)
    frame[:, :, 1] = (127 + 127 * np.sin(t * 1.4)).astype(np.uint8)
    frame[:, :, 2] = (127 + 127 * np.sin(t * 0.6)).astype(np.uint8)

    cv2.putText(
        frame, "NORMAL", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3
    )
    return frame


def create_tearing_glitch(frame):
    """创建撕裂花屏效果"""
    glitched = frame.copy()
    h, w = frame.shape[:2]

    num_tears = 15
    for _ in range(num_tears):
        y = np.random.randint(0, h)
        shift = np.random.randint(-w // 3, w // 3)
        glitched[y] = np.roll(glitched[y], shift)

    return glitched


def create_block_glitch(frame):
    """创建块状伪影效果"""
    glitched = frame.copy()
    h, w = frame.shape[:2]

    for _ in range(20):
        x = np.random.randint(0, w - 30)
        y = np.random.randint(0, h - 30)
        bw = np.random.randint(20, 80)
        bh = np.random.randint(20, 80)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        cv2.rectangle(glitched, (x, y), (x + bw, y + bh), color, -1)

    return glitched


def create_noise_glitch(frame):
    """创建噪点爆发效果"""
    glitched = frame.copy()
    h, w = frame.shape[:2]

    mask = np.random.random((h, w)) < 0.4
    noise = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    glitched[mask] = noise[mask]

    return glitched


def create_color_glitch(frame):
    """创建色彩异常效果"""
    glitched = frame.copy()
    w = frame.shape[1]

    shift = np.random.randint(-30, 30)
    if shift > 0:
        glitched[:, shift:] = frame[:, :-shift]
    else:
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

    glitch_funcs = [
        create_tearing_glitch,
        create_block_glitch,
        create_noise_glitch,
        create_color_glitch,
    ]
    glitch_names = ["TEARING", "BLOCK", "NOISE", "COLOR"]

    glitch_ranges = [
        (int(total_frames * 0.2), int(total_frames * 0.25)),
        (int(total_frames * 0.45), int(total_frames * 0.5)),
        (int(total_frames * 0.7), int(total_frames * 0.75)),
        (int(total_frames * 0.9), total_frames),
    ]

    for i in range(total_frames):
        normal = create_normal_frame(width, height, i)

        glitch_idx = None
        for idx, (start, end) in enumerate(glitch_ranges):
            if start <= i < end:
                glitch_idx = idx
                break

        if glitch_idx is not None:
            frame = glitch_funcs[glitch_idx](normal)
            cv2.putText(
                frame,
                f"GLITCH: {glitch_names[glitch_idx]}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )
        else:
            frame = normal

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
