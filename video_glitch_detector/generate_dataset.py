#!/usr/bin/env python3
"""
生成花屏检测训练数据
从视频中截取正常帧和各类花屏帧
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

    return frame


def create_tearing_glitch(frame):
    """创建撕裂花屏效果"""
    glitched = frame.copy()
    h, w = frame.shape[:2]
    for _ in range(15):
        y = np.random.randint(0, h)
        shift = np.random.randint(-w // 3, w // 3)
        glitched[y] = np.roll(glitched[y], shift)
    return glitched


def create_block_glitch(frame):
    """创建块状伪影效果"""
    glitched = frame.copy()
    h, w = frame.shape[:2]
    for _ in range(30):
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
    h, w = frame.shape[:2]
    shift = np.random.randint(-w // 4, w // 4)
    glitched = frame.copy()

    if shift > 0:
        glitched[:, shift:] = frame[:, :-shift]
    elif shift < 0:
        glitched[:, :shift] = frame[:, -shift:]

    channels = cv2.split(glitched)
    order = list(np.random.permutation([0, 1, 2]))
    glitched = cv2.merge([channels[order[0]], channels[order[1]], channels[order[2]]])
    return glitched


def create_freeze_glitch(frame):
    """创建帧冻结效果（重复上一帧，这里用全黑帧模拟）"""
    return frame.copy()


def generate_dataset(output_dir, num_samples=1000, img_size=224):
    """生成数据集"""
    output_dir = Path(output_dir)
    normal_dir = output_dir / "normal"
    glitch_dir = output_dir / "glitch"
    normal_dir.mkdir(parents=True, exist_ok=True)
    glitch_dir.mkdir(parents=True, exist_ok=True)

    glitch_funcs = [
        create_tearing_glitch,
        create_block_glitch,
        create_noise_glitch,
        create_color_glitch,
        create_freeze_glitch,
    ]

    samples_per_class = num_samples // 2
    normal_count = 0
    glitch_count = 0
    total_generated = 0

    print("生成正常帧...")
    while normal_count < samples_per_class:
        for i in range(100):
            if normal_count >= samples_per_class:
                break
            normal = create_normal_frame(640, 480, i + normal_count)
            normal_resized = cv2.resize(normal, (img_size, img_size))
            filepath = normal_dir / f"normal_{normal_count:05d}.png"
            cv2.imwrite(str(filepath), normal_resized)
            normal_count += 1
            total_generated += 1

    print("生成花屏帧...")
    glitch_idx = 0
    while glitch_count < samples_per_class:
        func = glitch_funcs[glitch_idx % len(glitch_funcs)]
        for i in range(100):
            if glitch_count >= samples_per_class:
                break
            normal = create_normal_frame(640, 480, i + glitch_count)
            glitched = func(normal)
            glitched_resized = cv2.resize(glitched, (img_size, img_size))
            filepath = glitch_dir / f"glitch_{glitch_count:05d}.png"
            cv2.imwrite(str(filepath), glitched_resized)
            glitch_count += 1
            total_generated += 1
        glitch_idx += 1

    print(f"数据集生成完成: {total_generated} 张图片")
    print(f"  - 正常: {normal_count}")
    print(f"  - 花屏: {glitch_count}")
    return output_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="生成花屏检测训练数据")
    parser.add_argument("--output", "-o", default="dataset", help="输出目录")
    parser.add_argument("--num", "-n", type=int, default=1000, help="总样本数")
    parser.add_argument("--size", "-s", type=int, default=224, help="图片尺寸")
    args = parser.parse_args()

    generate_dataset(args.output, args.num, args.size)
