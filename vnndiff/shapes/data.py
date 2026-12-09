"""SIMPLE SHAPES (Aithal et al., Sec. 1.1 and App. A.2), ported from the authors'
supplementary/Shapes/gen_simple_shapes_new.py with the drawing code unchanged.

Each 64x64 grayscale image has three 21-px-wide columns, triangle | square | pentagon.
Each column independently holds its shape with probability 0.5, at most once, at a random
position. All-black images are skipped. The original draws from the unseeded `random`
module; here every split has its own seeded generator, so the data is reproducible.

Usage: python data.py   (writes data/train.npz with 5000 images and data/val.npz with 1000)
"""
from vnndiff import layout  # folders of this repository, see vnndiff/layout.py
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw

HERE = layout.workdir("shapes_study")
SHAPES = ["triangle", "square", "pentagon"]
COLUMN = (21, 63)  # PIL (width, height) of one column
AREA = 60
P = 0.5


def draw_column(shape, rng):
    """One 63x21 column. Returns (array, metadata or None)."""
    image = Image.new("L", COLUMN, color=0)
    draw = ImageDraw.Draw(image)
    if rng.random() > P:
        return np.array(image), None
    if shape == "square":
        side = int(AREA ** 0.5)
        x1, y1 = rng.randint(1, COLUMN[0] - side * 2), rng.randint(1, COLUMN[1] - side * 2)
        draw.rectangle([x1, y1, x1 + side, y1 + side], fill=255, outline=255)
    elif shape == "triangle":
        side = int(math.sqrt((4 * AREA) / math.sqrt(3)))
        x1, y1 = rng.randint(0, COLUMN[0] - side), rng.randint(0, COLUMN[1] - side)
        draw.polygon([(x1, y1), (x1 + side, y1), (x1 + side // 2, y1 + int(side * math.sqrt(3) / 2))],
                     fill=255, outline=255)
    else:
        side = int(math.sqrt((4 * AREA) / math.sqrt(5 * (5 + 2 * math.sqrt(5)))))
        x1, y1 = rng.randint(side, COLUMN[0] - side), rng.randint(side, COLUMN[1] - side)
        angle, vertices = 72, []
        for _ in range(5):
            vertices.append((x1 + side * math.cos(math.radians(angle)), y1 - side * math.sin(math.radians(angle))))
            angle += 72
        draw.polygon(vertices, fill=255, outline=255)
    img = np.array(image)
    white = int((img == 255).sum())
    expected = {"square": (64, 0), "triangle": (65, 2), "pentagon": (70, 2)}[shape]
    assert abs(white - expected[0]) <= expected[1], (shape, white)
    return img, [shape, x1, y1, side]


def generate(n, seed):
    """n non-blank images (uint8, n x 64 x 64) and the shapes drawn in each."""
    rng = random.Random(seed)
    images, meta = [], []
    while len(images) < n:
        cols, shapes = zip(*(draw_column(s, rng) for s in SHAPES))
        shapes = [s for s in shapes if s is not None]
        if not shapes:
            continue
        img = np.zeros((64, 64), dtype=np.uint8)
        img[0:63, 0:63] = np.concatenate(cols, axis=1)
        images.append(img)
        meta.append(shapes)
    return np.stack(images), meta


def load(split="train"):
    """uint8 images, n x 64 x 64."""
    return np.load(os.path.join(HERE, "data", f"{split}.npz"))["X"]


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    for split, n, seed in (("train", 5000, 1234), ("val", 1000, 4321)):
        X, meta = generate(n, seed)
        counts = np.bincount([len(m) for m in meta], minlength=4)[1:]
        per_shape = {s: sum(any(x[0] == s for x in m) for m in meta) for s in SHAPES}
        np.savez_compressed(os.path.join(HERE, "data", f"{split}.npz"), X=X,
                            meta=np.array([str(m) for m in meta]))
        print(f"{split}: {len(X)} images, with 1/2/3 shapes: {counts.tolist()}, per shape: {per_shape}")
