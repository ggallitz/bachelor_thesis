import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .run import ROOT, run


def demo():
    base = Path("data/pilot")
    base.mkdir(parents=True, exist_ok=True)
    path = base / "mock.mp4"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 12, (1600, 1000))
    if not writer.isOpened():
        raise RuntimeError("No MPEG4 encoder")
    crops = [cv.imread(str(f)) for f in sorted(Path("crops").glob("*.jpg"))]
    assert len(crops) == 4
    oracle = []
    for i in range(12):
        frame = np.full((1000, 1600, 3), 45, np.uint8)
        boxes = []
        for j, img in enumerate(crops):
            x = 75 + j % 2 * 770 - i * 4
            y = 50 + j // 2 * 490
            frame[y : y + 400, x : x + 680] = cv.resize(img, (680, 400))
            boxes.append([x, y, x + 680, y + 400])
        oracle.append(boxes)
        writer.write(frame)
    writer.release()
    (base / "oracle.json").write_text(json.dumps(oracle))
    return path, oracle


if __name__ == "__main__":
    path, _ = demo()
    print(
        run(path, "mock", json.loads((ROOT / "config.json").read_text()), path.parent)
    )
