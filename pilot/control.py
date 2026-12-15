"""Known-text controls. All text here is invented. Never pool with camera observations."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .benchmark import score
from .run import ROOT, dump, run


def label():
    im = np.full((320, 590, 3), 245, np.uint8)
    for y, t, size in [
        (56, "Kaffee", 1.4),
        (113, "Art. Nr. 001239", 1),
        (163, "Statt 4,99", 1),
        (241, "Aktion 3,99", 1.5),
        (295, "1 kg = 7,98", 1),
    ]:
        cv.putText(
            im, t, (35, y), cv.FONT_HERSHEY_SIMPLEX, size, (10, 10, 10), 2, cv.LINE_AA
        )
    return im


def controls():
    out = Path("data/controls")
    out.mkdir(exist_ok=True, parents=True)
    truth = [
        {
            "id": k,
            "article": "001239",
            "name": "Kaffee",
            "selling": "3.99",
            "regular": "4.99",
            "promo": "3.99",
            "unit": "7.98",
            "readable": True,
        }
        for k in ["left", "right"]
    ]
    cfg = json.loads((ROOT / "config.json").read_text())
    reference = label()
    cv.imwrite(str(out / "reference.png"), reference)
    results = {}
    for mode, scale, blur in [
        ("reference", 1, 1),
        ("small", 0.4, 1),
        ("blur", 1, 17),
        ("small_blur", 0.4, 7),
    ]:
        path = out / (mode + ".mp4")
        stream = cv.VideoWriter(
            str(path), cv.VideoWriter_fourcc(*"mp4v"), 12, (1280, 420)
        )
        if not stream.isOpened():
            raise RuntimeError("missing MPEG4 codec")
        geometry = []
        for i in range(6):
            frame = np.full((420, 1280, 3), 45, np.uint8)
            boxes = []
            img = cv.resize(
                reference, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
            )
            h, w = img.shape[:2]
            for x in (45 - 3 * i, 65 + w - 3 * i):
                frame[50 : 50 + h, x : x + w] = img
                boxes.append([x, 50, x + w, 50 + h])
            geometry.append(boxes)
            stream.write(cv.filter2D(frame, -1, np.ones((1, blur), np.float32) / blur))
        stream.release()
        (out / (mode + ".json")).write_text(dump(geometry))
        for oracle in (True, False):
            folder = run(path, "control", cfg, out, geometry if oracle else None)
            metrics = score(folder, truth, geometry)
            key = mode + ("-oracle" if oracle else "-detected")
            results[key] = {
                "run": folder.name,
                "scale": scale,
                "kernel": blur,
                **metrics,
            }
            print(
                key,
                metrics["tracked"],
                metrics["correct"],
                metrics["joint_count"],
                metrics["wrong"],
                flush=True,
            )
    (out / "scores.json").write_text(dump(results))


if __name__ == "__main__":
    controls()
