"""Second smoke clip using the original portrait shelf image with a simulated pan."""

import json
from pathlib import Path

import cv2 as cv

from .benchmark import score
from .run import ROOT, dump, run


def main():
    im = cv.imread(str(next(Path(".gradio/flagged").glob("*/*/*.png"))))
    out = Path("data/scene")
    out.mkdir(exist_ok=True, parents=True)
    path = out / "shelf.mp4"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 12, (1512, 1008))
    if not writer.isOpened():
        raise RuntimeError(path)
    for i in range(12):
        y = 1650 + 16 * i
        writer.write(
            cv.resize(im[y : y + 2016], (1512, 1008), interpolation=cv.INTER_AREA)
        )
    writer.release()
    cfg = json.loads((ROOT / "config.json").read_text())
    labels = json.loads((ROOT / "splits.json").read_text())["groups"][1]["labels"]
    boxes = [
        [
            [x * 2, y * 2 - i * 8, r * 2, d * 2 - i * 8]
            for x, y, r, d in [l["box"] for l in labels]
        ]
        for i in range(12)
    ]
    (out / "oracle.json").write_text(dump(boxes))
    results = {}
    for variant in [
        {"confidence": 0.8, "start": 0.8, "k": 1},
        {},
        {"tiles": True},
        {"tracker": "byte_motion"},
    ]:
        folder = run(path, "stationery", cfg | variant, out)
        results[folder.name] = dict(config=variant, **score(folder, labels, boxes))
        print(
            folder,
            [
                (r["track"], r["selling"])
                for r in map(
                    json.loads, (folder / "records.jsonl").read_text().splitlines()
                )
            ],
            flush=True,
        )

    (out / "scores.json").write_text(dump(results))


if __name__ == "__main__":
    main()
