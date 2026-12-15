"""Reproduce the local still-image proxy and original detector settings."""

import sys
import time
from pathlib import Path

from .run import Reader, cv, dump, models, parse, save, zxingcpp


def main():
    out = Path("data/stills")
    out.mkdir(exist_ok=True, parents=True)
    for engine in ["v4", "v6"] if "--v6" in sys.argv else ["v4"]:
        models(engine)
        reader = Reader(engine)
        with (out / (engine + ".jsonl")).open("w") as f:
            for file in sorted(Path("crops").glob("*.jpg")):
                im = cv.imread(str(file))
                start = time.monotonic()
                rows = reader(im)
                seconds = time.monotonic() - start
                fields, issues = parse([r[1] for r in rows])
                codes = [(str(b.format), b.text) for b in zxingcpp.read_barcodes(im)]
                f.write(
                    dump(
                        {
                            "file": str(file),
                            "ocr": rows,
                            "seconds": seconds,
                            "fields": fields,
                            "issues": issues,
                            "codes": codes,
                        }
                    )
                    + "\n"
                )
    from ultralytics import YOLO

    photo = next(Path(".gradio/flagged").glob("*/*/*.png"))
    result = YOLO("best.pt").predict(str(photo), imgsz=640, conf=0.8, device="cpu")[0]
    (out / "detector.json").write_text(
        dump(
            {
                "photo": str(photo),
                "speed": result.speed,
                "boxes": result.boxes.data.tolist(),
            }
        )
    )
    for i, (x, y, r, d) in enumerate(result.boxes.xyxy.int().tolist()):
        save(out / f"photo-{i}.png", result.orig_img[y:d, x:r])


if __name__ == "__main__":
    main()
