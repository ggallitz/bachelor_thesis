import argparse
import csv
import hashlib
import html
import json
import os
import platform
import resource
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_CONFIG_DIR=str(Path("data/settings").resolve()),
)
import cv2 as cv
import rapidocr_onnxruntime
import zxingcpp

from .fields import FIELDS, parse, vote
from .media import decode, fuse, probe, rectify
from .ocr import Reader
from .tracking import collect

ROOT = Path(__file__).parent


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def models(engine):
    hashes = {}
    for line in (ROOT / "models.sha256").read_text().splitlines():
        sha, name = line.split()
        if "PP-OCRv6" in name and engine != "v6":
            continue
        p = (
            Path(rapidocr_onnxruntime.__file__).parent / "models" / Path(name).name
            if name.startswith("rapid/")
            else Path(name)
        )
        if digest(p) != sha:
            raise ValueError(f"Unexpected model {name}")
        hashes[name] = sha
    return hashes


def save(path, im):
    if not cv.imwrite(str(path), im):
        raise OSError(path)


def run(clip, session, c, out, oracle=None):
    start = time.monotonic()
    if (
        not clip.is_file()
        or clip.suffix.lower() not in (".mp4", ".mov")
        or not session.strip()
        or not 0 <= c["confidence"] <= c["start"] <= 1
        or c["padding"] < 0
        or c["stride"] < 1
        or c["k"] < 1
        or c["tracker"] not in ("motion", "byte", "byte_motion", "iou")
    ):
        raise ValueError(c)
    meta = probe(clip)
    packages = [
        "zxing-cpp",
        "ultralytics",
        "rapidocr-onnxruntime",
        "torch",
        "opencv-python",
        "onnxruntime",
    ] + (["paddlepaddle"] if c["engine"] == "v6" else [])
    provenance = {
        "clip": str(clip),
        "session": session,
        "sha256": digest(clip),
        "config": c,
        "models": models(c["engine"]),
        "versions": {p: version(p) for p in packages},
        "source": {
            p.name: digest(p)
            for p in [
                ROOT / name
                for name in ("run.py", "fields.py", "media.py", "ocr.py", "tracking.py")
            ]
        },
        "oracle": oracle,
        "os": platform.platform(),
        "python": platform.python_version(),
        "tools": {
            t: subprocess.check_output([t, "-version"], text=True).splitlines()[0]
            for t in ["ffmpeg", "ffprobe"]
        },
    }
    uid = hashlib.sha256(dump(provenance).encode()).hexdigest()[:20]
    folder = out / uid
    if (folder / "complete.json").exists():
        return folder
    folder.mkdir(exist_ok=True, parents=True)
    reader = Reader(c["engine"])
    model = None
    if oracle is None:
        from ultralytics import YOLO

        model = YOLO("best.pt")
    pool, history = collect(decode(clip, meta), model, c, oracle)
    (folder / "run.json").write_text(
        dump(dict(provenance, media=meta, history=history))
    )
    page = [
        "<meta charset=utf-8><title>Shelf review</title><style>body{font:16px sans-serif;margin:3em}img{max-width:31%;vertical-align:top}pre{white-space:pre-wrap}</style><h1>Shelf review</h1>"
    ]
    keys = [
        "session",
        "clip",
        "run",
        "track",
        "start",
        "end",
        *FIELDS,
        "catalogue",
        "fusion",
        "review",
        "raw",
        "evidence",
        "crops",
        "timestamps",
    ]
    calls = 0
    with (
        (folder / "records.jsonl").open("w") as js,
        (folder / "records.csv").open("w", newline="") as csvfile,
    ):
        writer = csv.DictWriter(csvfile, fieldnames=keys)
        writer.writeheader()
        for key, items in sorted(pool.items()):
            views = []
            for item, img in items:
                stem = f"{key}-{item['frame']}"
                item["crop"] = stem + ".png"
                save(folder / item["crop"], img)
                enhanced = rectify(img) if c["rectify"] else img
                if c["sharpen"]:
                    enhanced = cv.addWeighted(
                        enhanced, 1.6, cv.GaussianBlur(enhanced, (0, 0), 1), -0.6, 0
                    )
                if enhanced is not img:
                    item["enhanced"] = stem + "-processed.png"
                    save(folder / item["enhanced"], enhanced)
                rows = reader(enhanced)
                calls += 1
                item["ocr"] = rows
                item["fields"], item["issues"] = parse([r[1] for r in rows])
                codes = sorted(
                    {
                        str(b.format) + " " + b.text
                        for b in zxingcpp.read_barcodes(img)
                        if b.valid
                    }
                )
                item["barcodes"] = codes
                if len(codes) == 1:
                    item["fields"]["barcode"] = codes[0]
                elif codes:
                    item["issues"].append("multiple_barcodes")
                views.append(item)
            fields, evidence, reasons = vote(views)
            fusion = None
            if c.get("fusion"):
                blended, indices = fuse([img for _, img in items])
                if blended is not None:
                    name = f"{key}-fused.png"
                    save(folder / name, blended)
                    lines = reader(blended)
                    calls += 1
                    parsed, issues = parse([row[1] for row in lines])
                    fusion = {
                        "image": name,
                        "sources": [views[i]["crop"] for i in indices],
                        "ocr": lines,
                        "fields": parsed,
                        "issues": issues,
                    }
                    if parsed["selling"] and fields["selling"] != parsed["selling"]:
                        reasons.append("fusion_disagreement")
                        fields["selling"] = None
            times = [f["pts"] for f in history if key in f["tracks"]]
            record = dict(
                session=session,
                clip=str(clip),
                run=uid,
                track=key,
                start=min(times),
                end=max(times),
                **fields,
                catalogue=None,
                fusion=fusion,
                review=reasons,
                raw=[[r[1] for r in v["ocr"]] for v in views],
                evidence=evidence,
                crops=[v["crop"] for v in views],
                timestamps=[v["pts"] for v in views],
            )
            js.write(dump(dict(record, views=views)) + "\n")
            writer.writerow(
                {
                    k: dump(v) if isinstance(v, (dict, list)) else v
                    for k, v in record.items()
                }
            )
            page.append(
                f"<h2>Track {key} · {fields['selling'] or '?'} EUR</h2>"
                + "".join(
                    f'<a href="{v["crop"]}"><img src="{v["crop"]}" title="{v["pts"]} s"></a>'
                    for v in views
                )
                + "<pre>"
                + html.escape(dump(record["raw"]) + "\n" + ", ".join(reasons))
                + "</pre>"
            )
    (folder / "index.html").write_text("\n".join(page))
    stats = {
        "seconds": time.monotonic() - start,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "ocr_calls": calls,
        "tracks": len(pool),
        "seconds_per_input_minute": (time.monotonic() - start)
        * 60
        / float(meta["stream"]["duration"])
        if float(meta["stream"].get("duration", 0)) > 0
        else None,
        "bytes": sum(p.stat().st_size for p in folder.iterdir()),
    }
    (folder / "complete.json").write_text(dump(stats))
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip", type=Path)
    p.add_argument("--session", required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config.json")
    p.add_argument("--out", type=Path, default=Path("data/results"))
    a = p.parse_args()
    print(run(a.clip, a.session, json.loads(a.config.read_text()), a.out))
