"""Summarise native-pixel evidence. Line-box height is not a glyph-height annotation."""

import argparse
import json
from pathlib import Path
from statistics import median

from .fields import MONEY
from .run import dump


def span(values):
    return [min(values), median(values), max(values)] if values else None


def describe(folder):
    run = json.loads((folder / "run.json").read_text())
    rows = []
    for r in map(json.loads, (folder / "records.jsonl").read_text().splitlines()):
        observations = r["views"]
        amounts = []
        codes = []
        for v in observations:
            if "enhanced" in v:
                continue
            for box, text, _ in v["ocr"]:
                height = median(
                    [abs(box[3][1] - box[0][1]), abs(box[2][1] - box[1][1])]
                )
                if MONEY.fullmatch(text.strip()):
                    amounts.append(height)
                if text.isdigit() and len(text) >= 6:
                    codes.append(height)
        velocities = []
        frames = run["history"]
        visible = 0
        for i, f in enumerate(frames):
            if str(r["track"]) not in f["tracks"]:
                continue
            visible += 1
            if i and f["motion"] and f["motion"][2] > 0.2:
                dt = f["pts"] - frames[i - 1]["pts"]
                if dt > 0:
                    velocities.append(sum(x * x for x in f["motion"][:2]) ** 0.5 / dt)
        rows.append(
            {
                "track": r["track"],
                "visible_frames": visible,
                "selected": len(observations),
                "views_with_selling": sum(
                    bool(v["fields"]["selling"]) for v in observations
                ),
                "price_candidate_line_px": span(amounts),
                "long_number_line_px": span(codes),
                "scene_speed_px_s": span(velocities),
                **{
                    k: span([v["quality"][k] for v in observations])
                    for k in ("sharpness", "contrast", "clipping", "text_height_proxy")
                },
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    print(dump(describe(p.parse_args().folder)))
