"""Inventory footage, lock splits, then evaluate one partition at a time."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .benchmark import interval, score, validate
from .run import ROOT, digest, dump, probe, run


def freeze(manifest, output):
    data = json.loads(manifest.read_text())
    validate(data["groups"])
    for group in data["groups"]:
        if group["split"] not in ("train", "dev", "test"):
            raise ValueError("unknown partition")
        if len({l["id"] for l in group["labels"]}) != len(group["labels"]):
            raise ValueError("duplicate label")
        for key in ("clip", "geometry"):
            group[key + "_sha256"] = digest(group[key])
        meta = probe(group["clip"])
        boxes = json.loads(Path(group["geometry"]).read_text())
        if len(boxes) != len(meta["pts"]):
            raise ValueError("geometry length must match presentation frames")
        for row in boxes:
            if row is not None and (
                len(row) != len(group["labels"])
                or any(
                    b is not None and (len(b) != 4 or b[0] >= b[2] or b[1] >= b[3])
                    for b in row
                )
            ):
                raise ValueError("invalid annotated frame")
        if not any(row for row in boxes):
            raise ValueError("no annotated frames")
        group["media"] = meta
    with output.open("x") as out:
        out.write(dump(data))
    print(digest(output))


def aggregate(rows):
    def total(field):
        return sum(r[field] for r in rows)

    n, a, c = total("n"), total("accepted"), total("correct")
    j = total("joint_count")
    d = total("readable")
    result = {
        "n": n,
        "readable": d,
        "accepted": a,
        "correct": c,
        "price_precision": c / a if a else None,
        "price_ci": interval(c, a),
        "coverage": total("covered") / n,
        "full_price_recall": c / n,
        "readable_price_recall": total("read_price") / d if d else None,
        "unverified_truth": total("unknown_truth_accepted"),
        "wrong": total("wrong"),
        "fragments": total("fragments"),
        "merges": total("merges"),
        "extra_tracks": total("extra_tracks"),
        "tracked": total("tracked"),
        "joint_eligible": total("joint_n"),
        "joint_recall": None,
        "joint_readable": None,
    }
    if total("joint_n") == n:
        result.update(
            joint_recall=j / n,
            joint_ci=interval(j, n),
            joint_readable=total("read_joint") / d if d else None,
            readable_ci=interval(total("read_joint"), d),
        )
    return result


def evaluate(manifest, split, config, out):
    cfg = json.loads(config.read_text())
    groups = json.loads(manifest.read_text())["groups"]
    validate(groups)
    rows = []
    strata = defaultdict(list)
    for g in groups:
        if g["split"] != split:
            continue
        for key in ("clip", "geometry"):
            if digest(g[key]) != g[key + "_sha256"]:
                raise ValueError("changed " + key)
        boxes = json.loads(Path(g["geometry"]).read_text())
        folder = run(Path(g["clip"]), g["session"], cfg, out)
        stats = score(folder, g["labels"], boxes)
        stats.update(run=folder.name, clip=g["clip"])
        rows.append(stats)
        for key in ("device", "mode", "speed", "session", "shelf"):
            strata[key + "=" + str(g.get(key, "unknown"))].append(stats)
    if not rows:
        raise ValueError("empty partition")
    report = {
        "split": split,
        "manifest": digest(manifest),
        "config": digest(config),
        "clips": rows,
        "overall": aggregate(rows),
        "strata": {k: aggregate(v) for k, v in strata.items()},
    }
    target = out / (
        split + "-" + hashlib.sha256(dump(report).encode()).hexdigest()[:16] + ".json"
    )
    target.write_text(dump(report))
    print(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("probe").add_argument("clip", type=Path)
    f = commands.add_parser("freeze")
    f.add_argument("manifest", type=Path)
    f.add_argument("output", type=Path)
    e = commands.add_parser("score")
    e.add_argument("manifest", type=Path)
    e.add_argument("split", choices=["dev", "test"])
    e.add_argument("--config", type=Path, default=ROOT / "config.json")
    e.add_argument("--out", type=Path, default=Path("data/results"))
    a = p.parse_args()
    if a.command == "probe":
        print(dump(probe(a.clip)))
    elif a.command == "freeze":
        freeze(a.manifest, a.output)
    else:
        evaluate(a.manifest, a.split, a.config, a.out)
