"""One-to-one scoring by geometry, independent of price and identity."""

import json
import math
import sys
from collections import Counter, defaultdict

from .demo import demo
from .run import ROOT, dump, run
from .tracking import iou


def interval(n, d):
    if not d:
        return None
    z = 1.96
    p = n / d
    m = p + z * z / (2 * d)
    r = z * math.sqrt(p * (1 - p) / d + z * z / (4 * d * d))
    return [round(x / (1 + z * z / d), 4) for x in (m - r, m + r)]


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def validate(groups):
    seen = {}
    for g in groups:
        for key in [("session", g["session"]), ("shelf", g["shelf"])] + [
            ("id", r["id"]) for r in g["labels"]
        ]:
            if seen.setdefault(key, g["split"]) != g["split"]:
                raise ValueError(f"leakage {key}")


def score(folder, truth, oracle):
    history = json.loads((folder / "run.json").read_text())["history"]
    rows = {
        r["track"]: r
        for r in map(json.loads, (folder / "records.jsonl").read_text().splitlines())
    }
    links = defaultdict(Counter)
    hits = defaultdict(set)
    fp = 0
    detected = set()
    small = set()
    for frame, boxes in zip(history, oracle, strict=True):
        if boxes is None:
            continue
        for j, b in enumerate(boxes):
            if b is None:
                continue
            if b[3] - b[1] < 100:
                small.add(j)
            if any(iou(b, box) >= 0.5 for box, _ in frame["detections"]):
                detected.add(j)
        for key, box in frame["tracks"].items():
            overlap, j = max(
                ((iou(box, b), j) for j, b in enumerate(boxes) if b is not None),
                default=(0, -1),
            )
            if overlap >= 0.5:
                links[int(key)][j] += 1
                hits[j].add(int(key))
        fp += sum(
            all(b is None or iou(box, b) < 0.5 for b in boxes)
            for box, _ in frame["detections"]
        )
    match = {}
    for count, key, j in sorted(
        ((v, k, j) for k, c in links.items() for j, v in c.items() if k in rows),
        reverse=True,
    ):
        if j not in match and key not in match.values() and len(links[key]) == 1:
            match[j] = key
    accepted = sum(bool(r["selling"]) for r in rows.values())
    labels = len(truth)
    readable = sum(t["readable"] for t in truth)
    price = joint = read_price = read_joint = ids = edits = chars = unknown = 0
    counts = Counter()
    errors = []
    for j, t in enumerate(truth):
        r = rows.get(match.get(j), {})
        ok = bool(t["selling"]) and t["selling"] == r.get("selling")
        eligible = any(t.get(f) for f in ("gtin", "article"))
        identity = eligible and all(
            t.get(f) == r.get(f) for f in ("gtin", "article") if t.get(f)
        )
        price += ok
        joint += ok and identity
        ids += eligible
        read_price += ok and t["readable"]
        read_joint += ok and identity and t["readable"]
        unknown += bool(r.get("selling")) and not t["selling"]
        for f in [
            "regular",
            "promo",
            "loyalty",
            "unit",
            "article",
            "gtin",
            "barcode",
            "name",
        ]:
            if t.get(f):
                counts[f + "_n"] += 1
                counts[f + "_exact"] += t[f] == r.get(f)
        if t.get("name"):
            edits += distance(t["name"], r.get("name") or "")
            chars += len(t["name"])
        if not ok:
            error = (
                "miss"
                if not hits.get(j)
                else "merge_or_unmatched"
                if not r
                else "unreadable"
                if not t["readable"]
                else "abstain"
                if not r.get("selling")
                else "wrong_price"
            )
            errors.append([t["id"], error, r.get("selling")])
    duplicates = sum(max(0, len(s) - 1) for s in hits.values())
    return dict(
        read_price=read_price,
        read_joint=read_joint,
        joint_count=joint,
        covered=sum(bool(rows[k]["selling"]) for k in match.values()),
        n=labels,
        readable=readable,
        tracked=len(hits),
        detected=len(detected),
        small_detected=len(detected & small),
        small_labels=len(small),
        duplicate_rate=duplicates / len(rows) if rows else None,
        price_precision=price / accepted if accepted else None,
        price_recall_ci=interval(price, labels),
        readable_recall_ci=interval(read_price, readable),
        false_boxes=fp,
        fragments=duplicates,
        merges=sum(len(s) > 1 for s in links.values()),
        extra_tracks=len(rows) - len(match),
        accepted=accepted,
        correct=price,
        unknown_truth_accepted=unknown,
        wrong=accepted - price - unknown,
        precision_ci=interval(price, accepted),
        full_price_recall=price / labels,
        readable_price_recall=read_price / readable if readable else None,
        coverage=len([j for j, k in match.items() if rows[k]["selling"]]) / labels,
        abstained=sum(not r["selling"] for r in rows.values()),
        joint_n=ids,
        joint_full=joint / labels if ids == labels else None,
        joint_readable=read_joint / readable if ids == labels and readable else None,
        name_cer=edits / chars if chars else None,
        fields=dict(counts),
        errors=errors,
        **json.loads((folder / "complete.json").read_text()),
    )


def main():
    groups = json.loads((ROOT / "splits.json").read_text())["groups"]
    validate(groups)
    truth = groups[0]["labels"]
    path, oracle = demo()
    cfg = json.loads((ROOT / "config.json").read_text())
    variants = {
        "oracle1": {"k": 1},
        "detect1": {"k": 1},
        "iou3": {},
        "iou5": {"k": 5},
        "byte3": {"tracker": "byte"},
        "byte_motion": {"tracker": "byte_motion"},
        "drop": {"drop": True},
        "motion3": {"tracker": "motion"},
        "tiles": {"tiles": True},
        "rectify": {"rectify": True},
        "sharpen": {"sharpen": True},
        "fusion": {"fusion": True},
        "dense": {"stride": 1},
    }
    variants["thesis_detector"] = {"confidence": 0.8, "start": 0.8, "k": 1}
    if "--v6" in sys.argv:
        variants.update(oracle6={"engine": "v6", "k": 1}, v6={"engine": "v6"})
    results = {}
    for name, change in variants.items():
        folder = run(
            path,
            "mock",
            cfg | change,
            path.parent,
            oracle if name.startswith("oracle") else None,
        )
        stats = score(folder, truth, oracle)
        results[name] = dict(run=folder.name, **stats)
        print(
            name,
            folder.name,
            stats["tracked"],
            stats["correct"],
            stats["accepted"],
            stats["seconds"],
            flush=True,
        )
    (path.parent / "scores.json").write_text(dump(results))


if __name__ == "__main__":
    main()
