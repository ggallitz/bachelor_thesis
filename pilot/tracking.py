from collections import defaultdict

import cv2 as cv
import numpy as np

from .media import quality


def iou(a, b):
    x, y, r, d = a
    u, v, s, t = b
    inter = max(0, min(s, r) - max(x, u)) * max(0, min(d, t) - max(v, y))
    return inter / max(1, (r - x) * (d - y) + (s - u) * (t - v) - inter)


def detect(model, frame, c):
    h, w = frame.shape[:2]
    windows = [(0, 0, w, h)]
    if c["tiles"]:
        windows.extend(
            (x, y, x + 3 * w // 5 + 1, y + 3 * h // 5 + 1)
            for x in (0, 2 * w // 5)
            for y in (0, 2 * h // 5)
        )
    boxes = []
    for x, y, r, d in windows:
        for a, b, e, f, score, cls in model.predict(
            frame[y:d, x:r],
            imgsz=c["size"],
            device="cpu",
            conf=c["confidence"],
            verbose=False,
        )[0].boxes.data.tolist():
            if (
                (x and a < 4)
                or (y and b < 4)
                or (r < w and e > r - x - 4)
                or (d < h and f > d - y - 4)
            ):
                continue
            boxes.append(
                ([round(a + x), round(b + y), round(e + x), round(f + y)], score)
            )
    kept = []
    for box, score in sorted(boxes, key=lambda z: -z[1]):
        if all(iou(box, p) < 0.5 for p, _ in kept):
            kept.append((box, score))
    return kept


def associate(previous, boxes, serial, start):
    matches = {}
    used = set()
    pairs = sorted(
        (
            (iou(old, box), key, j)
            for key, old in previous.items()
            for j, (box, _) in enumerate(boxes)
        ),
        reverse=True,
    )
    for overlap, key, j in pairs:
        if overlap >= 0.35 and key not in matches and j not in used:
            matches[key] = boxes[j][0]
            used.add(j)
    for j, (box, score) in enumerate(boxes):
        if j not in used and score >= start:
            serial += 1
            matches[serial] = box
    return matches, serial


def collect(frames, model, c, oracle=None):
    active = {}
    serial = 0
    pool = defaultdict(list)
    history = []
    prev = None
    if c["tracker"].startswith("byte") and oracle is None:
        from types import SimpleNamespace

        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker

        tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=c["start"],
                track_low_thresh=c["confidence"],
                new_track_thresh=c["start"],
                track_buffer=8,
                match_thresh=0.8,
                fuse_score=True,
            )
        )
        if c["tracker"] == "byte_motion":
            from ultralytics.trackers.utils.gmc import GMC

            tracker.gmc = GMC(method="sparseOptFlow")
    for i, (pts, im) in enumerate(frames):
        h, w = im.shape[:2]
        gray = cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (384, 216)).astype(
            np.float32
        )
        motion = None
        if prev is not None:
            (dx, dy), response = cv.phaseCorrelate(prev, gray)
            motion = [dx * w / 384, dy * h / 216, response]
            if response < 0.1 or abs(dx) > 96 or abs(dy) > 54:
                active = {}
            elif c["tracker"] == "motion" or i % c["stride"]:
                active = {
                    k: [a + round(motion[j % 2]) for j, a in enumerate(b)]
                    for k, b in active.items()
                }
        prev = gray
        detected = i % c["stride"] == 0
        boxes = []
        if oracle is not None:
            active = {j + 1: b for j, b in enumerate(oracle[i])}
        elif detected:
            boxes = detect(model, im, c)
            if c["tracker"].startswith("byte"):
                raw = np.array(
                    [[*b, s, 0] for b, s in boxes], dtype=np.float32
                ).reshape(-1, 6)
                active = {
                    int(r[4]): list(map(round, r[:4]))
                    for r in tracker.update(Boxes(raw, (h, w)), im)
                }
            else:
                active, serial = associate(active, boxes, serial, c["start"])
        history.append(
            {
                "frame": i,
                "pts": pts,
                "motion": motion,
                "tracks": active.copy(),
                "detections": boxes,
            }
        )
        if not detected and c.get("drop"):
            continue
        for key, (a, b, r, d) in active.items():
            p = round(c["padding"] * min(r - a, d - b))
            x, y, u, v = max(0, a - p), max(0, b - p), min(w, r + p), min(h, d + p)
            if min(u - x, v - y) < 10:
                continue
            crop = im[y:v, x:u]
            q = quality(crop)
            item = {
                "frame": i,
                "pts": pts,
                "box": [x, y, u, v],
                "detected": detected,
                "quality": q,
            }
            # Keep one candidate per short time bucket, bounded by K.
            items = pool[key]
            bucket = int(pts * 10)
            competitor = next(
                (z for z in items if int(z[0]["pts"] * 10) == bucket), None
            )
            if competitor is not None:
                if competitor[0]["quality"]["score"] >= q["score"]:
                    continue
                items.remove(competitor)
            items.append((item, crop.copy()))
            items.sort(key=lambda z: -z[0]["quality"]["score"])
            del items[c["k"] :]
    if oracle is None and not c["tracker"].startswith("byte"):
        reconnect(pool, history, c)
    return pool, history


def reconnect(pool, history, c):
    """Bridge one missed detection only on unique, nearly stationary visual matches."""
    ends = {}
    starts = {}
    for frame in history:
        for key in frame["tracks"]:
            starts.setdefault(key, frame)
            ends[key] = frame
    candidates = defaultdict(list)
    for new in pool:
        first = starts[new]
        for old in pool:
            last = ends[old]
            if not (
                0 < first["frame"] - last["frame"] <= 2 * c["stride"]
                and first["pts"] - last["pts"] <= 0.35
            ):
                continue
            if iou(first["tracks"][new], last["tracks"][old]) < 0.75:
                continue
            if any(
                not f["motion"] or f["motion"][2] < 0.2
                for f in history[last["frame"] + 1 : first["frame"] + 1]
            ):
                continue
            a, b = [
                cv.resize(pool[k][0][1], (96, 48), interpolation=cv.INTER_AREA)
                for k in (old, new)
            ]
            if (
                cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0] > 0.95
                and a.std() > 10
            ):
                candidates[new].append(old)
    # Work backwards so chains preserve the earliest ID.
    for new in sorted(candidates, key=lambda k: starts[k]["frame"], reverse=True):
        if len(candidates[new]) != 1:
            continue
        old = candidates[new][0]
        if sum(old in targets for targets in candidates.values()) != 1:
            continue
        items = sorted(
            pool[old] + pool.pop(new), key=lambda p: -p[0]["quality"]["score"]
        )
        pool[old] = items[: c["k"]]
        for f in history:
            if new in f["tracks"]:
                f["tracks"][old] = f["tracks"].pop(new)
                f.setdefault("reconnected", []).append([new, old])
