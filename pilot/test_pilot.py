import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .benchmark import score, validate
from .fields import parse, vote
from .media import decode, probe
from .run import ROOT, run
from .session import combine
from .tracking import associate, reconnect


class Fields(unittest.TestCase):
    def test_suggestion_schema(self):
        from .vlm import validate as validate_vlm

        self.assertIsNone(
            validate_vlm('{"name":"Kaffee","selling":"1","unit":"Liter"}')
        )
        self.assertIsNone(validate_vlm('{"selling":"3.99"}'))
        self.assertIsNone(validate_vlm("No label"))
        self.assertEqual(
            validate_vlm('{"name":"Kaffee","selling":"3.99","unit":null}')["selling"],
            "3.99",
        )

    def test_prices(self):
        r, _ = parse(
            ["Kaffee", "statt 4,99", "Aktion 3,99", "App 3,49", "Grundpreis 7,98 €/kg"]
        )
        self.assertEqual(
            [r[k] for k in ("selling", "regular", "promo", "loyalty", "unit")],
            ["3.99", "4.99", "3.99", "3.49", "7.98"],
        )
        for lines in [
            ["nur mit Karte 1,20"],
            ["2 für 3,00"],
            ["1,00", "2,00"],
            ["3,99 2,99"],
            ["1.234"],
            ["Liter = 3.83"],
            ["statt 4,99"],
            ["1,2"],
            [],
        ]:
            self.assertIsNone(parse(lines)[0]["selling"], lines)

    def test_date_unit_and_pack(self):
        self.assertEqual(
            parse(["20.09.2025", "1.69", "1,690/st"])[0]["selling"], "1.69"
        )
        r, issues = parse(["300-ml-Packung", "1.15", "Liter = 3.63"])
        self.assertIsNone(r["unit"])
        self.assertIn("inconsistent_unit", issues)
        self.assertEqual(r["selling"], "1.15")

    def test_id(self):
        r, _ = parse(["Art.-Nr. 000123", "EAN 4006381333931"])
        self.assertEqual(r["article"], "000123")
        self.assertEqual(r["gtin"], "4006381333931")
        for value in ("EAN 4006381333932", "13629182", "4006381333931"):
            self.assertIsNone(parse([value])[0]["gtin"])

    def test_consensus(self):
        views = [
            {"fields": parse([t])[0], "crop": str(i), "issues": []}
            for i, t in enumerate(["1,99", "1.99", "1,09"])
        ]
        self.assertIsNone(vote(views)[0]["selling"])
        self.assertEqual(vote(views[:2])[0]["selling"], "1.99")

    def test_adjacent(self):
        before = {1: [0, 0, 50, 40], 2: [50, 0, 100, 40]}
        after, _ = associate(
            before, [([49, 0, 99, 40], 0.9), ([0, 0, 49, 40], 0.2)], 2, 0.45
        )
        self.assertEqual(after[1][0], 0)
        self.assertEqual(after[2][0], 49)
        self.assertFalse(associate({}, [([0, 0, 49, 40], 0.2)], 0, 0.45)[0])

    def test_groups(self):
        g = {"session": "a", "shelf": "b", "labels": [{"id": 1}], "split": "train"}
        for change in ({"session": "a"}, {"shelf": "b"}, {"labels": g["labels"]}):
            with self.assertRaises(ValueError):
                validate(
                    [
                        g,
                        {"session": "c", "shelf": "d", "labels": [], "split": "test"}
                        | change,
                    ]
                )


class Video(unittest.TestCase):
    def test_vfr_rotation_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.mp4"
            b = root / "b.mov"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=white:size=192x96:rate=10:duration=0.5",
                    "-vf",
                    "select=not(eq(n\\,2))",
                    "-vsync",
                    "vfr",
                    "-c:v",
                    "mpeg4",
                    str(a),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(a),
                    "-c",
                    "copy",
                    "-metadata:s:v:0",
                    "rotate=90",
                    str(b),
                ],
                check=True,
            )
            meta = probe(b)
            self.assertEqual(meta["pts"], [0, 0.1, 0.3, 0.4])
            self.assertEqual(next(decode(b, meta))[1].shape, (192, 96, 3))
            cfg = json.loads((ROOT / "config.json").read_text())
            boxes = [[[0, 0, 90, 180]]] * 4
            folder = run(b, "s", cfg, root, boxes)
            before = (folder / "records.jsonl").stat().st_mtime_ns
            self.assertEqual(folder, run(b, "s", cfg, root, boxes))
            self.assertEqual(before, (folder / "records.jsonl").stat().st_mtime_ns)
            self.assertNotEqual(folder, run(b, "other", cfg, root, boxes))
            self.assertNotEqual(folder, run(a, "s", cfg, root, boxes))
            self.assertEqual(
                score(folder, [{"selling": None, "readable": False, "id": "x"}], boxes)[
                    "accepted"
                ],
                0,
            )


class Session(unittest.TestCase):
    def test_fragment(self):
        image = np.arange(128 * 48 * 3, dtype=np.uint8).reshape(48, 128, 3)
        pool = {k: [({"quality": {"score": 1}}, image)] for k in (1, 2)}
        frames = [
            {"frame": i, "pts": i / 10, "tracks": tracks, "motion": [0, 0, 0.98]}
            for i, tracks in enumerate([{1: [0, 0, 128, 48]}, {}, {2: [1, 0, 129, 48]}])
        ]
        reconnect(pool, frames, {"stride": 1, "k": 3})
        self.assertEqual(list(pool), [1])
        self.assertIn(1, frames[-1]["tracks"])

    def test_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = []
            for name, price in [("a", "1.15"), ("b", "1.15"), ("c", "1.19")]:
                path = out / name
                path.mkdir()
                paths.append(path)
                (path / "run.json").write_text(
                    json.dumps({"session": "one", "sha256": name})
                )
                (path / "complete.json").write_text("{}")
                fields, issues = parse([price])
                view = {
                    "fields": fields,
                    "crop": "x.png",
                    "issues": issues,
                    "ocr": [[[], price, 1]],
                }
                row = {
                    "run": name,
                    "session": "one",
                    "track": 1,
                    "selling": price,
                    "clip": name,
                    "views": [view],
                    "review": [],
                    "start": 0,
                    "end": 1,
                }
                (path / "records.jsonl").write_text(json.dumps(row))

            def read(links):
                return list(
                    map(
                        json.loads,
                        (combine(paths, links, out) / "records.jsonl")
                        .read_text()
                        .splitlines(),
                    )
                )

            self.assertEqual(len(read({})), 3)
            links = {"a/1": "s1", "b/1": "s1"}
            self.assertEqual(len(read(links)), 2)
            self.assertEqual(read(links)[0]["selling"], "1.15")
            self.assertIsNone(read(links | {"c/1": "s1"})[0]["selling"])
            with self.assertRaises(ValueError):
                read({"no/1": "s1"})
            with self.assertRaises(ValueError):
                combine(paths + paths, {}, out)
