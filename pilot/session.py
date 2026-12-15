"""Combine reviewed clip tracks without inferring identity from text or price."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .fields import vote
from .run import digest, dump


def combine(folders, links, out):
    groups = defaultdict(list)
    sessions = set()
    sources = {}
    tracks = set()
    for folder in folders:
        if not (folder / "complete.json").is_file():
            raise ValueError("incomplete run")
        meta = json.loads((folder / "run.json").read_text())
        sessions.add(meta["session"])
        sha = meta["sha256"]
        if sha in sources:
            raise ValueError("multiple runs of the same clip")
        sources[sha] = {"run": folder.name, "records": digest(folder / "records.jsonl")}
        for row in map(json.loads, (folder / "records.jsonl").read_text().splitlines()):
            ref = f"{row['run']}/{row['track']}"
            if (
                row["run"] != folder.name
                or ref in tracks
                or row["session"] != meta["session"]
            ):
                raise ValueError(ref)
            tracks.add(ref)
            label = links.get(ref)
            if ref in links and (not isinstance(label, str) or not label.strip()):
                raise ValueError(ref)
            groups[("confirmed", label) if label else ("unlinked", ref)].append(
                (folder, row)
            )
    if len(sessions) != 1 or links.keys() - tracks:
        raise ValueError("mixed sessions or unmatched link")
    session = sessions.pop()
    spec = {
        "session": session,
        "sources": sources,
        "links": links,
        "code": digest(__file__),
        "fields": digest(Path(__file__).with_name("fields.py")),
    }
    folder = out / hashlib.sha256(dump(spec).encode()).hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for (status, label), members in sorted(groups.items()):
        views = []
        refs = []
        for path, row in members:
            refs.append(
                {
                    "clip": row["clip"],
                    "directory": str(path),
                    "track": row["track"],
                    "start": row["start"],
                    "end": row["end"],
                    "review": row["review"],
                }
            )
            for view in row["views"]:
                views.append({**view, "crop": str(path / view["crop"])})
        fields, evidence, reasons = vote(views)
        if status == "unlinked":
            reasons.append("unconfirmed_physical_id")
        # A session join must not promote a previously rejected price.
        if any(
            not row["selling"] or row["selling"] != fields["selling"]
            for _, row in members
        ):
            fields["selling"] = None
            reasons.append("review_price")
        records.append(
            {
                "session": session,
                "physical_id": label if status == "confirmed" else None,
                "key": label,
                **fields,
                "catalogue": None,
                "members": refs,
                "review": sorted(set(reasons)),
                "evidence": evidence,
                "raw": [[line[1] for line in v["ocr"]] for v in views],
            }
        )
    (folder / "manifest.json").write_text(dump(spec))
    (folder / "records.jsonl").write_text("".join(dump(r) + "\n" for r in records))
    with (folder / "records.csv").open("w", newline="") as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            for row in records:
                writer.writerow(
                    {
                        k: dump(v) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()
                    }
                )
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--links", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/sessions"))
    a = p.parse_args()
    print(combine(a.folders, json.loads(a.links.read_text()) if a.links else {}, a.out))
