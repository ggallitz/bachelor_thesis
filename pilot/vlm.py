"""Generate review suggestions only. Never replace accepted OCR values."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from .run import ROOT, digest, dump

Q = Path(".venv/qwen")
PROMPT = """These images show one German shelf label. Transcribe the brand and product, selling price, and price per unit exactly as printed. Ignore surrounding labels. Never infer missing digits. For cropped, obscured or ambiguous fields use null. Reply only with JSON with string or null fields name, selling, unit."""


STRICT = """Transcribe one German shelf label from the supplied views. Output exactly this JSON object, replacing null only with visible text: {"name":null,"selling":null,"unit":null}. name includes brand and product. selling is the main EUR amount. unit is the smaller numeric EUR amount per litre or kg. Prices must be strings with a decimal point and two visible cents digits. Do not output quantities, packaging or unit words. Leave incomplete prices null. Do not infer missing digits."""


def validate(raw):
    fenced = re.fullmatch(
        r"```(?:json)?\s*(\{.*\})\s*```", raw.strip(), re.DOTALL | re.IGNORECASE
    )
    if fenced:
        raw = fenced[1]
    try:
        answer = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(answer, dict) or set(answer) != {"name", "selling", "unit"}:
        return None
    if any(v is not None and not isinstance(v, str) for v in answer.values()):
        return None
    if any(
        answer[f] is not None and not re.fullmatch(r"[0-9]{1,4}[.,][0-9]{2}", answer[f])
        for f in ("selling", "unit")
    ):
        return None
    return answer


def compare(folder=None, original=False):
    for row in (ROOT / "qwen.sha256").read_text().splitlines():
        sha, name = row.split()
        if digest(Q / name) != sha:
            raise ValueError(name)
    if folder:
        jobs = [
            (str(r["track"]), [folder / c for c in r["crops"][:3]])
            for r in map(
                json.loads, (folder / "records.jsonl").read_text().splitlines()
            )
            if r["review"]
        ]
        out = folder / "vlm"
    else:
        jobs = [(p.stem, [p]) for p in sorted(Path("crops").glob("*.jpg"))]
        out = Path("data/stills/vlm")
    out.mkdir(parents=True, exist_ok=True)
    for key, images in jobs:
        cmd = [
            str(Q / "llama-b13340/llama-mtmd-cli"),
            "--offline",
            "--no-warmup",
            "-m",
            str(Q / "Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
            "--mmproj",
            str(Q / "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"),
            "-t",
            "4",
            "-ngl",
            "0",
            "-c",
            "4096",
            "-n",
            "100",
            "--temp",
            "0",
            "--seed",
            "0",
        ]
        for image in images:
            cmd.extend(["--image", str(image)])
        cmd.extend(["-p", PROMPT if original else STRICT])
        spec = {
            "command": cmd,
            "images": {str(p): digest(p) for p in images},
            "models": digest(ROOT / "qwen.sha256"),
        }
        filename = out / (
            key + "-" + hashlib.sha256(dump(spec).encode()).hexdigest()[:12] + ".json"
        )
        if filename.exists():
            cached = json.loads(filename.read_text())
            checked = validate(cached["raw"])
            if cached.get("suggestion") != checked:
                cached["suggestion"] = checked
                filename.write_text(dump(cached))
            continue
        start = time.monotonic()
        result = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=300
        )
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])
        raw = result.stdout.strip()
        answer = validate(raw)
        filename.write_text(
            dump(
                dict(
                    **spec,
                    raw=raw,
                    suggestion=answer,
                    seconds=time.monotonic() - start,
                    diagnostics=result.stderr,
                )
            )
        )
        print(filename, raw, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--original", action="store_true")
    a = p.parse_args()
    compare(a.folder, a.original)
