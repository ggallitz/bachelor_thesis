# Offline shelf-label pilot

Run from the repository root. The current workspace has a prepared .venv. The original Gradio entry point is independent.

```bash
source pilot/env.sh
python -m pilot.demo
```

Open index.html in the directory printed on the last line. The demo builds a one-second mock pan from the four repository JPEGs, then detects and reads the labels. [Baseline](BASELINE.md) · [Research](RESEARCH.md) · [Capture, annotation and freeze](CAPTURE.md) · [Results and limitations](RESULTS.md).

## Preparation on a fresh machine

The tested lock targets CPython 3.12.15 on Ubuntu ARM64. Use a fresh project environment with Python venv/ensurepip, curl, tar and dpkg-deb available. Run this network-enabled preparation once before going offline.

```bash
bash pilot/setup.sh --media --v6 --qwen
source pilot/env.sh
python -m unittest pilot.test_pilot
```

Omit --v6 and --qwen for the compact ONNX workflow. Omit --media if local FFmpeg and ffprobe with zscale and tonemap and libGL are already installed. The optional media archives pin the exact ARM64 builds used in this experiment. Use trusted local exports only. The optional llama.cpp binary also targets Ubuntu ARM64. The lock is CPU specific. For macOS or NVIDIA, prepare platform-specific PyTorch and video-tool binaries and validate results before comparison. No device switching or cloud fallback occurs.

The root best.pt and ONNX files bundled with rapidocr-onnxruntime are checked against models.sha256 before inference. V6 uses the same RapidOCR helpers and two pinned local Paddle checkpoints. The separate Qwen runner verifies model and projector against qwen.sha256. Network preparation and inference are separate commands. Raw footage, model downloads, annotated PNGs and generated clips remain in ignored directories. Keep permission records outside version control.

## Commands

```bash
python -m pilot.run data/pass.MOV --session aisle-A-01 --config pilot/config.json
python -m pilot.stills --v6
python -m pilot.benchmark --v6
python -m pilot.scene
python -m pilot.control
python -m pilot.vlm
python -m pilot.vlm "$(python -m pilot.demo | tail -1)"
```

The first command expects a local MP4 or MOV. One pass per invocation, no live capture. Use the same session ID across files belonging to a session. The last two commands are optional and write separate, untrusted VLM suggestions for original stills and flagged tracks. The ablations write data/pilot/scores.json and data/scene/scores.json. Remove --v6 from the first two comparison commands if that extra is absent. Results in measurements/ preserve the measured runs. Numbers will vary with machine load. Use a separate --out path for a fresh timed run. Cached results retain original timings.

## Configuration and interpretation

Copy config.json and edit only the factors being tested. The fields below are literal JSON keys.

| Keys | Meaning |
|---|---|
| engine, size | v4 uses bundled RapidOCR. v6 selects PP-OCRv6 Small. size sets YOLO inference side in pixels. |
| confidence, start | Minimum retained detector score and higher track-birth threshold. |
| stride, drop | Detect every Nth presentation frame. A missing or false drop keeps intermediate views using estimated displacement. True excludes them from ranking. |
| tracker | iou, motion (phase displacement), byte or byte_motion (sparse optical flow). Association is local to a clip. |
| tiles, padding | Add overlapping native tiles, then suppress overlaps. Expand boxes by a fraction of their shorter side. |
| k | Keep at most K ranked crops with one per 100 ms bucket. Test 1, 3 and 5. |
| rectify, sharpen, fusion | Optional quadrilateral warp, unsharp mask and registered median check. Fusion requires three aligned crops with ECC ≥.96, bounded rotation and translation. A conflicting fused price can veto, never create, a result. |

Quality uses component-height and crop-size proxies, Laplacian variance, contrast, clipped light pixels and dark edges. No trained pose or occlusion estimator is claimed. The simple tracker bridges a short gap only with unique high overlap, strong thumbnail similarity and reliable motion. ByteTrack uses its own lost-track logic. Similar text alone never joins labels. Tracks are hypotheses. Review repeated visits, scene cuts, long gaps, adjacent switches and cross-clip duplicates manually. Clip-local IDs are deliberately scoped by run. There is no guaranteed cross-clip physical deduplication.

## Output contract

Under data/results/RUN by default, the run ID hashes clip bytes and path, session, effective configuration, model digests, pipeline sources, tool versions and platform. A completed run is reused. A changed input produces another directory. A missing or changed model fails before batch inference.

- run.json stores provenance, stream metadata, ordered PTS seconds, detections, tracks and phase-correlation displacement/response. Boxes use display-oriented native pixels after autorotation. PQ and HLG are tone-mapped for OCR. PNG evidence retains the unenhanced decoded crop, not original HDR bit depth.
- records.jsonl has one object per observed track. session, clip, run, track, start, end and timestamps identify its evidence. views contains frame indices, boxes, crop paths, quality measures, raw OCR quadrilaterals/text/scores, decoded barcodes, parsed observations and issues. Enhanced OCR positions refer to the processed crop when present. evidence maps each field and candidate value to source filenames. fusion contains independent registration results if available.
- selling, regular, promo, loyalty and unit are decimal EUR strings or null. quantity and membership preserve qualifiers. Mixed roles, contradictory readings, incomplete offers and multi-buy totals trigger review. A lone eligible view can yield a value. With several views a field needs two observations and no contradictory value. Raw OCR can still be wrong. Check review reasons and source images before downstream use.
- name is a tentative transcription of up to two eligible lines. article requires explicit retailer-number text. gtin requires an EAN or GTIN prefix and valid check digit. barcode includes symbology. No guessed conversion to a catalogue key. catalogue is null. Independent truth is needed for identity scoring.
- records.csv has scalar columns with nested fields encoded as JSON and null scalar cells empty. Import text columns as text to preserve zeros and punctuation. index.html links evidence and displays review reasons. complete.json stores wall seconds, normalised seconds per input minute, process peak RSS (KiB on Linux), OCR calls, track count and bytes before the completion marker.

Scoring uses best overlapping geometry at IoU ≥.5 on annotated frames, then one-to-one assignment by number of matching frames. Tracks linked to multiple labels are excluded from correct matches. Every non-null output price counts toward precision, including duplicate outputs. Missing predictions count against recall. Extra tracks and fragment counts are reported independently. Unknown price truth is exposed separately and counted conservatively as unverified. Joint metrics remain null when verified identity truth is incomplete. See CAPTURE.md for real-data commands and limitations.

## Joining clips after review

Use the shelf map, reference photos, temporal continuity and positions to confirm repeated physical labels. Supply a JSON object mapping `RUN/TRACK` strings to stable label IDs, for example `{"runA/2":"aisle4-left","runB/7":"aisle4-left"}` using actual run directory names. Then run the following command.

```bash
python -m pilot.session data/results/runA data/results/runB --links data/links.json
```

The session directory includes manifest.json, records.jsonl and records.csv. Each confirmed ID gets one row. Other tracks remain separate with a null physical_id. Missing links never merge tracks. The command rejects mixed sessions, duplicate source bytes and unknown references. It retains clip and track membership, time spans, raw lines and evidence paths. Conflicting or previously withheld selling prices stay null. Do not mix ablations in one session export.

Run `python -m pilot.profile data/results/RUN` to print per-track evidence ranges as JSON. Each range is minimum, median and maximum. Missing observations yield null. Long-number and price-candidate box heights describe OCR lines, not manually measured glyphs. Scene velocity uses the displacement of the whole frame. The counts distinguish frames assigned to a track, selected crops and selected views with a parsed amount.

The VLM runner expects exactly three JSON fields, name, selling and unit. Non-null prices require two visible decimal digits. The raw response and command are retained. Invalid responses have a null suggestion. Shape validation cannot detect invented but plausible numbers. Append --original to replay the first experimental prompt. Each prompt has a separate cache entry.
