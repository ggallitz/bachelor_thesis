# Fixture results, 15 December 2026

**No hardware decision yet.** The checkout contains stills only. Two one-second 12 fps MP4 files were generated from them. One translates four grocery crops together, the other pans through the stationery image. All source views are correlated. No new camera information, real motion blur, reference-price validation or independent train/test partition is implied. These labels were used to debug the parser and tiling. They are unsuitable for selecting a production threshold.

The example configuration produced ten tracks for ten fixture positions, eight accepted prices, eight exact, two abstentions and zero observed false selling prices. Coverage and full-denominator recall were 8/10. Readable-price recall was 8/8. Illustrative Wilson 95% intervals are 49.0–94.3% for 8/10 and 67.6–100% for 8/8, ignoring dependence. No verified retailer or GTIN truth exists. Joint precision/recall, product assignment and catalogue matches are unavailable. A barcode decode is not an identity verification. Neither provisional target is established.

## Still proxy

The original detector at .8 found six stationery boxes, 103.7 ms inference after loading, without using the broken Gradio import. The hosted extractor has no comparable run. On the original JPEGs both local engines reported selling prices null, 1.15, 1.15, 1.39 in filename order. Times below include the OCR call only. See [v4 raw rows](measurements/v4.jsonl) and [v6 raw rows](measurements/v6.jsonl).

| Crop | Visible name | V4 seconds | V6 seconds | Error analysis |
|---|---|---:|---:|---|
| 0 | DELIKATO Meerrettich | .176 | .672 | Glare obscures the complete selling price. Both abstain. |
| 1 | DELIKATO Sauce Hollandaise | .210 | .649 | V4 takes stray DAISE as the first name line and drops the product. V6 name exact. |
| 2 | DELIKATO Feinschmecker Saucen | .216 | .649 | Both alter the brand and read 3.63 for the 3.83 unit price. The 300 ml consistency check now nulls the unit field without synthesising digits. |
| 3 | ASIA GREEN GARDEN Sojasauce | .197 | .657 | Both names and both displayed amounts exact. |

Raw decimal punctuation is retained. The grocery barcode strings were derived from the same images using ZXing, so comparisons below test decode consistency, not independent ID accuracy. One OCR guess, 13629182, passed a checksum despite mismatching Code 128 payload 29020102. Bare numbers can no longer populate GTIN. Retailer numbers require an explicit label.

## Paired grocery ablations

All configurations accepted exactly three prices, all correct. Missing tracks concern the glare case. Names are exact against the four transcribed names, with empty predictions counted as deletions in CER. Three unit amounts have truth. Runs share a Python process and later rows may benefit from warm imports. [Raw metrics and run IDs](measurements/pilot.json) include fields, geometry errors, timings, crop bytes and memory.

| Variant | Tracks | Names | Name CER | Units | Calls | Seconds | MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| thesis_detector | 3 | 1 | 44.1% | 2 | 3 | 1.37 | 1.01 |
| oracle1 | 4 | 3 | 2.0% | 3 | 4 | 1.00 | 1.31 |
| detect1 | 4 | 2 | 24.5% | 2 | 4 | 1.93 | 1.34 |
| iou3 | 4 | 2 | 27.5% | 2 | 12 | 3.27 | 3.98 |
| iou5 | 4 | 2 | 27.5% | 2 | 20 | 5.07 | 6.65 |
| byte3 | 3 | 1 | 47.1% | 2 | 9 | 2.66 | 3.02 |
| byte_motion | 3 | 1 | 73.5% | 2 | 9 | 2.70 | 3.02 |
| motion3 | 4 | 2 | 27.5% | 2 | 12 | 3.39 | 3.98 |
| tiles | 4 | 2 | 27.5% | 2 | 12 | 5.56 | 3.99 |
| dense | 4 | 2 | 53.9% | 2 | 12 | 3.90 | 4.00 |
| drop | 4 | 2 | 24.5% | 2 | 12 | 3.31 | 4.01 |
| rectify | 4 | 2 | 27.5% | 2 | 12 | 3.41 | 4.99 |
| sharpen | 4 | 2 | 53.9% | 2 | 12 | 3.52 | 8.67 |
| fusion | 4 | 2 | 27.5% | 2 | 16 | 4.43 | 5.30 |
| oracle6 | 4 | 3 | 1.0% | 2 | 4 | 3.53 | 1.31 |
| v6 | 4 | 3 | 28.4% | 2 | 12 | 9.53 | 3.98 |

The .8 detector proxy missed one physical label. Lowering the threshold recovered it. Both ByteTrack configurations saw four locations at detector level and emitted three tracks. K=1 gave the same price results with fewer calls than K=3 or 5. K=3 is left as the review demo for multiple supporting views. Dense detection, dropping non-detection views, geometric rectification, registered median fusion and unsharp masking gave no selling-price gain. Sharpening increased name CER. V6 gave one more exact detected name than V4 K=3, with higher cost and a longer remaining name error. Oracle K=1 crops substantially reduced name CER. A partial tile created a false 3.83 selling price during development. Excluding internal tile-edge boxes removed it here.

## Stationery pan

[Run metrics](measurements/scene.json) cover six annotated locations including four under 100 px in label height. One location at the left boundary shows only a partial digit. The other prices are 1.69, 2.99, 0.99, 1.49 and 0.99. Geometry matching kept the two 0.99 locations separate. All four variants recovered all four small locations and accepted five correct prices. The .8 K=1 proxy took 2.88 s, default 6.01 s, ByteTrack with compensation 5.95 s, tiles 8.78 s. Tiles added an unmatched abstaining track and four unmatched detection boxes, compared with one unmatched box for default and zero for the .8 proxy. The date 20.09.2025 initially caused a conflicting 20.09 price. A regression test covers the fix.

## Cost and scope

Linux aarch64, four visible CPUs, Python 3.12.15, CPU Torch, ONNX Runtime and optional Paddle JIT, two OpenMP threads. No accessible macOS/Metal or NVIDIA runtime. Default grocery and stationery runs used 12 and 18 OCR calls, respectively, and stored 3.98 and 2.36 decimal MB excluding source, weights and final stats. Wall time normalised to one minute is roughly 196 and 360 seconds, dominated by short-clip overhead. Linux process high-water RSS through those rows was about 753 and 999 MiB, respectively, excluding FFmpeg children. The V6 benchmark process peaked around 1,670 MiB. Never extrapolate this directly to a long aisle.

Tests include a 90° rotated VFR MOV with PTS 0, .1, .3, .4, cache reuse, separate clip/session provenance, split leakage, prices, qualifiers, codes and adjacent tracks. An additional synthetic HEVC Main10 BT.2020 PQ clip decoded all three frames through the SDR path. Actual HLG, Dolby Vision, shutter data and camera stabilisation remain unvalidated.

## Invented price and identifier controls

Run `python -m pilot.control` for two adjacent identical artificial paper labels in four paired renders. Both display Kaffee, Art. Nr. 001239, Statt 4,99, Aktion 3,99 and 1 kg = 7,98. Positions are separate even though every glyph is identical. The inputs have no independent camera, product or retailer provenance. [Control metrics](measurements/controls.json) use the known text as truth. All controls are kept in the denominator regardless of degradation.

| Render | Oracle joint | Detected tracks | Detected exact price | Detected joint |
|---|---:|---:|---:|---:|
| 590×320 native | 2/2 | 0/2 | 0/2 | 0/2 |
| 236×128 downsample | 2/2 | 2/2 | 2/2 | 2/2 |
| Native plus 17 px horizontal box blur | 0/2 | 0/2 | 0/2 | 0/2 |
| Downsample plus 7 px horizontal box blur | 0/2 | 2/2 | 2/2 | 0/2 |

Large artificial labels filled most of the view and were missed by the shelf detector despite exact oracle reads. The smaller sharp pair retained separate tracks and all fields. On the smaller blurred pair the price digits survived in detected crops, but the offer marker and ID were lost. Counting the amount alone masks that failure. These controls demonstrate sensitivity to context, blur and crop boundaries. They provide no basis for preferring a lower camera resolution. The generated clip uses fixed convolution, not an exposure model.

## Evidence scale

[Profiles of the selected views](measurements/profiles.json) include min, median and max for contrast, sharpness, clipped fraction, text-size proxies and estimated image speed. On the grocery montage the standalone amount-line boxes spanned 112–156.5 px. On the stationery pan they spanned 18–86 px. All eight accepted tracks had a selling-price observation in each of three selected views. Neither ambiguous track had one. OCR line boxes include padding and omit undetected strings, so these numbers cannot establish a minimum digit size. No true camera shutter or angle measurements are available.

## Local Qwen3-VL review

[Sixteen calls](measurements/vlm.json) used the official 2B Q4_K_M weights, Q8_0 projector and llama.cpp b13340 CPU, seed 0, temperature 0, four threads and no network. Each prompt saw four original JPEGs separately, then four tracks with three selected images each. Logs confirmed all three image encodings per multi-view call. Raw responses remain available even when schema validation fails. The detected views differ from the original stills in crop boundaries, resolution and encoding, so this is not an isolated test of adding images.

The initial prompt produced zero schema-valid objects in eight attempts. It split the requested name and returned unit words or mixed units with prices. On the obscured label it returned a lone 1 as the selling price twice. The revised prompt gave three usable objects per group after removing Markdown fences. All six selling amounts were exact. The three still unit amounts were correct, but the three-view prompt substituted 3.63 for 3.83 and 5.50 for 5.56. All six valid names were incomplete or contained transcription errors. On the obscured multi-view label the model assigned the printed identifier 1003843 to the selling-price field. Validation rejected it. One call took 5.8–25.6 seconds with overlapping workloads and model startup included. The model stays review-only. It did not resolve the missing price.

The final environment pins opt-einsum 3.3.0 as required by Paddle. Initial V6 measurements used 3.4.0. All four original V6 still transcriptions reproduced after the correction. The video timing table records the initial run.
