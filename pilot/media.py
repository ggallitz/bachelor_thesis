import itertools
import json
import subprocess

import cv2 as cv
import numpy as np


def probe(path):
    def read(*args):
        return json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    *args,
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )

    info = read("-show_streams", "-show_format")
    s = info["streams"][0]
    tags = {
        k.lower(): v
        for k, v in (info["format"].get("tags", {}) | s.get("tags", {})).items()
    }

    def tag(*keys):
        return next((v for k, v in tags.items() if any(key in k for key in keys)), None)

    frames = read("-show_frames", "-show_entries", "frame=best_effort_timestamp_time")[
        "frames"
    ]
    pts = [float(f["best_effort_timestamp_time"]) for f in frames]
    if not pts or any(b < a for a, b in itertools.pairwise(pts)):
        raise ValueError("Missing or unordered PTS")
    rotation = next(
        (x["rotation"] for x in s.get("side_data_list", []) if "rotation" in x),
        s.get("tags", {}).get("rotate", 0),
    )
    return {
        "stream": s,
        "pts": pts,
        "rotation": int(rotation),
        "exposure": tag("exposure"),
        "stabilisation": tag("stabiliz", "stabilis"),
        "shutter": tag("shutter", "exposure_time"),
        "file_bit_rate": info["format"].get("bit_rate"),
    }


def decode(path, meta):
    s = meta["stream"]
    w, h = s["width"], s["height"]
    if meta["rotation"] % 180:
        w, h = h, w
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vsync",
        "0",
    ]
    if s.get("color_transfer") in ("smpte2084", "arib-std-b67"):
        args += [
            "-vf",
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=mobius,zscale=t=bt709:m=bt709:r=tv,format=yuv420p",
        ]
    with subprocess.Popen(
        args + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE
    ) as p:
        try:
            for t in meta["pts"]:
                buf = p.stdout.read(w * h * 3)
                if len(buf) != w * h * 3:
                    raise ValueError("Decoded fewer frames than ffprobe")
                yield t, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            if p.stdout.read(1) or p.wait():
                raise ValueError("Decode/PTS mismatch")
        finally:
            if p.poll() is None:
                p.kill()


def quality(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    sharp = cv.Laplacian(gray, cv.CV_32F).var()
    contrast = gray.std()
    glare = (gray >= 250).mean()
    # Component heights estimate scale only. Background edges can bias this proxy.
    thumb = cv.resize(gray, (min(w, 512), max(1, round(h * min(w, 512) / w))))
    mask = cv.threshold(thumb, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
    stats = cv.connectedComponentsWithStats(mask)[2][1:]
    heights = [
        b[3] * w / thumb.shape[1]
        for b in stats
        if 3 <= b[3] <= thumb.shape[0] * 0.5 and 0.1 < b[2] / b[3] < 2
    ]
    text_px = float(np.median(heights)) if heights else 0
    clipped_edge = float((gray[:, [0, -1]] < 40).mean())
    score = (
        (1 + np.log1p(text_px) / 8)
        * (1 - 0.15 * clipped_edge)
        * np.log1p(sharp)
        * np.log1p(contrast)
        * min(h, w) ** 0.5
        * (1 - 0.8 * glare)
    )
    return {
        "text_height_proxy": text_px,
        "dark_edge_fraction": clipped_edge,
        "score": float(score),
        "sharpness": float(sharp),
        "contrast": float(contrast),
        "clipping": float(glare),
        "height": h,
        "width": w,
    }


def rectify(im):
    h, w = im.shape[:2]
    edges = cv.Canny(im, 50, 150)
    for contour in sorted(
        cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
        reverse=True,
    ):
        if cv.contourArea(contour) < 0.55 * h * w:
            break
        poly = cv.approxPolyDP(contour, 0.025 * cv.arcLength(contour, True), True)
        if len(poly) != 4 or not cv.isContourConvex(poly):
            continue
        p = poly.reshape(4, 2).astype("float32")
        a, b = p.sum(1), np.diff(p, axis=1)
        order = [a.argmin(), b.argmin(), a.argmax(), b.argmax()]
        if len(set(order)) == 4:
            mat = cv.getPerspectiveTransform(
                p[order], np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            )
            return cv.warpPerspective(im, mat, (w, h))
    return im


def fuse(images):
    """Only average views registered to the sharpest with high correlation."""
    reference = images[0]
    h, w = reference.shape[:2]
    base = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
    aligned = [reference]
    accepted = [0]
    for i, img in enumerate(images[1:], 1):
        resized = cv.resize(img, (w, h))
        try:
            score, mat = cv.findTransformECC(
                base,
                cv.cvtColor(resized, cv.COLOR_BGR2GRAY),
                np.eye(2, 3, dtype=np.float32),
                cv.MOTION_EUCLIDEAN,
                (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.0001),
            )
        except cv.error:
            continue
        if (
            score < 0.96
            or abs(mat[0, 1]) > 0.07
            or abs(mat[0, 2]) > 0.06 * w
            or abs(mat[1, 2]) > 0.06 * h
        ):
            continue
        aligned.append(
            cv.warpAffine(
                resized,
                mat,
                (w, h),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REPLICATE,
            )
        )
        accepted.append(i)
    if len(aligned) < 3:
        return None, []
    return np.median(aligned, axis=0).astype(np.uint8), accepted
