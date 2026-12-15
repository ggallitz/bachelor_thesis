from pathlib import Path

import cv2 as cv
import numpy as np
import yaml
from rapidocr_onnxruntime import RapidOCR


def predictor(path):
    import paddle

    net = paddle.jit.load(str(path / "inference"))
    net.eval()

    @paddle.no_grad()
    def run(x):
        return [net(paddle.to_tensor(x, dtype="float32")).numpy()]

    return run


class Reader:
    def __init__(self, engine):
        self.engine = engine
        self.base = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        if engine == "v6":
            det = Path(".venv/PP-OCRv6_small_det")
            rec = Path(".venv/PP-OCRv6_small_rec")
            d = self.base.text_det
            d.infer = predictor(det)
            d.mean = [0.485, 0.456, 0.406]
            d.std = [0.229, 0.224, 0.225]
            d.postprocess_op.thresh = 0.2
            d.postprocess_op.box_thresh = 0.45
            d.postprocess_op.unclip_ratio = 1.4
            self.rec = predictor(rec)
            self.keys = (
                [""]
                + yaml.safe_load((rec / "inference.yml").read_text())["PostProcess"][
                    "character_dict"
                ]
                + [" "]
            )
        elif engine != "v4":
            raise ValueError(engine)

    def __call__(self, im):
        if self.engine == "v4":
            rows, _ = self.base(im)
            return rows or []
        boxes, _ = self.base.auto_text_det(im)
        if boxes is None or len(boxes) == 0:
            return []
        results = []
        for box, img in zip(boxes, self.base.get_crop_img_list(im, boxes)):
            h, w = img.shape[:2]
            width = min(3200, max(1, round(w * 48 / h)))
            x = np.zeros((1, 3, 48, max(320, width)), np.float32)
            x[0, :, :, :width] = (
                cv.resize(img, (width, 48)).transpose(2, 0, 1) / 127.5 - 1
            )
            probs = self.rec(x)[0][0]
            ids = probs.argmax(-1)
            idx = [j for j, k in enumerate(ids) if k and (j == 0 or k != ids[j - 1])]
            if idx:
                score = float(probs.max(-1)[idx].mean())
                if score >= 0.5:
                    results.append(
                        [box.tolist(), "".join(self.keys[ids[j]] for j in idx), score]
                    )
        return results
