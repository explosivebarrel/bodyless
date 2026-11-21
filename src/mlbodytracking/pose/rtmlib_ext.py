"""Small rtmlib extensions (subclassing, not site-packages patches).

CachedYOLOX: the upstream preprocess allocates a fresh 640x640x3 letterbox
buffer and fills it with 114 on every detector call — a memset on a reused
buffer is strictly cheaper and allocation-free.
"""

import cv2
import numpy as np

from rtmlib.tools.object_detection.yolox import YOLOX


class CachedYOLOX(YOLOX):
    _pad_buf: np.ndarray | None = None

    def preprocess(self, img: np.ndarray):
        if img.shape[:2] == tuple(self.model_input_size[:2]):
            return img.copy(), 1.
        h, w = img.shape[:2]
        ih, iw = self.model_input_size[:2]
        ratio = min(ih / h, iw / w)
        resized = cv2.resize(img, (int(w * ratio), int(h * ratio)),
                             interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        rh, rw = resized.shape[:2]
        if self._pad_buf is None:
            self._pad_buf = np.full((ih, iw, 3), 114, dtype=np.uint8)
        else:
            self._pad_buf.fill(114)  # regions not overwritten must stay 114
        self._pad_buf[:rh, :rw] = resized
        return self._pad_buf, ratio

    def detect(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Runs detector and returns (boxes [N, 4], scores [N])."""
        image, ratio = self.preprocess(img)
        outputs = self.inference(image)[0]
        if outputs.shape[-1] == 5:
            final_boxes = outputs[0, :, :4] / ratio
            final_scores = outputs[0, :, 4]
            mask = final_scores > self.score_thr
            return final_boxes[mask], final_scores[mask]
        boxes = self.postprocess(outputs, ratio)
        scores = np.ones(len(boxes), dtype=np.float32) if len(boxes) > 0 else np.zeros(0, dtype=np.float32)
        return boxes, scores
