"""YOLOv5 pre- and post-processing with NumPy only, so it can be unit-tested.

The network itself runs through OpenCV's DNN module on an exported ONNX file,
which works on a laptop and on the Raspberry Pi 5 without PyTorch.
"""

from dataclasses import dataclass

import numpy as np

COCO_CLASSES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush',
)


@dataclass(frozen=True)
class Letterbox:
    """How an image was scaled and padded to the square network input."""
    scale: float
    pad_x: int
    pad_y: int
    new_w: int
    new_h: int


def letterbox_params(width: int, height: int, size: int) -> Letterbox:
    scale = min(size / width, size / height)
    new_w, new_h = round(width * scale), round(height * scale)
    return Letterbox(scale, (size - new_w) // 2, (size - new_h) // 2, new_w, new_h)


@dataclass(frozen=True)
class Detection:
    class_id: int
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self):
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def size(self):
        return self.x2 - self.x1, self.y2 - self.y1


def decode(pred: np.ndarray, lb: Letterbox, img_w: int, img_h: int,
           conf_threshold: float, allowed_classes=None):
    """Turn raw YOLOv5 rows [cx, cy, w, h, obj, cls0..clsN] into detections.

    Boxes are mapped back from the letterboxed input to original image pixels
    and clipped to the image. Score = objectness x best class probability.
    """
    pred = np.asarray(pred, dtype=np.float32).reshape(-1, pred.shape[-1])
    class_probs = pred[:, 5:]
    class_ids = class_probs.argmax(axis=1)
    scores = pred[:, 4] * class_probs[np.arange(len(pred)), class_ids]
    keep = scores >= conf_threshold
    if allowed_classes is not None:
        keep &= np.isin(class_ids, list(allowed_classes))
    pred, class_ids, scores = pred[keep], class_ids[keep], scores[keep]

    cx = (pred[:, 0] - lb.pad_x) / lb.scale
    cy = (pred[:, 1] - lb.pad_y) / lb.scale
    w, h = pred[:, 2] / lb.scale, pred[:, 3] / lb.scale
    x1 = np.clip(cx - w / 2, 0, img_w)
    y1 = np.clip(cy - h / 2, 0, img_h)
    x2 = np.clip(cx + w / 2, 0, img_w)
    y2 = np.clip(cy + h / 2, 0, img_h)
    return [Detection(int(c), float(s), float(a), float(b), float(d), float(e))
            for c, s, a, b, d, e in zip(class_ids, scores, x1, y1, x2, y2)]


def iou(a: Detection, b: Detection) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(dets, iou_threshold: float, max_detections: int = 100):
    """Greedy per-class NMS: keep the best box, drop same-class boxes overlapping it."""
    kept = []
    for d in sorted(dets, key=lambda d: d.score, reverse=True):
        if all(k.class_id != d.class_id or iou(k, d) < iou_threshold for k in kept):
            kept.append(d)
            if len(kept) >= max_detections:
                break
    return kept


def class_ids_for(names, wanted):
    """Map wanted class names to indices; raises on unknown names."""
    if not wanted:
        return None
    lookup = {n: i for i, n in enumerate(names)}
    missing = [w for w in wanted if w not in lookup]
    if missing:
        raise ValueError(f'unknown class name(s): {", ".join(missing)}')
    return {lookup[w] for w in wanted}
