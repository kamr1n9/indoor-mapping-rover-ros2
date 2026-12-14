import numpy as np
import pytest

from rover_nodes.yolo_core import (
    COCO_CLASSES, Detection, class_ids_for, decode, iou, letterbox_params,
    non_max_suppression,
)


def row(cx, cy, w, h, obj, cls, n_classes=80, p=0.9):
    r = np.zeros(5 + n_classes, dtype=np.float32)
    r[:5] = (cx, cy, w, h, obj)
    r[5 + cls] = p
    return r


def test_coco_has_80_classes():
    assert len(COCO_CLASSES) == 80 and COCO_CLASSES[0] == 'person'


def test_letterbox_landscape():
    lb = letterbox_params(640, 480, 640)
    assert (lb.scale, lb.new_w, lb.new_h, lb.pad_x, lb.pad_y) == (1.0, 640, 480, 0, 80)


def test_letterbox_portrait_downscale():
    lb = letterbox_params(1080, 1920, 640)
    assert lb.new_h == 640 and lb.pad_y == 0
    assert lb.new_w == 360 and lb.pad_x == 140


def test_decode_maps_back_to_image_pixels():
    lb = letterbox_params(1280, 960, 640)          # scale 0.5, pad_y 80
    pred = np.stack([row(320, 320, 100, 50, 1.0, 0)])
    (d,) = decode(pred, lb, 1280, 960, 0.5)
    assert d.class_id == 0 and d.score == pytest.approx(0.9)
    assert d.center == pytest.approx((640.0, 480.0))
    assert d.size == pytest.approx((200.0, 100.0))


def test_decode_threshold_and_class_filter():
    lb = letterbox_params(640, 640, 640)
    pred = np.stack([row(100, 100, 20, 20, 0.3, 0),    # score 0.27, too low
                     row(200, 200, 20, 20, 1.0, 2),    # car
                     row(300, 300, 20, 20, 1.0, 0)])   # person
    assert [d.class_id for d in decode(pred, lb, 640, 640, 0.5)] == [2, 0]
    assert [d.class_id for d in decode(pred, lb, 640, 640, 0.5, {0})] == [0]


def test_decode_clips_to_image():
    lb = letterbox_params(640, 640, 640)
    (d,) = decode(np.stack([row(5, 5, 40, 40, 1.0, 1)]), lb, 640, 640, 0.5)
    assert d.x1 == 0.0 and d.y1 == 0.0 and d.x2 == pytest.approx(25.0)


def test_iou():
    a = Detection(0, 1.0, 0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Detection(0, 1.0, 5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(a, Detection(0, 1.0, 20, 20, 30, 30)) == 0.0


def test_nms_is_per_class():
    dets = [Detection(0, 0.9, 0, 0, 10, 10), Detection(0, 0.8, 1, 1, 11, 11),
            Detection(1, 0.7, 1, 1, 11, 11)]
    kept = non_max_suppression(dets, 0.5)
    assert [(d.class_id, d.score) for d in kept] == [(0, 0.9), (1, 0.7)]


def test_class_ids_for():
    assert class_ids_for(COCO_CLASSES, []) is None
    assert class_ids_for(COCO_CLASSES, ['person', 'chair']) == {0, 56}
    with pytest.raises(ValueError, match='unicorn'):
        class_ids_for(COCO_CLASSES, ['unicorn'])
