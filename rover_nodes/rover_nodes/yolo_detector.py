"""yolo_detector: YOLOv5 object detection on the rover camera.

Subscribes  image                       sensor_msgs/Image
Publishes   detections                  vision_msgs/Detection2DArray
            detections/image            sensor_msgs/Image (boxes drawn, optional)

Runs a YOLOv5 ONNX export through OpenCV DNN, so no PyTorch is needed on the
Raspberry Pi. Works with the stock COCO model or a custom-trained one
(pass class_names_file with one class name per line).
"""

import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from rover_nodes.yolo_core import (
    COCO_CLASSES, class_ids_for, decode, letterbox_params, non_max_suppression,
)


class YoloDetector(Node):

    def __init__(self):
        super().__init__('yolo_detector')
        p = self.declare_parameter
        model_path = p('model_path', '').value
        names_file = p('class_names_file', '').value
        # Must match the size the ONNX file was exported with (640 for the official
        # v7.0 files); a smaller input needs its own export (export.py --imgsz 320).
        self.size = p('input_size', 640).value
        self.conf = p('conf_threshold', 0.4).value
        self.iou = p('iou_threshold', 0.45).value
        self.min_period = 1.0 / p('max_rate', 5.0).value
        self.annotate = p('publish_annotated', True).value
        p('classes', Parameter.Type.STRING_ARRAY)
        try:
            wanted = self.get_parameter('classes').value
        except rclpy.exceptions.ParameterUninitializedException:
            wanted = []
        if not model_path:
            raise ValueError('parameter "model_path" is required (YOLOv5 .onnx file)')

        self.names = self.read_names(names_file) if names_file else list(COCO_CLASSES)
        self.allowed = class_ids_for(self.names, wanted)
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.bridge = CvBridge()
        self.last_run = 0.0
        self.infer_ms = []

        self.det_pub = self.create_publisher(Detection2DArray, 'detections', 10)
        self.img_pub = self.create_publisher(Image, 'detections/image', 10) if self.annotate else None
        self.create_subscription(Image, 'image', self.on_image, qos_profile_sensor_data)
        self.get_logger().info(
            f'yolo_detector ready: {model_path}, {len(self.names)} classes, '
            f'filter={sorted(wanted) if wanted else "all"}')

    @staticmethod
    def read_names(path):
        with open(path, encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]

    def on_image(self, msg: Image):
        now = time.monotonic()
        if now - self.last_run < self.min_period:
            return  # rate limit: the Pi cannot run YOLO on every frame
        self.last_run = now

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        dets = self.detect(frame)

        out = Detection2DArray(header=msg.header)
        for d in dets:
            det = Detection2D(header=msg.header)
            (cx, cy), (w, h) = d.center, d.size
            det.bbox.center.position.x, det.bbox.center.position.y = cx, cy
            det.bbox.size_x, det.bbox.size_y = w, h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.names[d.class_id]
            hyp.hypothesis.score = d.score
            det.results.append(hyp)
            out.detections.append(det)
        self.det_pub.publish(out)

        if self.img_pub is not None:
            self.img_pub.publish(self.bridge.cv2_to_imgmsg(self.draw(frame, dets), 'bgr8',
                                                           header=msg.header))

    def detect(self, frame):
        h, w = frame.shape[:2]
        lb = letterbox_params(w, h, self.size)
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[lb.pad_y:lb.pad_y + lb.new_h, lb.pad_x:lb.pad_x + lb.new_w] = \
            cv2.resize(frame, (lb.new_w, lb.new_h), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        t0 = time.perf_counter()
        self.net.setInput(blob)
        pred = self.net.forward()[0]
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        if len(self.infer_ms) == 20:
            self.get_logger().info(f'mean inference {np.mean(self.infer_ms):.0f} ms')
            self.infer_ms.clear()
        return non_max_suppression(decode(pred, lb, w, h, self.conf, self.allowed), self.iou)

    def draw(self, frame, dets):
        img = frame.copy()
        # Scale line width and text with the image so labels stay readable.
        unit = max(img.shape[:2]) / 640
        thick, font = max(1, round(2 * unit)), 0.5 * unit
        for d in dets:
            p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
            cv2.rectangle(img, p1, p2, (0, 140, 255), thick)
            label = f'{self.names[d.class_id]} {d.score:.2f}'
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
            top = max(p1[1], th + base + thick)
            cv2.rectangle(img, (p1[0], top - th - base - thick), (p1[0] + tw + thick, top),
                          (0, 140, 255), -1)
            cv2.putText(img, label, (p1[0] + thick // 2, top - base), cv2.FONT_HERSHEY_SIMPLEX,
                        font, (255, 255, 255), thick, cv2.LINE_AA)
        return img


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
