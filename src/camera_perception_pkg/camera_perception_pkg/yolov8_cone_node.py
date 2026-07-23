#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, List

import cv2
import rclpy
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
from rclpy.qos import (
    QoSProfile,
    QoSHistoryPolicy,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
)

from cv_bridge import CvBridge
from ultralytics import YOLO
from ultralytics.engine.results import Results, Boxes, Masks, Keypoints
from torch import cuda

from sensor_msgs.msg import Image
from interfaces_pkg.msg import (
    Point2D,
    BoundingBox2D,
    Mask,
    KeyPoint2D,
    KeyPoint2DArray,
    Detection,
    DetectionArray,
)
from std_srvs.srv import SetBool


class Yolov8ConeNode(LifecycleNode):
    def __init__(self, **kwargs) -> None:
        super().__init__("yolov8_cone_node", **kwargs)

        self.declare_parameter("model_cone", "best_cone.pt")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("threshold", 1) # 초기값 0.5
        self.declare_parameter("enable", True)
        self.declare_parameter("image_topic", "camera1/image_raw")
        self.declare_parameter("det_topic", "detections")
        self.declare_parameter("image_reliability", QoSReliabilityPolicy.RELIABLE)

        self.get_logger().info("Yolov8ConeNode created")

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.model_cone_path = self.get_parameter("model_cone").get_parameter_value().string_value
        self.device = self.get_parameter("device").get_parameter_value().string_value
        self.threshold = self.get_parameter("threshold").get_parameter_value().double_value
        self.enable = self.get_parameter("enable").get_parameter_value().bool_value
        self.image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.det_topic = self.get_parameter("det_topic").get_parameter_value().string_value
        self.reliability = self.get_parameter("image_reliability").get_parameter_value().integer_value

        self.image_qos_profile = QoSProfile(
            reliability=self.reliability,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )

        self._pub = self.create_lifecycle_publisher(DetectionArray, self.det_topic, 10)
        self._srv = self.create_service(SetBool, "enable", self.enable_cb)
        self.cv_bridge = CvBridge()

        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        try:
            self.get_logger().info(f"Loading Cone Model: {self.model_cone_path}")
            self.yolo_cone = YOLO(self.model_cone_path)
        except Exception as e:
            self.get_logger().error(f"Failed to load cone model: {e}")
            return TransitionCallbackReturn.FAILURE

        self._sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_cb,
            self.image_qos_profile,
        )

        super().on_activate(state)
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        if hasattr(self, "yolo_cone"):
            del self.yolo_cone

        if "cuda" in self.device:
            cuda.empty_cache()

        if hasattr(self, "_sub") and self._sub is not None:
            self.destroy_subscription(self._sub)
            self._sub = None

        super().on_deactivate(state)
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.destroy_publisher(self._pub)
        del self.image_qos_profile
        return TransitionCallbackReturn.SUCCESS

    def enable_cb(self, request, response):
        self.enable = request.data
        response.success = True
        return response

    def parse_hypothesis(self, results: Results, class_names: Dict) -> List[Dict]:
        hypothesis_list = []
        box_data: Boxes
        for box_data in results.boxes:
            cls_id = int(box_data.cls)
            hypothesis_list.append(
                {
                    "class_id": cls_id,
                    "class_name": class_names.get(cls_id, f"unknown_{cls_id}"),
                    "score": float(box_data.conf),
                }
            )
        return hypothesis_list

    def parse_boxes(self, results: Results) -> List[BoundingBox2D]:
        boxes_list = []
        box_data: Boxes
        for box_data in results.boxes:
            msg = BoundingBox2D()
            box = box_data.xywh[0]
            msg.center.position.x = float(box[0])
            msg.center.position.y = float(box[1])
            msg.size.x = float(box[2])
            msg.size.y = float(box[3])
            boxes_list.append(msg)
        return boxes_list

    def parse_masks(self, results: Results) -> List[Mask]:
        masks_list = []

        def p2d(x: float, y: float) -> Point2D:
            p = Point2D()
            p.x = x
            p.y = y
            return p

        mask: Masks
        for mask in results.masks:
            msg = Mask()
            msg.data = [p2d(float(e[0]), float(e[1])) for e in mask.xy[0].tolist()]
            msg.height = results.orig_img.shape[0]
            msg.width = results.orig_img.shape[1]
            masks_list.append(msg)
        return masks_list

    def parse_keypoints(self, results: Results) -> List[KeyPoint2DArray]:
        keypoints_list = []
        points: Keypoints
        for points in results.keypoints:
            msg_array = KeyPoint2DArray()
            if points.conf is None:
                continue
            for kp_id, (p, conf) in enumerate(zip(points.xy[0], points.conf[0])):
                if conf >= self.threshold:
                    msg = KeyPoint2D()
                    msg.id = kp_id + 1
                    msg.point.x = float(p[0])
                    msg.point.y = float(p[1])
                    msg.score = float(conf)
                    msg_array.data.append(msg)
            keypoints_list.append(msg_array)
        return keypoints_list

    def process_model_results(self, results_list, detections_msg: DetectionArray):
        results: Results = results_list[0].cpu()
        class_names = results.names

        hypothesis = []
        boxes = []
        masks = []
        keypoints = []

        if results.boxes:
            hypothesis = self.parse_hypothesis(results, class_names)
            boxes = self.parse_boxes(results)

        if results.masks:
            masks = self.parse_masks(results)

        if results.keypoints:
            keypoints = self.parse_keypoints(results)

        for i in range(len(results)):
            msg = Detection()
            if results.boxes:
                msg.class_id = hypothesis[i]["class_id"]
                msg.class_name = hypothesis[i]["class_name"]
                msg.score = hypothesis[i]["score"]
                msg.bbox = boxes[i]
            if results.masks:
                msg.mask = masks[i]
            if results.keypoints:
                msg.keypoints = keypoints[i]
            detections_msg.detections.append(msg)

    def image_cb(self, msg: Image) -> None:
        if not self.enable:
            return

        cv_image = self.cv_bridge.imgmsg_to_cv2(msg)
        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

        detections_msg = DetectionArray()
        detections_msg.header = msg.header

        results_cone = self.yolo_cone.predict(
            source=cv_image,
            verbose=False,
            stream=False,
            conf=self.threshold,
            device=self.device,
        )
        self.process_model_results(results_cone, detections_msg)

        self._pub.publish(detections_msg)


def main():
    rclpy.init()
    node = Yolov8ConeNode()
    node.trigger_configure()
    node.trigger_activate()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
