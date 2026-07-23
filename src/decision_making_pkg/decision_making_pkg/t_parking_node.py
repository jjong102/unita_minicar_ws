#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Point32
from interfaces_pkg.msg import DetectionArray, MotionCommand
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


# =========================================================
# Tunable Params (핵심 튜닝 파라미터)
# =========================================================

# Topics
DET_TOPIC = "/detections"                    # YOLO detections
SCAN_TOPIC = "/scan"                         # LiDAR scan
IMAGE_TOPIC = "/camera1/image_raw"           # camera image
CMD_TOPIC = "topic_control_signal"           # motor command
MARKER_TOPIC = "/parking/debug_markers"      # RViz marker
DEBUG_IMAGE_TOPIC = "/parking/debug_image"   # RViz image

# Detection / planning
CLASS_KEYWORD = "cone"                       # 콘 클래스 키워드
DET_SCORE_MIN = 0.40                         # 최소 신뢰도
MIN_CONES_TO_PLAN = 2                        # 방향 계획 최소 콘 개수
PLAN_LOCK = True                             # 한번 정하면 방향 고정

# Camera geometry
IMAGE_CENTER_X = 320.0                       # 이미지 중심 x

# LiDAR geometry
LIDAR_FORWARD_IS_NEG_X = True                # 라이다 정면이 -x축
LIDAR_FRONT_FOV_DEG = 154.0                  # 정면 시야각
LIDAR_MIN_RANGE = 0.10                       # 최소 사용 거리(m)
LIDAR_MAX_RANGE = 6.00                       # 최대 사용 거리(m)
LIDAR_STRIDE = 1                             # 포인트 다운샘플 stride

# Side-only parking control
SIDE_Y_MIN = 0.03                            # 좌/우 분리 최소 y(m)
PARKING_SIDE_ONLY = True                     # 선택 방향 쪽 포인트만 주차 제어에 사용

# Clustering / rectangle
CLUSTER_EPS_M = 0.18                         # 클러스터 거리(m)
CLUSTER_MIN_POINTS = 3                       # 클러스터 최소 포인트
RECT_PAD_M = 0.08                            # 주차공간 사각형 패딩(m)

# State machine thresholds
TURN_START_DIST_M = 1.8                      # APPROACH->TURN 시작 거리(m)
ALIGN_START_DIST_M = 1.2                     # TURN->ALIGN 시작 거리(m)
DONE_SIDE_MIN_X_M = 0.45                     # 완료 판단(가까운 측면 포인트 전방거리)
DONE_RECT_CENTER_X_M = 0.90                  # 완료 판단(사각형 중심 전방거리)
DONE_CONFIRM_FRAMES = 6                      # 완료 연속 프레임

# Control gains / speed
MAX_STEER_CMD = 9.0                          # 조향 최대
STEER_SIGN = 1.0                             # 조향 반전 필요시 -1.0
K_APPROACH_Y = 6.0                           # APPROACH 측면 오차 게인
FIXED_TURN_STEER = 6.5                       # TURN 고정 조향
K_ALIGN_Y = 5.0                              # ALIGN y 오차 게인
K_ALIGN_YAW = 3.0                            # ALIGN yaw 오차 게인

SEARCH_SPEED = 55                            # SEARCH 속도
APPROACH_SPEED = 50                          # APPROACH 속도
TURN_SPEED = 42                              # TURN 속도
ALIGN_SPEED = 35                             # ALIGN 속도

# Loop / timeout
CONTROL_HZ = 15.0                            # 제어 주기
SCAN_TIMEOUT_SEC = 0.4                       # scan timeout
DET_TIMEOUT_SEC = 0.4                        # detection timeout
IMAGE_TIMEOUT_SEC = 0.6                      # image timeout


def clamp(v, vmin, vmax):
    return max(vmin, min(vmax, v))


def wrap_to_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


def pca_rectangle(points_xy: np.ndarray, pad: float = 0.08) -> Optional[np.ndarray]:
    if points_xy.shape[0] < 3:
        return None
    pts = points_xy.astype(np.float64)
    mean = pts.mean(axis=0)
    c = pts - mean

    cov = np.cov(c.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    v1 = eigvecs[:, 0]
    yaw = math.atan2(v1[1], v1[0])

    ca, sa = math.cos(-yaw), math.sin(-yaw)
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    rpts = (R @ c.T).T

    xmin, ymin = np.percentile(rpts, 2.0, axis=0)
    xmax, ymax = np.percentile(rpts, 98.0, axis=0)

    xmin -= pad
    ymin -= pad
    xmax += pad
    ymax += pad

    corners_r = np.array([
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
    ], dtype=np.float64)

    corners = (R.T @ corners_r.T).T + mean
    return corners


def euclidean_clusters(points_xy: np.ndarray, eps: float, min_points: int) -> List[np.ndarray]:
    n = points_xy.shape[0]
    if n == 0:
        return []

    visited = np.zeros(n, dtype=bool)
    clusters = []
    eps2 = eps * eps

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        q = [i]
        comp = [i]

        while q:
            cur = q.pop()
            d2 = np.sum((points_xy - points_xy[cur]) ** 2, axis=1)
            neigh = np.where((d2 <= eps2) & (~visited))[0]
            for j in neigh:
                visited[j] = True
                q.append(int(j))
                comp.append(int(j))

        if len(comp) >= min_points:
            clusters.append(np.array(comp, dtype=np.int32))

    return clusters


class TParkingNode(Node):
    def __init__(self):
        super().__init__("t_parking_node")

        # Declare params
        self.declare_parameter("det_topic", DET_TOPIC)
        self.declare_parameter("scan_topic", SCAN_TOPIC)
        self.declare_parameter("image_topic", IMAGE_TOPIC)
        self.declare_parameter("cmd_topic", CMD_TOPIC)
        self.declare_parameter("marker_topic", MARKER_TOPIC)
        self.declare_parameter("debug_image_topic", DEBUG_IMAGE_TOPIC)

        self.declare_parameter("class_keyword", CLASS_KEYWORD)
        self.declare_parameter("det_score_min", DET_SCORE_MIN)
        self.declare_parameter("min_cones_to_plan", MIN_CONES_TO_PLAN)
        self.declare_parameter("plan_lock", PLAN_LOCK)

        self.declare_parameter("image_center_x", IMAGE_CENTER_X)

        self.declare_parameter("lidar_forward_is_neg_x", LIDAR_FORWARD_IS_NEG_X)
        self.declare_parameter("lidar_front_fov_deg", LIDAR_FRONT_FOV_DEG)
        self.declare_parameter("lidar_min_range", LIDAR_MIN_RANGE)
        self.declare_parameter("lidar_max_range", LIDAR_MAX_RANGE)
        self.declare_parameter("lidar_stride", LIDAR_STRIDE)

        self.declare_parameter("side_y_min", SIDE_Y_MIN)
        self.declare_parameter("parking_side_only", PARKING_SIDE_ONLY)

        self.declare_parameter("cluster_eps_m", CLUSTER_EPS_M)
        self.declare_parameter("cluster_min_points", CLUSTER_MIN_POINTS)
        self.declare_parameter("rect_pad_m", RECT_PAD_M)

        self.declare_parameter("turn_start_dist_m", TURN_START_DIST_M)
        self.declare_parameter("align_start_dist_m", ALIGN_START_DIST_M)
        self.declare_parameter("done_side_min_x_m", DONE_SIDE_MIN_X_M)
        self.declare_parameter("done_rect_center_x_m", DONE_RECT_CENTER_X_M)
        self.declare_parameter("done_confirm_frames", DONE_CONFIRM_FRAMES)

        self.declare_parameter("max_steer_cmd", MAX_STEER_CMD)
        self.declare_parameter("steer_sign", STEER_SIGN)
        self.declare_parameter("k_approach_y", K_APPROACH_Y)
        self.declare_parameter("fixed_turn_steer", FIXED_TURN_STEER)
        self.declare_parameter("k_align_y", K_ALIGN_Y)
        self.declare_parameter("k_align_yaw", K_ALIGN_YAW)

        self.declare_parameter("search_speed", SEARCH_SPEED)
        self.declare_parameter("approach_speed", APPROACH_SPEED)
        self.declare_parameter("turn_speed", TURN_SPEED)
        self.declare_parameter("align_speed", ALIGN_SPEED)

        self.declare_parameter("control_hz", CONTROL_HZ)
        self.declare_parameter("scan_timeout_sec", SCAN_TIMEOUT_SEC)
        self.declare_parameter("det_timeout_sec", DET_TIMEOUT_SEC)
        self.declare_parameter("image_timeout_sec", IMAGE_TIMEOUT_SEC)

        # Load params
        self.det_topic = str(self.get_parameter("det_topic").value)
        self.scan_topic = str(self.get_parameter("scan_topic").value)
        self.image_topic = str(self.get_parameter("image_topic").value)
        self.cmd_topic = str(self.get_parameter("cmd_topic").value)
        self.marker_topic = str(self.get_parameter("marker_topic").value)
        self.debug_image_topic = str(self.get_parameter("debug_image_topic").value)

        self.class_keyword = str(self.get_parameter("class_keyword").value).lower().strip()
        self.det_score_min = float(self.get_parameter("det_score_min").value)
        self.min_cones_to_plan = int(self.get_parameter("min_cones_to_plan").value)
        self.plan_lock = bool(self.get_parameter("plan_lock").value)

        self.image_center_x = float(self.get_parameter("image_center_x").value)

        self.lidar_forward_is_neg_x = bool(self.get_parameter("lidar_forward_is_neg_x").value)
        self.lidar_front_fov_deg = float(self.get_parameter("lidar_front_fov_deg").value)
        self.lidar_min_range = float(self.get_parameter("lidar_min_range").value)
        self.lidar_max_range = float(self.get_parameter("lidar_max_range").value)
        self.lidar_stride = int(self.get_parameter("lidar_stride").value)

        self.side_y_min = float(self.get_parameter("side_y_min").value)
        self.parking_side_only = bool(self.get_parameter("parking_side_only").value)

        self.cluster_eps_m = float(self.get_parameter("cluster_eps_m").value)
        self.cluster_min_points = int(self.get_parameter("cluster_min_points").value)
        self.rect_pad_m = float(self.get_parameter("rect_pad_m").value)

        self.turn_start_dist_m = float(self.get_parameter("turn_start_dist_m").value)
        self.align_start_dist_m = float(self.get_parameter("align_start_dist_m").value)
        self.done_side_min_x_m = float(self.get_parameter("done_side_min_x_m").value)
        self.done_rect_center_x_m = float(self.get_parameter("done_rect_center_x_m").value)
        self.done_confirm_frames = int(self.get_parameter("done_confirm_frames").value)

        self.max_steer_cmd = float(self.get_parameter("max_steer_cmd").value)
        self.steer_sign = float(self.get_parameter("steer_sign").value)
        self.k_approach_y = float(self.get_parameter("k_approach_y").value)
        self.fixed_turn_steer = float(self.get_parameter("fixed_turn_steer").value)
        self.k_align_y = float(self.get_parameter("k_align_y").value)
        self.k_align_yaw = float(self.get_parameter("k_align_yaw").value)

        self.search_speed = int(self.get_parameter("search_speed").value)
        self.approach_speed = int(self.get_parameter("approach_speed").value)
        self.turn_speed = int(self.get_parameter("turn_speed").value)
        self.align_speed = int(self.get_parameter("align_speed").value)

        self.control_hz = float(self.get_parameter("control_hz").value)
        self.scan_timeout_sec = float(self.get_parameter("scan_timeout_sec").value)
        self.det_timeout_sec = float(self.get_parameter("det_timeout_sec").value)
        self.image_timeout_sec = float(self.get_parameter("image_timeout_sec").value)

        # QoS
        qos_cmd = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )

        # ROS I/O
        self.create_subscription(DetectionArray, self.det_topic, self.det_cb, qos_profile_sensor_data)
        self.create_subscription(LaserScan, self.scan_topic, self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(Image, self.image_topic, self.image_cb, qos_profile_sensor_data)

        self.pub_cmd = self.create_publisher(MotionCommand, self.cmd_topic, qos_cmd)
        self.pub_markers = self.create_publisher(MarkerArray, self.marker_topic, 10)
        self.pub_debug_img = self.create_publisher(Image, self.debug_image_topic, 10)

        # Buffers
        self.bridge = CvBridge()
        self.last_det: Optional[DetectionArray] = None
        self.last_det_time = None
        self.last_scan: Optional[LaserScan] = None
        self.last_scan_time = None
        self.last_img = None
        self.last_img_msg: Optional[Image] = None
        self.last_img_time = None

        # Planning / state
        self.plan_dir: Optional[str] = None          # "left" or "right"
        self.state = "SEARCH"                        # SEARCH -> APPROACH -> TURN -> ALIGN -> DONE
        self.done_count = 0

        # Debug values
        self.rect_corners = None
        self.rect_center = None
        self.rect_yaw = 0.0
        self.side_front_min_x = float("inf")
        self.cone_centers = np.zeros((0, 2), dtype=np.float64)

        self.create_timer(1.0 / max(1.0, self.control_hz), self.control_loop)
        self.get_logger().info("TParkingNode started")

    # ---------------- callbacks ----------------

    def det_cb(self, msg: DetectionArray):
        self.last_det = msg
        self.last_det_time = self.get_clock().now()

    def scan_cb(self, msg: LaserScan):
        self.last_scan = msg
        self.last_scan_time = self.get_clock().now()

    def image_cb(self, msg: Image):
        try:
            self.last_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.last_img_msg = msg
            self.last_img_time = self.get_clock().now()
        except Exception:
            self.last_img = None
            self.last_img_msg = None
            self.last_img_time = None

    # ---------------- helpers ----------------

    def _fresh(self, t, timeout_sec: float) -> bool:
        if t is None:
            return False
        return ((self.get_clock().now() - t).nanoseconds / 1e9) <= timeout_sec

    def _extract_cone_center_xs(self) -> List[float]:
        if self.last_det is None:
            return []
        out = []
        for d in self.last_det.detections:
            cname = str(getattr(d, "class_name", "")).lower()
            score = float(getattr(d, "score", 0.0))
            if score < self.det_score_min:
                continue
            if self.class_keyword not in cname:
                continue
            out.append(float(d.bbox.center.position.x))
        return out

    def _plan_direction(self, cone_xs: List[float]):
        if len(cone_xs) < self.min_cones_to_plan:
            return

        if self.plan_lock and self.plan_dir is not None:
            return

        left_n = sum(1 for x in cone_xs if x < self.image_center_x)
        right_n = len(cone_xs) - left_n

        if left_n == right_n:
            self.plan_dir = "left" if np.mean(cone_xs) < self.image_center_x else "right"
        else:
            self.plan_dir = "left" if left_n > right_n else "right"

    def _scan_to_points_car_frame(self) -> np.ndarray:
        if self.last_scan is None:
            return np.zeros((0, 2), dtype=np.float64)

        scan = self.last_scan
        ranges = np.asarray(scan.ranges, dtype=np.float64)
        n = ranges.shape[0]
        if n == 0:
            return np.zeros((0, 2), dtype=np.float64)

        angles = scan.angle_min + np.arange(n, dtype=np.float64) * scan.angle_increment

        valid = np.isfinite(ranges)
        valid &= (ranges >= max(self.lidar_min_range, float(scan.range_min)))
        valid &= (ranges <= min(self.lidar_max_range, float(scan.range_max)))

        if np.count_nonzero(valid) == 0:
            return np.zeros((0, 2), dtype=np.float64)

        r = ranges[valid]
        a = angles[valid]

        # raw lidar frame (x_raw, y_raw)
        x_raw = r * np.cos(a)
        y_raw = r * np.sin(a)

        # convert to car frame used in control: X(forward), Y(left)
        if self.lidar_forward_is_neg_x:
            x_f = -x_raw
            y_l = y_raw
            forward_angle_raw = math.pi
            bearing_raw = np.arctan2(y_raw, x_raw)
            diff = np.arctan2(np.sin(bearing_raw - forward_angle_raw), np.cos(bearing_raw - forward_angle_raw))
        else:
            x_f = x_raw
            y_l = y_raw
            bearing_raw = np.arctan2(y_raw, x_raw)
            diff = bearing_raw  # forward raw = 0

        half = math.radians(self.lidar_front_fov_deg * 0.5)
        front = np.abs(diff) <= half
        front &= (x_f > 0.0)

        pts = np.stack([x_f[front], y_l[front]], axis=1).astype(np.float64)
        if pts.shape[0] > 0 and self.lidar_stride > 1:
            pts = pts[::self.lidar_stride]
        return pts

    def _split_side_points(self, points_fwd_left: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if points_fwd_left.shape[0] == 0:
            z = np.zeros((0, 2), dtype=np.float64)
            return z, z
        left = points_fwd_left[points_fwd_left[:, 1] > self.side_y_min]
        right = points_fwd_left[points_fwd_left[:, 1] < -self.side_y_min]
        return left, right

    def _cluster_centers(self, points_xy: np.ndarray) -> np.ndarray:
        if points_xy.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float64)
        idxs = euclidean_clusters(points_xy, self.cluster_eps_m, self.cluster_min_points)
        if not idxs:
            return np.zeros((0, 2), dtype=np.float64)

        centers = []
        for idx in idxs:
            c = points_xy[idx].mean(axis=0)
            centers.append(c)
        return np.asarray(centers, dtype=np.float64)

    def _estimate_rect(self, map_points: np.ndarray) -> Optional[np.ndarray]:
        centers = self._cluster_centers(map_points)
        self.cone_centers = centers
        if centers.shape[0] < 3:
            return None
        return pca_rectangle(centers, pad=self.rect_pad_m)

    def _rect_pose(self, corners: np.ndarray):
        center = corners.mean(axis=0)
        e = corners[1] - corners[0]
        yaw = wrap_to_pi(math.atan2(e[1], e[0]))
        if yaw > math.pi / 2.0:
            yaw -= math.pi
        if yaw < -math.pi / 2.0:
            yaw += math.pi
        return center, yaw

    def _publish_cmd(self, steer: float, speed: int):
        steer = clamp(self.steer_sign * steer, -self.max_steer_cmd, self.max_steer_cmd)
        m = MotionCommand()
        m.steering = int(round(steer))
        m.left_speed = int(speed)
        m.right_speed = int(speed)
        self.pub_cmd.publish(m)

    def _set_state(self, s: str):
        if self.state != s:
            self.get_logger().info(f"[STATE] {self.state} -> {s}")
            self.state = s

    @staticmethod
    def _to_lidar_xy(x_fwd: float, y_left: float, forward_is_neg_x: bool):
        if forward_is_neg_x:
            return -x_fwd, y_left
        return x_fwd, y_left

    # ---------------- debug publish ----------------

    def _publish_markers(self):
        ma = MarkerArray()
        del_all = Marker()
        del_all.action = Marker.DELETEALL
        ma.markers.append(del_all)

        frame_id = "laser"
        stamp = self.get_clock().now().to_msg()

        # Car forward arrow
        arr = Marker()
        arr.header.frame_id = frame_id
        arr.header.stamp = stamp
        arr.ns = "car"
        arr.id = 0
        arr.type = Marker.ARROW
        arr.action = Marker.ADD
        arr.scale.x = 0.08
        arr.scale.y = 0.15
        arr.scale.z = 0.15
        arr.color = ColorRGBA(r=0.2, g=0.8, b=1.0, a=1.0)
        p0 = Point(x=0.0, y=0.0, z=0.0)
        xf, yf = self._to_lidar_xy(0.6, 0.0, self.lidar_forward_is_neg_x)
        p1 = Point(x=float(xf), y=float(yf), z=0.0)
        arr.points = [p0, p1]
        ma.markers.append(arr)

        # Cone centers
        for i, c in enumerate(self.cone_centers):
            sp = Marker()
            sp.header.frame_id = frame_id
            sp.header.stamp = stamp
            sp.ns = "cone_centers"
            sp.id = 100 + i
            sp.type = Marker.SPHERE
            sp.action = Marker.ADD
            lx, ly = self._to_lidar_xy(float(c[0]), float(c[1]), self.lidar_forward_is_neg_x)
            sp.pose.position.x = lx
            sp.pose.position.y = ly
            sp.pose.position.z = 0.02
            sp.pose.orientation.w = 1.0
            sp.scale.x = 0.12
            sp.scale.y = 0.12
            sp.scale.z = 0.12
            sp.color = ColorRGBA(r=1.0, g=0.7, b=0.1, a=0.9)
            ma.markers.append(sp)

        # Rectangle
        if self.rect_corners is not None:
            rect = Marker()
            rect.header.frame_id = frame_id
            rect.header.stamp = stamp
            rect.ns = "parking_rect"
            rect.id = 200
            rect.type = Marker.LINE_STRIP
            rect.action = Marker.ADD
            rect.scale.x = 0.05
            rect.color = ColorRGBA(r=0.1, g=1.0, b=0.1, a=1.0)

            for p in list(self.rect_corners) + [self.rect_corners[0]]:
                lx, ly = self._to_lidar_xy(float(p[0]), float(p[1]), self.lidar_forward_is_neg_x)
                rect.points.append(Point(x=lx, y=ly, z=0.02))
            ma.markers.append(rect)

        # Text: direction/state
        txt = Marker()
        txt.header.frame_id = frame_id
        txt.header.stamp = stamp
        txt.ns = "status"
        txt.id = 300
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.pose.position.x = 0.0
        txt.pose.position.y = 0.0
        txt.pose.position.z = 0.8
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.18
        txt.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        d = self.plan_dir if self.plan_dir is not None else "none"
        txt.text = f"dir:{d} state:{self.state}"
        ma.markers.append(txt)

        # Text: relative pose
        if self.rect_center is not None:
            t2 = Marker()
            t2.header.frame_id = frame_id
            t2.header.stamp = stamp
            t2.ns = "relative_pose"
            t2.id = 301
            t2.type = Marker.TEXT_VIEW_FACING
            t2.action = Marker.ADD
            lx, ly = self._to_lidar_xy(float(self.rect_center[0]), float(self.rect_center[1]), self.lidar_forward_is_neg_x)
            t2.pose.position.x = lx
            t2.pose.position.y = ly
            t2.pose.position.z = 0.35
            t2.pose.orientation.w = 1.0
            t2.scale.z = 0.14
            t2.color = ColorRGBA(r=0.9, g=0.9, b=0.2, a=1.0)
            t2.text = f"dx:{self.rect_center[0]:.2f} dy:{self.rect_center[1]:.2f} yaw:{math.degrees(self.rect_yaw):.1f}deg"
            ma.markers.append(t2)

        self.pub_markers.publish(ma)

    def _publish_debug_image(self):
        if self.last_img is None or not self._fresh(self.last_img_time, self.image_timeout_sec):
            return

        img = self.last_img.copy()
        h, w = img.shape[:2]
        cx = int(self.image_center_x)
        cv2.line(img, (cx, 0), (cx, h - 1), (70, 70, 70), 1)

        d = self.plan_dir if self.plan_dir is not None else "none"
        color = (0, 255, 255)
        if d == "left":
            cv2.arrowedLine(img, (cx, 40), (max(10, cx - 120), 40), (0, 255, 0), 3, tipLength=0.25)
        elif d == "right":
            cv2.arrowedLine(img, (cx, 40), (min(w - 10, cx + 120), 40), (0, 255, 0), 3, tipLength=0.25)

        cv2.putText(img, f"Plan: {d}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.putText(img, f"State: {self.state}", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        if self.rect_center is not None:
            cv2.putText(
                img,
                f"rect dx:{self.rect_center[0]:.2f} dy:{self.rect_center[1]:.2f} yaw:{math.degrees(self.rect_yaw):.1f}",
                (12, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 220, 120),
                2,
            )

        if self.state == "DONE":
            cv2.putText(img, "PARKING COMPLETE", (int(w * 0.23), int(h * 0.52)),
                        cv2.FONT_HERSHEY_DUPLEX, 1.05, (0, 255, 0), 3)

        out = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        if self.last_img_msg is not None:
            out.header = self.last_img_msg.header
        self.pub_debug_img.publish(out)

    # ---------------- main loop ----------------

    def control_loop(self):
        if not self._fresh(self.last_scan_time, self.scan_timeout_sec):
            self._publish_cmd(0.0, 0)
            self._publish_markers()
            self._publish_debug_image()
            return

        cone_xs = self._extract_cone_center_xs() if self._fresh(self.last_det_time, self.det_timeout_sec) else []
        self._plan_direction(cone_xs)

        points_all = self._scan_to_points_car_frame()
        left_pts, right_pts = self._split_side_points(points_all)

        side_sign = 0.0
        side_pts = points_all
        if self.plan_dir == "left":
            side_sign = +1.0
            side_pts = left_pts if self.parking_side_only else points_all
        elif self.plan_dir == "right":
            side_sign = -1.0
            side_pts = right_pts if self.parking_side_only else points_all

        # Map rectangle from all visible cones first, fallback to side only
        rect = self._estimate_rect(points_all)
        if rect is None:
            rect = self._estimate_rect(side_pts)
        self.rect_corners = rect

        self.rect_center = None
        self.rect_yaw = 0.0
        if rect is not None:
            self.rect_center, self.rect_yaw = self._rect_pose(rect)

        self.side_front_min_x = float(np.min(side_pts[:, 0])) if side_pts.shape[0] > 0 else float("inf")

        # state transitions
        if self.plan_dir is None:
            self._set_state("SEARCH")
        elif self.state == "SEARCH":
            self._set_state("APPROACH")

        # control
        steer = 0.0
        speed = 0

        if self.state == "SEARCH":
            steer = 0.0
            speed = self.search_speed

        elif self.state == "APPROACH":
            if side_pts.shape[0] > 0:
                y_mean = float(np.mean(side_pts[:, 1]))
                y_target = side_sign * 0.75  # 좌측 진입이면 +, 우측 진입이면 -
                y_err = y_target - y_mean
                steer = self.k_approach_y * y_err
            else:
                steer = side_sign * 2.0  # side 정보 없으면 약하게 탐색 조향
            speed = self.approach_speed

            if self.side_front_min_x <= self.turn_start_dist_m:
                self._set_state("TURN")

        elif self.state == "TURN":
            steer = side_sign * self.fixed_turn_steer
            speed = self.turn_speed

            if self.side_front_min_x <= self.align_start_dist_m:
                self._set_state("ALIGN")

        elif self.state == "ALIGN":
            if self.rect_center is not None:
                y_err = -float(self.rect_center[1])      # 목표 y=0
                yaw_err = -float(self.rect_yaw)          # 목표 yaw=0
                steer = self.k_align_y * y_err + self.k_align_yaw * yaw_err
            else:
                steer = side_sign * 1.5
            speed = self.align_speed

            done_cond = (
                (self.side_front_min_x <= self.done_side_min_x_m)
                and (self.rect_center is not None)
                and (self.rect_center[0] <= self.done_rect_center_x_m)
            )
            if done_cond:
                self.done_count += 1
            else:
                self.done_count = 0

            if self.done_count >= self.done_confirm_frames:
                self._set_state("DONE")

        elif self.state == "DONE":
            steer = 0.0
            speed = 0

        self._publish_cmd(steer, speed)
        self._publish_markers()
        self._publish_debug_image()

    def destroy_node(self):
        try:
            self._publish_cmd(0.0, 0)
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TParkingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
