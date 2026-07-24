# UNITA 자율주행 미니카 프로젝트

인천대학교 자율주행 동아리 **UNITA**가 유아용 전동차를 개조하여
자율주행(차선 인식 + 라바콘 회피)을 구현하고, 이를 **제3회 인천과학축제**
부스에서 직접 시연한 프로젝트입니다.

---

## 1. 인천과학축제 부스 운영

<p align="center">
  <img src="doc/인천과학거점센터,_제3회_인천과학축제_개최.jpg" width="480"><br>
  <sub>제3회 인천과학축제 (2026.4.17.(금) ~ 4.19.(일), 청라호수공원 멀티프라자)</sub>
</p>

<p align="center">
  <img src="doc/booth-layout.png" width="600"><br>
  <sub>부스 전체 배치도</sub>
</p>

실제 트랙(라바콘 코스) 위에서
미니카가 카메라·라이다로 차선과 장애물을 인식해 스스로 주행하는 모습을 초등학생들에게 설명해주고 직접 시연했습니다.

<p align="center">
  <img src="doc/부스운영.jpg" width="420">
  <img src="doc/부스운영_2.jpg" width="420"><br>
  <sub>부스 트랙 주행 시연(좌) / 현장 차량 점검(우)</sub>
</p>

---

## 2. 어떻게 준비했는가?

겨울방학 동안 인천대학교 자율주행 동아리 **UNITA**에서 유아용 전동차를
베이스로 자율주행 하드웨어(카메라, 라이다, 제어 보드)를 탑재하고,
ROS2 기반 인지-판단-제어 파이프라인을 처음부터 구축했습니다.
카메라-라이다 캘리브레이션, YOLO 기반 차선/라바콘 인식, 센서 퓨전,
경로 계획 및 조향 제어까지 전 과정을 자체적으로 개발하여
과학축제 현장에서 안정적으로 동작하도록 준비했습니다.

<p align="center">
  <img src="doc/라이다 카메라 캘리브레이션.png" width="600"><br>
  <sub>카메라-라이다 센서 퓨전 캘리브레이션 및 디버그 화면</sub>
</p>

### 시연 영상

**주행 시연**

[![주행 시연 1](https://img.youtube.com/vi/iBkl9KuUVoM/hqdefault.jpg)](https://youtu.be/iBkl9KuUVoM)

---

**주행 시연 디버그**

[![주행 시연 2](https://img.youtube.com/vi/VNBQn27Nwfw/hqdefault.jpg)](https://youtu.be/VNBQn27Nwfw)

---

## 3. 시스템 구성 — `drive_car.launch.py`

`ros2 launch minicar_bringup drive_car.launch.py` 실행 시 구동되는 모든 노드와
데이터 흐름입니다. (패키지별 상세 문서: [minicar_bringup/README.md](src/minicar_bringup/README.md))

### 실행 순서

1. **하드웨어/드라이버 계열**이 즉시 실행됩니다.
   - `minicar_description/launch/display.launch.py`
   - `usb_cam/launch/camera.launch.py`
   - `rplidar_ros/launch/rplidar_c1_launch.py`
2. `TimerAction`으로 **3초 뒤**, 자율주행 알고리즘 노드 7개가 한꺼번에 실행됩니다.
   (드라이버들이 먼저 안정적으로 토픽을 퍼블리시하기 시작할 시간을 벌기 위함)

### 전체 데이터 흐름

```mermaid
flowchart LR
    CAM["usb_cam_node\n(camera1)\n/camera1/image_raw"]
    LIDAR["rplidar_node\n/scan"]

    YOLO["yolov8_node\n/detections"]
    VIS["yolov8_visualizer_node\n/dbg_image"]
    FUSE["box_lidar_match_node\n/lidar_obstacle_info"]
    LANE["lane_info_extractor_node\n/yolov8_lane_info"]
    PATH["path_planner_node\n/path_planning_result"]
    MOTION["motion_planner_node\n/topic_control_signal"]
    SERIAL["serial_sender_node\n(→ /dev/ttyACM0)"]

    CAM --> YOLO
    CAM --> FUSE
    CAM --> VIS
    LIDAR --> FUSE

    YOLO --> VIS
    YOLO --> FUSE
    YOLO --> LANE
    YOLO --> MOTION

    FUSE --> LANE

    LANE --> PATH
    PATH --> MOTION
    MOTION --> SERIAL
    SERIAL --> HW["모터/서보 하드웨어"]
```

> 참고: `motion_planner_node`는 `/yolov8_traffic_light_info`(`std_msgs/String`)도
> 구독하지만, 이 launch 파일에서 실행되는 노드 중 이를 퍼블리시하는 노드는 없습니다
> (별도/비활성화된 신호등 인식 노드가 필요).

### 3-1. 하드웨어 드라이버 (include 되는 launch 파일)

#### `minicar_description/launch/display.launch.py`
| 노드 | 역할 | 주요 토픽 |
|---|---|---|
| `robot_state_publisher` | `urdf/unita_minicar.urdf` 로드 후 TF 발행 | `/tf`, `/tf_static`, `/robot_description` |
| `joint_state_publisher_gui` | 조인트 상태 GUI 슬라이더 발행 | `/joint_states` |
| `rviz2` | `rviz/minicar.rviz` 설정으로 시각화 | - |

#### `usb_cam/launch/camera.launch.py`
- 노드: `usb_cam_node_exe` (이름/네임스페이스: `camera1`)
- 파라미터(`config/params_1.yaml`): `video_device: /dev/video4`, 해상도 `640x480`,
  `framerate: 30`, `frame_id: front_camera_link_optical`, `pixel_format: mjpeg2rgb`
- 퍼블리시: `/camera1/image_raw` (`sensor_msgs/Image`), `/camera1/camera_info`

#### `rplidar_ros/launch/rplidar_c1_launch.py`
- 노드: `rplidar_node`
- 파라미터: `serial_port: /dev/ttyUSB0`, `serial_baudrate: 460800`,
  `frame_id: laser`, `scan_mode: Standard`
- 퍼블리시: `/scan` (`sensor_msgs/LaserScan`)

### 3-2. 자율주행 알고리즘 노드 (3초 지연 실행)

#### `yolov8_node` (`camera_perception_pkg`)
- **역할**: `lane.pt`, `best_cone.pt` 두 YOLO 모델을 매 프레임 추론 후 결과를 하나의 `DetectionArray`로 병합
- Sub: `/camera1/image_raw` (`sensor_msgs/Image`)
- Pub: `/detections` (`interfaces_pkg/DetectionArray`)
- Service: `enable` (`std_srvs/SetBool`)

#### `yolov8_visualizer_node` (`debug_pkg`)
- **역할**: 카메라 이미지와 detections를 시간 동기화하여 박스/마스크/키포인트를 그려 디버그용으로 시각화
- Sub: `/camera1/image_raw`, `/detections`
- Pub: `dbg_image` (`sensor_msgs/Image`), `dgb_bb_markers`, `dgb_kp_markers` (`visualization_msgs/MarkerArray`)

#### `box_lidar_match_node` (`camera_perception_pkg`)
- **역할**: 카메라 프레임(`front_camera_link_optical`)과 라이다 프레임(`laser`) 간 TF를 이용해 라이다 포인트를 `cone` 클래스 바운딩박스에 투영·융합, 거리/방향 산출
- Sub: `/camera1/image_raw`, `/scan`, `/detections`
- Pub: `/box_fusion/matched_rectangles` (`visualization_msgs/MarkerArray`), `/box_fusion/annotated_image`(옵션), `/lidar_obstacle_info` (`geometry_msgs/Point32`: x=거리(m), y=이미지 중심 픽셀 X, z=검출 여부)

#### `lane_info_extractor_node` (`camera_perception_pkg`)
- **역할**: 차선(lane_1/lane_2) 바운딩박스로 현재 차선 판단, 장애물 정보로 횡방향 오프셋 적용 후 버드아이뷰 변환하여 차선 중심 목표점 계산
- Sub: `/detections`, `/lidar_obstacle_info`
- Pub: `/yolov8_lane_info` (`interfaces_pkg/LaneInfo`), `/roi_image` (`sensor_msgs/Image`)

#### `path_planner_node` (`decision_making_pkg`)
- **역할**: 차선 목표점 3개 이상 + 차량 기준점을 이용해 3차 스플라인으로 부드러운 경로 생성
- Sub: `/yolov8_lane_info`
- Pub: `/path_planning_result` (`interfaces_pkg/PathPlanningResult`)

#### `motion_planner_node` (`decision_making_pkg`)
- **역할**: Pure Pursuit + PD 조향 제어로 경로를 추종, 신호등/장애물 정지 로직 포함, 10Hz로 제어 신호 발행
- Sub: `/path_planning_result`, `/detections`, `/yolov8_traffic_light_info` (`std_msgs/String`, 현재 미연결)
- Pub: `/topic_control_signal` (`interfaces_pkg/MotionCommand`: `steering`, `left_speed`, `right_speed`)

#### `serial_sender_node` (`serial_communication_pkg`)
- **역할**: 제어 신호를 바이트로 변환해 `/dev/ttyACM0` (115200 baud)로 시리얼 전송 → 실제 모터/서보 구동
- Sub: `/topic_control_signal`
- Pub: 없음 (시리얼 하드웨어 출력)

### 3-3. 주요 커스텀 메시지 (`interfaces_pkg`)

| 메시지 | 필드 |
|---|---|
| `DetectionArray` | `header`, `Detection[] detections` |
| `Detection` | `class_id`, `class_name`, `score`, `id`, `bbox`(`BoundingBox2D`), `bbox3d`, `mask`, `keypoints`, `keypoints3d` |
| `BoundingBox2D` | `Pose2D center`, `Vector2 size` |
| `LaneInfo` | `float32 slope`, `TargetPoint[] target_points` |
| `TargetPoint` | `int64 target_x`, `int64 target_y` |
| `PathPlanningResult` | `float64[] x_points`, `float64[] y_points` |
| `MotionCommand` | `int32 steering`, `int32 left_speed`, `int32 right_speed` |

---

## 4. UNITA 최종 활동 보고서

축제 운영을 위해 겨울방학 동안 프로젝트 준비 결과를 정리한 최종 보고서입니다.

- [UNITA 최종 활동 보고서.pdf](doc/UNITA%20최종%20활동%20보고서.pdf)
