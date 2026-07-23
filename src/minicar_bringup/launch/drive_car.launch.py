import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():

    description_pkg_share = get_package_share_directory('minicar_description')

    urdf_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(description_pkg_share, 'launch', 'display.launch.py')
        ),
    )

    # [1] YOLO 모델 경로 설정
    workspace_model_path = os.path.join(os.getcwd(), 'lane.pt')
    print(f"\n[Real-Car] Loading YOLO model from: {workspace_model_path}\n")

    # =============================================================
    # [Hardware 1] USB 카메라 실행 (usb_cam)
    # =============================================================

    usb_cam_share = get_package_share_directory('usb_cam')
    camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(usb_cam_share, 'launch', 'camera.launch.py')
        ),
    )

    # =============================================================
    # [Hardware 2] LiDAR 실행 (rplidar_ros)
    # =============================================================
    rplidar_pkg_dir = get_package_share_directory('rplidar_ros')
    lidar_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(rplidar_pkg_dir, 'launch', 'rplidar_c1_launch.py')
        ),
    )

    # =============================================================
    # [Brain] 자율주행 알고리즘
    # =============================================================

    # 1. YOLO 객체 인식 
    yolo_node = Node(
        package='camera_perception_pkg',
        executable='yolov8_node',
        name='yolov8_node',
        output='screen',
    )

    yolo_visualizer_node = Node(
        package='debug_pkg',
        executable='yolov8_visualizer_node',
        name='yolov8_visualizer_node',
        output='screen',
    )

    # 2. [Fusion] Box-LiDAR Match Node
    box_lidar_match_node = Node(
        package='camera_perception_pkg',
        executable='box_lidar_match_node',
        name='box_lidar_match_node',
        output='screen',
        parameters=[{
            # [수정] 실제 주행이므로 False여야 합니다!
            'use_sim_time': False,

            # [토픽 설정]
            'image_topic': '/camera1/image_raw',
            'scan_topic': '/scan',
            'det_topic': '/detections',

            # [프레임 설정] (usb_cam 설정과 일치시킴)
            'camera_frame': 'front_camera_link_optical',
            'lidar_frame': 'laser',  # rplidar 기본값이 보통 laser 임 (확인 필요)

            # [카메라 파라미터] (실제 웹캠에 맞춰 튜닝 필요할 수 있음)
            'fx': 438.783367,  # k 리스트의 0번째 값
            'fy': 437.302876,  # k 리스트의 4번째 값
            'cx': 305.593336,  # k 리스트의 2번째 값
            'cy': 243.738352,  # k 리스트의 5번째 값

            'min_range': 0.1,
            'max_range': 10.0,
            'class_keyword': 'cone',
            'debug_log': True
        }]
    )

    # 3. 차선 정보 추출
    lane_info_node = Node(
        package='camera_perception_pkg',
        executable='lane_info_extractor_node',
        name='lane_info_extractor_node',
        output='screen'
    )

    # 4. 경로 계획
    path_planner_node = Node(
        package='decision_making_pkg',
        executable='path_planner_node',
        name='path_planner_node',
        output='screen'
    )

    # 5. 모션 계획
    motion_planner_node = Node(
        package='decision_making_pkg',
        executable='motion_planner_node',
        name='motion_planner_node',
        output='screen'
    )

    serial_sender_node = Node(
            package='serial_communication_pkg',
            executable='serial_sender_node',
            name='serial_sender_node',
            output='screen'
        )
    
    # image_fusion_node = Node(
    #         package='camera_perception_pkg',
    #         executable='image_fusion_node',
    #         name='image_fusion_node',
    #         output='screen'
    #     )


    return LaunchDescription([
        # 하드웨어 먼저 실행
        urdf_launch,
        camera_launch,
        lidar_launch,

        # 알고리즘 실행 (3초 뒤)
        TimerAction(
            period=3.0,
            actions=[
                yolo_node,
                yolo_visualizer_node,
                box_lidar_match_node,
                lane_info_node,
                path_planner_node,
                motion_planner_node,
                serial_sender_node,
                # image_fusion_node
            ]
        )
    ])
