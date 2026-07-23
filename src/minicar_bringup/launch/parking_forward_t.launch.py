import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    # -------------------------
    # Base launches
    # -------------------------
    description_pkg_share = get_package_share_directory("minicar_description")
    urdf_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(description_pkg_share, "launch", "display.launch.py")
        ),
    )

    usb_cam_share = get_package_share_directory("usb_cam")
    camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(usb_cam_share, "launch", "camera.launch.py")
        ),
    )

    rplidar_pkg_dir = get_package_share_directory("rplidar_ros")
    lidar_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(rplidar_pkg_dir, "launch", "rplidar_c1_launch.py")
        ),
    )

    # -------------------------
    # YOLO model paths
    # -------------------------
    model_lane = os.path.join(os.getcwd(), "lane.pt")
    model_cone = os.path.join(os.getcwd(), "best_cone.pt")
    print(f"\n[T-Parking] lane model : {model_lane}")
    print(f"[T-Parking] cone model : {model_cone}\n")

    # -------------------------
    # Perception
    # -------------------------
    yolo_node = Node(
        package="camera_perception_pkg",
        executable="yolov8_node",
        name="yolov8_node",
        output="screen",
        parameters=[{
            "model_lane": model_lane,
            "model_cone": model_cone,
            "threshold": 0.45,
            "device": "cpu",
        }],
    )

    yolo_visualizer_node = Node(
        package="debug_pkg",
        executable="yolov8_visualizer_node",
        name="yolov8_visualizer_node",
        output="screen",
    )

    # -------------------------
    # T Parking controller
    # -------------------------
    t_parking_node = Node(
        package="decision_making_pkg",
        executable="t_parking_node",
        name="t_parking_node",
        output="screen",
    )

    serial_sender_node = Node(
        package="serial_communication_pkg",
        executable="serial_sender_node",
        name="serial_sender_node",
        output="screen",
    )

    # RViz2 (디버깅)
    rviz2_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2_t_parking",
        output="screen",
    )

    return LaunchDescription([
        urdf_launch,
        camera_launch,
        lidar_launch,

        TimerAction(
            period=3.0,
            actions=[
                yolo_node,
                yolo_visualizer_node,
            ],
        ),

        TimerAction(
            period=4.0,
            actions=[
                t_parking_node,
                serial_sender_node,
                rviz2_node,
            ],
        ),
    ])
