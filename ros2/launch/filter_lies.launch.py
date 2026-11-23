"""FilterTrust demo 3, 'the filter lies': TurtleBot 4 in the Nav2 depot, localized by a
robot_localization EKF from noisy odometry and absolute position fixes that drop out in a shadow.

    source /opt/ros/lyrical/setup.bash
    ros2 launch ros2/launch/filter_lies.launch.py \
        scale:=0.25 k:=3.0 use_nis:=false seed:=0 headless:=true out_dir:=/tmp/ft

scale: filter mis-tuning, multiplies every noise standard deviation the filter assumes (process
noise, odometry and fix covariances); < 1 = overconfident. q_nom: nominal process-noise factor (the
calibrated filter; robot_localization's default Q is not tied to this simulation). shadow_*: fix
shadow circle (map frame); start_*/goal_*: each leg starts at start (teleport + EKF reset), goal is
the Nav2 goal; timeout: per leg, s of sim time. k: keep-out margin in sigmas (0 = Nav2's plain
keep-out mask); cap: largest margin (m). use_nis: inflate sigma by the NIS consistency check.
trials: number of legs driven by run_trials.py (0 = do not drive; for manual demos in RViz).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
ROS2 = os.path.dirname(HERE)
PKG = os.path.join(ROS2, "filtertrust_ros")
# robot_localization's default process noise diagonal (x y z roll pitch yaw vx vy vz vroll vpitch vyaw ax ay az)
Q_DIAG = [0.05, 0.05, 0.06, 0.03, 0.03, 0.06, 0.025, 0.025, 0.04, 0.01, 0.01, 0.02, 0.01, 0.01, 0.015]


def setup(context):
    a = {k: context.launch_configurations[k] for k in
         ("scale", "k", "use_nis", "seed", "headless", "use_rviz", "out_dir", "trials", "rviz_config",
          "q_nom", "cap", "shadow_x", "shadow_y", "shadow_r", "start_x", "start_y", "goal_x", "goal_y", "timeout")}
    scale = float(a["scale"])
    os.makedirs(a["out_dir"], exist_ok=True)
    nav2 = get_package_share_directory("nav2_bringup")
    sim = get_package_share_directory("nav2_minimal_tb4_sim")
    params = os.path.join(ROS2, "params", "nav2_params_demo3.yaml")
    q = [0.0] * 225
    for i, v in enumerate(Q_DIAG):
        q[i * 15 + i] = v * (float(a["q_nom"]) * scale) ** 2
    py = ["/usr/bin/python3"]
    env = {"PYTHONPATH": PKG + os.pathsep + os.environ.get("PYTHONPATH", "")}
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(sim, "launch", "simulation.launch.py")),
            launch_arguments={"headless": a["headless"], "use_rviz": "False"}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav2, "launch", "bringup_launch.py")),
            launch_arguments={
                "use_localization": "False", "serve_static_map": "True", "slam": "False",
                "map": os.path.join(nav2, "maps", "depot.yaml"),
                "keepout_mask": os.path.join(nav2, "maps", "depot_keepout.yaml"),
                "speed_mask": os.path.join(nav2, "maps", "depot_speed.yaml"),
                "use_keepout_zones": "True", "use_speed_zones": "True",
                "use_sim_time": "True", "params_file": params, "autostart": "True",
                "use_composition": "True", "container_name": "nav2_container"}.items()),
        Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node",
             parameters=[os.path.join(ROS2, "params", "ekf_demo3.yaml"), {"process_noise_covariance": q}]),
        ExecuteProcess(cmd=py + [os.path.join(PKG, "sensors_node.py"), "--ros-args",
                                 "-p", "use_sim_time:=true", "-p", f"seed:={int(a['seed'])}",
                                 "-p", f"q_scale:={scale}", "-p", f"r_scale:={scale}",
                                 "-p", f"shadow_x:={float(a['shadow_x'])}", "-p", f"shadow_y:={float(a['shadow_y'])}",
                                 "-p", f"shadow_r:={float(a['shadow_r'])}"],
                       additional_env=env, output="screen"),
        ExecuteProcess(cmd=py + [os.path.join(PKG, "margin_mask_node.py"), "--ros-args",
                                 "-p", "use_sim_time:=true", "-p", f"k:={float(a['k'])}",
                                 "-p", f"use_nis:={a['use_nis'].lower()}", "-p", f"cap:={float(a['cap'])}"],
                       additional_env=env, output="screen"),
        ExecuteProcess(cmd=py + [os.path.join(PKG, "logger_node.py"), "--ros-args",
                                 "-p", "use_sim_time:=true",
                                 "-p", f"out:={os.path.join(a['out_dir'], 'log.csv')}"],
                       additional_env=env, output="screen"),
    ]
    if int(a["trials"]) > 0:
        actions.append(ExecuteProcess(
            cmd=py + [os.path.join(PKG, "run_trials.py"), a["trials"], os.path.join(a["out_dir"], "legs.csv"),
                      a["timeout"], "5.0", a["start_x"], a["start_y"], a["goal_x"], a["goal_y"],
                      "--ros-args", "-p", "use_sim_time:=true"],
            additional_env=env, output="screen"))
    if a["use_rviz"].lower() == "true":
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav2, "launch", "rviz_launch.py")),
            launch_arguments={"use_sim_time": "True", "rviz_config": a["rviz_config"]}.items()))
    return actions


def generate_launch_description():
    args = [("scale", "1.0"), ("k", "0.0"), ("use_nis", "false"), ("seed", "0"), ("headless", "True"),
            ("use_rviz", "False"), ("out_dir", "/tmp/filtertrust_demo3"), ("trials", "0"),
            ("rviz_config", os.path.join(ROS2, "rviz", "demo3.rviz")), ("q_nom", "1.0"), ("cap", "0.6"),
            ("shadow_x", "22.0"), ("shadow_y", "7.05"), ("shadow_r", "3.0"), ("start_x", "14.0"),
            ("start_y", "7.05"), ("goal_x", "29.0"), ("goal_y", "7.05"), ("timeout", "150.0")]
    return LaunchDescription([DeclareLaunchArgument(n, default_value=v) for n, v in args]
                             + [OpaqueFunction(function=setup)])
