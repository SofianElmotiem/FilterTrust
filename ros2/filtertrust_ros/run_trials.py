"""Drive corridor legs for the 'filter lies' demo and record their outcomes.

Every leg starts the same way, so legs are independent: the robot is teleported in Gazebo to the
start (default map 14.0, 7.05, facing +x), the EKF is reset to that pose (robot_localization
set_pose), fixes run for `settle` s of sim time, then Nav2 drives it to the goal (default 29.0, 7.05).
Arguments: legs, out, timeout_s, settle, start_x, start_y, goal_x, goal_y. Each leg publishes its
index on /ft/leg (logger; margin node resets its NIS average on a new leg) and writes one row to
`out`: leg, start and end sim time, Nav2 result.
"""

import csv
import sys

import rclpy
from geometry_msgs.msg import PoseStamped
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.pose_pb2 import Pose as GzPose
from gz.transport import Node as GzNode
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from robot_localization.srv import SetPose
from std_msgs.msg import Int32

from common import MAP_OFFSET

WEST, EAST = (14.0, 7.05), (29.0, 7.05)
ROBOT, WORLD = "nav2_turtlebot4", "depot"


def teleport(gz: GzNode, xy) -> bool:
    req = GzPose()
    req.name = ROBOT
    req.position.x, req.position.y, req.position.z = xy[0] - MAP_OFFSET[0], xy[1] - MAP_OFFSET[1], 0.01
    req.orientation.w = 1.0
    ok, rep = gz.request(f"/world/{WORLD}/set_pose", req, GzPose, Boolean, 2000)
    return bool(ok and rep.data)


def reset_ekf(nav: BasicNavigator, cli, xy) -> None:
    req = SetPose.Request()
    req.pose.header.frame_id = "map"
    req.pose.header.stamp = nav.get_clock().now().to_msg()
    req.pose.pose.pose.position.x, req.pose.pose.pose.position.y = xy
    req.pose.pose.pose.orientation.w = 1.0
    cov = [0.0] * 36
    cov[0] = cov[7] = 0.01 ** 2
    cov[35] = 0.01 ** 2
    req.pose.pose.covariance = cov
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(nav, fut, timeout_sec=5.0)


def wait_sim(nav: BasicNavigator, seconds: float) -> None:
    t0 = nav.get_clock().now().nanoseconds * 1e-9
    while nav.get_clock().now().nanoseconds * 1e-9 - t0 < seconds:
        rclpy.spin_once(nav, timeout_sec=0.1)


def pose(nav, xy, yaw_w):
    p = PoseStamped()
    p.header.frame_id = "map"
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y = xy
    p.pose.orientation.w, p.pose.orientation.z = yaw_w
    return p


def main():
    argv = rclpy.utilities.remove_ros_args(sys.argv)
    legs = int(argv[1]) if len(argv) > 1 else 10
    out = argv[2] if len(argv) > 2 else "ft_legs.csv"
    timeout_s = float(argv[3]) if len(argv) > 3 else 150.0
    settle = float(argv[4]) if len(argv) > 4 else 5.0
    start = (float(argv[5]), float(argv[6])) if len(argv) > 6 else WEST
    goal = (float(argv[7]), float(argv[8])) if len(argv) > 8 else EAST
    rclpy.init()
    nav = BasicNavigator()
    nav.waitUntilNav2Active(localizer="robot_localization")
    pub = nav.create_publisher(Int32, "/ft/leg", 10)
    cli = nav.create_client(SetPose, "/set_pose")
    cli.wait_for_service(timeout_sec=10.0)
    gz = GzNode()
    east_q = (1.0, 0.0)                                   # facing +x
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["leg", "t_start", "t_end", "result", "goal_x", "goal_y", "teleport_ok"])
        for leg in range(legs):
            xy, q = goal, east_q
            pub.publish(Int32(data=-1))                   # between legs: not analysed
            ok = teleport(gz, start)
            wait_sim(nav, 0.5)
            reset_ekf(nav, cli, start)
            wait_sim(nav, settle)
            nav.clearAllCostmaps()
            pub.publish(Int32(data=leg))
            t0 = nav.get_clock().now().nanoseconds * 1e-9
            nav.goToPose(pose(nav, xy, q))
            while not nav.isTaskComplete():
                pub.publish(Int32(data=leg))
                if nav.get_clock().now().nanoseconds * 1e-9 - t0 > timeout_s:
                    nav.cancelTask()
                rclpy.spin_once(nav, timeout_sec=0.2)
            res = nav.getResult()
            name = {TaskResult.SUCCEEDED: "succeeded", TaskResult.CANCELED: "timeout",
                    TaskResult.FAILED: "failed"}.get(res, str(res))
            w.writerow([leg, t0, nav.get_clock().now().nanoseconds * 1e-9, name, *xy, int(ok)])
            f.flush()
            nav.get_logger().info(f"leg {leg}: {name}")
    pub.publish(Int32(data=-2))
    rclpy.shutdown()


if __name__ == "__main__":
    main()
