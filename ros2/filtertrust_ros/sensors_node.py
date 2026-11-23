"""Degraded sensors for the 'filter lies' demo, mirroring the 2D study.

- /ft/gt (PoseStamped, map frame): Gazebo's true robot pose, read with gz-transport directly from
  /world/<world>/pose/info (the ros_gz bridge drops the entity names from that list).
- /fix (PoseWithCovarianceStamped, map frame): absolute position fixes, standing in for the beacons:
  true position + N(0, sigma_fix^2) at fix_rate Hz, none while the true robot is inside the shadow
  circle. The reported covariance is (r_scale * sigma_fix)^2: r_scale < 1 makes the filter
  overconfident about the fixes.
- /odom_noisy (Odometry): Gazebo's wheel odometry twist plus N(0, sigma_v^2) and N(0, sigma_w^2) at
  odom_rate Hz (the 2D study's odometry noise and rate), reported covariance (q_scale * sigma)^2.
- /ft/fix_on (Bool): whether fixes are available now.
- /ft/shadow (Marker, latched): the shadow circle, for RViz.

Every noise draw comes from one numpy Generator seeded with `seed`.
"""

import threading

import numpy as np
import rclpy
from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node as GzNode
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker

from common import MAP_OFFSET


class Sensors(Node):
    def __init__(self):
        super().__init__("ft_sensors")
        p = self.declare_parameters("", [
            ("robot_name", "nav2_turtlebot4"), ("world", "depot"), ("seed", 0),
            ("fix_rate", 5.0), ("sigma_fix", 0.10), ("r_scale", 1.0),
            ("odom_rate", 10.0), ("sigma_v", 0.15), ("sigma_w", 0.30), ("q_scale", 1.0),
            ("shadow_x", 22.0), ("shadow_y", 7.05), ("shadow_r", 3.0),
        ])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.robot, self.rng = g("robot_name"), np.random.default_rng(int(g("seed")))
        self.sigma_fix, self.r_scale = g("sigma_fix"), g("r_scale")
        self.sigma_v, self.sigma_w, self.q_scale = g("sigma_v"), g("sigma_w"), g("q_scale")
        self.shadow = np.array([g("shadow_x"), g("shadow_y"), g("shadow_r")])
        self.gt = None
        self.last_twist = None
        self.lock = threading.Lock()
        self.gz_pose = None
        self.gz = GzNode()
        self.gz.subscribe(Pose_V, f"/world/{g('world')}/pose/info", self.on_world)
        self.create_timer(0.02, self.publish_gt)
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.pub_gt = self.create_publisher(PoseStamped, "/ft/gt", 10)
        self.pub_fix = self.create_publisher(PoseWithCovarianceStamped, "/fix", 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom_noisy", 20)
        self.pub_on = self.create_publisher(Bool, "/ft/fix_on", 10)
        self.create_timer(1.0 / g("fix_rate"), self.publish_fix)
        self.create_timer(1.0 / g("odom_rate"), self.publish_odom)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_shadow = self.create_publisher(Marker, "/ft/shadow", latched)
        mk = Marker()
        mk.header.frame_id = "map"
        mk.ns, mk.id, mk.type, mk.action = "shadow", 0, Marker.CYLINDER, Marker.ADD
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(self.shadow[0]), float(self.shadow[1]), -0.05
        mk.pose.orientation.w = 1.0
        mk.scale.x = mk.scale.y = 2.0 * float(self.shadow[2])
        mk.scale.z = 0.02
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.2, 0.3, 1.0, 0.25
        self.pub_shadow.publish(mk)

    def on_world(self, msg: Pose_V):
        """gz-transport thread: keep the robot's latest world pose."""
        for p in msg.pose:
            if p.name == self.robot:
                with self.lock:
                    self.gz_pose = (p.position.x, p.position.y, p.orientation)
                return

    def publish_gt(self):
        with self.lock:
            pose = self.gz_pose
        if pose is None:
            return
        ps = PoseStamped()
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.header.frame_id = "map"
        ps.pose.position.x = pose[0] + MAP_OFFSET[0]
        ps.pose.position.y = pose[1] + MAP_OFFSET[1]
        q = pose[2]
        ps.pose.orientation.x, ps.pose.orientation.y = q.x, q.y
        ps.pose.orientation.z, ps.pose.orientation.w = q.z, q.w
        self.gt = ps
        self.pub_gt.publish(ps)

    def fix_on(self) -> bool:
        if self.gt is None:
            return False
        p = np.array([self.gt.pose.position.x, self.gt.pose.position.y])
        return bool(np.hypot(*(p - self.shadow[:2])) >= self.shadow[2])

    def publish_fix(self):
        on = self.fix_on()
        self.pub_on.publish(Bool(data=on))
        n = self.rng.normal(0.0, self.sigma_fix, 2)      # drawn every tick: stream independent of shadow
        if not on:
            return
        m = PoseWithCovarianceStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "map"
        m.pose.pose.position.x = self.gt.pose.position.x + n[0]
        m.pose.pose.position.y = self.gt.pose.position.y + n[1]
        m.pose.pose.orientation.w = 1.0
        var = (self.r_scale * self.sigma_fix) ** 2
        cov = np.zeros(36)
        cov[0] = cov[7] = var
        cov[14] = cov[21] = cov[28] = cov[35] = 1e6       # z, roll, pitch, yaw: not measured
        m.pose.covariance = cov.tolist()
        self.pub_fix.publish(m)

    def on_odom(self, msg: Odometry):
        self.last_twist = msg.twist.twist

    def publish_odom(self):
        n = self.rng.normal(0.0, [self.sigma_v, self.sigma_w])
        if self.last_twist is None:
            return
        m = Odometry()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "odom"
        m.child_frame_id = "base_link"
        m.twist.twist.linear.x = self.last_twist.linear.x + n[0]
        m.twist.twist.angular.z = self.last_twist.angular.z + n[1]
        cov = np.zeros(36)
        cov[0] = (self.q_scale * self.sigma_v) ** 2
        cov[35] = (self.q_scale * self.sigma_w) ** 2
        cov[7] = cov[14] = cov[21] = cov[28] = 1e-6       # vy, vz, roll/pitch rates: known zero (2D)
        m.twist.covariance = cov.tolist()
        self.pub_odom.publish(m)


def main():
    import os
    rclpy.init()
    try:
        rclpy.spin(Sensors())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        os._exit(0)     # skip interpreter teardown while the gz-transport thread is still delivering


if __name__ == "__main__":
    main()
