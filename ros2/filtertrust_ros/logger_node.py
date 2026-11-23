"""Logs truth against estimate at 10 Hz (sim time) to a CSV for the 'filter lies' demo.

Columns: t, leg, gt_x, gt_y, gt_yaw, est_x, est_y, est_yaw, p_xx, p_xy, p_yy, p_yawyaw, fix_on,
margin, nis_ema, in_keepout (true robot centre inside a keep-out-only zone of the depot mask),
pos_err, nees_xy. `leg` comes from /ft/leg (Int32), published by run_trials.py.
"""

import csv

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Int32

from common import in_mask, keepout_only_mask, yaw_from_quat

FIELDS = ["t", "leg", "gt_x", "gt_y", "gt_yaw", "est_x", "est_y", "est_yaw", "p_xx", "p_xy", "p_yy",
          "p_yawyaw", "fix_on", "margin", "nis_ema", "in_keepout", "pos_err", "nees_xy"]


class Logger(Node):
    def __init__(self):
        super().__init__("ft_logger")
        self.declare_parameter("out", "ft_log.csv")
        self.f = open(self.get_parameter("out").value, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS)
        self.w.writeheader()
        self.mask = keepout_only_mask()
        self.gt = self.est = None
        self.fix_on, self.margin, self.nis, self.leg = False, 0.0, 2.0, -1
        self.create_subscription(PoseStamped, "/ft/gt", lambda m: setattr(self, "gt", m), 10)
        self.create_subscription(Odometry, "/odometry/filtered", lambda m: setattr(self, "est", m), 10)
        self.create_subscription(Bool, "/ft/fix_on", lambda m: setattr(self, "fix_on", m.data), 10)
        self.create_subscription(Float32, "/ft/margin", lambda m: setattr(self, "margin", m.data), 10)
        self.create_subscription(Float32, "/ft/nis_ema", lambda m: setattr(self, "nis", m.data), 10)
        self.create_subscription(Int32, "/ft/leg", lambda m: setattr(self, "leg", m.data), 10)
        self.create_timer(0.1, self.tick)

    def tick(self):
        if self.gt is None or self.est is None:
            return
        g, e = self.gt.pose, self.est.pose.pose
        P = np.array(self.est.pose.covariance).reshape(6, 6)
        d = np.array([g.position.x - e.position.x, g.position.y - e.position.y])
        Pxy = P[:2, :2]
        nees = float(d @ np.linalg.solve(Pxy, d)) if np.linalg.det(Pxy) > 0 else float("nan")
        self.w.writerow({
            "t": self.get_clock().now().nanoseconds * 1e-9, "leg": self.leg,
            "gt_x": g.position.x, "gt_y": g.position.y, "gt_yaw": yaw_from_quat(g.orientation),
            "est_x": e.position.x, "est_y": e.position.y, "est_yaw": yaw_from_quat(e.orientation),
            "p_xx": P[0, 0], "p_xy": P[0, 1], "p_yy": P[1, 1], "p_yawyaw": P[5, 5],
            "fix_on": int(self.fix_on), "margin": self.margin, "nis_ema": self.nis,
            "in_keepout": int(in_mask(self.mask, g.position.x, g.position.y)),
            "pos_err": float(np.hypot(*d)), "nees_xy": nees})
        self.f.flush()


def main():
    rclpy.init()
    rclpy.spin(Logger())


if __name__ == "__main__":
    main()
