"""Covariance-inflated keep-out mask: the ROS counterpart of the 2D classical planner.

Reads Nav2's static keep-out mask (/keepout_filter_mask_static, from the mask map_server) and
republishes it on /keepout_filter_mask (what Nav2's KeepoutFilter reads), with every keep-out cell
dilated by a margin (only keep-out zones are dilated; walls and obstacles, which the depot mask also
marks, are left as they are)

    m = min(k * sigma, cap),   sigma = sqrt of the largest eigenvalue of the EKF position covariance,
    use_nis: sigma * sqrt(max(1, NIS_ema / 2)), NIS from the /fix innovations against /odometry/filtered.

keep_free: the added margin cells (not the original keep-out cells) within free_r of the EKF estimate
are cleared, a hole that moves with the estimate, so the margin never boxes the robot in while a
passage ahead stays closed. (Before 2026-11-09 the margin itself was lowered to d_est - free_r, which
reopened a passage as the robot approached it; see docs/experiment_log.md.)

k = 0 republishes the mask unchanged (the 'fixed margin' condition: Nav2's own footprint handling
only). Margins are quantized to the mask resolution, and the mask is republished only when the
quantized margin or (with keep_free and a margin) the estimate's cell changes. Also publishes /ft/margin (Float32) and /ft/nis_ema (Float32).
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32, Int32

from common import keepout_only_mask

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def dilate(mask: np.ndarray, r_cells: int) -> np.ndarray:
    if r_cells <= 0:
        return mask.copy()
    h, w = mask.shape
    P = np.pad(mask, r_cells)
    out = np.zeros_like(mask)
    for di in range(-r_cells, r_cells + 1):
        for dj in range(-r_cells, r_cells + 1):
            if di * di + dj * dj <= r_cells * r_cells:
                out |= P[r_cells + di:r_cells + di + h, r_cells + dj:r_cells + dj + w]
    return out


class MarginMask(Node):
    def __init__(self):
        super().__init__("ft_margin_mask")
        self.declare_parameters("", [("k", 3.0), ("use_nis", False), ("cap", 0.6), ("nis_alpha", 0.05),
                                     ("keep_free", True), ("free_r", 0.5)])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.k, self.use_nis, self.cap, self.alpha = g("k"), g("use_nis"), g("cap"), g("nis_alpha")
        self.keep_free, self.free_r = g("keep_free"), g("free_r")
        self.static = None
        self.cache: dict[int, list] = {}
        self.state = None
        self.est = None
        self.nis_ema = 2.0
        self.create_subscription(OccupancyGrid, "/keepout_filter_mask_static", self.on_mask, LATCHED)
        self.create_subscription(Odometry, "/odometry/filtered", self.on_est, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/fix", self.on_fix, 10)
        self.leg = None
        self.create_subscription(Int32, "/ft/leg", self.on_leg, 10)
        self.pub = self.create_publisher(OccupancyGrid, "/keepout_filter_mask", LATCHED)
        self.pub_m = self.create_publisher(Float32, "/ft/margin", 10)
        self.pub_nis = self.create_publisher(Float32, "/ft/nis_ema", 10)
        self.create_timer(0.2, self.update)

    def on_mask(self, msg: OccupancyGrid):
        self.static = msg
        self.grid = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        ko = keepout_only_mask()
        if ko.shape != self.grid.shape:
            raise RuntimeError(f"mask shape {self.grid.shape} != depot keep-out mask {ko.shape}")
        self.ko = ko & (self.grid >= 100)
        self.cache.clear()
        self.state = None
        self.update()

    def on_leg(self, msg: Int32):
        if msg.data != self.leg:          # new leg (or between legs): independent NIS average
            self.leg = msg.data
            self.nis_ema = 2.0

    def on_est(self, msg: Odometry):
        self.est = msg

    def on_fix(self, msg: PoseWithCovarianceStamped):
        if self.est is None:
            return
        y = np.array([msg.pose.pose.position.x - self.est.pose.pose.position.x,
                      msg.pose.pose.position.y - self.est.pose.pose.position.y])
        P = np.array(self.est.pose.covariance).reshape(6, 6)[:2, :2]
        R = np.array(msg.pose.covariance).reshape(6, 6)[:2, :2]
        nis = float(y @ np.linalg.solve(P + R, y))
        self.nis_ema += self.alpha * (nis - self.nis_ema)
        self.pub_nis.publish(Float32(data=self.nis_ema))

    def margin(self) -> float:
        if self.k == 0.0 or self.est is None:
            return 0.0
        P = np.array(self.est.pose.covariance).reshape(6, 6)[:2, :2]
        sigma = float(np.sqrt(max(np.linalg.eigvalsh(P)[-1], 0.0)))
        if self.use_nis:
            sigma *= float(np.sqrt(max(1.0, self.nis_ema / 2.0)))
        return min(self.k * sigma, self.cap)

    def update(self):
        if self.static is None:
            return
        m = self.margin()
        self.pub_m.publish(Float32(data=m))
        info = self.static.info
        res, o = info.resolution, info.origin.position
        b = int(round(m / res))
        cell = None
        if self.keep_free and b > 0 and self.est is not None:
            cell = (int((self.est.pose.pose.position.y - o.y) // res), int((self.est.pose.pose.position.x - o.x) // res))
        if (b, cell) == self.state:
            return
        if b not in self.cache:
            d = dilate(self.ko, b)
            self.cache[b] = (np.where(d & (self.grid < 100), 100, self.grid).astype(np.int8), d & ~self.ko)
        data, added = self.cache[b]
        if cell is not None:
            data = data.copy()
            rc = int(np.ceil(self.free_r / res))
            i0, i1 = max(cell[0] - rc, 0), min(cell[0] + rc + 1, data.shape[0])
            j0, j1 = max(cell[1] - rc, 0), min(cell[1] + rc + 1, data.shape[1])
            if i0 < i1 and j0 < j1:
                ii, jj = np.mgrid[i0:i1, j0:j1]
                disc = (ii - cell[0]) ** 2 + (jj - cell[1]) ** 2 <= rc * rc
                sel = disc & added[i0:i1, j0:j1]
                data[i0:i1, j0:j1][sel] = self.grid[i0:i1, j0:j1][sel]
        out = OccupancyGrid()
        out.header.frame_id = self.static.header.frame_id
        out.header.stamp = self.get_clock().now().to_msg()
        out.info = info
        out.data = data.ravel().tolist()
        self.pub.publish(out)
        self.state = (b, cell)


def main():
    rclpy.init()
    rclpy.spin(MarginMask())


if __name__ == "__main__":
    main()
