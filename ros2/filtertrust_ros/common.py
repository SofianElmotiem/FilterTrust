"""Shared helpers for the FilterTrust ROS 2 demo (run with the system Python after sourcing ROS 2).

Frames: Gazebo world -> depot map frame is a pure shift by MAP_OFFSET (derivation in
ros2/params/nav2_params_tb4.yaml). Keep-out zones come from Nav2's depot keep-out mask, minus the
cells that are walls or obstacles in the occupancy map, like the zones the 2D study uses.
"""

import re
from pathlib import Path

import numpy as np

MAP_OFFSET = np.array([15.1, 7.68])
MAPS = Path("/opt/ros/lyrical/share/nav2_bringup/maps")
RES = 0.05


def read_pgm(path: Path) -> np.ndarray:
    b = path.read_bytes()
    toks, i = [], 0
    while len(toks) < 4:
        m = re.match(rb"\s*(#[^\n]*\n|\S+)", b[i:])
        i += m.end()
        if not m.group(1).startswith(b"#"):
            toks.append(m.group(1))
    w, h = int(toks[1]), int(toks[2])
    return np.frombuffer(b[i + 1:i + 1 + w * h], np.uint8).reshape(h, w)


def keepout_only_mask() -> np.ndarray:
    """Bool grid in map-frame row order (row 0 = y 0), True where a keep-out zone is that is not a
    wall or obstacle of the occupancy map."""
    k = read_pgm(MAPS / "depot_keepout.pgm")[::-1]
    m = read_pgm(MAPS / "depot.pgm")[::-1]
    return (k < 100) & (m > 250)


def in_mask(mask: np.ndarray, x: float, y: float) -> bool:
    i, j = int(y / RES), int(x / RES)
    return 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and bool(mask[i, j])


def yaw_from_quat(q) -> float:
    return float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))


def wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)
