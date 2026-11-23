# ROS 2 / Gazebo / Nav2 transfer check

<p align="center"><img src="../docs/media/gazebo_depot.jpg" width="640" alt="TurtleBot 4 in the Nav2 depot world, seen from above in Gazebo"></p>

Does the classical result of the 2D study (a keep-out margin that grows with the EKF covariance avoids risky
passages, an overconfident filter undoes this, NIS-based inflation restores it) carry over to a standard
navigation stack? Plans and outcomes: [`docs/experiment_log.md`](../docs/experiment_log.md), entries
"demo 3" from 2026-11-08 on. **Outcome: negative**: the widened zones made Nav2 give up rather than detour.

<p align="center"><img src="../docs/media/demo_ros2.gif" width="560" alt="Two runs in the depot: with Nav2's zones the robot drives through the passage; with zones widened by the covariance Nav2 gives up"></p>

<p align="center"><img src="../docs/media/gazebo_demo.gif" width="720" alt="Animation: the TurtleBot 4 in Gazebo, then RViz views of a run with Nav2's keep-out zones as mapped and one with the zones widened by the covariance."></p>

One recorded run per condition, from the Gazebo overhead camera and RViz (made with `record_demo3.sh`; illustration
only; [full-quality MP4](../docs/media/gazebo_demo.mp4)).

The logged runs are in `data/results.tar.xz` (`results/ros2/{A,B,C,D}`, one folder per condition:
A Nav2's zones, B widened, C widened with an overconfident filter, D widened with an overconfident filter and
NIS). Analysis: `scripts/analyze_demo3.py results/ros2/{A,B,C,D}` and `scripts/test_demo3.py results/ros2`.

ROS 2 Lyrical, Gazebo (gz-sim 10), Nav2 1.5.2 with its default parameters, TurtleBot 4 in the Nav2 depot
world, `robot_localization` EKF, all from the official Lyrical packages (`nav2_bringup`,
`nav2_minimal_tb4_sim`, `robot_localization`). Nothing here needs to be built: the nodes are plain Python
scripts run with the system Python after sourcing ROS 2.

## How it works

| file | role |
|---|---|
| `launch/filter_lies.launch.py` | Gazebo + Nav2 (keep-out filter on, no AMCL) + the EKF + the nodes below |
| `filtertrust_ros/sensors_node.py` | noisy odometry (the 2D study's noise, 10 Hz) and position fixes (σ 0.1 m, 5 Hz) that drop out inside a shadow circle; reported covariances scaled by the mis-tuning factor |
| `filtertrust_ros/margin_mask_node.py` | dilates Nav2's keep-out zones by min(kσ, cap), optionally with NIS inflation, and republishes the mask Nav2's keep-out filter reads; a small hole around the estimate keeps the robot from being boxed in |
| `filtertrust_ros/run_trials.py` | drives the legs: teleport to the start, reset the EKF, send the Nav2 goal, record the result |
| `filtertrust_ros/logger_node.py` | 10 Hz log of ground truth, estimate, covariance, margin, NIS and keep-out entry |
| `run_demo3.sh` | runs N legs headless, restarting the stack if it hangs at start-up (a hung start never cuts off a leg) |
| `record_demo3.sh`, `filtertrust_ros/overhead_cam.py`, `rviz/` | recording: a Gazebo overhead camera (server-side, no screen capture) and the RViz window |
| `params/` | Nav2 parameters for the demo, the EKF configuration |

Coordinates are in the depot map frame, which is the Gazebo world frame shifted by (15.1, 7.68) m.

## Run

```bash
source /opt/ros/lyrical/setup.bash
# one condition, 8 legs, sensor seed 8000, 240 s per leg (here: plain Nav2 keep-out mask, calibrated filter)
ros2/run_demo3.sh results/demo3/A 8 8000 240 k:=0.0 scale:=1.0 q_nom:=0.25 \
    shadow_x:=16.0 shadow_r:=3.0 start_x:=9.0 goal_x:=29.0 cap:=0.8
# analysis (venv)
env -u PYTHONPATH .venv/bin/python scripts/analyze_demo3.py results/demo3/A
```

Launch arguments: `k` margin in σ (0 = Nav2's plain mask), `scale` filter mis-tuning (0.25 = overconfident),
`use_nis` NIS inflation, `q_nom` nominal process noise, `cap` largest margin (m), `shadow_*`, `start_*`,
`goal_*`, `timeout`, `seed`, `trials`, `headless`, `use_rviz`. See the launch file's docstring.

Recording one leg with video (needs a display; RViz runs under XWayland):

```bash
ros2/record_demo3.sh media/B 1 k:=3.0 scale:=1.0 q_nom:=0.25 shadow_x:=16.0 shadow_r:=3.0 \
    start_x:=9.0 goal_x:=29.0 cap:=0.8 seed:=9000
```

## Practical notes

- Some processes (`image_bridge`, Nav2's component container) survive SIGINT and SIGTERM and break the next
  start; the scripts kill them. Check that none are left before a run:
  `ps -eo pid,cmd | grep -E "/opt/ros/lyrical|filtertrust_ros"`.
- The stack hangs at start-up in a large share of starts (Nav2 never becomes active); `run_demo3.sh` and
  `record_demo3.sh` restart it after 300 s without a started leg.
- With `robot_localization`'s default process noise the filter is far too cautious in the shadow (NEES about
  0.1); `q_nom` scales it, and the plans calibrate it on the in-shadow NEES.
- `QT_QPA_PLATFORM=xcb` is needed for the Gazebo and RViz GUIs under Wayland.

## Nav2 with keep-out zones on its own

```bash
QT_QPA_PLATFORM=xcb ros2 launch nav2_bringup tb4_simulation_launch.py headless:=False \
  params_file:=ros2/params/nav2_params_tb4.yaml
```

`params/nav2_params_tb4.yaml` is Nav2's default `nav2_params.yaml` with one change: AMCL gets the start pose.
Keep-out zones in map coordinates (from the mask, without the walls): x 16.5–17.9 / 20.3–21.8 / 24.2–25.5 for
y 7.8–13.1; x 17.6–27.2, y 2.4–6.3; x 27.5–28.9, y 11.0–15.0.
