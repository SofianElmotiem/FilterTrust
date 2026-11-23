#!/usr/bin/env bash
# Record demo 3 ("the filter lies") without a screen recorder:
#  - 3D view: a fixed overhead camera rendered by the Gazebo server (filtertrust_ros/overhead_cam.py),
#    frames piped straight into GStreamer, video time = simulation time. Gazebo runs headless.
#  - RViz (true pose, EKF estimate + covariance, shadow, costmaps with the keep-out margin): its
#    window, captured with GStreamer ximagesrc (RViz runs on XWayland). If that capture dies (e.g. the
#    window is resized), it restarts into a new segment rviz_NN.webm.
# Stops once every leg has a row in legs.csv. If no leg has started 300 s after launch (the stack sometimes hangs
# at start-up, Nav2 never activating), everything is stopped, the attempt's files are deleted (no leg in them)
# and the stack is started again, up to 5 attempts.
#
#   ros2/record_demo3.sh OUT_DIR LEGS [launch args...]
#   ros2/record_demo3.sh media/overconf_k3 2 scale:=0.25 k:=3.0
#
# Output: OUT_DIR/overhead.webm, rviz_NN.webm, log.csv, legs.csv, launch.log, record.log.
source /opt/ros/lyrical/setup.bash     # before set -u: the ROS setup reads unset variables
set -u
OUT=$(realpath -m "$1"); LEGS=$2; shift 2
HERE=$(dirname "$(realpath "$0")")
FPS=${FPS:-15}
mkdir -p "$OUT"
export QT_QPA_PLATFORM=xcb
GZPAT="[g]z_sim_vendor/libexec/gz/sim10/gz-sim"
if pgrep -f "$GZPAT" > /dev/null; then   # a second 'depot' world would answer our service calls
    echo "Gazebo is already running (pids $(pgrep -f "$GZPAT" | tr '\n' ' ')); stop it first."; exit 1
fi

started() {   # any sample of leg >= 0 in log.csv
    [ -f "$OUT/log.csv" ] && awk -F, 'NR==1{for(i=1;i<=NF;i++)if($i=="leg")c=i;next} $c>=0{f=1;exit} END{exit !f}' "$OUT/log.csv"
}
for attempt in 1 2 3 4 5; do
    rm -f "$OUT"/*.webm "$OUT/log.csv" "$OUT/legs.csv"
    ros2 launch "$HERE/launch/filter_lies.launch.py" headless:=True use_rviz:=True trials:="$LEGS" \
        out_dir:="$OUT" "$@" > "$OUT/launch.log" 2>&1 &
    LAUNCH=$!

    # Overhead camera as soon as the world's create service exists.
    for _ in $(seq 1 60); do gz service -l 2>/dev/null | grep -q "^/world/depot/create$" && break; sleep 2; done
    /usr/bin/python3 "$HERE/filtertrust_ros/overhead_cam.py" "$OUT/overhead.webm" --rate "$FPS" >> "$OUT/record.log" 2>&1 &
    CAM=$!

    # RViz window capture, restarted into a new segment if it dies.
    rviz_loop() {
        local i=0 id
        while [ ! -e "$OUT/.stop" ]; do
            id=$(xwininfo -root -tree 2>/dev/null | grep -E ' - RViz": \("rviz2"' | grep -oE '0x[0-9a-f]+' | head -1)
            if [ -z "$id" ]; then sleep 2; continue; fi
            sleep 3                              # let RViz apply its window geometry
            gst-launch-1.0 -q -e ximagesrc xid="$id" use-damage=false show-pointer=false \
                ! video/x-raw,framerate=$FPS/1 ! videoconvert \
                ! vp8enc deadline=1 cpu-used=8 threads=2 target-bitrate=3000000 ! webmmux \
                ! filesink location="$OUT/$(printf 'rviz_%02d.webm' $i)" >> "$OUT/record.log" 2>&1 &
            echo $! > "$OUT/.rviz_pid"
            wait $!
            i=$((i + 1))
            sleep 1
        done
    }
    rm -f "$OUT/.stop"
    rviz_loop &
    LOOP=$!
    echo "recording to $OUT"

    T0=$(date +%s); HUNG=0
    while kill -0 $LAUNCH 2>/dev/null; do
        n=0; [ -f "$OUT/legs.csv" ] && n=$(($(wc -l < "$OUT/legs.csv") - 1))
        [ "$n" -ge "$LEGS" ] && break
        if ! started && [ $(( $(date +%s) - T0 )) -gt 300 ]; then HUNG=1; echo "no leg started within 300 s"; break; fi
        sleep 5
    done
    sleep 3
    touch "$OUT/.stop"
    kill -INT "$(cat "$OUT/.rviz_pid" 2>/dev/null)" $CAM 2>/dev/null
    wait $LOOP $CAM 2>/dev/null
    rm -f "$OUT/.stop" "$OUT/.rviz_pid"
    kill -INT $LAUNCH 2>/dev/null; sleep 10
    kill $(pgrep -f "$GZPAT") 2>/dev/null   # gz-sim outlives ros2 launch; none ran before we started
    kill $(pgrep -f "[r]viz2 -d $HERE") $(pgrep -f "[c]omponent_container.*nav2_container") \
         $(pgrep -f "[i]mage_bridge") $(pgrep -f "[p]arameter_bridge") $(pgrep -f "[r]obot_state_publisher") 2>/dev/null
    sleep 3
    kill $(pgrep -f "[e]kf_node") $(pgrep -f "filtertrust_ros/[a-z_]*_node.py") $(pgrep -f "[r]un_trials.py") 2>/dev/null
    sleep 2
    kill -9 $LAUNCH $(pgrep -f "[i]mage_bridge") $(pgrep -f "[c]omponent_container.*nav2_container") \
         $(pgrep -f "filtertrust_ros/[a-z_]*_node.py") $(pgrep -f "[r]un_trials.py") 2>/dev/null   # these ignore SIGINT/SIGTERM and keep ros2 launch alive
    [ $HUNG -eq 0 ] && break
    echo "attempt $attempt hung at start-up, restarting" | tee -a "$OUT/record.log"
    sleep 5
done
echo "done:"; ls -la "$OUT"
