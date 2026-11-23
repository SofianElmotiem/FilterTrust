#!/usr/bin/env bash
# Run demo 3 legs headless (no GUI, no recording) with a watchdog. The ROS 2 / Gazebo stack sometimes
# hangs at start-up (world file not found; Nav2 never activating). If no new leg finishes within
# TIMEOUT + 180 s of wall time, everything this script started is stopped and the remaining legs run
# in a fresh stack. Each start is a part OUT_DIR/part_NN with sensor seed SEED + NN; restarts are
# logged in OUT_DIR/runner.log. A part whose first leg has not started after 300 s is restarted too. A leg cut off by a hang has no row in legs.csv and is not counted.
#
#   ros2/run_demo3.sh OUT_DIR LEGS SEED TIMEOUT [launch args...]
#   ros2/run_demo3.sh results/demo3/A 8 1000 240 k:=0.0 scale:=1.0
source /opt/ros/lyrical/setup.bash     # before set -u: the ROS setup reads unset variables
set -u
OUT=$(realpath -m "$1"); LEGS=$2; SEED=$3; TIMEOUT=$4; shift 4
HERE=$(dirname "$(realpath "$0")")
mkdir -p "$OUT"
GZPAT="[g]z_sim_vendor/libexec/gz/sim10/gz-sim"
if pgrep -f "$GZPAT" > /dev/null; then
    echo "Gazebo is already running; stop it first."; exit 1
fi
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/runner.log"; }

stop_stack() {
    kill -INT "$1" 2>/dev/null; sleep 10
    kill $(pgrep -f "$GZPAT") $(pgrep -f "[c]omponent_container.*nav2_container") \
         $(pgrep -f "[r]un_trials.py") $(pgrep -f "[e]kf_node") $(pgrep -f "filtertrust_ros/[a-z_]*_node.py") \
         $(pgrep -f "[p]arameter_bridge") $(pgrep -f "[r]obot_state_publisher") \
         $(pgrep -f "[i]mage_bridge") 2>/dev/null
    sleep 3
    kill -9 "$1" $(pgrep -f "[i]mage_bridge") $(pgrep -f "[c]omponent_container.*nav2_container") 2>/dev/null   # these ignore SIGINT/SIGTERM
    sleep 1
}
started() {   # any sample of leg >= 0 in this part's log
    [ -f "$1/log.csv" ] && awk -F, 'NR==1{for(i=1;i<=NF;i++)if($i=="leg")c=i;next} $c>=0{f=1;exit} END{exit !f}' "$1/log.csv"
}
done_legs() {
    local n=0 f
    for f in "$OUT"/part_*/legs.csv; do [ -f "$f" ] && n=$((n + $(wc -l < "$f") - 1)); done
    echo $n
}

log "start: legs $LEGS seed $SEED timeout $TIMEOUT args $*"
part=0
while [ "$(done_legs)" -lt "$LEGS" ] && [ $part -lt 20 ]; do
    left=$((LEGS - $(done_legs)))
    P=$(printf "%s/part_%02d" "$OUT" $part); mkdir -p "$P"
    log "part $part: $left legs, seed $((SEED + part))"
    ros2 launch "$HERE/launch/filter_lies.launch.py" headless:=True use_rviz:=False trials:="$left" \
        out_dir:="$P" seed:=$((SEED + part)) timeout:="$TIMEOUT" "$@" > "$P/launch.log" 2>&1 &
    L=$!
    t0=$(date +%s); last=$t0; seen=$(done_legs)
    while kill -0 $L 2>/dev/null; do
        sleep 5
        now=$(done_legs)
        [ "$now" -ge "$LEGS" ] && break
        if [ "$now" -gt "$seen" ]; then seen=$now; last=$(date +%s); fi
        if ! started "$P" && [ $(( $(date +%s) - t0 )) -gt 300 ]; then
            log "part $part: no leg started within 300 s (Nav2 not active), restarting"; break
        fi
        if [ $(( $(date +%s) - last )) -gt $((${TIMEOUT%.*} + 180)) ]; then
            log "part $part: no leg finished for $((${TIMEOUT%.*} + 180)) s, restarting"; break
        fi
    done
    stop_stack $L
    part=$((part + 1))
done
log "end: $(done_legs) legs in $part parts"
