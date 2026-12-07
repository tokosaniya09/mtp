#!/usr/bin/env bash
# Start / stop the SITL stack used from G1 on (docs/gazebo_plan.md): PX4 v1.18 SITL + Gazebo Harmonic (x500) and the
# Micro XRCE-DDS Agent that connects PX4 to ROS 2. Run as the normal user inside Ubuntu-22.04:
#   bash sitl_stack.sh start [--gui]                         # one vehicle, instance 0, topics /fmu/...
#   bash sitl_stack.sh start [--gui] --poses "x,y;x,y;x,y"   # one vehicle per pose (Gazebo ENU, m), instances 1..N,
#                                                            # topics /px4_<i>/fmu/..., MAVLink system id i + 1
#   bash sitl_stack.sh stop
#   bash sitl_stack.sh status
# Logs: /tmp/px4_sitl.log (instance 0) or /tmp/px4_sitl_<i>.log, and /tmp/xrce_agent.log.
# [Eng] NAV_DLL_ACT = 0 on every instance (no ground station; our ROS 2 node is the controller, E45).
set -u
PX4_DIR=~/PX4-Autopilot
B=$PX4_DIR/build/px4_sitl_default/bin
AGENT=~/ros2_px4_ws/install/microxrcedds_agent/bin/MicroXRCEAgent

stop() {
    pkill -f px4_sitl_default/bin/px4; pkill -f "gz sim"; pkill -f MicroXRCEAgent; sleep 2
    pkill -9 -f px4_sitl_default/bin/px4; pkill -9 -f "gz sim"; pkill -9 -f MicroXRCEAgent; true
}

wait_for() {   # wait_for <log> <text> <seconds>   (local counter: the caller's loop variable must not change)
    local k
    for k in $(seq 1 "$3"); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 1; done; return 1
}

start_agent() {
    # The agent links ROS 2's Fast DDS (needs the ROS environment; its setup file fails under set -u) and its own
    # library, which is not on the workspace's library path (plain CMake package).
    (set +u; source /opt/ros/humble/setup.bash
        export LD_LIBRARY_PATH="$(dirname "$AGENT")/../lib:${LD_LIBRARY_PATH:-}"
        nohup "$AGENT" udp4 -p 8888 > /tmp/xrce_agent.log 2>&1 &)
}

case "${1:-}" in
start)
    shift
    GUI=0; POSES=""
    while [ $# -gt 0 ]; do
        case "$1" in --gui) GUI=1 ;; --poses) POSES="$2"; shift ;; esac; shift
    done
    stop >/dev/null 2>&1
    rm -f /tmp/px4_sitl*.log /tmp/xrce_agent.log
    export PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500
    [ "$GUI" = 1 ] || export HEADLESS=1
    start_agent
    if [ -z "$POSES" ]; then
        (cd "$PX4_DIR" && nohup $B/px4 -d > /tmp/px4_sitl.log 2>&1 &)
        wait_for /tmp/px4_sitl.log "Startup script returned successfully" 90
        (cd "$PX4_DIR" && $B/px4-param set NAV_DLL_ACT 0 >/dev/null)
        wait_for /tmp/px4_sitl.log "Ready for takeoff" 90 && echo "SITL READY" || { echo "SITL NOT READY"; tail -20 /tmp/px4_sitl.log; exit 1; }
    else
        IFS=';' read -ra P <<< "$POSES"
        i=0
        for pose in "${P[@]}"; do
            i=$((i + 1))
            # instance 1 starts Gazebo; the others join the running world
            (cd "$PX4_DIR" && PX4_GZ_MODEL_POSE="$pose" nohup $B/px4 -i $i -d > /tmp/px4_sitl_$i.log 2>&1 &)
            wait_for /tmp/px4_sitl_$i.log "Startup script returned successfully" 90 || { echo "instance $i did not start"; tail -20 /tmp/px4_sitl_$i.log; exit 1; }
            (cd "$PX4_DIR" && $B/px4-param --instance $i set NAV_DLL_ACT 0 >/dev/null)
        done
        for k in $(seq 1 $i); do
            wait_for /tmp/px4_sitl_$k.log "Ready for takeoff" 120 || { echo "instance $k NOT READY"; tail -20 /tmp/px4_sitl_$k.log; exit 1; }
        done
        echo "SITL READY ($i vehicles)"
    fi
    ;;
stop)
    stop; echo "SITL STOPPED" ;;
status)
    pgrep -af "px4_sitl_default/bin/px4|gz sim|MicroXRCEAgent" | grep -v pgrep || echo "nothing running" ;;
*)
    echo "usage: $0 start [--gui] [--poses \"x,y;...\"] | stop | status"; exit 2 ;;
esac
