#!/usr/bin/env bash
# Start / stop the SITL stack used from G1 on (docs/gazebo_plan.md): PX4 v1.18 SITL + Gazebo Harmonic (x500) and the
# Micro XRCE-DDS Agent that connects PX4 to ROS 2. Run as the normal user inside Ubuntu-22.04:
#   bash sitl_stack.sh start [--gui]    # headless by default; logs /tmp/px4_sitl.log, /tmp/xrce_agent.log
#   bash sitl_stack.sh stop
#   bash sitl_stack.sh status
# [Eng] NAV_DLL_ACT = 0 (no ground station; our ROS 2 node is the controller, E45).
set -u
PX4_DIR=~/PX4-Autopilot
B=$PX4_DIR/build/px4_sitl_default/bin
AGENT=~/ros2_px4_ws/install/microxrcedds_agent/bin/MicroXRCEAgent

stop() {
    (cd "$PX4_DIR" && $B/px4-shutdown >/dev/null 2>&1); sleep 2
    pkill -f px4_sitl_default/bin/px4; pkill -f "gz sim"; pkill -f MicroXRCEAgent; true
}

case "${1:-}" in
start)
    stop >/dev/null 2>&1
    rm -f /tmp/px4_sitl.log /tmp/xrce_agent.log
    export PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500
    [ "${2:-}" = "--gui" ] || export HEADLESS=1
    (cd "$PX4_DIR" && nohup $B/px4 -d > /tmp/px4_sitl.log 2>&1 &)
    # The agent links ROS 2's Fast DDS (needs the ROS environment; its setup file fails under set -u) and its own
    # library, which is not on the workspace's library path (plain CMake package).
    (set +u; source /opt/ros/humble/setup.bash
        export LD_LIBRARY_PATH="$(dirname "$AGENT")/../lib:${LD_LIBRARY_PATH:-}"
        nohup "$AGENT" udp4 -p 8888 > /tmp/xrce_agent.log 2>&1 &)
    for i in $(seq 1 90); do grep -q "Startup script returned successfully" /tmp/px4_sitl.log && break; sleep 1; done
    (cd "$PX4_DIR" && $B/px4-param set NAV_DLL_ACT 0 >/dev/null)
    for i in $(seq 1 90); do grep -q "Ready for takeoff" /tmp/px4_sitl.log && break; sleep 1; done
    grep -q "Ready for takeoff" /tmp/px4_sitl.log && echo "SITL READY" || { echo "SITL NOT READY"; tail -20 /tmp/px4_sitl.log; exit 1; }
    ;;
stop)
    stop; echo "SITL STOPPED" ;;
status)
    pgrep -af "px4_sitl_default/bin/px4|gz sim|MicroXRCEAgent" | grep -v pgrep || echo "nothing running" ;;
*)
    echo "usage: $0 start [--gui] | stop | status"; exit 2 ;;
esac
