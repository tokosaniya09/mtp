#!/usr/bin/env bash
# Start one PX4 quadrotor (x500) in Gazebo Harmonic with the 3D window (G0 check, docs/gazebo_plan.md).
#   wsl -d Ubuntu-22.04 -- bash /mnt/c/Users/tokos/Desktop/project/mtp/scripts/gazebo/start_gz_x500.sh
# Interactive: gives the PX4 console ("pxh>"); type  commander takeoff , then  commander land , then  shutdown .
# With --daemon: runs in the background (log /tmp/px4_gui.log); then --takeoff, --land, and --stop to end it.
cd ~/PX4-Autopilot || exit 1
B=./build/px4_sitl_default/bin
if [ "${1:-}" = "--takeoff" ] || [ "${1:-}" = "--land" ]; then
    exec $B/px4-commander "${1#--}"
fi
if [ "${1:-}" = "--stop" ]; then
    $B/px4-shutdown >/dev/null 2>&1; sleep 2; pkill -f px4_sitl_default/bin/px4; pkill -f "gz sim"; exit 0
fi
export PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500
if [ "${1:-}" = "--daemon" ]; then
    exec $B/px4 -d > /tmp/px4_gui.log 2>&1
fi
exec $B/px4
