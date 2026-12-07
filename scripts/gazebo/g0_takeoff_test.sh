#!/usr/bin/env bash
# G0 "done" check (docs/gazebo_plan.md §4): one PX4 quadrotor (gz_x500) takes off in Gazebo Harmonic, headless.
# Run as the normal user inside Ubuntu-22.04:
#   wsl -d Ubuntu-22.04 -- bash /mnt/c/Users/tokos/Desktop/project/mtp/scripts/gazebo/g0_takeoff_test.sh
# Prints the PX4 boot lines, the local position before / during / after take-off, then shuts PX4 and Gazebo down.
set -u
cd ~/PX4-Autopilot
B=./build/px4_sitl_default/bin
LOG=/tmp/px4_takeoff.log

cleanup() { $B/px4-shutdown >/dev/null 2>&1; sleep 2; pkill -f px4_sitl_default/bin/px4 ; pkill -f "gz sim" ; true; }
trap cleanup EXIT

HEADLESS=1 PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 $B/px4 -d > "$LOG" 2>&1 &

for i in $(seq 1 60); do grep -q "Startup script returned successfully" "$LOG" && break; sleep 1; done
# [Eng] (D90/E45) No ground station (QGroundControl) is used: our ROS 2 node is the controller. With NAV_DLL_ACT > 0
# PX4 refuses to arm without a GCS link ("Preflight Fail: No connection to the GCS"), so it is set to 0 in SITL.
$B/px4-param set NAV_DLL_ACT 0
echo "waiting for PX4 to be ready for take-off ..."
for i in $(seq 1 120); do grep -q "Ready for takeoff" "$LOG" && break; sleep 1; done
grep -E "INFO  \[(init|gz_bridge|px4)\]|Ready for takeoff|ERROR|WARN" "$LOG" | head -20
grep -q "Ready for takeoff" "$LOG" || { echo "TAKEOFF TEST FAILED: PX4 not ready after 120 s"; tail -30 "$LOG"; exit 1; }

pos() { $B/px4-listener vehicle_local_position -n 1 | grep -E "^\s+(x|y|z|vz):" | tr -s ' ' | tr '\n' ' '; echo; }
echo "before take-off: $(pos)"
$B/px4-commander takeoff
for t in 5 10 15; do sleep 5; echo "t+${t}s: $(pos)"; done
Z=$($B/px4-listener vehicle_local_position -n 1 | awk '$1=="z:"{print $2}')
echo "altitude after 15 s: $(awk -v z="$Z" 'BEGIN{printf "%.2f m", -z}')"
$B/px4-commander land
sleep 12
echo "after land: $(pos)"
awk -v z="$Z" 'BEGIN{ if (-z > 1.5) print "TAKEOFF TEST PASSED"; else print "TAKEOFF TEST FAILED: altitude too low" }'
