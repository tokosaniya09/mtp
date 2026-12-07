#!/usr/bin/env bash
# G3 flights (docs/gazebo_plan.md): the G2 set-up with the noisy camera (0.5 px, note 7 + note 8 filter), UWB and
# the gap timetable; followers on our estimator (ours_c1t), the Kalman baseline (kf) or never losing the camera
# (always). Run as the normal user inside Ubuntu-22.04:
#   bash fly_g3.sh <seed> <scenario A2|A5> <method always|ours_c1t|kf> [more methods ...]
# One flight per method, one after the other; writes results/gazebo/g3/g3_<scenario>_<method>_seed<seed>.{npz,log}.
set -u
# On battery Windows throttles the CPU and the follower processes fall behind PX4 + Gazebo (E54): refuse to fly.
BAT=$(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Battery).BatteryStatus" 2>/dev/null | tr -dc '0-9')
if [ "$BAT" = "1" ] && [ "${ALLOW_BATTERY:-0}" != "1" ]; then
    echo "NOT FLYING: the laptop is on battery (plug in the charger; ALLOW_BATTERY=1 to override)"; exit 2
fi
SEED="$1"; SCEN="$2"; shift 2
# Simulation speed (E55): Gazebo + PX4 run at this fraction of real time, so the follower processes get more wall
# time per simulated second; physics and the method are unchanged (everything uses simulation time).
export PX4_SIM_SPEED_FACTOR="${SPEED:-0.5}"
echo "simulation speed factor $PX4_SIM_SPEED_FACTOR"
REPO=/mnt/c/Users/tokos/Desktop/project/mtp
OUT=$REPO/results/gazebo/g3
mkdir -p "$OUT"
set +u; source /opt/ros/humble/setup.bash; source ~/ros2_px4_ws/install/setup.bash; set -u
(cd ~/ros2_px4_ws && colcon build --symlink-install --packages-select vsfc_ros > /tmp/colcon_vsfc_ros.log 2>&1) \
    || { echo "colcon build failed, see /tmp/colcon_vsfc_ros.log"; exit 1; }
set +u; source ~/ros2_px4_ws/install/setup.bash; set -u
POSES=$(python3 -m vsfc_ros.g2_formation --spawn --seed "$SEED" 2>/dev/null | tail -1)
for METHOD in "$@"; do
    SC=$SCEN; [ "$METHOD" = "always" ] && SC=always
    echo "=== seed $SEED, $SC, $METHOD: spawn $POSES"
    bash $REPO/scripts/gazebo/sitl_stack.sh start --poses "$POSES" || exit 1
    PYTHONUNBUFFERED=1 timeout 1800 ros2 run vsfc_ros g2_formation --ros-args -p seed:=$SEED -p out_dir:=$OUT \
        -p method:=$METHOD -p scenario:=$SC 2>&1 \
        | grep --line-buffered -v -E "UserWarning|warnings.warn" | tee "$OUT/g3_${SC}_${METHOD}_seed$SEED.log"
    bash $REPO/scripts/gazebo/sitl_stack.sh stop
done
