#!/usr/bin/env bash
# One G2 flight (docs/gazebo_plan.md): three x500 spawned under their start points, then the g2_formation node.
# Run as the normal user inside Ubuntu-22.04:
#   bash fly_g2.sh [seed] [--gui|--headless] [subfolder]
# Writes results/gazebo/g2[/subfolder]/g2_seed<seed>.npz and .log; stops the stack at the end.
set -u
SEED="${1:-100}"
GUI=""; [ "${2:-}" = "--gui" ] && GUI="--gui"
REPO=/mnt/c/Users/tokos/Desktop/project/mtp
OUT=$REPO/results/gazebo/g2${3:+/$3}
mkdir -p "$OUT"
set +u; source /opt/ros/humble/setup.bash; source ~/ros2_px4_ws/install/setup.bash; set -u
POSES=$(python3 -m vsfc_ros.g2_formation --spawn --seed "$SEED" 2>/dev/null | tail -1)
echo "spawn poses (ENU): $POSES"
bash $REPO/scripts/gazebo/sitl_stack.sh start $GUI --poses "$POSES" || exit 1
PYTHONUNBUFFERED=1 timeout 900 ros2 run vsfc_ros g2_formation --ros-args -p seed:=$SEED -p out_dir:=$OUT 2>&1 \
    | grep --line-buffered -v -E "UserWarning|warnings.warn" | tee "$OUT/g2_seed$SEED.log"
bash $REPO/scripts/gazebo/sitl_stack.sh stop
