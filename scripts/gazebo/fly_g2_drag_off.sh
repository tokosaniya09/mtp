#!/usr/bin/env bash
# G2 diagnostic (G-OQ2, D93): one G2 flight with the x500's rotor drag switched off, to test whether drag explains
# the larger formation error in Gazebo. The model file is backed up, the four rotorDragCoefficient values are set
# to 0, and the original file is restored afterwards in every case (checked byte for byte).
#   bash fly_g2_drag_off.sh [seed]          -> results/gazebo/g2/drag_off/g2_seed<seed>.npz
set -u
SEED="${1:-100}"
SDF=~/PX4-Autopilot/Tools/simulation/gz/models/x500/model.sdf
BAK=/tmp/x500_model.sdf.orig
cp "$SDF" "$BAK"
restore() {
    cp "$BAK" "$SDF"
    cmp -s "$BAK" "$SDF" && echo "x500 model restored (drag on again): $(grep -c '8.06428e-05' "$SDF") drag lines" \
        || echo "WARNING: x500 model NOT restored, backup in $BAK"
}
trap restore EXIT
sed -i 's|<rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>|<rotorDragCoefficient>0.0</rotorDragCoefficient>|' "$SDF"
echo "drag off: $(grep -c '<rotorDragCoefficient>0.0</rotorDragCoefficient>' "$SDF") of 4 rotors"
bash /mnt/c/Users/tokos/Desktop/project/mtp/scripts/gazebo/fly_g2.sh "$SEED" --headless drag_off
