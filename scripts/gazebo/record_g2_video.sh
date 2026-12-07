#!/usr/bin/env bash
# G2 demo video [Eng]: one G2 flight (leader + two followers, paper controller, exact sensing) with the Gazebo window
# open and the camera following the leader; the window is captured frame by frame through Gazebo's screenshot
# service and the frames are joined into an MP4 with ffmpeg. Run as the normal user inside Ubuntu-22.04 (needs WSLg):
#   bash record_g2_video.sh [seed]               # fly + capture + assemble
#   bash record_g2_video.sh [seed] --assemble    # assemble again from the frames in ~/g2_frames
# Writes media/gazebo/g2_seed<seed>.mp4; flight data go to results/gazebo/g2/video/ (not the result folders).
# Why screenshots: Gazebo 8's VideoRecorder can only be started from its button (no /gui/record_video service);
# without GPU access in WSL the window renders in software at ~1.5 frames/s, so the video is a time-lapse.
set -u
SEED="${1:-100}"
REPO=/mnt/c/Users/tokos/Desktop/project/mtp
OUT=$REPO/results/gazebo/g2/video
MEDIA=$REPO/media/gazebo
FRAMES=$HOME/g2_frames      # not /tmp: Ubuntu empties /tmp when WSL restarts the distribution
SPEED=4                     # playback speed-up of the time-lapse
mkdir -p "$OUT" "$MEDIA"

assemble() {
    local n dur fps
    n=$(ls $FRAMES/*.png | wc -l)
    dur=$(python3 - "$FRAMES" <<'PY'
import os, sys, datetime as d
f = sorted(os.listdir(sys.argv[1]))
def t(s):                                   # file names: 2026-12-07T17:58:29.41604012.png
    a, b = s[:-4].split(".")
    return d.datetime.fromisoformat(a) + d.timedelta(seconds=float("0." + b))
print((t(f[-1]) - t(f[0])).total_seconds())
PY
)
    fps=$(python3 -c "print(round($n / $dur * $SPEED, 2))")
    echo "frames $n over $dur s -> $fps frames/s at ${SPEED}x"
    ffmpeg -y -loglevel error -framerate "$fps" -pattern_type glob -i "$FRAMES/*.png" \
        -vf "crop=trunc(iw*0.7/2)*2:trunc(iw*0.7*9/32)*2:iw*0.15:ih*0.52-iw*0.7*9/32,scale=1280:-2,drawtext=text='PX4 SITL + Gazebo  |  leader + 2 followers, paper controller  |  ${SPEED}x speed':x=12:y=12:fontsize=18:fontcolor=black:box=1:boxcolor=white@0.7:boxborderw=6" \
        -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -movflags +faststart -an "$MEDIA/g2_seed${SEED}.mp4"
    ls -la "$MEDIA/g2_seed${SEED}.mp4"
}
if [ "${2:-}" = "--assemble" ]; then assemble; exit 0; fi

CFG=/tmp/g2_record_gui.config      # the user's default Gazebo GUI, no start/exit dialogs
sed -e 's|show_again="true"|show_again="false"|' \
    -e 's|<dialog_on_exit>true</dialog_on_exit>|<dialog_on_exit>false</dialog_on_exit>|' \
    ~/.gz/sim/8/gui.config > "$CFG"

set +u; source /opt/ros/humble/setup.bash; source ~/ros2_px4_ws/install/setup.bash; set -u
set +u; source ~/PX4-Autopilot/build/px4_sitl_default/rootfs/gz_env.sh; set -u
POSES=$(python3 -m vsfc_ros.g2_formation --spawn --seed "$SEED" 2>/dev/null | tail -1)
echo "spawn poses (ENU): $POSES"
bash $REPO/scripts/gazebo/sitl_stack.sh start --poses "$POSES" || exit 1      # server headless; window below

gz sim -g --gui-config "$CFG" > /tmp/g2_gui.log 2>&1 &
GUI_PID=$!
for k in $(seq 60); do gz service -l 2>/dev/null | grep -q "/gui/screenshot" && break; sleep 1; done
sleep 3
# camera: follow the leader (x500_1) from behind-left and above, looking at it
gz topic -t /gui/track -m gz.msgs.CameraTrack -p 'track_mode: FOLLOW_LOOK_AT, follow_target: {name: "x500_1"},
    track_target: {name: "x500_1"}, follow_offset: {x: -8, y: -8, z: 3}, follow_pgain: 0.2, track_pgain: 0.2'

PYTHONUNBUFFERED=1 timeout 900 ros2 run vsfc_ros g2_formation --ros-args -p seed:=$SEED -p out_dir:=$OUT 2>&1 \
    | grep --line-buffered -v -E "UserWarning|warnings.warn" | tee "$OUT/g2_seed$SEED.log" &
FLY_PID=$!
rm -rf $FRAMES; mkdir -p $FRAMES
sleep 5
while pgrep -f "vsfc_ros/g2_formation|lib/vsfc_ros/g2_formation" > /dev/null; do
    gz service -s /gui/screenshot --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean --timeout 2000 \
        --req "data: \"$FRAMES\"" > /dev/null 2>&1
done
wait $FLY_PID
kill $GUI_PID 2>/dev/null
bash $REPO/scripts/gazebo/sitl_stack.sh stop
assemble
