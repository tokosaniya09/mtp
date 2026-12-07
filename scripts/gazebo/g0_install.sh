#!/usr/bin/env bash
# G0 install for the Gazebo + PX4 SITL validation (docs/gazebo_plan.md, D88). [Eng]
#   1. Ubuntu update + ROS 2 apt source        2. ROS 2 Humble (desktop + dev tools)
#   3. PX4-Autopilot v1.18.0 (clone)           4. PX4 dependencies + Gazebo Harmonic (Tools/setup/ubuntu.sh --no-nuttx)
#   5. PX4 SITL build (make px4_sitl)          6. Micro XRCE-DDS Agent v2.4.2 (ROS 2 <-> PX4 bridge)
# Run as root inside the Ubuntu-22.04 WSL distribution (root avoids the sudo password; user files are made as <user>):
#   wsl -d Ubuntu-22.04 -u root -- bash /mnt/c/Users/tokos/Desktop/project/mtp/scripts/gazebo/g0_install.sh tokosaniya
# Every step is skipped when already done, so the script can simply be rerun after a failure.
# Versions checked against the PX4 docs on 2026-12-07 (gazebo_plan.md status line).
set -Eeuo pipefail

U="${1:-tokosaniya}"
H="/home/$U"
PX4_TAG=v1.18.0
XRCE_TAG=v2.4.2
ROS_APT_SOURCE_VERSION=1.3.0
JOBS="${JOBS:-3}"                       # compile jobs: WSL has 3.8 GB RAM shared with the other distributions
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
APT_OPTS=(-y -q -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold)

# PX4's requirements.txt has an unpinned pandas, which would pull numpy 2 into ~/.local and break the ROS 2 Humble
# packages built against numpy 1.x. Cap numpy for every pip call in this script.
echo "numpy<2" > /tmp/g0_pip_constraints.txt
chmod 644 /tmp/g0_pip_constraints.txt
export PIP_CONSTRAINT=/tmp/g0_pip_constraints.txt

step() { echo; echo "=== $(date '+%F %T') $*"; }
as_user() { sudo -u "$U" -H env PIP_CONSTRAINT="$PIP_CONSTRAINT" bash -c "$1"; }
trap 'echo "=== $(date "+%F %T") FAILED at line $LINENO (exit $?)"' ERR

step "0 start: user $U, PX4 $PX4_TAG, XRCE agent $XRCE_TAG, jobs $JOBS"
lsb_release -ds; nproc; free -h | head -2; df -h / | tail -1

step "1 Ubuntu update + ROS 2 apt source"
apt-get update -q
apt-get upgrade "${APT_OPTS[@]}"
apt-get install "${APT_OPTS[@]}" software-properties-common curl git
add-apt-repository -y universe
if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
    CODENAME=$(. /etc/os-release && echo "$VERSION_CODENAME")
    curl -fsSL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${CODENAME}_all.deb"
    dpkg -i /tmp/ros2-apt-source.deb
fi
apt-get update -q

step "2 ROS 2 Humble"
apt-get install "${APT_OPTS[@]}" ros-humble-desktop ros-dev-tools
grep -q '/opt/ros/humble/setup.bash' "$H/.bashrc" || echo 'source /opt/ros/humble/setup.bash' >> "$H/.bashrc"
bash -c 'source /opt/ros/humble/setup.bash && echo "ROS_DISTRO=$ROS_DISTRO" && ros2 pkg list | wc -l'

step "3 PX4-Autopilot $PX4_TAG (shallow clone with submodules)"
# Shallow (release snapshot only): the full-history clone broke off with a GnuTLS network error (E44). Retried.
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "retry $i/5 after failure"; sleep 20; done; return 1; }
if [ ! -d "$H/PX4-Autopilot/.git" ]; then
    rm -rf "$H/PX4-Autopilot"
    retry as_user "git clone --depth 1 --branch $PX4_TAG https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot" \
        || { rm -rf "$H/PX4-Autopilot"; false; }
fi
retry as_user "cd ~/PX4-Autopilot && git submodule update --init --recursive --depth 1 --jobs 4"
as_user "cd ~/PX4-Autopilot && git describe --tags"

step "4 PX4 dependencies + Gazebo Harmonic (ubuntu.sh --no-nuttx; installs only, no build)"
bash "$H/PX4-Autopilot/Tools/setup/ubuntu.sh" --no-nuttx
# ubuntu.sh ran as root, so its pip --user install went to /root; repeat it for the user.
as_user "python3 -m pip install --user -r ~/PX4-Autopilot/Tools/setup/requirements.txt"
as_user "python3 -c 'import numpy; print(\"numpy\", numpy.__version__)'"
gz sim --versions || true

step "5 PX4 SITL build (make px4_sitl j=$JOBS)"
as_user "cd ~/PX4-Autopilot && make px4_sitl j=$JOBS"
ls -la "$H/PX4-Autopilot/build/px4_sitl_default/bin/px4"

step "6 Micro XRCE-DDS Agent $XRCE_TAG"
as_user "mkdir -p ~/ros2_px4_ws/src && cd ~/ros2_px4_ws/src && { [ -d Micro-XRCE-DDS-Agent ] || git clone -b $XRCE_TAG https://github.com/eProsima/Micro-XRCE-DDS-Agent.git; }"
as_user "source /opt/ros/humble/setup.bash && cd ~/ros2_px4_ws && MAKEFLAGS=-j$JOBS colcon build --parallel-workers 1"
grep -q 'ros2_px4_ws/install/setup.bash' "$H/.bashrc" || \
    echo '[ -f ~/ros2_px4_ws/install/setup.bash ] && source ~/ros2_px4_ws/install/setup.bash' >> "$H/.bashrc"

step "G0 INSTALL DONE"
df -h / | tail -1
