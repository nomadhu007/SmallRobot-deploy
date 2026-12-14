#!/usr/bin/env bash
# One-shot install on the robot's board (RDK X5 / Raspberry Pi, run as the login user, asks for sudo once).
#   bash ~/minihumanoid/install/install.sh <robot>     first install: <robot> = a name in config/robots/ (8dof 12dof pry r3)
#   bash ~/minihumanoid/install/install.sh             re-install / update: keeps the robot already chosen
# - python deps from apt (pyserial, numpy) - no pip, no pypi (guest networks block it)
# - the robot description: config/robots/<robot>.json -> config/mini_humanoid_legs_robot.json (switching robots archives
#   calib.json / poses.json first - minihumanoid.tools use-robot)
# - the released models of that robot: release/<robot>/ -> config/policies/, release/dances/ -> config/dances/ (install_release.sh)
# - udev rule: FE-URT-1 (CH340 1a86:7523) or CH343 (1a86:55d3) -> /dev/humanoid_bus, dialout group
# - systemd service minihumanoid.service (enabled, starts in torque-off mode, HTTP :8090)
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="${SUDO_USER:-$(id -un)}"   # run via sudo -> still the login user (11-01: service ran as root, calib_history unwritable)
ROBOT="${1:-}"
# files under $APP belong to the login user even when this runs through sudo (deploy.py --install does): the service
# runs as that user and must be able to write logs/ and config/ (11-01: a root-owned calib_history broke calibration)
as_user() { if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ]; then sudo -u "$SUDO_USER" "$@"; else "$@"; fi; }
ACTIVE="$APP/config/mini_humanoid_legs_robot.json"
echo "app dir $APP, user $USER_NAME, robot ${ROBOT:-(keep current)}"
KNOWN="$(ls "$APP/config/robots" | sed -n 's/\.json$//p' | tr '\n' ' ')"
if [ -n "$ROBOT" ] && [ ! -f "$APP/config/robots/$ROBOT.json" ]; then
    echo "unknown robot '$ROBOT' - choose one of: $KNOWN"; exit 1
fi
if [ -z "$ROBOT" ] && [ ! -f "$APP/config/calib.json" ]; then
    echo "first install: name the robot, e.g.  bash $0 r3   (choose one of: $KNOWN)"; exit 1
fi

sudo apt-get install -y --no-install-recommends python3-serial python3-numpy >/dev/null
python3 -c "import serial, numpy; print('pyserial', serial.__version__, 'numpy', numpy.__version__)"

as_user mkdir -p "$APP/logs" "$APP/config/policies"
if [ -n "$ROBOT" ]; then
    same="$(python3 -c "import json,sys; a,b=(json.load(open(p,encoding='utf-8')).get('name') for p in sys.argv[1:]); print(int(a==b))" "$ACTIVE" "$APP/config/robots/$ROBOT.json" 2>/dev/null || echo 0)"
    if [ -f "$ACTIVE" ] && [ "$same" = "1" ]; then
        as_user cp "$APP/config/robots/$ROBOT.json" "$ACTIVE"  # same robot: newer description, calibration kept
    elif [ -f "$ACTIVE" ]; then
        (cd "$APP" && as_user python3 -m minihumanoid.tools use-robot "$ROBOT")   # another robot: calib / poses archived first
    else
        as_user cp "$APP/config/robots/$ROBOT.json" "$ACTIVE"
    fi
    echo "robot description: $ROBOT"
fi
as_user bash "$APP/install/install_release.sh" "$ROBOT"      # released models / arm dances of this robot -> config/

sudo usermod -aG dialout "$USER_NAME"
sudo install -m 644 "$APP/install/99-humanoid.rules" /etc/udev/rules.d/99-humanoid.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
sleep 1
ls -l /dev/humanoid_bus 2>/dev/null || echo "WARNING: /dev/humanoid_bus not present yet (FE-URT-1 unplugged?) - rule installed, replug the adapter"
sudo bash "$APP/install/serial_console_off.sh"     # 12-14: Pi login console on the IMU's UART -> no IMU, RL falls back to hold

# network: hotspot when no known Wi-Fi at boot + Wi-Fi setup from the control page (NetworkManager boards only - never
# installs NetworkManager itself: switching the network stack on a board reached over that network cuts it off)
net_deps() { sudo apt-get install -y --no-install-recommends dnsmasq-base avahi-daemon >/dev/null 2>&1; }   # hotspot DHCP; <hostname>.local
if systemctl is-active --quiet NetworkManager && command -v nmcli >/dev/null; then
    # 12-02: never change the board's package sources (user).  The RDK X5 image has no Ubuntu archive, so these two are
    # not available there: skip with a warning instead of stopping the whole install (set -e did that on robot No. 3).
    net_deps || echo "WARNING: dnsmasq-base / avahi-daemon not available from this board's package sources - the hotspot cannot hand out addresses (Raspberry Pi OS has them)"
    sudo systemctl enable --now avahi-daemon >/dev/null 2>&1 || true
    sudo install -m 755 "$APP/install/minihumanoid-wifi" /usr/local/sbin/minihumanoid-wifi
    echo "$USER_NAME ALL=(root) NOPASSWD: /usr/local/sbin/minihumanoid-wifi" > /tmp/minihumanoid-wifi.sudoers
    if sudo visudo -cf /tmp/minihumanoid-wifi.sudoers >/dev/null; then
        sudo install -m 440 /tmp/minihumanoid-wifi.sudoers /etc/sudoers.d/minihumanoid-wifi
    fi
    rm -f /tmp/minihumanoid-wifi.sudoers
    sudo install -m 644 "$APP/install/minihumanoid-wifi.service" /etc/systemd/system/minihumanoid-wifi.service
    sudo systemctl daemon-reload
    sudo systemctl enable minihumanoid-wifi.service >/dev/null
    echo "network: hotspot at boot when no Wi-Fi is found ($(sudo /usr/local/sbin/minihumanoid-wifi status | python3 -c 'import json,sys; print(json.load(sys.stdin).get("hotspot_ssid"))'), password in /usr/local/sbin/minihumanoid-wifi)"
else
    echo "network: NetworkManager not running - no hotspot / Wi-Fi setup page on this board (connect it to Wi-Fi yourself)"
fi

sed -e "s#__APP__#$APP#g" -e "s#__USER__#$USER_NAME#g" "$APP/install/minihumanoid.service" | sudo tee /etc/systemd/system/minihumanoid.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable minihumanoid.service
sudo systemctl restart minihumanoid.service
sleep 2
systemctl --no-pager --lines=5 status minihumanoid.service || true
curl -s http://127.0.0.1:8090/healthz && echo
echo "done. Web UI: http://$(hostname -I | awk '{print $1}'):8090   logs: $APP/logs/   journal: journalctl -u minihumanoid -f"
