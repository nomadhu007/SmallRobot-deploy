#!/usr/bin/env bash
# Head camera viewer + person following (minihumanoid/vision.py, HTTP :8091) on the robot's board.  After install.sh:
#   sudo bash ~/minihumanoid/install/install_vision.sh
# - needs python3-opencv (cv2) and python3-numpy; the RDK X5 image has both, plus the BPU detector (hobot_dnn + the
#   YOLOv5s sample under /app/pydev_demo).  A board without the BPU still gets the camera viewer.
# - settings (camera, follow gains FOLLOW_STOP_SIZE=0.35 ...): /etc/minihumanoid-vision.conf, one VAR=value per line
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="${SUDO_USER:-$(id -un)}"
echo "app dir $APP, user $USER_NAME"

python3 -c "import cv2" 2>/dev/null || sudo apt-get install -y --no-install-recommends python3-opencv >/dev/null
sudo usermod -aG video "$USER_NAME"
python3 -c "import cv2, numpy; print('cv2', cv2.__version__, 'numpy', numpy.__version__)"
python3 -c "import hobot_dnn.pyeasy_dnn" 2>/dev/null && echo "BPU detector: hobot_dnn ok" || echo "no hobot_dnn: viewer only, following unavailable"
sudo touch /etc/minihumanoid-vision.conf

sed -e "s#__APP__#$APP#g" -e "s#__USER__#$USER_NAME#g" "$APP/install/minihumanoid-vision.service" | sudo tee /etc/systemd/system/minihumanoid-vision.service >/dev/null
sudo systemctl daemon-reload

# 12-07 user: on demand only - not started at boot (CPU / memory); the control page starts it through this helper
sudo install -m 755 "$APP/install/minihumanoid-svc" /usr/local/sbin/minihumanoid-svc
echo "$USER_NAME ALL=(root) NOPASSWD: /usr/local/sbin/minihumanoid-svc" > /tmp/minihumanoid-svc.sudoers
if sudo visudo -cf /tmp/minihumanoid-svc.sudoers >/dev/null; then sudo install -m 440 /tmp/minihumanoid-svc.sudoers /etc/sudoers.d/minihumanoid-svc; fi
rm -f /tmp/minihumanoid-svc.sudoers
sudo systemctl disable minihumanoid-vision.service >/dev/null 2>&1 || true   # on demand, not at boot
sudo systemctl restart minihumanoid-vision.service
sleep 3
systemctl is-active minihumanoid-vision.service || { journalctl -u minihumanoid-vision --no-pager -n 20; exit 1; }
curl -s -m 5 http://127.0.0.1:8091/api/vision/state | python3 -c 'import json,sys; s=json.load(sys.stdin); print({k: s.get(k) for k in ("camera", "stereo", "size", "ctl_mode")})' || true
sudo systemctl stop minihumanoid-vision.service           # one check run, then stopped again
echo "done. Camera service is ON DEMAND: not started at boot; the control page starts it (Interact tab, Camera · Follow); log ~/minihumanoid/logs/vision.log"
