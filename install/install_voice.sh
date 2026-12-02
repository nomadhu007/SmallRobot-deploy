#!/usr/bin/env bash
# Voice chat + camera (flagship feature) on the robot's board.  Run as the login user after install.sh:
#   bash ~/minihumanoid/install/install_voice.sh
# - apt: alsa-utils (arecord / aplay), v4l-utils (camera), python3-websockets, python3-numpy; python3-av if available
#   (Opus upload; without it the recogniser uploads WAV)
# - the DashScope key: ~/.dashscope_key (mode 600) - put it there yourself, or  DASHSCOPE_API_KEY=sk-... bash install_voice.sh
# - systemd service minihumanoid-voice (HTTP :8092; listens only after the control page / POST /start turns it on)
# - settings (sound card, wake word, robot name, city, camera...): /etc/minihumanoid-voice.conf, one VAR=value per line
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="${SUDO_USER:-$(id -un)}"
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6)"
echo "app dir $APP, user $USER_NAME"

sudo apt-get install -y --no-install-recommends alsa-utils v4l-utils python3-websockets python3-numpy >/dev/null
sudo apt-get install -y --no-install-recommends python3-av >/dev/null 2>&1 || echo "python3-av not available: speech is uploaded as WAV (works, a little slower)"
sudo usermod -aG audio,video "$USER_NAME"
python3 -c "import websockets, numpy; print('websockets', getattr(websockets, '__version__', None) or websockets.version.version, 'numpy', numpy.__version__)"

if [ -n "${DASHSCOPE_API_KEY:-}" ]; then
    umask 077
    printf '%s\n' "$DASHSCOPE_API_KEY" > "$HOME_DIR/.dashscope_key"
    sudo chown "$USER_NAME" "$HOME_DIR/.dashscope_key"
    echo "key written to $HOME_DIR/.dashscope_key (mode 600, not shown)"
fi
[ -s "$HOME_DIR/.dashscope_key" ] || echo "WARNING: no $HOME_DIR/.dashscope_key yet - the voice service starts, but cannot hear or talk until it exists"

# an older per-robot install of the same service (robot No. 2 used robot2-voice.service from ~/robot2_voice): one at a time
if systemctl list-unit-files robot2-voice.service >/dev/null 2>&1 && systemctl list-unit-files robot2-voice.service | grep -q robot2-voice; then
    sudo systemctl disable --now robot2-voice.service >/dev/null 2>&1 || true
    echo "old robot2-voice.service stopped and disabled (same port 8092)"
fi

sed -e "s#__APP__#$APP#g" -e "s#__USER__#$USER_NAME#g" "$APP/install/minihumanoid-voice.service" | sudo tee /etc/systemd/system/minihumanoid-voice.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable minihumanoid-voice.service >/dev/null
sudo systemctl restart minihumanoid-voice.service
sleep 3
systemctl is-active minihumanoid-voice.service || { journalctl -u minihumanoid-voice --no-pager -n 20; exit 1; }
curl -s -m 5 http://127.0.0.1:8092/status | python3 -c 'import json,sys; s=json.load(sys.stdin); print({k: s.get(k) for k in ("listening", "key", "card", "llm", "bot_name")})' || true
echo "done. Voice: the control page turns listening on; settings in /etc/minihumanoid-voice.conf (then: sudo systemctl restart minihumanoid-voice)"
