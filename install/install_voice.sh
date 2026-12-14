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

sudo apt-get install -y --no-install-recommends alsa-utils v4l-utils python3-numpy >/dev/null
# 12-07 robot No. 4 (RDK X5, Ubuntu 22.04): apt has no python3-websockets there, the board image ships it from pip
python3 -c "import websockets" 2>/dev/null || sudo apt-get install -y --no-install-recommends python3-websockets >/dev/null 2>&1 \
    || sudo pip3 install "websockets>=10"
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

# 12-07 robot No. 4: its HK MIC card starts with PCM playback 0 = mute; the service sets it at start (robot2_voice.set_card_volume)
sudo touch /etc/minihumanoid-voice.conf
grep -q '^VOICE_CARD_VOLUME=' /etc/minihumanoid-voice.conf || echo 'VOICE_CARD_VOLUME=100%' | sudo tee -a /etc/minihumanoid-voice.conf >/dev/null

# 12-07 robot No. 4 (RDK X5 desktop image): PulseAudio of the desktop users (wheeltec, juji) grabs the USB "HK MIC" card and
# every reply failed with "aplay: audio open error: Device or resource busy" (the turn was silent, nothing else noticed).
# The voice service needs the card alone: PulseAudio's udev detection skips a card tagged PULSE_IGNORE.
echo 'SUBSYSTEM=="sound", KERNEL=="card*", ATTR{id}=="MIC", ENV{PULSE_IGNORE}="1"' | sudo tee /etc/udev/rules.d/89-minihumanoid-voice-card.rules >/dev/null
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=sound --action=change
if pgrep -x pulseaudio >/dev/null; then
    sudo pkill -x pulseaudio || true          # the desktop sessions restart it; it comes back without the voice card
    sleep 2
    echo "PulseAudio restarted without the voice card (PULSE_IGNORE)"
fi

sed -e "s#__APP__#$APP#g" -e "s#__USER__#$USER_NAME#g" "$APP/install/minihumanoid-voice.service" | sudo tee /etc/systemd/system/minihumanoid-voice.service >/dev/null
sudo systemctl daemon-reload

# 12-07 user: on demand only - not started at boot (CPU / memory); the control page starts it through this helper
sudo install -m 755 "$APP/install/minihumanoid-svc" /usr/local/sbin/minihumanoid-svc
echo "$USER_NAME ALL=(root) NOPASSWD: /usr/local/sbin/minihumanoid-svc" > /tmp/minihumanoid-svc.sudoers
if sudo visudo -cf /tmp/minihumanoid-svc.sudoers >/dev/null; then sudo install -m 440 /tmp/minihumanoid-svc.sudoers /etc/sudoers.d/minihumanoid-svc; fi
rm -f /tmp/minihumanoid-svc.sudoers
sudo systemctl disable minihumanoid-voice.service >/dev/null 2>&1 || true
sudo systemctl restart minihumanoid-voice.service          # one check run, then stopped again
sleep 3
systemctl is-active minihumanoid-voice.service || { journalctl -u minihumanoid-voice --no-pager -n 20; exit 1; }
curl -s -m 5 http://127.0.0.1:8092/status | python3 -c 'import json,sys; s=json.load(sys.stdin); print({k: s.get(k) for k in ("listening", "key", "card", "llm", "bot_name")})' || true
sudo systemctl stop minihumanoid-voice.service
echo "done. Voice service is ON DEMAND: not started at boot; the control page starts it (Voice chat card). Settings in /etc/minihumanoid-voice.conf"
