#!/usr/bin/env bash
# Free the 40-pin UART for the pelvis IMU (Raspberry Pi: /dev/serial0 -> ttyAMA0).  Idempotent, run as root.
# 12-14 robot No. 5: Raspberry Pi OS ships "console=serial0,115200" in cmdline.txt, so a login getty (agetty) and the kernel
# console sat on the IMU's port next to the controller.  The controller logged "imu none (no WitMotion frames)" from boot,
# every RL start fell back to hold ("policy: IMU not ok").  install.sh and every deploy.py run this.
# - stops + masks serial-getty@ttyAMA0 / @serial0 / @ttyS0 now (the controller's IMU retry picks the IMU up in ~5 s)
# - removes console=serial0 / ttyAMA0 / ttyS0 from cmdline.txt (kernel messages; takes effect at the next boot)
# Boards without /dev/serial0 (RDK X5: IMU on /dev/ttyS1, no console there) are left alone.
set -u
[ -e /dev/serial0 ] || { echo "serial console: no /dev/serial0 on this board - nothing to do"; exit 0; }
changed=0
for u in serial-getty@ttyAMA0 serial-getty@serial0 serial-getty@ttyS0; do
    if [ "$(systemctl is-active "$u" 2>/dev/null)" = active ] || [ "$(systemctl is-enabled "$u" 2>/dev/null)" != masked ]; then
        systemctl stop "$u" >/dev/null 2>&1
        systemctl mask "$u" >/dev/null 2>&1 && changed=1
    fi
done
for f in /boot/firmware/cmdline.txt /boot/cmdline.txt; do
    [ -f "$f" ] || continue
    if grep -qE 'console=(serial0|ttyAMA0|ttyS0),[0-9]+' "$f"; then
        cp -n "$f" "$f.before_imu_uart"
        sed -i -E 's/console=(serial0|ttyAMA0|ttyS0),[0-9]+ ?//g' "$f"
        echo "serial console: removed from $f (kernel messages leave the IMU port after the next reboot)"
        changed=1
    fi
    break
done
# a stopped agetty leaves the tty as root:tty 0600 -> the controller (dialout) gets "Permission denied"; let udev restore it
for d in /dev/ttyAMA0 /dev/ttyS0; do
    [ -e "$d" ] && [ "$(stat -c %G "$d")" != dialout ] && { udevadm trigger --action=add "$d"; udevadm settle; } 2>/dev/null
    [ -e "$d" ] && [ "$(stat -c %G "$d")" != dialout ] && { chgrp dialout "$d"; chmod 660 "$d"; }
done
holders="$(fuser /dev/serial0 2>/dev/null | tr -s ' ')"
echo "serial console: off$([ $changed = 1 ] && echo ' (changed now)') - /dev/serial0 held by pid:${holders:- none}"
