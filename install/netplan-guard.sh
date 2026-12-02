#!/bin/sh
# 2026-11-19 robot No. 2 (Raspberry Pi OS trixie): NetworkManager keeps its profiles in /etc/netplan/90-NM-*.yaml and
# rewrites them at boot; a power cut right after left all four 0 bytes -> no WiFi, no rescue IP.  Runs before
# NetworkManager: any empty or unparsable netplan file is moved aside and the boot partition's network-config (the one
# the card was flashed with) is restored, so the board always comes back on WiFi + 10.42.0.18.
SRC=/boot/firmware/network-config
BAK=/var/backups/netplan-bad
bad=0
for f in /etc/netplan/*.yaml; do
  [ -e "$f" ] || continue
  if [ ! -s "$f" ]; then mkdir -p "$BAK"; mv "$f" "$BAK/$(basename "$f").$(date +%s)"; bad=1; fi
done
if [ "$bad" = 0 ] && ls /etc/netplan/*.yaml >/dev/null 2>&1 && netplan generate >/dev/null 2>&1; then
  exit 0
fi
# something was empty, nothing is left, or the rest does not parse: start again from the flashed config
mkdir -p "$BAK"
for f in /etc/netplan/*.yaml; do [ -e "$f" ] && mv "$f" "$BAK/$(basename "$f").$(date +%s)"; done
install -m 600 -o root -g root "$SRC" /etc/netplan/50-robot2.yaml
sync
netplan generate
echo "netplan-guard: restored /etc/netplan from $SRC" | systemd-cat -t netplan-guard -p warning
