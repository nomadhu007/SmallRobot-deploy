#!/usr/bin/env bash
# Put the released models of THIS robot into config/ (called by install.sh and by deploy.py; safe to run again).
#   bash install/install_release.sh [<robot>]     <robot> = a name in config/robots/; default: the robot now in use
# - release/<robot>/policies/*.npz|*.json -> config/policies/   (a file is replaced only by a newer one)
#   release/<robot>/policies/models.json   -> merged into config/policies/models.json: missing entries are added,
#                                             entries already on the board (yours) are kept as they are
# - release/dances/*.npz -> config/dances/  (arm dances; only robots with arm servos)
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
ROBOT="${1:-}"
if [ -z "$ROBOT" ]; then      # the robot now in use: the config/robots/<name>.json with the same "name" as the active one
    ROBOT="$(python3 - "$APP" <<'EOF'
import json, sys
from pathlib import Path
app = Path(sys.argv[1])
try:
    cur = json.loads((app / "config" / "mini_humanoid_legs_robot.json").read_text(encoding="utf-8")).get("name")
except (OSError, ValueError):
    cur = None
for p in sorted((app / "config" / "robots").glob("*.json")):
    if json.loads(p.read_text(encoding="utf-8")).get("name") == cur:
        print(p.stem)
        break
EOF
)"
fi
[ -n "$ROBOT" ] || { echo "release models: robot unknown (no active description yet) - skipped"; exit 0; }

SRC="$APP/release/$ROBOT/policies"
DST="$APP/config/policies"
mkdir -p "$DST"
if [ -d "$SRC" ]; then
    for f in "$SRC"/*.npz "$SRC"/*.json; do
        [ -e "$f" ] || continue
        [ "$(basename "$f")" = "models.json" ] && continue
        cp -u "$f" "$DST/"
    done
    python3 - "$SRC/models.json" "$DST/models.json" <<'EOF'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
new = json.load(open(src, encoding="utf-8"))
try:
    cur = json.load(open(dst, encoding="utf-8"))
except (OSError, ValueError):
    cur = []
have = {e.get("file") for e in cur}
added = [e for e in new if e.get("file") not in have]
json.dump(cur + added, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"release models ({len(new)}): {len(added)} added to config/policies/models.json, {len(new) - len(added)} already listed")
EOF
    # 12-13 user: a new robot must walk right after calibration (students) - no model chosen yet (no config/policy.npz)
    # -> the release entry marked "default": true becomes the boot model.  A model already chosen on the board is kept.
    if [ ! -s "$APP/config/policy.npz" ]; then
        def="$(python3 -c "import json,sys; print(next((e['file'] for e in json.load(open(sys.argv[1],encoding='utf-8')) if e.get('default')), ''))" "$SRC/models.json")"
        if [ -n "$def" ] && [ -s "$DST/$def" ]; then
            cp "$DST/$def" "$APP/config/policy.npz.tmp" && mv "$APP/config/policy.npz.tmp" "$APP/config/policy.npz"
            echo "default walking model: $def -> config/policy.npz (loaded at the next start)"
        fi
    fi
else
    echo "release models: none released for robot '$ROBOT'"
fi

has_arms="$(python3 -c "import json,sys; print(int(bool(json.load(open(sys.argv[1],encoding='utf-8')).get('arm_servo_ids'))))" "$APP/config/robots/$ROBOT.json" 2>/dev/null || echo 0)"
if [ "$has_arms" = "1" ] && [ -d "$APP/release/dances" ]; then
    mkdir -p "$APP/config/dances"
    cp -u "$APP/release/dances/"*.npz "$APP/config/dances/"
    echo "arm dances: $(ls "$APP/config/dances" | sed -n 's/^pry_dance_\(.*\)\.npz$/\1/p' | tr '\n' ' ')"
fi
sync
