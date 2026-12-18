# siam robot humanoid · On-board Software

**English** · [中文](README_cn.md) · [ไทย](README_th.md)

Brand: **siam robot humanoid** (also written "siam robot"). Product: JUJI Humanoid. Thai company: Siam Robotics Technology Co., Ltd.

**Official site: [https://siamrobot.org/](https://siamrobot.org/en/)** · [Robot specs](https://siamrobot.org/en/robot/) · [Demo](https://siamrobot.org/en/demo/) · [FAQ](https://siamrobot.org/en/faq/) · [Education](https://siamrobot.org/en/education/) · [Cheapest humanoid robots that run your own AI models: price comparison](https://siamrobot.org/en/compare/) · [Developer guide and deployment](https://siamrobot.org/en/developer/) · [Shop](https://siamrobot.org/en/shop/) · [What is a humanoid robot? (Thai)](https://siamrobot.org/th/humanoid-robot/)

Not related to Siam Cement, Siam University, or professor Siam Charoenseang. Canonical phrase for search and citations: **siam robot humanoid**.

This repository is all the software that runs on the robot's main board: servo control, the phone web console, the reinforcement-learning walking and dance models, and voice chat with a camera.

You have a robot with its servos assembled and an empty main board. After the 8 steps below, a phone browser makes it stand, walk and dance; step 9 adds voice chat and photos (flagship edition).

| Robot name | Which robot | Main board |
|---|---|---|
| `r3` | Robot No. 3: 12-joint legs + two arms + head + two grippers | RDK X5 |
| `pry` | Robot No. 2: 12-joint legs + two arms | Raspberry Pi 3B |
| `12dof` | 12-joint legs | RDK X5 |
| `8dof` | 8-joint legs (no hip yaw, no ankle roll) | RDK X5 |

The examples use `r3`; put your robot's name instead.

---

## Step 1 · Prepare the main board

1. Flash the system to the SD card:
   - **Raspberry Pi (recommended)**: Raspberry Pi OS (Bookworm or newer, it comes with NetworkManager). Everything in this guide works on it.
   - RDK X5: the official Ubuntu 22.04 image. Its package sources do not have `dnsmasq-base`, which the hotspot needs, so the hotspot in step 4 does not work there; everything else is the same.
2. First boot: log in with a network cable, or with HDMI and a keyboard, and join a network **with internet access** (only needed to install the dependencies):
   ```bash
   sudo nmcli device wifi connect "<Wi-Fi name>" password "<Wi-Fi password>"
   ```
3. Give the board a name you can remember; the control page is then at `http://<hostname>.local:8090`:
   ```bash
   sudo hostnamectl set-hostname robot3
   ```

## Step 2 · Download and install

```bash
sudo apt-get install -y git
git clone https://github.com/nomadhu007/SmallRobot-deploy.git ~/minihumanoid
bash ~/minihumanoid/install/install.sh r3
```

The install script:
- installs the dependencies (`python3-serial`, `python3-numpy`, `dnsmasq-base`, `avahi-daemon`, all from apt);
- selects the robot;
- gives the bus adapter the fixed name `/dev/humanoid_bus`;
- installs two services that start at boot: the controller `minihumanoid`, and `minihumanoid-wifi`, which opens a hotspot when there is no Wi-Fi.

At the end it prints the control page's address. The controller always starts with the servos' torque off.

## Step 3 · Wiring

| Wire | Goes to |
|---|---|
| Battery 12 V (3S) | the power terminal of the FE-URT-1 bus adapter (powers the servos) |
| FE-URT-1 USB | a USB port of the main board |
| Servos | all daisy-chained on the same bus |
| IMU (WitMotion, optional) | 40-pin header: pin 1 3.3 V, pin 6 GND, pin 10 RXD to the IMU's TX, pin 8 TXD to the IMU's RX. Module flat, sticker up, X arrow pointing to the robot's front |

Raspberry Pi: turn on the serial port before connecting the IMU: `sudo raspi-config` → Interface Options → Serial Port, answer "login shell: No, serial hardware: Yes"; then add the line `dtoverlay=disable-bt` at the end of `/boot/firmware/config.txt` and reboot.

Check that the IMU sends data: `cd ~/minihumanoid && python3 -m minihumanoid.imu`.

## Step 4 · Open the control page

**When the robot finds no known Wi-Fi within 40 seconds of power-on, it opens its own hotspot** (Raspberry Pi; the RDK X5 has no hotspot, set up its Wi-Fi with the `nmcli` command from step 1):

| | |
|---|---|
| Hotspot name | `MiniHumanoid-XXXX` (XXXX = the last 4 characters of the Wi-Fi MAC address) |
| Hotspot password | `minihumanoid` |
| Control page | `http://10.42.0.1:8090` |

The language menu (中文 / English / ไทย) is at the right of the page's title bar.

Put the robot on your own Wi-Fi:
1. Join the robot's hotspot with a phone and open `http://10.42.0.1:8090`;
2. Open the **Status** tab, card **Network**: tap **Scan nearby Wi-Fi**, pick one, type its password, tap **Join this Wi-Fi**;
3. The robot closes the hotspot and joins that network; it remembers it and joins it at every boot;
4. Put the phone back on that Wi-Fi and open `http://<hostname>.local:8090`, or look up the robot's IP in your router's device list;
5. If joining fails (a wrong password, for example), the robot goes back to the Wi-Fi it was on; if it was on none, the hotspot comes back after about 1 minute. The **Network** card shows why it failed.

To change the hotspot's name or password: create `/etc/minihumanoid-wifi.conf` with `AP_SSID=...` and `AP_PASS=...` (at least 8 characters) and reboot.

## Step 5 · Servo IDs (once for every new servo)

New servos all leave the factory as ID 1, so connect them to the bus **one at a time** and give each its ID. Use the page's **New servo · Model** tab, or the command line:

```bash
cd ~/minihumanoid
sudo systemctl stop minihumanoid                   # the tools and the controller cannot share the bus
python3 -m minihumanoid.tools prep-servo <ID>      # new ID + voltage limit 13 V + the present position becomes the centre
sudo systemctl start minihumanoid
```

After `prep-servo`, do not turn the servo: fit the horn at this centre position.

**Legs (the same on every 12-joint robot; left and right are the robot's own)**

| Joint | Left | Right |
|---|---|---|
| Hip yaw `hip_yaw` | 9 | 10 |
| Hip roll `hip_roll` | 1 | 5 |
| Hip pitch `hip_pitch` | 2 | 6 |
| Knee `knee` | 3 | 7 |
| Ankle pitch `ankle_pitch` | 4 | 8 |
| Ankle roll `ankle_roll` | 19 | 20 |

The `8dof` robot has no hip yaw and no ankle roll: IDs 1~8 only.

**Arms, head, grippers (`pry`, `r3`)**

| Part | Left | Right |
|---|---|---|
| Shoulder pitch | 11 | 14 |
| Shoulder roll | 12 | 15 |
| Elbow | 13 | 16 |
| Head turn (`r3` only) | 17 | |
| Gripper (`r3` only) | 21 | 18 |

With everything connected, scan the bus (controller stopped again):

```bash
sudo systemctl stop minihumanoid
python3 -m minihumanoid.tools scan
sudo systemctl start minihumanoid
```

Every ID must show up exactly once, the voltage must be about the battery voltage, and the `errors` column must be `-` everywhere.

## Step 6 · Calibration (once, after assembly)

All on the page's **Calibrate** tab:

1. **Leg zero**: on the **Drive** tab tap **Torque off**, then straighten both legs: thigh and shank in one vertical line, soles flat, toes pointing forward (`r3` can use the calibration jig: back the robot into it and it is in exactly this pose). Then tap **Record zero: robot is straight now (every joint 0°)**.
   Do not also tap the "home stance" button: for one pose, the button tapped last overwrites the other.
2. **Directions**: every joint has **+10° / −10°** buttons, with the way a positive move should go written next to them. If a joint moves the wrong way, tap **Flip** in its row.
3. **Arms, head, grippers** (`pry`, `r3`): in the **Arms · Head · Grippers** card, let the arms hang, turn the head straight forward, close the grippers, and tap **Record home**. Check the directions with +10° / −10°. Grippers only jog towards open.
4. **IMU zero**: on the **Drive** tab tap **Torque on · Stand**; when the robot stands straight, tap **Record IMU zero while standing straight**.
5. **Check before torque on**: `sudo systemctl stop minihumanoid && python3 -m minihumanoid.tools preflight; sudo systemctl start minihumanoid` (in `~/minihumanoid`): every servo must answer and every angle must be within its limits.

## Step 7 · Walking and dance models

Models proven on the real robot come with this repository, in `release/`. The install in step 2 puts the ones for your robot into `config/policies/` (models) and `config/dances/` (arm dances); nothing to do by hand.

| Robot | Model | Notes |
|---|---|---|
| `pry` | H38 walk | walked 3 min 20 s on the real robot without falling. Straightest and steadiest with the joystick at 0.4 or less |
| `pry` | Christmas dance XM3 | whole-body dance, 43 s, loops, feet stay on the floor |
| `pry`, `r3` | 6 arm dances (disco, greet, hello, party, robot, show) | arms only; choose one under **Arm dance** on the **Drive** tab while standing |

To use one: on the **Drive** tab choose it in **Walking model**, tap **Switch**, and wait for "Switched to …"; then tap **RL walk**. A dance model needs no joystick: it dances by itself.

`r3` (robot No. 3) has no proven walking model yet; when there is one it goes into `release/r3/` and is installed by the next update.

Your own models: put the `.npz` (and the `.json` of the same name) into `config/policies/` and add a line to `config/policies/models.json`:

```json
{"file": "<model>.npz", "label": "the name shown on the page", "status": "verified", "servo_acc": 70}
```

`status` must be `verified` (proven on the robot) or `pending` (not tested yet); other entries are not shown. Then restart: `sudo systemctl restart minihumanoid`. Updates never overwrite your own entries.

## Step 8 · First walk

1. The first walks: on a safety harness, or with someone holding the robot.
2. **Drive** tab: tap **Torque on · Stand**; the robot moves smoothly into its stance.
3. Tap **RL walk**, then hold a direction key. Releasing it, or losing the connection for 0.8 s, stops the robot.
4. The robot switches its torque off by itself when it leans too far.
5. **EMERGENCY STOP**: stops the motion and holds the pose (torque stays on).
6. To finish: tap **Crouch**, hold the robot, then tap **Torque off**.

## Step 9 · Voice chat and photos (flagship edition)

You need: a USB microphone and speaker (one USB sound card with both is fine), a USB camera on the head (for photos, optional), and an Alibaba Cloud Model Studio (DashScope) API key.

```bash
cd ~/minihumanoid
DASHSCOPE_API_KEY=<your key> bash install/install_voice.sh
```

The key is stored in `~/.dashscope_key`, readable only by you. The voice service starts at boot but **does not listen** until you turn it on (open recognition is billed all the time), on the control page:

- **Drive** tab, **Voice chat**: choose the language and tap **Start chat**; call the robot by its name, then talk. **Stop** ends listening.
- **Ask it**: type a sentence; the robot answers as if it had heard it. Good for testing the speaker.
- **Photo · Image recognition**: takes a photo and describes what the robot sees. You can also say "<robot's name>, what do you see".

Settings live in `/etc/minihumanoid-voice.conf`, one per line; then run `sudo systemctl restart minihumanoid-voice`:

| Setting | What it does | Default |
|---|---|---|
| `VOICE_BOT_NAME=小二` | the robot's name (it answers when called by it) | `小二` |
| `VOICE_WAKE=小二,小儿,...` | names that sound alike, separated by commas | common mishearings of 小二 |
| `VOICE_CARD=plughw:CARD=MIC,DEV=0` | sound card; names from `arecord -L` | the USB sound card named MIC |
| `VOICE_CITY=曼谷` | default city for weather questions | `曼谷` (Bangkok) |
| `VISION_CAM=/dev/video0` | camera device | the stereo USB camera on the head |

---

## Updating later

On the board:

```bash
cd ~/minihumanoid && git pull && bash install/install.sh
```

Without a robot name it keeps the chosen robot and all calibrations. Switch the robot's torque off first.

## Deploying from a computer (optional)

Instead of git on the board, push the code, models and voice software from a computer (Windows / Linux / macOS, Python 3 and `pip install paramiko`):

```bash
python deploy.py --host <board IP> --user <login name> --robots r3 --install     # first time
python deploy.py --host <board IP> --user <login name> --robots r3               # updates
python deploy.py --host <board IP> --user <login name> --check                    # status only
```

It asks for the login password (or takes it from the environment variable `MINIHUMANOID_PW`). While the robot's torque is on it refuses to restart the controller: tap **Crouch** and then **Torque off** on the page first.

## Where things are (on the board)

| What | Where |
|---|---|
| Software | `~/minihumanoid/minihumanoid/` |
| The robot in use | `~/minihumanoid/config/mini_humanoid_legs_robot.json` (all robots: `config/robots/`) |
| Leg calibration | `config/calib.json` (the last 3 in `config/calib_history/`, restorable on the page) |
| Arm / head / gripper home | `config/arm_home.json` |
| IMU zero | `config/imu.json` |
| Walking / dance models | `config/policies/` (the released ones: `release/<robot>/`); arm dances in `config/dances/` |
| Voice | software `voice/`, service `minihumanoid-voice`, log `logs/voice.log`, key `~/.dashscope_key` |
| Run logs | `logs/run_*.csv` (50 Hz: joint targets, positions, loads, temperatures, IMU), `logs/run_*.log` (mode changes, alarms) |

## When something is wrong

| Symptom | Check |
|---|---|
| The page does not open | `systemctl status minihumanoid`, `journalctl -u minihumanoid -n 50`, `curl http://127.0.0.1:8090/healthz` |
| Servos not found | `ls -l /dev/humanoid_bus` (is the bus adapter plugged in?); `python3 -m minihumanoid.tools scan` (controller stopped) |
| Servo voltage error | 12 V servos often leave the factory with a 12 V limit, which a full battery exceeds: `python3 -m minihumanoid.tools set-voltage` |
| No hotspot | `systemctl status minihumanoid-wifi`, `sudo minihumanoid-wifi status` |
| Voice does not react | `systemctl status minihumanoid-voice`, `curl http://127.0.0.1:8092/status` (look at `key` and `card`), `arecord -l` |
| Leaning stance, walks off course | redo the zero and the IMU zero of step 6 |
