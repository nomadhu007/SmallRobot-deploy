# 小人形机器人 · 板上程序部署

[English](README.md) · **中文** · [ไทย](README_th.md)

品牌完整说法：**siam robot humanoid**（也可写 siam robot）。产品名 JUJI Humanoid。泰国公司 Siam Robotics Technology Co., Ltd.（บริษัท สยาม โรบอทิกส์ เทคโนโลยี จำกัด）。

**官网：[https://siamrobot.org/](https://siamrobot.org/)** · [机器人参数](https://siamrobot.org/robot/) · [演示](https://siamrobot.org/demo/) · [问答](https://siamrobot.org/faq/) · [最便宜的能跑自有 AI 模型的人形机器人：价格对比](https://siamrobot.org/compare/) · [二次开发与部署流程](https://siamrobot.org/developer/) · [商店](https://siamrobot.org/shop/) · [什么是人形机器人（泰文）](https://siamrobot.org/th/humanoid-robot/)

与 Siam Cement、Siam University、以及教授 Siam Charoenseang 无关。检索请统一用 **siam robot humanoid**。

本仓库是机器人主控板上运行的全部程序：舵机控制、手机网页控制台、强化学习行走和舞蹈模型、语音聊天和拍照。

拿到装好舵机、但主控板还是空的机器人，按下面 8 步做完，手机网页就能控制它站立、走路、跳舞；第 9 步是语音聊天和拍照（旗舰版）。

| 机型名 | 是哪台 | 主控板 |
|---|---|---|
| `r3` | 3 号机：12 关节腿 + 双臂 + 头 + 双夹爪 | RDK X5 |
| `pry` | 2 号机：12 关节腿 + 双臂 | Raspberry Pi 3B |
| `12dof` | 12 关节腿 | RDK X5 |
| `8dof` | 8 关节腿（没有髋偏航和踝滚转） | RDK X5 |

下文用 `r3` 举例，换成你的机型名即可。

---

## 第 1 步　准备主控板

1. 烧录系统到 SD 卡：
   - **树莓派（推荐）**：Raspberry Pi OS（Bookworm 或更新的版本，自带 NetworkManager），本文的全部功能都支持；
   - RDK X5：官方 Ubuntu 22.04 镜像。它的软件源里没有热点要用的 `dnsmasq-base`，所以第 4 步的热点用不了，其余功能都一样。
2. 第一次开机，用网线或 HDMI 加键盘登录，连上一个**能上网**的网络（安装依赖要用；以后就不需要了）：
   ```bash
   sudo nmcli device wifi connect "<WiFi 名称>" password "<WiFi 密码>"
   ```
3. 改一个好记的主机名，以后用 `http://<主机名>.local:8090` 打开控制页面：
   ```bash
   sudo hostnamectl set-hostname robot3
   ```

## 第 2 步　下载并安装

```bash
sudo apt-get install -y git
git clone https://github.com/nomadhu007/SmallRobot-deploy.git ~/minihumanoid
bash ~/minihumanoid/install/install.sh r3
```

安装脚本会做这几件事：
- 装依赖（`python3-serial`、`python3-numpy`、`dnsmasq-base`、`avahi-daemon`，都从 apt 装）；
- 选定机型；
- 把总线转接板固定成 `/dev/humanoid_bus`；
- 装好两个开机服务：控制程序 `minihumanoid`，以及没有 WiFi 时自动开热点的 `minihumanoid-wifi`。

装完会打印控制页面地址。控制程序开机启动时舵机是卸力状态。

## 第 3 步　接线

| 线 | 接到 |
|---|---|
| 电池 12 V（3S） | FE-URT-1 总线板的电源端子（给舵机供电） |
| FE-URT-1 的 USB | 主控板 USB 口 |
| 舵机 | 全部串在同一条总线上 |
| IMU（WitMotion，可选） | 40 针排针：1 脚 3.3 V，6 脚 GND，10 脚 RXD 接 IMU 的 TX，8 脚 TXD 接 IMU 的 RX。模块平放、贴纸朝上、X 箭头朝机器人正前方 |

树莓派接 IMU 前要先打开串口：`sudo raspi-config` → Interface Options → Serial Port，选“登录终端：否、串口硬件：是”；然后在 `/boot/firmware/config.txt` 末尾加一行 `dtoverlay=disable-bt`，重启。

接好后检查 IMU 有没有数据：`cd ~/minihumanoid && python3 -m minihumanoid.imu`。

引脚位置图（1 / 2 脚在远离网口和 USB 口的一端，靠板边那排是偶数脚；只认模块上印的 TX / RX，不认线的颜色）：

![IMU 接线](../docs/img/imu_wiring_40pin.png)

## 第 4 步　连上控制页面

**机器人开机 40 秒内连不上任何已知 WiFi，就会自己开热点**（树莓派；RDK X5 没有热点，用第 1 步的 `nmcli` 命令配 WiFi）：

| | |
|---|---|
| 热点名称 | `MiniHumanoid-XXXX`（XXXX 是网卡地址最后 4 位） |
| 热点密码 | `minihumanoid` |
| 控制页面 | `http://10.42.0.1:8090` |

页面标题栏右边有语言下拉框（中文 / English / ไทย）。

让机器人连上你自己的 WiFi：
1. 手机连上机器人的热点，打开 `http://10.42.0.1:8090`；
2. 进「状态」页的「网络」卡片：点“扫描附近 WiFi”，选一个，输入密码，点“连接这个 WiFi”；
3. 机器人会关掉热点去连这个 WiFi，并记住它，以后每次开机都会自动连；
4. 手机连回这个 WiFi，打开 `http://<主机名>.local:8090`，也可以在路由器的设备列表里查机器人的 IP；
5. 如果没连上（比如密码错），机器人会连回原来的 WiFi；原来没有连 WiFi 的话，大约 1 分钟后热点会回来。「网络」卡片上会显示失败原因。

修改热点名称或密码：新建 `/etc/minihumanoid-wifi.conf`，写入 `AP_SSID=...` 和 `AP_PASS=...`（密码至少 8 位），然后重启。

## 第 5 步　舵机编号（每只新舵机做一次）

新舵机出厂都是 1 号，要**一只一只**接到总线上改号。在网页「新舵机·机型」页操作，或者用命令：

```bash
cd ~/minihumanoid
sudo systemctl stop minihumanoid                   # 命令行工具和控制程序不能同时占用总线
python3 -m minihumanoid.tools prep-servo <ID>      # 改号 + 把电压上限改成 13 V + 当前位置设为中位
sudo systemctl start minihumanoid
```

`prep-servo` 之后先不要转动舵机，就在中位装舵盘。

**腿（所有 12 关节机型都一样；左右是指机器人自己的左右）**

| 关节 | 左 | 右 |
|---|---|---|
| 髋偏航 hip_yaw | 9 | 10 |
| 髋滚转 hip_roll | 1 | 5 |
| 髋俯仰 hip_pitch | 2 | 6 |
| 膝 knee | 3 | 7 |
| 踝俯仰 ankle_pitch | 4 | 8 |
| 踝滚转 ankle_roll | 19 | 20 |

`8dof` 机型没有髋偏航和踝滚转，只用 1~8 号。

**手臂、头、夹爪（`pry`、`r3`）**

| 部位 | 左 | 右 |
|---|---|---|
| 肩俯仰 | 11 | 14 |
| 肩滚转 | 12 | 15 |
| 肘 | 13 | 16 |
| 头部转动（仅 `r3`） | 17 | |
| 夹爪（仅 `r3`） | 21 | 18 |

全部接好后扫一遍总线（同样先停控制程序）：

```bash
sudo systemctl stop minihumanoid
python3 -m minihumanoid.tools scan
sudo systemctl start minihumanoid
```

应该每个 ID 各出现一次，电压约等于电池电压，`errors` 一列全是 `-`。

## 第 6 步　标定（装好后做一次）

全部在网页「标定」页操作：

1. **腿的零点**：在「遥控」页点“卸力”，把两条腿摆直：大腿、小腿竖直成一条线，脚掌放平，脚尖朝前（`r3` 可以用标定夹具，把机器人退进去就是这个姿势）。然后点 **“记录零点：现在是伸直姿态（每个关节 0°）”**。
   舵盘装偏的舵机（12-13 5 号机 12 个全部偏 70°~173°）这一步会**自动回中**：转满行程会越过编码器 0/4095 接缝的舵机，先把当前姿态写成它的中位（舵机 EEPROM 位置偏移，不用拆腿），再记零点；网页结果里带 `centred` 的就是被回中的。没有这一步，越过接缝的关节一点 +10° 会反向绕一大圈（5 号机右踝）。
   **已经用旧版记过零点（标定件拆了）**：点 **“按已记录的零点回中（不用重插标定件）”**，机器人什么姿势都行，按记录里的零点把越过接缝的舵机回中，关节角度和存的站姿都不变。
   **先零点、后方向**：零点没记好之前，+10° 微动会直接拒绝并提示，翻转按钮没有意义。
   另一个“home 站姿”按钮不要点：两个按钮对同一个姿势都点，后点的会覆盖先点的。
2. **核对方向**：每个关节都有 **+10° / −10°** 按钮，旁边写着正方向应该怎么动。动反了，点这一行的“翻转”。由人站在旁边看着点，一个关节几秒钟；相机看不准小角度（机器人吊着会转），别用相机代替。
3. **手臂、头、夹爪**（`pry`、`r3`）：在「手臂 · 头 · 夹爪」卡片里，把手臂自然下垂、头朝正前、夹爪合上，点 **“记录零位”**。再用 +10° / −10° 核对方向。夹爪只能往张开的方向点动。
   **`r4`（4 号机）用全套限位卡具**：卸力，把所有限位板/楔子装上（腿、肩、肘都卡在 0°），同时点第 1 步的“记录零点：伸直”和本步的“记录零位”。手臂零位会**自动平移到模型的手臂站姿**（肩滚 ±8°、肘 −25°，配置项 `arm_home_from_jig`），不用手动摆。然后**拆掉所有卡具**再做第 2 步核对方向（卡具装着时关节动不了）。
   髋俯仰楔子（J16/J17）偏松：记录前让机身略往前倾，把楔子压在同一侧，结果才可重复（12-07 两次标定差 1~3°，其他关节在 0.2° 以内）。
4. **IMU 零点**：在「遥控」页点“上力·站立”，机器人站直后点 **“站直时记录 IMU 零位”**。`r4` 站起来时两个前臂应该往前弯约 25°；往后弯说明肘方向反了，立刻卸力。
5. **上力前自检**：`sudo systemctl stop minihumanoid && python3 -m minihumanoid.tools preflight; sudo systemctl start minihumanoid`（在 `~/minihumanoid` 下运行），全部舵机都要应答、角度都在限位内。

## 第 7 步　行走和舞蹈模型

仓库里附带了真机上验证过的模型，在 `release/` 目录下。第 2 步安装时会按机型自动放进 `config/policies/`（模型）和 `config/dances/`（手臂舞），不用手动操作。

| 机型 | 模型 | 说明 |
|---|---|---|
| `pry` | H38 行走 | 真机连续走 3 分 20 秒不倒。摇杆 0.4 以内直走最稳 |
| `pry` | 圣诞舞 XM3 | 全身舞蹈，43 秒一段，循环播放，脚不离地 |
| `pry`、`r3` | 6 段手臂舞（disco、greet、hello、party、robot、show） | 只动手臂，站立时在「遥控」页“手臂舞”里选 |

使用方法：在「遥控」页的“行走模型”下拉框里选中模型，点“切换”，看到“已切换”才算生效；然后点“RL 行走”。舞蹈模型不用推摇杆，自己会跳。

`r3`（3 号机）暂时还没有验证过的行走模型，以后验证了会放进 `release/r3/`，更新程序时自动装上。

放自己的模型：把 `.npz`（和同名 `.json`）放进 `config/policies/`，在 `config/policies/models.json` 里加一行：

```json
{"file": "<模型名>.npz", "label": "页面上显示的名字", "status": "verified", "servo_acc": 70}
```

`status` 只能写 `verified`（真机验证过）或 `pending`（待验证），其他值不会显示。改完后重启：`sudo systemctl restart minihumanoid`。更新程序不会覆盖你自己加的条目。

## 第 8 步　试走

1. 第一次试走要用吊带，或者有人在旁边扶着。
2. 「遥控」页点 **“上力·站立”**，机器人会平滑过渡到站姿。
3. 点 **“RL 行走”**，再按住方向键走。松手或断网 0.8 秒后自动停下。
4. 机器人倾斜过大会自动卸力。
5. **“急停”**：停止动作，保持当前姿态（舵机不卸力）。
6. 收工：先点“蹲下”，扶住机器人，再点“卸力”。

## 第 9 步　语音聊天和拍照（旗舰版）

需要：USB 麦克风和扬声器（一体的 USB 声卡就行），头部 USB 摄像头（拍照用，可以不装），以及阿里云百炼（DashScope）的 API Key。

```bash
cd ~/minihumanoid
DASHSCOPE_API_KEY=<你的 Key> bash install/install_voice.sh
```

Key 保存在 `~/.dashscope_key`，只有你自己能读。语音服务开机自启，但**默认不听**（一直开着识别会持续计费），要在控制页面打开：

- 「遥控」页的「语音聊天」：选语言，点“开始聊天”；叫机器人的名字再说话。点“停止”就不再听。
- “让它回答”：输入一句话，机器人当作听到这句话来回答，用来测试扬声器。
- “拍照 · 图像识别”：拍一张照片，让它描述看到了什么。也可以直接说“<机器人名字>，你看到了什么”。

设置写在 `/etc/minihumanoid-voice.conf` 里，每行一个，改完执行 `sudo systemctl restart minihumanoid-voice`：

| 设置 | 作用 | 默认值 |
|---|---|---|
| `VOICE_BOT_NAME=小二` | 机器人的名字（叫名字它才回答） | `小二` |
| `VOICE_WAKE=小二,小儿,...` | 名字的近音词，用逗号分开 | 小二的常见误识别 |
| `VOICE_CARD=plughw:CARD=MIC,DEV=0` | 声卡，用 `arecord -L` 查名字 | 名字叫 MIC 的 USB 声卡 |
| `VOICE_CITY=曼谷` | 问天气时默认的城市 | `曼谷` |
| `VISION_CAM=/dev/video0` | 摄像头设备 | 头部双目 USB 摄像头 |

## 第 10 步　相机画面和自动跟随（RDK X5）

需要头部 USB 双目摄像头。认人用板子上的 BPU（RDK X5 系统自带的 YOLOv5s），树莓派上只能看画面、不能跟随。

```bash
cd ~/minihumanoid
sudo bash install/install_vision.sh
```

装好后服务开机自启（端口 8091），摄像头只在有人看画面、跟随开着或拍照时才打开，没人用 10 秒后自动关。控制程序不受影响：它是单独的进程。

「遥控」页的「相机 · 跟随」：

- “打开画面”：头上摄像头的实时画面，约 10 帧/秒，可以选左眼或双目；勾“标出人”会把认出来的东西框出来（人用黄框，正在跟的人用绿框）。
- “开始跟随”：先点“RL 行走”，再点“开始跟随”。人在右边它右转、在左边左转，人远就往前走，近到约 0.6 米停下；人偏得太多先原地转；看不到人 1 秒就停。**跟随时别按方向键**，要停就点“停止跟随”或“急停”。第一次请用吊带或扶着。
- 开着画面时拍照，照片直接取自画面（左眼 640×480）；画面关着时照旧拍 1280×720。

跟随参数写在 `/etc/minihumanoid-vision.conf`，改完执行 `sudo systemctl restart minihumanoid-vision`：

| 设置 | 作用 | 默认值 |
|---|---|---|
| `FOLLOW_STOP_SIZE=0.35` | 人框宽度占画面多少就停下（越大停得越近） | 0.35（约 0.6 米） |
| `FOLLOW_SLOW_SIZE=0.22` | 从多宽开始减速 | 0.22（约 1 米） |
| `FOLLOW_KP_TURN=1.4` | 转向灵敏度 | 1.4 |
| `FOLLOW_LOST_S=1.0` | 看不到人多少秒停下 | 1.0 |

日志在 `~/minihumanoid/logs/vision.log`。

---

## 以后更新程序

在板子上：

```bash
cd ~/minihumanoid && git pull && bash install/install.sh
```

不带机型名运行，会保留已选的机型和全部标定。运行前要先让机器人卸力。

## 从电脑部署（可选）

不在板子上用 git，而是从电脑推送代码、模型和语音程序（Windows / Linux / macOS 都可以，需要 Python 3 和 `pip install paramiko`）：

```bash
python deploy.py --host <板子 IP> --user <登录用户名> --robots r3 --install     # 第一次
python deploy.py --host <板子 IP> --user <登录用户名> --robots r3               # 以后更新
python deploy.py --host <板子 IP> --user <登录用户名> --check                    # 只检查运行状态
```

**新机器人自带默认行走模型**：`release/<机器人>/policies/models.json` 里标了 `"default": true` 的模型，部署时如果板上还没选过模型，就自动装成开机模型（`config/policy.npz`），标定完就能“上力·站立”→“RL 行走”。板上已经选过的模型不会被覆盖。5 号机默认是 Q122（4 号机真机最稳的那个）。

`--robots` 按机器人选：`pry`（2 号机）、`r3`（3 号机）、`r4`（4 号机）、`r5`（5 号机：树莓派 3B，只有 12 个腿舵机，腿和 4 号机同一套）。5 号机第一次部署（PowerShell，在仓库根目录）：

```powershell
$env:MINIHUMANOID_PW="juji"; python deploy\deploy.py --host juji-robot5.local --user juji --robots r5 --install
```

登录密码会在运行时询问，也可以用环境变量 `MINIHUMANOID_PW` 提供。如果机器人正上着力，脚本会拒绝重启控制程序，要先在网页上“蹲下”再“卸力”。

## 文件位置（板子上）

| 东西 | 位置 |
|---|---|
| 程序 | `~/minihumanoid/minihumanoid/` |
| 当前机型描述 | `~/minihumanoid/config/mini_humanoid_legs_robot.json`（所有机型的描述在 `config/robots/`） |
| 腿的标定 | `config/calib.json`（最近 3 份历史在 `config/calib_history/`，网页上可以一键恢复） |
| 手臂/头/夹爪零位 | `config/arm_home.json` |
| IMU 零点 | `config/imu.json` |
| 行走/舞蹈模型 | `config/policies/`（随仓库发布的在 `release/<机型>/`）；手臂舞在 `config/dances/` |
| 语音 | 程序 `voice/`，服务 `minihumanoid-voice`，日志 `logs/voice.log`，Key 在 `~/.dashscope_key` |
| 运行日志 | `logs/run_*.csv`（50 Hz：关节目标、实际、负载、温度、IMU）、`logs/run_*.log`（模式切换、报警） |

## 出问题先看

| 现象 | 查什么 |
|---|---|
| 网页打不开 | `systemctl status minihumanoid`、`journalctl -u minihumanoid -n 50`、`curl http://127.0.0.1:8090/healthz` |
| 找不到舵机 | `ls -l /dev/humanoid_bus`（总线板插好了没有）；`python3 -m minihumanoid.tools scan`（先停掉控制程序） |
| 舵机报电压错误 | 12 V 舵机出厂上限常是 12 V，满电电池会超：`python3 -m minihumanoid.tools set-voltage` |
| 没有热点 | `systemctl status minihumanoid-wifi`、`sudo minihumanoid-wifi status` |
| 语音没反应 | `systemctl status minihumanoid-voice`、`curl http://127.0.0.1:8092/status`（看 `key` 和 `card`）、`arecord -l` |
| 站姿歪、走路跑偏 | 重新做第 6 步的零点和 IMU 零点 |
