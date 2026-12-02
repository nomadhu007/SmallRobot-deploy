"""VAD 阈值的计算。抽成纯函数是为了能在没有麦克风的机器上测。

**为什么需要上限**（2026-09-16 实事）：
电机上力后舵机静止微振把麦克风底噪从 ~20 抬到 ~400。标定窗口只有 0.8 秒，
里面混进一个瞬时尖峰（P90=2618），算出阈值 **3272**。正常说话到这套麦阵
大概 RMS 300~1000，**永远够不到 3272**，于是台灯彻底"听不见"——
而日志里一切正常，只是再没有一条"听到"。

**为什么还需要下限之外的"可信"判据**（2026-09-30 实事）：
为了躲开上面那个尖峰，标定改成采多次取"中位数最低"的一次。结果一次
采集**返回了全 0**（设备没出数，Recorder 不报错），中位数 0 自然最低，
于是它胜出，阈值落到下限 300 —— 而这台机器真实底噪是 ~390。
阈值低于底噪 = VAD 每一帧都判"有人在说话"，永远等不到句子结束。

两个方向的失败**都是静默的**：不会报错，只是"它不理我了"或者
"它一句话要等十几秒"。所以这里的规则是：
  * 超上限 -> 截断并大声报警
  * 采样不可信 -> **宁可不改阈值**，也不装一个没量准的数

这种失败最坏的地方是静默：用的人只会觉得"它今天不理我了"，然后不会来
反馈。所以任何一边出问题都必须留下大声的日志。
"""
from __future__ import annotations

# ---- 采样是否可信 ----------------------------------------------------------
# 中位数低于这个值，不是"房间很安静"，是麦克风压根没出数：真实房间
# 底噪在任何一台台灯上都是两位数往上（一号 ~200、四号 ~390）。
DEAD_MEDIAN = 2.0
# 一半以上的帧是精确 0 —— 模拟麦克风做不到这件事，只有掉帧能做到。
DEAD_ZERO_RATIO = 0.5
# （2026-10-01 删掉了"中位数相差 4 倍就丢弃安静那次"的规则。它的前提
# "房间不会这么快安静下来"是错的：噪声来自**台灯自己**（开机动作的舵机声、
# 开机那句话）时持续好几秒，一停房间立刻就安静。实测开机三次采样
# 中位 4992 / 1195 / 556，那条规则恰好把两次安静的扔了、留下最吵的，
# 阈值顶到 1200 —— 那个进程要是一直跑下去，怎么喊都听不见。）


def percentile(sorted_vals, q: float) -> float:
    """已排序序列的分位数。q 取 0~1。"""
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, int(len(sorted_vals) * q))
    return float(sorted_vals[i])


def compute(frames, margin: float = 2.5, floor_min: float = 300.0,
            ceiling: float = 1200.0) -> dict:
    """由一段静音的逐帧 RMS 算出 VAD 阈值。

    返回 dict，带上中间量和是否被上限截断 —— 调用方要把这些写进日志，
    否则出问题时又只能靠猜。
    """
    if not frames:
        return {"threshold": floor_min, "median": 0.0, "p90": 0.0,
                "raw": floor_min, "clamped": False, "samples": 0,
                "zeros": 0, "zero_ratio": 1.0}
    vals = sorted(float(v) for v in frames)
    med = percentile(vals, 0.5)
    p90 = percentile(vals, 0.9)
    zeros = sum(1 for v in vals if v <= 0.0)
    # 以中位数为基准，P90 只做兜底（尖峰噪声中位数看不见，但也不该主导）。
    base = max(med, p90 * 0.5)
    raw = max(base * margin, floor_min)
    thr = min(raw, ceiling)
    return {"threshold": thr, "median": med, "p90": p90, "raw": raw,
            "clamped": raw > ceiling, "samples": len(vals),
            "zeros": zeros, "zero_ratio": zeros / float(len(vals))}


def dead_reason(r: dict) -> str:
    """这次采样是不是死的。返回中文原因，''=可信。"""
    if not r.get("samples"):
        return "一帧都没采到"
    if r.get("zero_ratio", 0.0) >= DEAD_ZERO_RATIO:
        return "%.0f%% 的帧是精确 0（设备没出数）" % (r["zero_ratio"] * 100)
    if r.get("median", 0.0) < DEAD_MEDIAN:
        return "中位数只有 %.1f（低于真实底噪的可能下限）" % r.get("median", 0.0)
    return ""


def polluted(r: dict, ratio: float = 3.0) -> bool:
    """P90 远高于中位数 = 窗口里混进了尖峰（舵机动作/说话声）。"""
    med = r.get("median", 0.0)
    if med <= 0:
        return False
    return r.get("p90", 0.0) > med * ratio


def pick(samples, polluted_ratio: float = 3.0) -> dict:
    """从多次采样里挑一次可信的。

    返回 {"best": dict|None, "rejected": [(sample, 原因), ...]}。
    best 为 None 表示**没有一次可信**，调用方此时必须保持原阈值不动
    并报警 —— 装一个没量准的阈值比不改更糟。
    """
    rejected = []
    live = []
    for r in samples:
        why = dead_reason(r)
        if why:
            rejected.append((r, why))
        else:
            live.append(r)
    if not live:
        return {"best": None, "rejected": rejected}
    # 先挑没被尖峰污染的；同样干净（或同样脏）时挑算出来阈值最低的 ——
    # 死采样已经在上面排除了，剩下的采样里阈值偏高只可能是噪声混了进来。
    live.sort(key=lambda r: (polluted(r, polluted_ratio), r["threshold"]))
    return {"best": live[0], "rejected": rejected}


# ---------------------------------------------------------------- 实时底噪
class NoiseTracker:
    """实时跟踪底噪，让 VAD 阈值跟着环境走，而不是只在开机定一次。

    2026-10-01 四号台灯："台灯台灯，跳个舞"被识别成"还能还能跳个舞"，没唤醒。
    开机标定时舵机没动，底噪 394 -> 阈值 591；之后视觉跟随一直在转，舵机声把
    底噪抬到 ~600，和阈值一样高 —— 台灯以为一直有人在说话，一段段录到 15 秒
    上限，噪音和人声混成一团送去识别，唤醒词就丢了。

    做法：最近 window 帧的音量取低分位数当作"此刻的底噪"。说话总有停顿，
    低分位数代表的是噪音而不是人声；舵机的咔哒声是尖峰，也进不了低分位。
    阈值 = max(标定值, 底噪 × margin)，不超过 ceiling。噪音退了阈值自己回落。
    """

    def __init__(self, window: int = 100, pct: float = 0.2, margin: float = 1.5,
                 ceiling: float = 1200.0, min_frames: int = 30, every: int = 10):
        import collections
        self.levels = collections.deque(maxlen=window)
        self.pct, self.margin, self.ceiling = pct, margin, ceiling
        self.min_frames, self.every = min_frames, every
        self.floor = 0.0
        self._n = 0

    def push(self, level: float) -> None:
        self.levels.append(float(level))
        self._n += 1
        if len(self.levels) >= self.min_frames and self._n % self.every == 0:
            self.floor = percentile(sorted(self.levels), self.pct)

    def ready(self) -> bool:
        return len(self.levels) >= self.min_frames and self.floor > 0

    def threshold(self, base: float, trust_base: bool = True,
                  floor_min: float = 0.0) -> float:
        """当前该用的阈值。底噪还没攒够帧数时就用标定值。

        trust_base=False：开机标定本身被污染了（截断到上限 / 被尖峰污染）。
        这时标定值不能再当下限 —— 2026-10-01 15:41 四号台灯开机标定撞上人
        说话，中位 768 -> 阈值截到 1200，老规则 max(标定值, 实时) 让它一直
        卡在 1200，正常音量说话再也触发不了。实时底噪攒够之后改听实时的，
        只保留 floor_min 这道绝对下限。
        """
        dyn = min(self.ceiling, self.floor * self.margin)
        if not trust_base and self.ready():
            return max(float(floor_min), dyn)
        return max(float(base), dyn)
