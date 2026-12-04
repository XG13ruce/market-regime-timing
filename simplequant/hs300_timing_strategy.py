# -*- coding: utf-8 -*-
"""
沪深300 六因子线性加权择时（日/周/月三频次）

因子（6个）：
  dev_pct      年线(MA250)偏离度
  tsmom_252    252日时序动量
  mom_60       60日动量
  mom_20       20日动量
  above_ma200  是否站上200日线(0/1)
  bull_bear    技术性牛熊(±20%阈值状态机)

方法：6因子 z-score（训练期 2016-2021 统计量固定，避免未来函数）→ 线性加权 score
      score 上穿买入线 → 满仓；下穿卖出线 → 空仓
频次：params.freq = daily / weekly / monthly（默认 monthly，样本外唯一为正）

信号时序：K线收盘产生信号，下一根K线开盘成交（与 SimpleQuant 一致）。
标的选择：请选「沪深300 指数」或「沪深300 ETF」作为唯一标的。
注意：bull_bear 状态机是路径依赖的，建议回测区间从 2016 年起，才能与训练期完全一致。
"""


class Strategy(PerAsset):
    params = (
        ("freq", "monthly"),    # daily / weekly / monthly
        ("position_pct", 100),  # 满仓
    )

    FACTOR_KEYS = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]

    # z-score 训练期统计量（沪深300，2016-2021）
    Z_MEAN = {
        "dev_pct": 4.547064,
        "tsmom_252": 11.077741,
        "mom_60": 2.316236,
        "mom_20": 0.744883,
        "above_ma200": 0.606434,
        "bull_bear": 0.747433,
    }
    Z_STD = {
        "dev_pct": 9.493842,
        "tsmom_252": 15.637988,
        "mom_60": 8.400304,
        "mom_20": 4.974842,
        "above_ma200": 0.488708,
        "bull_bear": 0.434633,
    }

    # 三频次权重与阈值（收益回撤比目标，样本内 2016-2021 优化）
    CONFIGS = {
        "daily":   {"w": [0.038, -0.247, -0.341, -0.756, 0.491, -0.091], "buy": 1.309, "sell": 0.368},
        "weekly":  {"w": [0.165, -0.603, 0.384, -0.609, -0.279, 0.117], "buy": 1.679, "sell": -1.381},
        "monthly": {"w": [-0.134, -0.556, -0.408, 0.056, 0.577, 0.414], "buy": 0.591, "sell": -0.062},
    }

    def __init__(self):
        super().__init__()
        d = self.datas[0]
        self._d = d
        self.ma20 = bt.ind.SMA(d.close, period=20)
        self.ma60 = bt.ind.SMA(d.close, period=60)
        self.ma200 = bt.ind.SMA(d.close, period=200)
        self.ma250 = bt.ind.SMA(d.close, period=250)
        # 预扫描月末/周末交易日（回测批量模式，数据已完整加载）
        n = len(d)
        dates = [d.datetime.date(-i) for i in range(n)][::-1]
        self._month_ends = set()
        self._week_ends = set()
        for i in range(n):
            y, m = dates[i].year, dates[i].month
            if i == n - 1 or (y, m) != (dates[i + 1].year, dates[i + 1].month):
                self._month_ends.add(dates[i])
            if i == n - 1 or dates[i].isocalendar()[:2] != dates[i + 1].isocalendar()[:2]:
                self._week_ends.add(dates[i])
        # 技术牛熊状态机
        self._state = "bear"
        self._ref_low = None
        self._ref_high = None

    def _update_bb(self, close):
        if self._ref_low is None:
            self._ref_low = self._ref_high = close
            return 0.0
        if self._state == "bull":
            self._ref_high = max(self._ref_high, close)
            if close <= self._ref_high * 0.80:
                self._state = "bear"
                self._ref_low = self._ref_high = close
        else:
            self._ref_low = min(self._ref_low, close)
            if close >= self._ref_low * 1.20:
                self._state = "bull"
                self._ref_high = self._ref_low = close
        return 1.0 if self._state == "bull" else 0.0

    def next(self):
        d = self._d
        close = d.close[0]
        # 每根 K 线都更新技术牛熊状态机（从数据起点开始，保证与全历史一致）
        self._update_bb(close)
        if len(d) < 253:
            return
        freq = self.p.freq
        dt = d.datetime.date(0)
        if freq == "monthly":
            if dt not in self._month_ends:
                return
        elif freq == "weekly":
            if dt not in self._week_ends:
                return
        # 计算 6 因子原始值
        ma250 = self.ma250[0]
        if ma250 != ma250 or ma250 <= 0:
            return
        ma200 = self.ma200[0]
        dev_pct = (close - ma250) / ma250 * 100.0
        tsmom_252 = (close / d.close[-252] - 1.0) * 100.0
        mom_60 = (close / d.close[-60] - 1.0) * 100.0
        mom_20 = (close / d.close[-20] - 1.0) * 100.0
        above_ma200 = 1.0 if close > ma200 else 0.0
        bull_bear = 1.0 if self._state == "bull" else 0.0
        raw = [dev_pct, tsmom_252, mom_60, mom_20, above_ma200, bull_bear]
        # z-score 标准化 + 线性加权
        keys = self.FACTOR_KEYS
        z = [(raw[i] - self.Z_MEAN[keys[i]]) / self.Z_STD[keys[i]] for i in range(6)]
        cfg = self.CONFIGS[freq]
        score = sum(cfg["w"][i] * z[i] for i in range(6))
        # 阈值买卖
        holding = self.getposition(d).size > 0
        if not holding and score > cfg["buy"]:
            self.order_target_pct(d, self.slot_pct, ("", {}))
        elif holding and score < cfg["sell"]:
            self.order_target_pct(d, 0.0, ("", {}))
