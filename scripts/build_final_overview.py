# -*- coding: utf-8 -*-
"""
生成「六因子 + 沪深300」总览图的画图数据。
口径：沪深300自身判断牛熊（bull_bear 用沪深300 状态机）。
参数：沪深300口径 · 月频 · calmar 目标 迭代确认的最终参数。
输出 data/final_overview.json：六因子 z-score 月度序列、沪深300月度收盘、月频买卖点。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

FACTORS = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]
FACTOR_CN = {
    "dev_pct": "年线偏离", "tsmom_252": "252日动量", "mom_60": "60日动量",
    "mom_20": "20日动量", "above_ma200": "200日线上方", "bull_bear": "技术牛熊",
}
# 最终参数（沪深300口径 · 月频 · calmar）
WEIGHTS = {"dev_pct": -0.134, "tsmom_252": -0.556, "mom_60": -0.408,
           "mom_20": 0.056, "above_ma200": 0.577, "bull_bear": 0.414}
BUY, SELL = 0.591, -0.062
COST = 0.001


def bullbear_state(closes):
    state = "bear"; rh = rl = closes[0]; out = []
    for c in closes:
        if state == "bull":
            rh = max(rh, c)
            if c <= rh * 0.8:
                state = "bear"; rh = rl = c
        else:
            rl = min(rl, c)
            if c >= rl * 1.2:
                state = "bull"; rh = rl = c
        out.append(1 if state == "bull" else 0)
    return out


hs = pd.read_csv(os.path.join(DATA, "hs300_daily.csv")).drop_duplicates("date").reset_index(drop=True)
hs["date"] = pd.to_datetime(hs["date"])

c = hs["close"]
for w in (20, 60, 200, 250):
    hs[f"ma{w}"] = c.rolling(w).mean()
hs["dev_pct"] = (c - hs["ma250"]) / hs["ma250"] * 100
hs["tsmom_252"] = c.pct_change(252) * 100
hs["mom_60"] = c.pct_change(60) * 100
hs["mom_20"] = c.pct_change(20) * 100
hs["above_ma200"] = (c > hs["ma200"]).astype(int)
hs["bull_bear"] = bullbear_state(c.values)

train_mask = hs["date"] <= "2021-12-31"
train_end = int(train_mask.sum())
N = len(hs)

# z-score（训练期统计量）
z_mean = hs[FACTORS].loc[train_mask].mean()
z_std = hs[FACTORS].loc[train_mask].std().replace(0, 1)
zdf = ((hs[FACTORS] - z_mean) / z_std).clip(-3.5, 3.5).fillna(0.0)

# score = 权重(归一化) · z
w = np.array([WEIGHTS[f] for f in FACTORS])
w = w / np.linalg.norm(w)
score = zdf.values @ w

# 月频再平衡日（每月最后交易日）
hs["_month"] = hs["date"].dt.to_period("M").astype(str)
last_month = hs.groupby("_month")["date"].transform("max")
is_monthly = (hs["date"] == last_month).values.astype(bool)

# 月频买卖点（全样本，从有信号起）
pos = 0.0
trades = []
for i in range(N):
    if is_monthly[i] and i > 0 and not np.isnan(score[i]):
        s = score[i]
        if pos == 0 and s > BUY:
            pos = 1.0; trades.append([str(hs["date"].iloc[i].date()), "BUY", float(c.iloc[i])])
        elif pos == 1 and s < SELL:
            pos = 0.0; trades.append([str(hs["date"].iloc[i].date()), "SELL", float(c.iloc[i])])

# 月度采样（对齐价格与六因子 z-score）
monthly = hs[is_monthly].reset_index(drop=True)
zmonthly = zdf[is_monthly].reset_index(drop=True)
labels = [str(d.date()) for d in monthly["date"]]
price = [round(float(v), 2) for v in monthly["close"]]
factors = {f: [round(float(v), 3) for v in zmonthly[f]] for f in FACTORS}
score_m = [round(float(v), 3) for v in score[is_monthly]]

out = {
    "index": "沪深300 sh000300",
    "params": {"weights": WEIGHTS, "buy": BUY, "sell": SELL, "objective": "calmar"},
    "factor_cn": FACTOR_CN,
    "labels": labels,
    "price": price,
    "factors": factors,
    "score": score_m,
    "trades": trades,
    "z_mean": {f: round(float(v), 4) for f, v in z_mean.items()},
    "z_std": {f: round(float(v), 4) for f, v in z_std.items()},
}
json.dump(out, open(os.path.join(DATA, "final_overview.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("月度数:", len(labels), "| 范围:", labels[0], "->", labels[-1])
print("买卖点:", len(trades), "笔 | 买", sum(1 for t in trades if t[1] == "BUY"),
      "卖", sum(1 for t in trades if t[1] == "SELL"))
print("末月收盘:", price[-1], "| 六因子z值末月:", {f: factors[f][-1] for f in FACTORS})
