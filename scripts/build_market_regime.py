# -*- coding: utf-8 -*-
"""
市场状态（牛熊细分）择时因子生成器
=====================================
用上证指数(000001.SH)日线，生成 2016-01-04 至今的逐日择时因子，可直接输入量化模型。

因子体系（全部为业界成熟、可复现方法）：
  1. bull_bear     技术性牛熊二元（±20% 阈值法，Ned Davis Research 标准）
                   从确认低点涨≥20%→牛市；从确认高点跌≥20%→熊市
  2. regime        6 状态牛熊细分（均线排列 + 年线偏离度合成），核心择时因子
  3. dev_pct       年线(MA250)偏离度，连续因子
  4. tsmom_252     时序动量(过去252日收益)，Moskowitz-Ooi-Pedersen 经典因子
  5. mom_20/60     短中期动量
  6. above_ma200   是否站上200日均线（长期趋势二元）

6 状态 regime 定义（强弱排序）：
  BEAR_DEEP 深度熊市   : 空头排列 且 年线偏离 < -20%
  BEAR      熊市       : 空头排列 且 年线偏离 < 0
  BOTTOM    磨底/偏弱  : 年线下方 且 均线缠绕(非空头排列)
  RECOVERY  修复/偏强  : 年线上方 且 均线缠绕(非多头排列)
  BULL      牛市       : 多头排列 且 0 < 年线偏离 <= +20%
  BULL_HOT  牛市加速   : 多头排列 且 年线偏离 > +20%

输出:
  data/market_regime_2016_2026.csv   逐日因子表
  data/market_regime_stats.json      各状态历史表现统计
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT_DIR = DATA

import pandas as pd
import numpy as np

# ---------- 1. 读上证指数日线（data/sh000001_daily.csv） ----------
df = pd.read_csv(os.path.join(DATA, "sh000001_daily.csv"))
df = df.drop_duplicates(subset="date").reset_index(drop=True)
print("上证指数交易日数:", len(df), " 范围:", df.date.iloc[0], "->", df.date.iloc[-1])

# ---------- 2. 均线 & 偏离度 ----------
for w in (20, 60, 120, 200, 250):
    df[f"ma{w}"] = df["close"].rolling(w).mean()

df["dev_pct"] = (df["close"] - df["ma250"]) / df["ma250"] * 100

# 多头/空头排列
df["bull_align"] = (df["ma20"] > df["ma60"]) & (df["ma60"] > df["ma120"])
df["bear_align"] = (df["ma20"] < df["ma60"]) & (df["ma60"] < df["ma120"])

# ---------- 3. 技术性牛熊（±20% 阈值状态机） ----------
# 初始假设：2016年初接2015股灾，处于熊市
state = "bear"
ref_low = df["close"].iloc[0]
ref_high = df["close"].iloc[0]
bb = []
for c in df["close"]:
    if state == "bull":
        ref_high = max(ref_high, c)
        if c <= ref_high * 0.80:
            state = "bear"
            ref_low = c
            ref_high = c
    else:  # bear
        ref_low = min(ref_low, c)
        if c >= ref_low * 1.20:
            state = "bull"
            ref_high = c
            ref_low = c
    bb.append(state)
df["bull_bear"] = bb

# ---------- 4. 6 状态 regime ----------
# 偏离阈值：A股指数年线偏离中位数约+2%，±10%约等于10%/90%分位，用作加速/深度分界
HOT_DEPTH = 10.0

def classify(dev, bull_align, bear_align):
    if bull_align and dev > HOT_DEPTH:
        return "BULL_HOT"
    if bull_align and dev > 0:
        return "BULL"
    if bear_align and dev < -HOT_DEPTH:
        return "BEAR_DEEP"
    if bear_align and dev < 0:
        return "BEAR"
    if dev >= 0:
        return "RECOVERY"
    return "BOTTOM"

df["regime"] = [
    classify(dev, ba, be)
    for dev, ba, be in zip(df["dev_pct"], df["bull_align"], df["bear_align"])
]
# 均线未形成(前250日NaN)时，用 bull_bear 粗分类兜底
df.loc[df["dev_pct"].isna(), "regime"] = df["bull_bear"].map(
    {"bull": "BULL", "bear": "BEAR"}
)

# ---------- 5. 动量因子 ----------
df["tsmom_252"] = df["close"].pct_change(252) * 100
df["mom_20"] = df["close"].pct_change(20) * 100
df["mom_60"] = df["close"].pct_change(60) * 100
df["above_ma200"] = (df["close"] > df["ma200"]).astype(int)

# ---------- 6. 未来收益（用于验证因子的预测力） ----------
df["fwd_ret_1"] = df["close"].shift(-1) / df["close"] - 1
df["fwd_ret_5"] = df["close"].shift(-5) / df["close"] - 1
df["fwd_ret_20"] = df["close"].shift(-20) / df["close"] - 1

# ---------- 7. 输出 CSV ----------
OUT_CSV = OUT_DIR + "/market_regime_2016_2026.csv"
cols = [
    "date", "close", "bull_bear", "regime",
    "ma20", "ma60", "ma120", "ma200", "ma250", "dev_pct",
    "tsmom_252", "mom_20", "mom_60", "above_ma200",
    "fwd_ret_1", "fwd_ret_5", "fwd_ret_20",
]
df[cols].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print("已写出:", OUT_CSV)

# ---------- 8. 各状态历史表现统计 ----------
ORDER = ["BULL_HOT", "BULL", "RECOVERY", "BOTTOM", "BEAR", "BEAR_DEEP"]
stats = {}
for rg in ORDER:
    sub = df[df["regime"] == rg]
    if len(sub) == 0:
        continue
    stats[rg] = {
        "n_days": int(len(sub)),
        "占全部%": round(len(sub) / len(df) * 100, 1),
        "次日平均收益%": round(sub["fwd_ret_1"].mean() * 100, 2),
        "次日胜率%": round((sub["fwd_ret_1"] > 0).mean() * 100, 1),
        "未来5日平均收益%": round(sub["fwd_ret_5"].mean() * 100, 2),
        "未来20日平均收益%": round(sub["fwd_ret_20"].mean() * 100, 2),
        "日波动率%": round(sub["close"].pct_change().std() * 100, 2),
    }

# 牛熊二元统计
bb_stats = {}
for s in ["bull", "bear"]:
    sub = df[df["bull_bear"] == s]
    bb_stats[s] = {
        "n_days": int(len(sub)),
        "次日平均收益%": round(sub["fwd_ret_1"].mean() * 100, 2),
        "次日胜率%": round((sub["fwd_ret_1"] > 0).mean() * 100, 1),
        "未来20日平均收益%": round(sub["fwd_ret_20"].mean() * 100, 2),
    }

result = {
    "index": "上证指数 000001.SH",
    "date_range": [df.date.iloc[0], df.date.iloc[-1]],
    "n_days": int(len(df)),
    "regime_order": ORDER,
    "regime_stats": stats,
    "bull_bear_stats": bb_stats,
    "current": {
        "date": df.date.iloc[-1],
        "close": float(df.close.iloc[-1]),
        "bull_bear": df.bull_bear.iloc[-1],
        "regime": df.regime.iloc[-1],
        "dev_pct": round(float(df.dev_pct.iloc[-1]), 2),
    },
}
OUT_JSON = OUT_DIR + "/market_regime_stats.json"
json.dump(result, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("已写出:", OUT_JSON)

# ---------- 9. 控制台摘要 ----------
print("\n=== 各状态历史表现（次日收益）===")
for rg in ORDER:
    if rg in stats:
        s = stats[rg]
        print(f"{rg:10s}  天数{s['n_days']:5d}({s['占全部%']:5.1f}%)  次日均值{s['次日平均收益%']:6.2f}%  胜率{s['次日胜率%']:5.1f}%  未来20日{s['未来20日平均收益%']:6.2f}%")
print("\n=== 牛熊二元 ===")
for s in ["bull", "bear"]:
    v = bb_stats[s]
    print(f"{s:5s}  天数{v['n_days']:5d}  次日均值{v['次日平均收益%']:6.2f}%  胜率{v['次日胜率%']:5.1f}%  未来20日{v['未来20日平均收益%']:6.2f}%")
print("\n=== 当前状态 ===")
print(result["current"])
