# -*- coding: utf-8 -*-
"""
生成三种频次策略净值曲线 + 买卖点，供一张图展示。
复用 optimize_timing_factor.py 的数据加载与因子逻辑，
用 calmar 目标下三频次各自的最优权重重放回测。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data")

FACTORS = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]
COST = 0.001

# 读沪深300日线（data/hs300_daily.csv）
df = pd.read_csv(os.path.join(OUT, "hs300_daily.csv"))
df = df.drop_duplicates("date").reset_index(drop=True)

for w in (20, 60, 200, 250):
    df[f"ma{w}"] = df["close"].rolling(w).mean()
df["dev_pct"] = (df["close"] - df["ma250"]) / df["ma250"] * 100
df["tsmom_252"] = df["close"].pct_change(252) * 100
df["mom_60"] = df["close"].pct_change(60) * 100
df["mom_20"] = df["close"].pct_change(20) * 100
df["above_ma200"] = (df["close"] > df["ma200"]).astype(int)

state = "bear"; ref_low = df["close"].iloc[0]; ref_high = df["close"].iloc[0]
bb = []
for c in df["close"]:
    if state == "bull":
        ref_high = max(ref_high, c)
        if c <= ref_high * 0.80:
            state = "bear"; ref_low = c; ref_high = c
    else:
        ref_low = min(ref_low, c)
        if c >= ref_low * 1.20:
            state = "bull"; ref_high = c; ref_low = c
    bb.append(state)
df["bull_bear"] = [1 if s == "bull" else 0 for s in bb]

df["date"] = pd.to_datetime(df["date"])
train_mask = df["date"] <= "2021-12-31"
z_mean = df.loc[train_mask, FACTORS].mean()
z_std = df.loc[train_mask, FACTORS].std().replace(0, 1)
zdf = (df[FACTORS] - z_mean) / z_std
zdf = zdf.fillna(0.0)
Z = zdf.values
CLOSE = df["close"].values
N = len(df)
DATES = df["date"].dt.strftime("%Y-%m-%d").tolist()

df["is_daily"] = 1
df["is_weekly"] = 0
df["is_monthly"] = 0
df["_week"] = df["date"].dt.isocalendar().week.astype(int) + df["date"].dt.year * 100
df["_month"] = df["date"].dt.to_period("M").astype(str)
last_week = df.groupby("_week")["date"].transform("max")
df.loc[df["date"] == last_week, "is_weekly"] = 1
last_month = df.groupby("_month")["date"].transform("max")
df.loc[df["date"] == last_month, "is_monthly"] = 1

REBAL = {
    "daily": df["is_daily"].values.astype(bool),
    "weekly": df["is_weekly"].values.astype(bool),
    "monthly": df["is_monthly"].values.astype(bool),
}

opt = json.load(open(OUT + "/hs300_timing_optimize.json", encoding="utf-8"))

def replay(freq):
    r = opt["results"]["calmar_" + freq]
    w = np.array([r["weights"][f] for f in FACTORS], dtype=float)
    norm = np.linalg.norm(w)
    if norm > 1e-9:
        w = w / norm
    buy, sell = r["buy_thresh"], r["sell_thresh"]
    if sell > buy:
        buy, sell = sell, buy
    score = Z @ w
    pos = 0.0
    nav = 1.0
    navs = np.empty(N)
    trades = []
    for i in range(N):
        if i > 0:
            nav *= (1 + pos * (CLOSE[i] / CLOSE[i - 1] - 1))
        navs[i] = nav
        if REBAL[freq][i]:
            s = score[i]
            if pos == 0 and s > buy:
                pos = 1.0; nav *= (1 - COST)
                trades.append([DATES[i], "BUY", round(float(nav), 4)])
            elif pos == 1 and s < sell:
                pos = 0.0; nav *= (1 - COST)
                trades.append([DATES[i], "SELL", round(float(nav), 4)])
    return navs, trades

series = {}
all_trades = {}
for freq in ["daily", "weekly", "monthly"]:
    navs, trades = replay(freq)
    series[freq] = navs
    all_trades[freq] = trades
    print(f"[{freq}] 最终净值 {navs[-1]:.3f} | 交易 {len(trades)} 次")

# 基准
bh = CLOSE / CLOSE[0]
series["bench"] = bh
print(f"[bench] 最终净值 {bh[-1]:.3f}")

# 导出逐日净值 CSV（4列）
out_df = pd.DataFrame({
    "date": DATES,
    "daily": series["daily"],
    "weekly": series["weekly"],
    "monthly": series["monthly"],
    "bench": series["bench"],
})
out_df.to_csv(OUT + "/hs300_3freq_nav.csv", index=False, encoding="utf-8-sig")

# 导出买卖点 JSON
json.dump(all_trades, open(OUT + "/hs300_3freq_trades.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("已导出 hs300_3freq_nav.csv 和 hs300_3freq_trades.json")

# 打印月度采样坐标（供画图）
df["ym"] = df["date"].dt.to_period("M")
ym_last = df.groupby("ym")["date"].transform("max")
msk = (df["date"] == ym_last).values
msk_idx = np.where(msk)[0]

# 打印各频次最终净值范围和交易点数量
print("\n=== 月度采样点数量:", len(msk_idx), "===")
for freq in ["daily", "weekly", "monthly", "bench"]:
    vals = series[freq][msk_idx]
    print(f"{freq}: min={vals.min():.2f} max={vals.max():.2f} 末={vals[-1]:.2f}")
