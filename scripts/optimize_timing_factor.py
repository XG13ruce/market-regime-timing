# -*- coding: utf-8 -*-
"""
沪深300 择时因子线性加权回测 + 参数优化
==========================================
目标：6个数值因子线性加权 → score = Σ w_i * z_i
      score 上穿买入线 → 满仓；下穿卖出线 → 空仓
      在三种交易频次（每日/每周/每月）下，分别优化权重+阈值，使收益最大化。

方法：
  - 因子 z-score 用【训练期】(2016-2021) 的均值/标准差，避免未来函数
  - 样本内(训练期 2016~2021)用差分进化优化 6权重+2阈值
  - 样本外(2022~2026)验证，暴露过拟合
  - 交易成本：单边 0.1%（指数ETF，含手续费+冲击）

6个因子：
  dev_pct      年线(MA250)偏离度
  tsmom_252    252日时序动量
  mom_60       60日动量
  mom_20       20日动量
  above_ma200  是否站上200日线(0/1)
  bull_bear    技术性牛熊(±20%阈值, 牛=1 熊=0)
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data")

FACTORS = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]
FACTOR_NAMES = {
    "dev_pct": "年线偏离", "tsmom_252": "252日动量", "mom_60": "60日动量",
    "mom_20": "20日动量", "above_ma200": "200日线上方", "bull_bear": "技术牛熊",
}
COST = 0.001  # 单边 0.1%

# ---------- 1. 读沪深300日线（data/hs300_daily.csv） ----------
df = pd.read_csv(os.path.join(OUT, "hs300_daily.csv"))
df = df.drop_duplicates("date").reset_index(drop=True)
print("沪深300 交易日:", len(df), df.date.iloc[0], "->", df.date.iloc[-1])

# ---------- 2. 因子 ----------
for w in (20, 60, 200, 250):
    df[f"ma{w}"] = df["close"].rolling(w).mean()
df["dev_pct"] = (df["close"] - df["ma250"]) / df["ma250"] * 100
df["tsmom_252"] = df["close"].pct_change(252) * 100
df["mom_60"] = df["close"].pct_change(60) * 100
df["mom_20"] = df["close"].pct_change(20) * 100
df["above_ma200"] = (df["close"] > df["ma200"]).astype(int)

# 技术性牛熊（±20% 阈值状态机）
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

# ---------- 3. 训练/测试分割 + z-score ----------
df["date"] = pd.to_datetime(df["date"])
train_mask = df["date"] <= "2021-12-31"
test_mask = ~train_mask
z_mean = df.loc[train_mask, FACTORS].mean()
z_std = df.loc[train_mask, FACTORS].std().replace(0, 1)
zdf = (df[FACTORS] - z_mean) / z_std
zdf = zdf.fillna(0.0)
Z = zdf.values
CLOSE = df["close"].values
N = len(df)

# 调仓日标记（三种频次）
df["is_daily"] = 1
df["is_weekly"] = 0
df["is_monthly"] = 0
df["_week"] = df["date"].dt.isocalendar().week.astype(int) + df["date"].dt.year * 100
df["_month"] = df["date"].dt.to_period("M").astype(str)
# 每周最后一个交易日
last_week = df.groupby("_week")["date"].transform("max")
df.loc[df["date"] == last_week, "is_weekly"] = 1
# 每月最后一个交易日
last_month = df.groupby("_month")["date"].transform("max")
df.loc[df["date"] == last_month, "is_monthly"] = 1

REBAL = {
    "daily": df["is_daily"].values.astype(bool),
    "weekly": df["is_weekly"].values.astype(bool),
    "monthly": df["is_monthly"].values.astype(bool),
}

# ---------- 4. 回测函数 ----------
def run_backtest(weights, buy, sell, rebal, start_idx=0, end_idx=N):
    norm = np.linalg.norm(weights)
    if norm < 1e-9:
        w = np.zeros_like(weights)
    else:
        w = weights / norm
    score = Z @ w
    if sell > buy:
        buy, sell = sell, buy
    pos = 0.0
    nav = 1.0
    nav_curve = np.empty(end_idx - start_idx)
    daily_ret = np.empty(end_idx - start_idx)
    trades = 0
    for i in range(start_idx, end_idx):
        if i > start_idx:
            r = CLOSE[i] / CLOSE[i - 1] - 1
            nav *= (1 + pos * r)
        nav_curve[i - start_idx] = nav
        daily_ret[i - start_idx] = (CLOSE[i] / CLOSE[i - 1] - 1) * pos if i > start_idx else 0
        if rebal[i]:
            s = score[i]
            if pos == 0 and s > buy:
                pos = 1.0; trades += 1; nav *= (1 - COST)
            elif pos == 1 and s < sell:
                pos = 0.0; trades += 1; nav *= (1 - COST)
    nav_curve[-1] = nav
    total_ret = nav - 1
    years = (end_idx - start_idx) / 252
    ann_ret = nav ** (1 / years) - 1 if years > 0 else 0
    # 最大回撤
    peak = np.maximum.accumulate(nav_curve)
    mdd = float(((peak - nav_curve) / peak).max())
    # 夏普
    dr = daily_ret[1:] if len(daily_ret) > 1 else daily_ret
    sharpe = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 0 else 0
    return dict(total_ret=total_ret, ann_ret=ann_ret, mdd=mdd, sharpe=sharpe, trades=trades, nav=nav)

# ---------- 5. 优化（样本内 2016~2021） ----------
train_start = 0
train_end = int(train_mask.sum())
bounds = [(-3, 3)] * 6 + [(-3, 3), (-3, 3)]
OBJECTIVES = {"ret_only": "纯收益最大化", "calmar": "收益回撤比最大化"}

results = {}
for obj_name, obj_label in OBJECTIVES.items():
    for freq in ["daily", "weekly", "monthly"]:
        def obj(x):
            w = x[:6]; buy = x[6]; sell = x[7]
            r = run_backtest(w, buy, sell, REBAL[freq], train_start, train_end)
            if obj_name == "ret_only":
                return -r["ann_ret"]
            return -(r["ann_ret"] / max(r["mdd"], 0.05))
        de = differential_evolution(obj, bounds, maxiter=60, popsize=15, seed=42,
                                    tol=1e-4, polish=True, disp=False)
        x = de.x
        w = x[:6] / (np.linalg.norm(x[:6]) + 1e-12)
        buy, sell = x[6], x[7]
        if sell > buy:
            buy, sell = sell, buy
        tr = run_backtest(x[:6], buy, sell, REBAL[freq], train_start, train_end)
        te = run_backtest(x[:6], buy, sell, REBAL[freq], train_end, N)
        full = run_backtest(x[:6], buy, sell, REBAL[freq], 0, N)
        key = f"{obj_name}_{freq}"
        results[key] = {
            "objective": obj_label,
            "freq": freq,
            "weights": dict(zip(FACTORS, [round(float(v), 3) for v in w])),
            "weight_names": dict(zip(FACTORS, [FACTOR_NAMES[f] for f in FACTORS])),
            "buy_thresh": round(float(buy), 3),
            "sell_thresh": round(float(sell), 3),
            "train": {k: round(float(v), 4) for k, v in tr.items() if k != "nav"},
            "test": {k: round(float(v), 4) for k, v in te.items() if k != "nav"},
            "full": {k: round(float(v), 4) for k, v in full.items() if k != "nav"},
        }
        print(f"\n[{obj_name}/{freq}] 训练年化 {tr['ann_ret']*100:.2f}% | 测试年化 {te['ann_ret']*100:.2f}% | 全样本年化 {full['ann_ret']*100:.2f}% | 回撤 {full['mdd']*100:.1f}% | 交易{full['trades']}次")

# ---------- 6. 基准（买入持有） ----------
bh_total = CLOSE[-1] / CLOSE[train_start] - 1
bh_ann = (CLOSE[-1] / CLOSE[train_start]) ** (252 / N) - 1
# 样本外基准
bh_test_total = CLOSE[-1] / CLOSE[train_end] - 1
bh_test_ann = (CLOSE[-1] / CLOSE[train_end]) ** (252 / (N - train_end)) - 1

summary = {
    "index": "沪深300 sh000300",
    "date_range": [str(df.date.iloc[0].date()), str(df.date.iloc[-1].date())],
    "n_days": N,
    "train_period": "2016-01 ~ 2021-12",
    "test_period": "2022-01 ~ 2026-12",
    "cost_per_side": COST,
    "factors": FACTOR_NAMES,
    "baseline": {
        "buy_hold_total": round(float(bh_total), 4),
        "buy_hold_ann": round(float(bh_ann), 4),
        "buy_hold_test_ann": round(float(bh_test_ann), 4),
    },
    "results": results,
}
out_json = OUT + "/hs300_timing_optimize.json"
json.dump(summary, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n已写出:", out_json)
print("\n=== 基准(买入持有) ===")
print(f"全样本年化 {bh_ann*100:.2f}% | 样本外年化 {bh_test_ann*100:.2f}%")

# ---------- 7. 导出最优方案净值曲线（calmar/monthly） ----------
best = results["calmar_monthly"]
w_best = np.array([best["weights"][f] for f in FACTORS])
buy_b, sell_b = best["buy_thresh"], best["sell_thresh"]
score = Z @ w_best
pos = 0.0
nav = 1.0
navs = np.empty(N)
for i in range(N):
    if i > 0:
        nav *= (1 + pos * (CLOSE[i] / CLOSE[i - 1] - 1))
    navs[i] = nav
    if REBAL["monthly"][i]:
        s = score[i]
        if pos == 0 and s > buy_b:
            pos = 1.0; nav *= (1 - COST)
        elif pos == 1 and s < sell_b:
            pos = 0.0; nav *= (1 - COST)
navs[-1] = nav
out_nav = pd.DataFrame({
    "date": df["date"].dt.strftime("%Y-%m-%d"),
    "strategy": navs,
    "buy_hold": CLOSE / CLOSE[0],
})
out_nav.to_csv(OUT + "/hs300_nav_curve.csv", index=False, encoding="utf-8-sig")
print("净值曲线已导出:", OUT + "/hs300_nav_curve.csv")
