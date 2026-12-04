# -*- coding: utf-8 -*-
"""
牛熊口径对比：上证指数 vs 沪深300
====================================
A. 牛熊划分差异：两指数 bull_bear / regime 的一致率；用【沪深300未来20日收益】验证哪个口径预测力更强。
B. 择时参数对比：bull_bear 因子分别用「沪深300口径」vs「上证口径」，其余5因子不变，
   各自差分进化重新优化（calmar 目标），对比样本内外收益。

结论判定标准：我们交易的是沪深300，因此「正确答案」一律用沪深300的未来收益。
"""
import json, os
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

FACTORS = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]
FACTOR_NAMES = {
    "dev_pct": "年线偏离", "tsmom_252": "252日动量", "mom_60": "60日动量",
    "mom_20": "20日动量", "above_ma200": "200日线上方", "bull_bear": "技术牛熊",
}
COST = 0.001


def bullbear_state(closes):
    """±20% 阈值技术性牛熊状态机，返回 1(牛)/0(熊) 序列"""
    state = "bear"
    rh = rl = closes[0]
    out = []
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


# ---------- 加载数据 ----------
hs = pd.read_csv(os.path.join(DATA, "hs300_daily.csv")).drop_duplicates("date").reset_index(drop=True)
sh = pd.read_csv(os.path.join(DATA, "sh000001_daily.csv")).drop_duplicates("date").reset_index(drop=True)

# 上证 bull_bear 状态机，按日期对齐到沪深300（缺失日向前填充）
sh_bb = dict(zip(sh["date"], bullbear_state(sh["close"].values)))
hs["sh_bb"] = hs["date"].map(sh_bb).ffill().astype(int)

# 沪深300 自身 bull_bear
hs["hs300_bb"] = bullbear_state(hs["close"].values)

# 沪深300 其余 5 因子
c = hs["close"]
for w in (20, 60, 200, 250):
    hs[f"ma{w}"] = c.rolling(w).mean()
hs["dev_pct"] = (c - hs["ma250"]) / hs["ma250"] * 100
hs["tsmom_252"] = c.pct_change(252) * 100
hs["mom_60"] = c.pct_change(60) * 100
hs["mom_20"] = c.pct_change(20) * 100
hs["above_ma200"] = (c > hs["ma200"]).astype(int)

# ---------- A. 牛熊划分对比 ----------
sh_r = pd.read_csv(os.path.join(DATA, "market_regime_2016_2026.csv"))[["date", "bull_bear", "regime"]]
hs_r = pd.read_csv(os.path.join(DATA, "hs300_market_regime.csv"))[["date", "bull_bear", "regime", "fwd_ret_20"]]
sh_r = sh_r.rename(columns={"bull_bear": "sh_bb", "regime": "sh_regime"})
hs_r = hs_r.rename(columns={"bull_bear": "hs_bb", "regime": "hs_regime"})
m = sh_r.merge(hs_r, on="date", how="inner")
n = len(m)

bb_agree = float((m["sh_bb"] == m["hs_bb"]).mean())
rg_agree = float((m["sh_regime"] == m["hs_regime"]).mean())

# 分歧方向：上证判牛而沪深300判熊的天数 / 反之
sh_bull_hs_bear = int(((m["sh_bb"] == "bull") & (m["hs_bb"] == "bear")).sum())
sh_bear_hs_bull = int(((m["sh_bb"] == "bear") & (m["hs_bb"] == "bull")).sum())

# 预测力验证：target = 沪深300未来20日收益（剔除尾部NaN）
target = m["fwd_ret_20"].astype(float)
valid = target.notna()
def spread(col):
    bull = target[(m[col] == "bull") & valid].mean()
    bear = target[(m[col] == "bear") & valid].mean()
    return float(bull), float(bear), float(bull - bear)

sh_bull, sh_bear, sh_spread = spread("sh_bb")
hs_bull, hs_bear, hs_spread = spread("hs_bb")

# regime 6状态预测力：用沪深300未来20日收益，看两口径 regime 的组间差异（std of group means）
def regime_spread(col):
    grp = target[(valid)].groupby(m.loc[valid, col]).mean()
    return float(grp.std())

sh_rg_std = regime_spread("sh_regime")
hs_rg_std = regime_spread("hs_regime")

part_a = {
    "n_common_days": n,
    "bull_bear_一致率": round(bb_agree * 100, 2),
    "regime_一致率": round(rg_agree * 100, 2),
    "分歧_上证牛沪深熊_天数": sh_bull_hs_bear,
    "分歧_上证熊沪深牛_天数": sh_bear_hs_bull,
    "预测力_bull_bear_区分度(未来20日%)": {
        "上证口径": {"bull组": round(sh_bull * 100, 2), "bear组": round(sh_bear * 100, 2), "差": round(sh_spread * 100, 2)},
        "沪深300口径": {"bull组": round(hs_bull * 100, 2), "bear组": round(hs_bear * 100, 2), "差": round(hs_spread * 100, 2)},
    },
    "预测力_regime_组间波动(未来20日%)": {
        "上证口径": round(sh_rg_std * 100, 3),
        "沪深300口径": round(hs_rg_std * 100, 3),
    },
}
print("=" * 60)
print("A. 牛熊划分对比（共同交易日 %d 天）" % n)
print("  bull_bear 一致率: %.2f%%" % (bb_agree * 100))
print("  regime    一致率: %.2f%%" % (rg_agree * 100))
print("  分歧: 上证牛/沪深熊 %d 天 | 上证熊/沪深牛 %d 天" % (sh_bull_hs_bear, sh_bear_hs_bull))
print("  预测力(bull_bear 区分度, 未来20日沪深300收益):")
print("    上证口径: bull %+.2f%% / bear %+.2f%% / 差 %+.2f%%" % (sh_bull * 100, sh_bear * 100, sh_spread * 100))
print("    沪深300: bull %+.2f%% / bear %+.2f%% / 差 %+.2f%%" % (hs_bull * 100, hs_bear * 100, hs_spread * 100))
print("  预测力(regime 组间波动): 上证 %.3f%% | 沪深300 %.3f%%" % (sh_rg_std * 100, hs_rg_std * 100))

# ---------- B. 择时参数对比 ----------
hs["date"] = pd.to_datetime(hs["date"])
train_mask = hs["date"] <= "2021-12-31"
train_end = int(train_mask.sum())
N = len(hs)

hs["is_daily"] = 1
hs["is_weekly"] = 0
hs["is_monthly"] = 0
hs["_week"] = hs["date"].dt.isocalendar().week.astype(int) + hs["date"].dt.year * 100
hs["_month"] = hs["date"].dt.to_period("M").astype(str)
last_week = hs.groupby("_week")["date"].transform("max")
hs.loc[hs["date"] == last_week, "is_weekly"] = 1
last_month = hs.groupby("_month")["date"].transform("max")
hs.loc[hs["date"] == last_month, "is_monthly"] = 1

REBAL = {
    "daily": hs["is_daily"].values.astype(bool),
    "weekly": hs["is_weekly"].values.astype(bool),
    "monthly": hs["is_monthly"].values.astype(bool),
}
CLOSE = hs["close"].values


def run_backtest(weights, buy, sell, rebal, Z, start_idx=0, end_idx=N):
    norm = np.linalg.norm(weights)
    w = weights / norm if norm > 1e-9 else np.zeros_like(weights)
    score = Z @ w
    if sell > buy:
        buy, sell = sell, buy
    pos = 0.0; nav = 1.0; trades = 0
    nav_curve = np.empty(end_idx - start_idx)
    daily_ret = np.empty(end_idx - start_idx)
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
    peak = np.maximum.accumulate(nav_curve)
    mdd = float(((peak - nav_curve) / peak).max())
    dr = daily_ret[1:] if len(daily_ret) > 1 else daily_ret
    sharpe = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 0 else 0
    return dict(total_ret=total_ret, ann_ret=ann_ret, mdd=mdd, sharpe=sharpe, trades=trades, nav=nav)


bounds = [(-3, 3)] * 6 + [(-3, 3), (-3, 3)]
results = {}

for bb_name, bb_col in [("hs300", "hs300_bb"), ("sh", "sh_bb")]:
    factor_df = hs[[FACTORS[0], FACTORS[1], FACTORS[2], FACTORS[3], FACTORS[4]]].copy()
    factor_df["bull_bear"] = hs[bb_col]
    z_mean = factor_df.loc[train_mask].mean()
    z_std = factor_df.loc[train_mask].std().replace(0, 1)
    zdf = (factor_df - z_mean) / z_std
    zdf = zdf.fillna(0.0)
    Z = zdf.values
    for freq in ["daily", "weekly", "monthly"]:
        def obj(x):
            w = x[:6]; buy = x[6]; sell = x[7]
            r = run_backtest(w, buy, sell, REBAL[freq], Z, 0, train_end)
            return -(r["ann_ret"] / max(r["mdd"], 0.05))
        de = differential_evolution(obj, bounds, maxiter=60, popsize=15, seed=42,
                                    tol=1e-4, polish=True, disp=False)
        x = de.x
        w = x[:6] / (np.linalg.norm(x[:6]) + 1e-12)
        buy, sell = x[6], x[7]
        if sell > buy:
            buy, sell = sell, buy
        tr = run_backtest(x[:6], buy, sell, REBAL[freq], Z, 0, train_end)
        te = run_backtest(x[:6], buy, sell, REBAL[freq], Z, train_end, N)
        full = run_backtest(x[:6], buy, sell, REBAL[freq], Z, 0, N)
        key = f"{bb_name}_{freq}"
        results[key] = {
            "bull_bear口径": "沪深300自身" if bb_name == "hs300" else "上证指数",
            "freq": freq,
            "weights": dict(zip(FACTORS, [round(float(v), 3) for v in w])),
            "buy_thresh": round(float(buy), 3),
            "sell_thresh": round(float(sell), 3),
            "train": {k: round(float(v), 4) for k, v in tr.items() if k != "nav"},
            "test": {k: round(float(v), 4) for k, v in te.items() if k != "nav"},
            "full": {k: round(float(v), 4) for k, v in full.items() if k != "nav"},
        }
        print("\n[%s/%s] 训练年化 %.2f%% | 样本外年化 %.2f%% | 全样本 %.2f%% | 回撤 %.1f%% | 交易 %d次" % (
            bb_name, freq, tr["ann_ret"] * 100, te["ann_ret"] * 100, full["ann_ret"] * 100,
            full["mdd"] * 100, full["trades"]))

# 基准
bh_ann = (CLOSE[-1] / CLOSE[0]) ** (252 / N) - 1
bh_test_ann = (CLOSE[-1] / CLOSE[train_end]) ** (252 / (N - train_end)) - 1

out = {
    "index": "沪深300 sh000300",
    "target": "沪深300未来20日收益",
    "part_a_牛熊划分对比": part_a,
    "part_b_择时参数对比": results,
    "baseline": {"buy_hold_ann": round(float(bh_ann), 4), "buy_hold_test_ann": round(float(bh_test_ann), 4)},
}
out_json = os.path.join(DATA, "regime_comparison.json")
json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n已写出:", out_json)
print("\n=== 基准 ===")
print("全样本年化 %.2f%% | 样本外年化 %.2f%%" % (bh_ann * 100, bh_test_ann * 100))
