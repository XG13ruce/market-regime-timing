# -*- coding: utf-8 -*-
"""
牛熊口径交叉验证（修复"训练集变了导致参数不同"的归因漏洞）
================================================================
上一轮对比的漏洞：bull_bear 因子两种口径在训练期有 2 天差异，导致 z-score 统计量
与差分进化参数在日频/周频上出现漂移，样本外收益差异混杂了「口径效应」与「参数效应」。

本脚本做 2×2 交叉对照：固定参数，只切换 bull_bear 口径，把两种效应拆开。

矩阵（每频次）：
                       bull_bear = 沪深300口径     bull_bear = 上证口径
  参数 = 沪深300口径        (A) 原始                 (B) 固定参数切口径
  参数 = 上证口径          (C) 固定参数切口径         (D) 原始

- A vs B：同一套参数下，切换牛熊口径，收益差 = 纯「口径效应」
- C vs D：同上（用另一套参数再验一次）
- 结论稳健性：若 A>B 且 C>D 同时成立，说明「沪深300口径更好」与参数无关。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

FACTORS = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]
COST = 0.001


def bullbear_state(closes):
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


# ---------- 加载数据，算因子 ----------
hs = pd.read_csv(os.path.join(DATA, "hs300_daily.csv")).drop_duplicates("date").reset_index(drop=True)
sh = pd.read_csv(os.path.join(DATA, "sh000001_daily.csv")).drop_duplicates("date").reset_index(drop=True)

sh_bb = dict(zip(sh["date"], bullbear_state(sh["close"].values)))
hs["sh_bb"] = hs["date"].map(sh_bb).ffill().astype(int)
hs["hs300_bb"] = bullbear_state(hs["close"].values)

c = hs["close"]
for w in (20, 60, 200, 250):
    hs[f"ma{w}"] = c.rolling(w).mean()
hs["dev_pct"] = (c - hs["ma250"]) / hs["ma250"] * 100
hs["tsmom_252"] = c.pct_change(252) * 100
hs["mom_60"] = c.pct_change(60) * 100
hs["mom_20"] = c.pct_change(20) * 100
hs["above_ma200"] = (c > hs["ma200"]).astype(int)

hs["date"] = pd.to_datetime(hs["date"])
train_mask = hs["date"] <= "2021-12-31"
train_end = int(train_mask.sum())
N = len(hs)
CLOSE = hs["close"].values

# 再平衡日历
hs["is_daily"] = 1
hs["_week"] = hs["date"].dt.isocalendar().week.astype(int) + hs["date"].dt.year * 100
hs["_month"] = hs["date"].dt.to_period("M").astype(str)
last_week = hs.groupby("_week")["date"].transform("max")
hs["is_weekly"] = (hs["date"] == last_week).astype(int)
last_month = hs.groupby("_month")["date"].transform("max")
hs["is_monthly"] = (hs["date"] == last_month).astype(int)
REBAL = {
    "daily": hs["is_daily"].values.astype(bool),
    "weekly": hs["is_weekly"].values.astype(bool),
    "monthly": hs["is_monthly"].values.astype(bool),
}


def run_backtest(weights, buy, sell, rebal, Z, start_idx, end_idx):
    norm = np.linalg.norm(weights)
    w = weights / norm if norm > 1e-9 else np.zeros_like(weights)
    score = Z @ w
    if sell > buy:
        buy, sell = sell, buy
    pos = 0.0; nav = 1.0; trades = 0
    nav_curve = np.empty(end_idx - start_idx)
    for i in range(start_idx, end_idx):
        if i > start_idx:
            nav *= (1 + pos * (CLOSE[i] / CLOSE[i - 1] - 1))
        nav_curve[i - start_idx] = nav
        if rebal[i]:
            s = score[i]
            if pos == 0 and s > buy:
                pos = 1.0; trades += 1; nav *= (1 - COST)
            elif pos == 1 and s < sell:
                pos = 0.0; trades += 1; nav *= (1 - COST)
    nav_curve[-1] = nav
    years = (end_idx - start_idx) / 252
    ann_ret = nav ** (1 / years) - 1 if years > 0 else 0
    peak = np.maximum.accumulate(nav_curve)
    mdd = float(((peak - nav_curve) / peak).max())
    return dict(ann_ret=ann_ret, mdd=mdd, trades=trades, nav=nav)


# ---------- 构造两套 Z 矩阵（口径不同 → bull_bear 列不同 + z-score 统计量不同） ----------
base = hs[["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200"]].copy()
Z_sets = {}
for name, bb_col in [("hs300", "hs300_bb"), ("sh", "sh_bb")]:
    fd = base.copy()
    fd["bull_bear"] = hs[bb_col]
    z_mean = fd.loc[train_mask].mean()
    z_std = fd.loc[train_mask].std().replace(0, 1)
    Z_sets[name] = ((fd - z_mean) / z_std).fillna(0.0).values

# ---------- 读已优化的参数（两口径 × 三频次） ----------
opt = json.load(open(os.path.join(DATA, "regime_comparison.json"), encoding="utf-8"))
pb = opt["part_b_择时参数对比"]


def get_params(bb, freq):
    r = pb[f"{bb}_{freq}"]
    w = np.array([r["weights"][f] for f in FACTORS], dtype=float)
    return w, r["buy_thresh"], r["sell_thresh"]


# ---------- 2×2 交叉回测（只看样本外 2022-2026） ----------
print("=" * 78)
print("交叉验证：固定参数 vs 切换 bull_bear 口径（样本外 2022-2026 年化收益）")
print("=" * 78)
report = {}
for freq in ["daily", "weekly", "monthly"]:
    w_hs, b_hs, s_hs = get_params("hs300", freq)
    w_sh, b_sh, s_sh = get_params("sh", freq)
    A = run_backtest(w_hs, b_hs, s_hs, REBAL[freq], Z_sets["hs300"], train_end, N)
    B = run_backtest(w_hs, b_hs, s_hs, REBAL[freq], Z_sets["sh"], train_end, N)
    C = run_backtest(w_sh, b_sh, s_sh, REBAL[freq], Z_sets["hs300"], train_end, N)
    D = run_backtest(w_sh, b_sh, s_sh, REBAL[freq], Z_sets["sh"], train_end, N)

    # 口径效应（固定参数）：
    effect_on_hs_param = A["ann_ret"] - B["ann_ret"]   # 用沪深300参数：hs口径 - sh口径
    effect_on_sh_param = C["ann_ret"] - D["ann_ret"]   # 用上证参数：hs口径 - sh口径

    print(f"\n【{freq}】")
    print(f"  参数=沪深300口径:  hs300牛熊 {A['ann_ret']*100:+.2f}%  vs  上证牛熊 {B['ann_ret']*100:+.2f}%   → 口径效应 {effect_on_hs_param*100:+.2f}pp")
    print(f"  参数=上证口径  :  hs300牛熊 {C['ann_ret']*100:+.2f}%  vs  上证牛熊 {D['ann_ret']*100:+.2f}%   → 口径效应 {effect_on_sh_param*100:+.2f}pp")
    print(f"  原始对比(hs300口径整体 vs 上证口径整体): {A['ann_ret']*100:+.2f}% vs {D['ann_ret']*100:+.2f}%  差 {A['ann_ret']*100-D['ann_ret']*100:+.2f}pp")

    report[freq] = {
        "A_参数hs_牛熊hs": round(A["ann_ret"] * 100, 2),
        "B_参数hs_牛熊sh": round(B["ann_ret"] * 100, 2),
        "C_参数sh_牛熊hs": round(C["ann_ret"] * 100, 2),
        "D_参数sh_牛熊sh": round(D["ann_ret"] * 100, 2),
        "口径效应_固定hs参数": round(effect_on_hs_param * 100, 2),
        "口径效应_固定sh参数": round(effect_on_sh_param * 100, 2),
        "A_mdd": round(A["mdd"] * 100, 1),
        "D_mdd": round(D["mdd"] * 100, 1),
    }

out = {"index": "沪深300", "target": "样本外2022-2026年化", "cross_validation": report}
json.dump(out, open(os.path.join(DATA, "regime_cross_validation.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n已写出 data/regime_cross_validation.json")
