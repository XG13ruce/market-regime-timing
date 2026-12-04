# -*- coding: utf-8 -*-
"""
完整对比：上证口径 vs 沪深300口径（日/周/月三频次） vs 沪深300买入持有
======================================================================
读 regime_comparison.json 里已迭代确认的 6 组参数（上证口径/沪深300口径 × 日/周/月），
重建 6 条策略净值曲线 + 沪深300买入持有基准，输出：
  data/full_comparison.json   —— 净值曲线（月度采样）+ 全样本/样本外统计
  comparison_report.html      —— 自包含 HTML 报告（净值图 + 对比表 + 结论）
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
FREQ_CN = {"daily": "日频", "weekly": "周频", "monthly": "月频"}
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


# ---------- 数据 ----------
hs = pd.read_csv(os.path.join(DATA, "hs300_daily.csv")).drop_duplicates("date").reset_index(drop=True)
sh = pd.read_csv(os.path.join(DATA, "sh000001_daily.csv")).drop_duplicates("date").reset_index(drop=True)
hs["date"] = pd.to_datetime(hs["date"])
sh["date"] = pd.to_datetime(sh["date"])

# 沪深300 5 个共同因子
c = hs["close"]
for w in (20, 60, 200, 250):
    hs[f"ma{w}"] = c.rolling(w).mean()
hs["dev_pct"] = (c - hs["ma250"]) / hs["ma250"] * 100
hs["tsmom_252"] = c.pct_change(252) * 100
hs["mom_60"] = c.pct_change(60) * 100
hs["mom_20"] = c.pct_change(20) * 100
hs["above_ma200"] = (c > hs["ma200"]).astype(int)

# 两种口径的 bull_bear
hs["hs300_bb"] = bullbear_state(c.values)
sh_bb_map = dict(zip(sh["date"], bullbear_state(sh["close"].values)))
hs["sh_bb"] = hs["date"].map(sh_bb_map).ffill().astype(int)

train_mask = hs["date"] <= "2021-12-31"
train_end = int(train_mask.sum())
N = len(hs)
CLOSE = hs["close"].values

# 调仓日标记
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


def run_backtest(Z, weights, buy, sell, rebal, start_idx=0, end_idx=N):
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
    years = (end_idx - start_idx) / 252
    ann_ret = nav ** (1 / years) - 1 if years > 0 else 0
    peak = np.maximum.accumulate(nav_curve)
    mdd = float(((peak - nav_curve) / peak).max())
    dr = daily_ret[1:] if len(daily_ret) > 1 else daily_ret
    sharpe = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 0 else 0
    return dict(total_ret=nav - 1, ann_ret=ann_ret, mdd=mdd, sharpe=sharpe,
                trades=trades, nav=nav, nav_curve=nav_curve)


# ---------- 读已优化参数 ----------
cmp = json.load(open(os.path.join(DATA, "regime_comparison.json"), encoding="utf-8"))
params = cmp["part_b_择时参数对比"]

series = []          # 每条序列的全样本日频净值 + 统计
for key in ["sh_daily", "sh_weekly", "sh_monthly",
            "hs300_daily", "hs300_weekly", "hs300_monthly"]:
    p = params[key]
    bb_col = "sh_bb" if p["bull_bear口径"] == "上证指数" else "hs300_bb"
    factor_df = hs[FACTORS[:5]].copy()
    factor_df["bull_bear"] = hs[bb_col]
    z_mean = factor_df.loc[train_mask].mean()
    z_std = factor_df.loc[train_mask].std().replace(0, 1)
    Z = ((factor_df - z_mean) / z_std).fillna(0.0).values
    w = np.array([p["weights"][f] for f in FACTORS], dtype=float)
    buy, sell = p["buy_thresh"], p["sell_thresh"]
    freq = p["freq"]
    full = run_backtest(Z, w, buy, sell, REBAL[freq], 0, N)
    test = run_backtest(Z, w, buy, sell, REBAL[freq], train_end, N)
    series.append({
        "key": key,
        "口径": "上证指数" if bb_col == "sh_bb" else "沪深300自身",
        "freq": freq,
        "freq_cn": FREQ_CN[freq],
        "weights": p["weights"],
        "buy_thresh": buy, "sell_thresh": sell,
        "full": {k: round(float(v), 4) for k, v in full.items() if k != "nav_curve"},
        "test": {k: round(float(v), 4) for k, v in test.items() if k != "nav_curve"},
        "nav_curve": full["nav_curve"],
    })

# ---------- 基准：沪深300 买入持有 ----------
bh_nav = CLOSE / CLOSE[0]
bh_full = dict(
    total_ret=float(bh_nav[-1] - 1),
    ann_ret=float(bh_nav[-1] ** (252 / N) - 1),
    mdd=float(((np.maximum.accumulate(bh_nav) - bh_nav) / np.maximum.accumulate(bh_nav)).max()),
    sharpe=float(np.mean(np.diff(bh_nav) / bh_nav[:-1]) / np.std(np.diff(bh_nav) / bh_nav[:-1]) * np.sqrt(252)),
    trades=0,
)
bh_test_nav = bh_nav[train_end:]
bh_test = dict(
    total_ret=float(bh_test_nav[-1] / bh_test_nav[0] - 1),
    ann_ret=float((bh_test_nav[-1] / bh_test_nav[0]) ** (252 / (N - train_end)) - 1),
    mdd=float(((np.maximum.accumulate(bh_test_nav) - bh_test_nav) / np.maximum.accumulate(bh_test_nav)).max()),
    sharpe=float(np.mean(np.diff(bh_test_nav) / bh_test_nav[:-1]) / np.std(np.diff(bh_test_nav) / bh_test_nav[:-1]) * np.sqrt(252)),
    trades=0,
)

# ---------- 月度采样（画图用） ----------
is_monthly = hs["is_monthly"].values.astype(bool)
labels = [str(d.date()) for d in hs.loc[is_monthly, "date"]]
nav_monthly = {}
for s in series:
    nav_monthly[s["key"]] = [round(float(v), 4) for v in s["nav_curve"][is_monthly]]
nav_monthly["buy_hold"] = [round(float(v), 4) for v in bh_nav[is_monthly]]

# ---------- 汇总 ----------
rows = []
for s in series:
    rows.append({
        "key": s["key"], "口径": s["口径"], "freq_cn": s["freq_cn"],
        "全样本年化%": round(s["full"]["ann_ret"] * 100, 2),
        "全样本累计%": round(s["full"]["total_ret"] * 100, 1),
        "样本外年化%": round(s["test"]["ann_ret"] * 100, 2),
        "样本外累计%": round(s["test"]["total_ret"] * 100, 1),
        "最大回撤%": round(s["full"]["mdd"] * 100, 1),
        "夏普": round(s["full"]["sharpe"], 2),
        "Calmar": round(s["full"]["ann_ret"] / max(s["full"]["mdd"], 0.05), 2),
        "交易次数": int(s["full"]["trades"]),
    })
bh_row = {
    "key": "buy_hold", "口径": "—", "freq_cn": "买入持有",
    "全样本年化%": round(bh_full["ann_ret"] * 100, 2),
    "全样本累计%": round(bh_full["total_ret"] * 100, 1),
    "样本外年化%": round(bh_test["ann_ret"] * 100, 2),
    "样本外累计%": round(bh_test["total_ret"] * 100, 1),
    "最大回撤%": round(bh_full["mdd"] * 100, 1),
    "夏普": round(bh_full["sharpe"], 2),
    "Calmar": round(bh_full["ann_ret"] / max(bh_full["mdd"], 0.05), 2),
    "交易次数": 0,
}

out = {
    "index": "沪深300 sh000300",
    "date_range": [labels[0], labels[-1]],
    "n_days": N,
    "train_period": "2016-01 ~ 2021-12",
    "test_period": "2022-01 ~ 2026-12",
    "cost_per_side": COST,
    "labels": labels,
    "nav_monthly": nav_monthly,
    "baseline": {"full": {k: round(v, 4) for k, v in bh_full.items()},
                 "test": {k: round(v, 4) for k, v in bh_test.items()}},
    "strategies": [{k: s[k] for k in ("key", "口径", "freq", "freq_cn", "weights",
                                      "buy_thresh", "sell_thresh", "full", "test")} for s in series],
    "table": rows + [bh_row],
}
json.dump(out, open(os.path.join(DATA, "full_comparison.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("已写出 data/full_comparison.json")

# 控制台摘要
print("\n=== 对比摘要（全样本 / 样本外 年化） ===")
for r in rows + [bh_row]:
    print("%-14s %-6s 全样本 %6.2f%%  样本外 %6.2f%%  回撤 %5.1f%%  夏普 %5.2f  交易 %d" % (
        r["口径"], r["freq_cn"], r["全样本年化%"], r["样本外年化%"], r["最大回撤%"], r["夏普"], r["交易次数"]))
