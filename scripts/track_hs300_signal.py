# -*- coding: utf-8 -*-
"""
沪深300 六因子线性加权择时 · 模拟盘跟踪
从 2026-12-01 起虚拟盘（初始 10 万现金、空仓），逐日判断三频次买入/卖出信号。
信号口径与 scripts/optimize_timing_factor.py 完全一致（calmar 目标、样本内 2016-2021 权重）。
成交简化：信号在 T 日收盘产生、按 T 日收盘价成交（与回测的"次日开盘成交"有 1 日差，方向一致）。
"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

FACTOR_KEYS = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]
FACTOR_CN = {
    "dev_pct": "年线偏离", "tsmom_252": "252日动量", "mom_60": "60日动量",
    "mom_20": "20日动量", "above_ma200": "200日线上方", "bull_bear": "技术牛熊",
}
Z_MEAN = {
    "dev_pct": 4.547064, "tsmom_252": 11.077741, "mom_60": 2.316236,
    "mom_20": 0.744883, "above_ma200": 0.606434, "bull_bear": 0.747433,
}
Z_STD = {
    "dev_pct": 9.493842, "tsmom_252": 15.637988, "mom_60": 8.400304,
    "mom_20": 4.974842, "above_ma200": 0.488708, "bull_bear": 0.434633,
}
CONFIGS = {
    "daily":   {"w": [0.038, -0.247, -0.341, -0.756, 0.491, -0.091], "buy": 1.309, "sell": 0.368},
    "weekly":  {"w": [0.165, -0.603, 0.384, -0.609, -0.279, 0.117], "buy": 1.679, "sell": -1.381},
    "monthly": {"w": [-0.134, -0.556, -0.408, 0.056, 0.577, 0.414], "buy": 0.591, "sell": -0.062},
}
START = "2026-12-01"
INIT_CASH = 100000.0


def load():
    df = pd.read_csv(os.path.join(DATA, "hs300_daily.csv"))
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df


def add_factors(df):
    c = df["close"]
    for w in (20, 60, 200, 250):
        df[f"ma{w}"] = c.rolling(w).mean()
    df["dev_pct"] = (c - df["ma250"]) / df["ma250"] * 100.0
    df["tsmom_252"] = c.pct_change(252) * 100.0
    df["mom_60"] = c.pct_change(60) * 100.0
    df["mom_20"] = c.pct_change(20) * 100.0
    df["above_ma200"] = (c > df["ma200"]).astype(float)
    # 技术牛熊状态机（从数据起点开始，路径依赖）
    state = "bear"; rh = rl = c.iloc[0]; bb = []
    for v in c:
        if state == "bull":
            rh = max(rh, v)
            if v <= rh * 0.8:
                state = "bear"; rh = rl = v
        else:
            rl = min(rl, v)
            if v >= rl * 1.2:
                state = "bull"; rh = rl = v
        bb.append(1.0 if state == "bull" else 0.0)
    df["bull_bear"] = bb
    return df


def add_scores(df):
    for f in FACTOR_KEYS:
        df[f"{f}_z"] = (df[f] - Z_MEAN[f]) / Z_STD[f]
    for freq, cfg in CONFIGS.items():
        df[f"score_{freq}"] = sum(cfg["w"][i] * df[f"{FACTOR_KEYS[i]}_z"] for i in range(6))
    return df


def mark_ends(df):
    n = len(df)
    m_end = [False] * n
    w_end = [False] * n
    for i in range(n):
        if i == n - 1:
            m_end[i] = w_end[i] = True
        else:
            a, b = df["date"].iloc[i], df["date"].iloc[i + 1]
            if (a.year, a.month) != (b.year, b.month):
                m_end[i] = True
            if a.isocalendar()[:2] != b.isocalendar()[:2]:
                w_end[i] = True
    df["is_month_end"] = m_end
    df["is_week_end"] = w_end
    return df


def run_paper(df):
    mask = df["date"] >= pd.to_datetime(START)
    idx = df.index[mask].tolist()
    pos = {f: 0.0 for f in CONFIGS}
    entry = {f: None for f in CONFIGS}
    nav = {f: INIT_CASH for f in CONFIGS}
    records = []
    for i in idx:
        row = df.loc[i]
        d = row["date"].strftime("%Y-%m-%d")
        close = float(row["close"])
        rec = {"date": d, "close": close}
        for freq, cfg in CONFIGS.items():
            score = row[f"score_{freq}"]
            score = float(score) if pd.notna(score) else None
            is_eval = (freq == "daily") or (freq == "weekly" and row["is_week_end"]) or \
                      (freq == "monthly" and row["is_month_end"])
            signal = None
            if is_eval and score is not None:
                if pos[freq] == 0.0 and score > cfg["buy"]:
                    signal = "BUY"; pos[freq] = 1.0; entry[freq] = close
                elif pos[freq] == 1.0 and score < cfg["sell"]:
                    signal = "SELL"; nav[freq] = nav[freq] * (close / entry[freq])
                    pos[freq] = 0.0; entry[freq] = None
            if pos[freq] == 1.0 and entry[freq] is not None:
                cur_nav = nav[freq] * (close / entry[freq])
            else:
                cur_nav = nav[freq]
            rec[f"{freq}_score"] = round(score, 3) if score is not None else None
            rec[f"{freq}_signal"] = signal
            rec[f"{freq}_pos"] = int(pos[freq])
            rec[f"{freq}_nav"] = round(cur_nav, 2)
        records.append(rec)
    return records


def main():
    df = load()
    df = add_factors(df)
    df = add_scores(df)
    df = mark_ends(df)
    recs = run_paper(df)
    out = {
        "index": "沪深300 sh000300",
        "start": START,
        "init_cash": INIT_CASH,
        "latest_date": recs[-1]["date"],
        "latest_close": recs[-1]["close"],
        "records": recs,
    }
    with open(os.path.join(DATA, "hs300_paper_signal.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("日期        收盘       日频score  周频score  月频score   日信号  周信号  月信号")
    for r in recs:
        print("%s  %8.2f   %8.3f  %8.3f  %8.3f   %-6s %-6s %-6s" % (
            r["date"], r["close"], r["daily_score"], r["weekly_score"], r["monthly_score"],
            r["daily_signal"] or "-", r["weekly_signal"] or "-", r["monthly_signal"] or "-"))
    print()
    last = recs[-1]
    for freq, cfg in CONFIGS.items():
        s = last[f"{freq}_score"]
        dist = cfg["buy"] - s
        print("[%s] score=%.3f | 买入线=%.3f | 距买入线=%+.3f | %s | 净值=%.2f" % (
            freq, s, cfg["buy"], dist, "满仓" if last[f"{freq}_pos"] else "空仓", last[f"{freq}_nav"]))


if __name__ == "__main__":
    main()
