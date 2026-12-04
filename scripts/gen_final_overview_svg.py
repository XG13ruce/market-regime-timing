# -*- coding: utf-8 -*-
"""生成「六因子 + 沪深300」总览 SVG 图"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

d = json.load(open(os.path.join(DATA, "final_overview.json"), encoding="utf-8"))
labels = d["labels"]
price = d["price"]
factors = d["factors"]
trades = d["trades"]
cn = d["factor_cn"]

N = len(labels)
X0, X1 = 52, 660
def X(i): return X0 + i * (X1 - X0) / (N - 1)

# 价格面板
P_TOP, P_BOT = 52, 190
pmin, pmax = min(price), max(price)
pad = (pmax - pmin) * 0.06
pmin -= pad; pmax += pad
def PY(v): return P_BOT - (v - pmin) / (pmax - pmin) * (P_BOT - P_TOP)

# 因子面板
F_TOP, F_BOT = 236, 416
ZMIN, ZMAX = -3.0, 3.0
def FY(z): return F_BOT - (z - ZMIN) / (ZMAX - ZMIN) * (F_BOT - F_TOP)

COL = {
    "price": "#185FA5",
    "dev_pct": "#BA7517", "tsmom_252": "#378ADD", "mom_60": "#0F6E56",
    "mom_20": "#534AB7", "above_ma200": "#5F5E5A", "bull_bear": "#A32D2D",
}

def polyline(vals, fn, color, w=1.6, dash=None):
    pts = " ".join("%.1f,%.1f" % (X(i), fn(v)) for i, v in enumerate(vals))
    dsh = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{w}"{dsh}/>'

parts = []
parts.append('<svg viewBox="0 0 680 520" role="img" xmlns="http://www.w3.org/2000/svg">')
parts.append('<title>六因子与沪深300总览图</title>')
parts.append('<desc>沪深300价格与六因子z-score月度序列，含月频买卖点</desc>')

# 价格面板背景网格 + 刻度
for v in [3000, 3500, 4000, 4500, 5000, 5500]:
    if pmin < v < pmax:
        y = PY(v)
        parts.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" stroke="#D3D1C7" stroke-width="0.5"/>')
        parts.append(f'<text x="{X0-6}" y="{y+3:.1f}" font-size="11" fill="#888780" text-anchor="end">{v}</text>')

# 价格标题
parts.append('<text x="%d" y="40" font-size="13" font-weight="500" fill="#444441">沪深300收盘价（左轴）</text>' % X0)
parts.append('<text x="%d" y="40" font-size="11" fill="#888780">月频买卖点：▲买 / ▼卖</text>' % 340)

# 价格线
parts.append(polyline(price, PY, COL["price"], 2.2))

# 买卖点
date_idx = {lbl: i for i, lbl in enumerate(labels)}
for dt, typ, px in trades:
    if dt not in date_idx:
        continue
    i = date_idx[dt]; x = X(i); y = PY(px)
    s = 5.0
    if typ == "BUY":
        parts.append(f'<path d="M{x:.1f} {y-s:.1f} L{x-s*0.8:.1f} {y+s*0.6:.1f} L{x+s*0.8:.1f} {y+s*0.6:.1f} Z" fill="#E24B4A"/>')
    else:
        parts.append(f'<path d="M{x:.1f} {y+s:.1f} L{x-s*0.8:.1f} {y-s*0.6:.1f} L{x+s*0.8:.1f} {y-s*0.6:.1f} Z" fill="#3B6D11"/>')

# 因子面板
for z in [-3, -2, -1, 0, 1, 2, 3]:
    y = FY(z)
    stroke = "#B4B2A9" if z == 0 else "#D3D1C7"
    wdt = 0.8 if z == 0 else 0.5
    parts.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{wdt}"/>')
    parts.append(f'<text x="{X0-6}" y="{y+3:.1f}" font-size="11" fill="#888780" text-anchor="end">{z:+d}</text>')

parts.append('<text x="%d" y="224" font-size="13" font-weight="500" fill="#444441">六因子 z-score（训练期标准化）</text>' % X0)

# 六条因子线
order = ["dev_pct", "tsmom_252", "mom_60", "mom_20", "above_ma200", "bull_bear"]
for f in order:
    parts.append(polyline(factors[f], FY, COL[f], 1.5))

# x 轴年份刻度
year_pos = {}
for i, lbl in enumerate(labels):
    yr = lbl[:4]
    if yr not in year_pos:
        year_pos[yr] = i
parts.append(f'<line x1="{X0}" y1="{F_BOT}" x2="{X1}" y2="{F_BOT}" stroke="#888780" stroke-width="0.5"/>')
for yr, i in year_pos.items():
    x = X(i)
    parts.append(f'<line x1="{x:.1f}" y1="{F_BOT}" x2="{x:.1f}" y2="{F_BOT+4}" stroke="#888780" stroke-width="0.5"/>')
    parts.append(f'<text x="{x:.1f}" y="{F_BOT+16}" font-size="11" fill="#888780" text-anchor="middle">{yr}</text>')

# 图例
leg_y = 452
items = [("price", "沪深300价格", 2.2)] + [(f, cn[f], 1.5) for f in order]
bx = X0
for key, name, w in items:
    color = COL[key]
    parts.append(f'<line x1="{bx}" y1="{leg_y}" x2="{bx+18}" y2="{leg_y}" stroke="{color}" stroke-width="{w}"/>')
    parts.append(f'<text x="{bx+24}" y="{leg_y+4}" font-size="11" fill="#444441">{name}</text>')
    bx += 22 + len(name) * 12 + 14
    if bx > 600:
        bx = X0; leg_y += 20

parts.append('</svg>')

svg = "\n".join(parts)
out = os.path.join(DATA, "final_overview.svg")
open(out, "w", encoding="utf-8").write(svg)
print("SVG 已写出:", out, "| 长度:", len(svg))
print("价格范围:", round(pmin), "->", round(pmax))
print("买卖点映射成功:", sum(1 for t in trades if t[0] in date_idx), "/", len(trades))
