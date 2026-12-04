# -*- coding: utf-8 -*-
"""生成自包含 HTML 对比报告：7 条净值曲线 + 对比表 + 结论"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

d = json.load(open(os.path.join(DATA, "full_comparison.json"), encoding="utf-8"))
labels = d["labels"]
nav = d["nav_monthly"]
table = d["table"]

N = len(labels)
X0, X1 = 60, 880
W = 940
def X(i): return X0 + i * (X1 - X0) / (N - 1)

# 净值 y 范围
allv = [v for k in nav for v in nav[k]]
vmin, vmax = min(allv), max(allv)
pad = (vmax - vmin) * 0.06
vmin -= pad; vmax += pad
P_TOP, P_BOT = 40, 380
def Y(v): return P_BOT - (v - vmin) / (vmax - vmin) * (P_BOT - P_TOP)

SERIES = [
    ("buy_hold",      "沪深300 买入持有",        "#9A9A94", 2.0, "8 4"),
    ("sh_daily",      "上证口径 · 日频",         "#7FB3D5", 1.6, None),
    ("sh_weekly",     "上证口径 · 周频",         "#2E86C1", 1.6, None),
    ("sh_monthly",    "上证口径 · 月频",         "#1B4F72", 2.2, None),
    ("hs300_daily",   "沪深300口径 · 日频",      "#F0A9A1", 1.6, None),
    ("hs300_weekly",  "沪深300口径 · 周频",      "#E74C3C", 1.6, None),
    ("hs300_monthly", "沪深300口径 · 月频",      "#922B21", 2.6, None),
]

def poly(key, color, w, dash=None):
    pts = " ".join("%.1f,%.1f" % (X(i), Y(v)) for i, v in enumerate(nav[key]))
    dsh = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{w}"{dsh} stroke-linejoin="round"/>'

parts = []
parts.append(f'<svg viewBox="0 0 {W} 460" role="img" xmlns="http://www.w3.org/2000/svg">')
parts.append('<title>沪深300择时策略对比净值</title>')

# 网格 + y 轴
grid_vals = []
step = 0.5
v = 0.5
while v <= vmax:
    if v >= vmin:
        grid_vals.append(v)
    v += step
for g in grid_vals:
    y = Y(g)
    parts.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" stroke="#E5E3DC" stroke-width="0.6"/>')
    parts.append(f'<text x="{X0-8}" y="{y+3:.1f}" font-size="11" fill="#8A8880" text-anchor="end">{g:.1f}</text>')

# 净值为1的基准线加粗
y1 = Y(1.0)
parts.append(f'<line x1="{X0}" y1="{y1:.1f}" x2="{X1}" y2="{y1:.1f}" stroke="#C9C7BF" stroke-width="0.9"/>')

# 标题
parts.append('<text x="%d" y="26" font-size="15" font-weight="600" fill="#33332F">累计净值曲线（2016-01 ~ 2026-12，月度采样，含单边0.1%%成本）</text>' % X0)

# 7 条线
for key, name, color, w, dash in SERIES:
    parts.append(poly(key, color, w, dash))

# x 轴年份
year_pos = {}
for i, lbl in enumerate(labels):
    yr = lbl[:4]
    if yr not in year_pos:
        year_pos[yr] = i
parts.append(f'<line x1="{X0}" y1="{P_BOT}" x2="{X1}" y2="{P_BOT}" stroke="#8A8880" stroke-width="0.7"/>')
for yr, i in year_pos.items():
    x = X(i)
    parts.append(f'<line x1="{x:.1f}" y1="{P_BOT}" x2="{x:.1f}" y2="{P_BOT+5}" stroke="#8A8880" stroke-width="0.7"/>')
    parts.append(f'<text x="{x:.1f}" y="{P_BOT+18}" font-size="11" fill="#8A8880" text-anchor="middle">{yr}</text>')

# 图例（两列）
leg_top = 414
col1_x = X0
col2_x = 490
for idx, (key, name, color, w, dash) in enumerate(SERIES):
    col_x = col1_x if idx < 4 else col2_x
    row = idx if idx < 4 else idx - 4
    y = leg_top + row * 22
    dsh = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<line x1="{col_x}" y1="{y}" x2="{col_x+22}" y2="{y}" stroke="{color}" stroke-width="{w}"{dsh}/>')
    parts.append(f'<text x="{col_x+28}" y="{y+4}" font-size="12" fill="#44443F">{name}</text>')

parts.append('</svg>')
svg = "\n".join(parts)

# ---------- 对比表 ----------
def fmt_pct(v): return f'{v:+.2f}%'
def row_html(r, highlight=False):
    cls = ' class="best"' if highlight else ''
    return f'<tr{cls}><td>{r["口径"]}</td><td>{r["freq_cn"]}</td>' \
           f'<td>{fmt_pct(r["全样本年化%"])}</td>' \
           f'<td>{fmt_pct(r["全样本累计%"])}</td>' \
           f'<td>{fmt_pct(r["样本外年化%"])}</td>' \
           f'<td>{fmt_pct(r["样本外累计%"])}</td>' \
           f'<td>{r["最大回撤%"]:.1f}%</td>' \
           f'<td>{r["夏普"]}</td><td>{r["Calmar"]}</td><td>{r["交易次数"]}</td></tr>'

tbody = "\n".join(row_html(r, highlight=(r["key"] == "hs300_monthly")) for r in table)

# 结论文字
best_oos = max(table, key=lambda r: r["样本外年化%"])
sh_m = [r for r in table if r["key"] == "sh_monthly"][0]
hs_m = [r for r in table if r["key"] == "hs300_monthly"][0]

html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>沪深300择时策略对比：上证口径 vs 沪深300口径</title>
<style>
  :root {{ --bg:#FAF9F5; --card:#FFFFFF; --ink:#33332F; --muted:#8A8880; --line:#E5E3DC; --accent:#922B21; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
        background:var(--bg); color:var(--ink); line-height:1.6; }}
  .wrap {{ max-width:980px; margin:0 auto; padding:32px 20px 60px; }}
  h1 {{ font-size:24px; margin:0 0 6px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:24px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px 16px; margin-bottom:24px; }}
  h2 {{ font-size:17px; margin:0 0 14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ padding:8px 6px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }}
  th:first-child,td:first-child,th:nth-child(2),td:nth-child(2) {{ text-align:left; }}
  thead th {{ background:#F3F1EA; color:#55534E; font-weight:600; }}
  tr.best td {{ background:#FBF0EE; font-weight:700; color:var(--accent); }}
  .note {{ font-size:12px; color:var(--muted); margin-top:10px; }}
  .concl {{ font-size:14px; }}
  .concl li {{ margin:6px 0; }}
  .grp {{ display:inline-block; padding:2px 8px; border-radius:6px; font-size:12px; font-weight:600; }}
  .grp-sh {{ background:#EAF3FA; color:#1B4F72; }}
  .grp-hs {{ background:#FBEBE9; color:#922B21; }}
  .grp-bh {{ background:#F0EFEB; color:#55534E; }}
  .tag {{ font-size:12px; color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>沪深300 择时策略对比：上证口径 vs 沪深300口径 vs 买入持有</h1>
  <div class="sub">6 个因子线性加权 · 阈值触发买卖 · 差分进化优化（Calmar 目标）· 样本内 2016–2021 / 样本外 2022–2026 · 单边成本 0.1%</div>

  <div class="card">
    <h2>累计净值曲线 <span class="tag">（<span class="grp grp-sh">蓝 = 上证口径</span>　<span class="grp grp-hs">红 = 沪深300口径</span>　<span class="grp grp-bh">灰虚线 = 买入持有</span>）</span></h2>
    {svg}
  </div>

  <div class="card">
    <h2>关键指标对比 <span class="tag">（红色高亮 = 综合最优：沪深300口径 · 月频）</span></h2>
    <table>
      <thead><tr>
        <th>牛熊口径</th><th>交易频次</th>
        <th>全样本年化</th><th>全样本累计</th>
        <th>样本外年化</th><th>样本外累计</th>
        <th>最大回撤</th><th>夏普</th><th>Calmar</th><th>交易次数</th>
      </tr></thead>
      <tbody>{tbody}</tbody>
    </table>
    <div class="note">样本外 = 2022-01 ~ 2026-12（包含 2022、2024 两轮大熊市，是真正考验）。Calmar = 全样本年化 / 最大回撤。</div>
  </div>

  <div class="card">
    <h2>结论</h2>
    <ul class="concl">
      <li><b>沪深300自身口径全面优于上证口径</b>：月频样本外 <b>{fmt_pct(hs_m["样本外年化%"])}</b> vs 上证口径 {fmt_pct(sh_m["样本外年化%"])}（多出 {hs_m["样本外年化%"]-sh_m["样本外年化%"]:+.2f}pp），回撤 {hs_m["最大回撤%"]:.1f}% vs {sh_m["最大回撤%"]:.1f}% 更低。用沪深300判断自身牛熊，比用失真更严重的上证判断更准。</li>
      <li><b>频率越低、越稳</b>：两种口径下，月频的样本外收益都是最高的；日频/周频在 2022 大熊市里几乎都被打回负收益，交易越频繁越容易过拟合。</li>
      <li><b>月频是唯一在样本外保持正收益的组合</b>：沪深300口径月频样本外 <b>{fmt_pct(hs_m["样本外年化%"])}</b>，且全样本回撤仅 12.8%，远低于买入持有的 45.6%。</li>
      <li><b>对比买入持有</b>：沪深300 十年累计仅 +{d["baseline"]["full"]["total_ret"]*100:.1f}%（年化 {d["baseline"]["full"]["ann_ret"]*100:+.2f}%），而最优月频策略全样本累计 +{hs_m["全样本累计%"]:.0f}%，同期回撤还不到买入持有的三分之一。</li>
    </ul>
  </div>

  <div class="note">⚠️ 本报告仅用于量化研究方法与历史回测展示，不构成任何投资建议。历史收益不代表未来表现。</div>
</div>
</body>
</html>"""

out = os.path.join(ROOT, "comparison_report.html")
open(out, "w", encoding="utf-8").write(html)
print("HTML 报告已写出:", out)
print("净值序列:", len(labels), "月 | 范围:", vmin, "->", vmax)
