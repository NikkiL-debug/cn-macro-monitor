"""
cn_market_dashboard.py — A 股宏观状态与杠杆情绪看板

与美股版的结构差异（刻意不照搬）
--------------------------------
1. 第一层不是「信用与压力」，而是「杠杆与情绪」：
   A 股没有可信的高收益债 OAS 日频序列，但有两融余额、涨跌停家数——
   这些才是 A 股踩踏的真实触发路径（2015 股灾、2024 初小盘流动性危机都是杠杆踩踏）。
2. 估值层同时看沪深300 与中证1000：A 股大小盘估值分化极大，只看一个会漏掉风格风险。
3. 趋势层用 MA20/MA60 而不是 MA50/MA200：A 股周期短、换手高，50/200 太钝。
4. 删掉的：CCC 尾部利差（无数据）、VIX 期限结构（iVIX 已停发）、CTA 仓位（无公开模型）、
   AAII（用两融替代）、Polymarket（用政策日历替代）。

2026-12 复盘后的修订（对应一轮外部评审）
----------------------------------------
· 判级与文案彻底分离：所有分支收敛到纯函数 decide()，每个数字都过 fmt()，
  并在 triggers 里记录"到底是谁触发的"。此前 mg_v 缺失 + 跌停潮会直接
  TypeError 崩页（已实测复现：line 518 `mg_v['rzyezb']`）。
· 两融净买入按方向分开判：净流入=追高（越高越差），净流出=去杠杆（越低越差）。
  此前用 abs()，把「5 日净流出 950 亿的强平踩踏」判成了「杠杆过热」。
· 成交额改用中证全指（000985，全 A 5100+ 只）而不是沪深300：
  国家队扫货 ETF 会把沪深300 成交额顶到 2x，那是护盘不是过热；而微盘题材过热
  在沪深300 上根本看不见。同时补地量监控（A 股缩量阴跌同样重要）。
· 补「融资买入额 ÷ 全 A 成交额」：存量占比（rzyezb）2016 年后被流通市值扩容
  摊平在 2.0–2.6% 窄区间，几乎摸不到 3.20% 红线；流量占比才是短线情绪的温度计。
· 估值层加 PE 分位约束与近 3 年分位：低利率会让 ERP 长期停在高分位，
  出现「PE 只在中位数、ERP 却在 85 分位」的伪便宜。单看 ERP 分位会被低利率麻痹。
· 放量涨停加位置过滤：大级别反转第一天必然百股涨停 + 巨量，
  不再一律喊「兑现」，低位判启动、高位才判高潮。
· 过期判定按工作日与发布时点，周末/周一早盘不再每周误报一次黄色警告。
· 2026-12 指数持仓与盘前定纪律适配：
  1) 行动条标签按时段动态切换（今日纪律 / 昨日纪律 / 明日纪律）；
  2) 行情条盘中 60s 轮询；盘中照常展示涨跌停家数，但标「盘中，还在变」、不并列阈值
     （2026-12-09 曾把盘中家数藏掉，12-28 用户要求加回来：它就在成交额旁边，是看情绪的重要一眼）；
  3) decide() 文案全部改为「宽基 + 行业指数」低频纪律，去掉个股做T/止损与融资盘指令；
  4) 新鲜度与两融滞后提示适配「21:45 全量（外部定时器三轮）+ 次日补跑」调度。
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import cn_data as D

BASE = Path(__file__).resolve().parent
CACHE = BASE / "cache"
CN_TZ = ZoneInfo("Asia/Shanghai")

# 行业代码表只从 cn_data 取一次，且**允许它不存在**。
# 2026-12-09 线上真实事故：Streamlit Cloud 收到新提交后重跑了脚本，但进程里的
# cn_data 还是旧模块（没有 SECTOR_CODES）→ 取属性抛 AttributeError，
# 整页 500。板块块是纯观察的可选功能，绝不该因为它把判级一起拖死。
SEC_CODES = getattr(D, "SECTOR_CODES", None) or {}

st.set_page_config(page_title="A 股状态与杠杆情绪看板", page_icon="🇨🇳",
                   layout="wide", initial_sidebar_state="collapsed")

# =========================================================
# 1. 阈值真源
#    标定依据：本地实测分位（2026-12-08 重跑，2016-01 起，两融用 2015 起）
#      ERP(沪深300)  p10 +3.08 / p25 +4.03 / p50 +5.08 / p75 +5.71 / p90 +6.28
#      PE(沪深300)   p10 11.37 / p50 13.08 / p75 14.34 / p90 15.28
#      两融占比      p50 2.29 / p75 2.41 / p90 2.70 / p99 4.01（max 4.70，2015 牛市）
#      两融净买5d    p5 -434 / p50 +16 / p95 +560（亿元）
#      融资买入占比  p10 7.31 / p50 9.18 / p85 10.68 / p95 11.49 / p99 12.30（%）
#      全A成交额比   p10 0.802 / p50 0.981 / p90 1.231 / p95 1.322 / p97 1.400（中证全指）
#      沪深300成交额比 p10 0.76 / p50 0.97 / p90 1.31 / p99 1.78（旧口径，已弃用）
#      大小盘20d     p10 -5.80 / p50 -0.35 / p90 +5.84
#      微盘20d       p5 -9.19 / p50 +0.20 / p95 +9.17 / p99 +12.93
# =========================================================
TH = {
    # ---- L1 杠杆与情绪 ----
    # 2016 起实测 p95 = 2.62 / p99 = 2.84（最高 3.06）。旧值 2.70/3.20 取的是
    # 「2015 起含场外配资牛市」的分位，2016 年后流通市值扩容把它压平，3.20 从未触发过。
    "rzyezb":      {"warn": 2.62,   "crit": 2.84},    # 融资余额/流通市值 %（p95 / p99，2016 起）
    "rzjme5":      {"warn": 560.0,  "crit": 900.0},   # 5 日累计融资净买入 亿元（加杠杆方向）
    "rzjme5_out":  {"warn": -500.0, "crit": -900.0},  # 5 日累计净流出；crit=强平区，只判黄（见 grade_rz5d）
    "rz_buy":      {"warn": 10.7,   "crit": 11.5},    # 融资买入额/全A成交额 %（p85 / p95）
    "zt":          {"hot": 100,     "warm": 60},      # 涨停家数（情绪极值）
    "dt":          {"warn": 30,     "crit": 60},      # 跌停家数（恐慌）
    # ---- L2 估值与赔率 ----
    "erp_pct":     {"warn": 35.0,   "crit": 20.0},    # ERP 全历史分位，越低越贵
    "erp_pct_3y":  {"warn": 40.0,   "crit": 20.0},    # ERP 近 3 年分位（对冲利率中枢下移）
    "pe_pct":      {"warn": 70.0,   "crit": 85.0},    # PE 分位，越高越贵（防低利率麻痹）
    # ---- L3 趋势与宽度 ----
    "ma20":        {"warn": 55.0,   "crit": 40.0},    # 站上 MA20 占比 %
    "ma60":        {"warn": 50.0,   "crit": 35.0},
    "style20":     {"warn": -6.0,   "crit": -10.0},   # 中证1000 相对沪深300 20 日变化 %
    # 微盘相对：已移出判级。回测显示低端是均值回复买点（≤-13% 后中证2000 自己 +8.18%），
    # 只有高端（≥+9%）有负超额（60 日 -1.71%），所以阈值只用来触发「拥挤」提示。
    "micro20":     {"lo_warn": -8.0, "lo_crit": -13.0, "hi_warn": 9.0, "hi_crit": 12.5},
    "amt_ratio":   {"warn": 1.25,   "crit": 1.45},    # 全A成交额 / 20 日均值（p92 / p98）
    "amt_dry":     {"warn": 0.80,   "crit": 0.70},    # 地量（p10 / p1），越低越差
    # 红利相对沪深300 的 20 日强度。实测 p25 -1.70 / p50 +0.07 / p75 +1.79，
    # 所以 |x| < 1.7 属于噪声，不能叫「红利占优」。这一项只用于判断资金去向，不判红黄绿：
    # 红利强弱的成因是「市场弱」，它是结果不是原因，进判级会与广度重复计分。
    "div20":       {"band": 1.7},
}

LAYER_META = {
    "leverage": {
        "cn": "杠杆与情绪", "q": "杠杆加没加到危险位置", "accent": "#f59e0b",
        "labels": {"green": "杠杆温和", "yellow": "杠杆偏热", "red": "杠杆失衡（过热 / 踩踏）",
                   "unknown": "数据不足"},
    },
    "valuation": {
        "cn": "估值与赔率", "q": "值不值得买、能不能加杠杆", "accent": "#3b82f6",
        "labels": {"green": "赔率偏厚", "yellow": "赔率中性", "red": "赔率偏薄",
                   "unknown": "数据不足"},
    },
    "trend": {
        "cn": "趋势与宽度", "q": "顺势还是逆向", "accent": "#10b981",
        "labels": {"green": "趋势健康", "yellow": "广度偏弱", "red": "趋势转弱",
                   "unknown": "数据不足"},
    },
}

LEVEL_RANK = {"green": 3, "yellow": 2, "red": 1}
LEVEL_HEX = {"green": "#10b981", "yellow": "#f59e0b", "red": "#ef4444", "unknown": "#64748b"}

# 指标悬停释义（阈值全部从 TH 取，不另写数字）
TIP = {
    "两融余额占比": ("融资余额 ÷ 流通市值",
                 f"场内杠杆的<b>存量</b>水位。&lt;{TH['rzyezb']['warn']:.1f}% 温和；"
                 f"≥{TH['rzyezb']['crit']:.1f}% 接近历史极值（2015 峰值 4.70%）。"
                 "注意：2016 年后流通市值扩容把它摊平在 2.0–2.6% 窄区间，单看它会很钝"),
    "两融净买入": ("5 日累计融资净买入（亿元）",
               f"净流入 ≥{TH['rzjme5']['crit']:.0f} 亿＝加杠杆追高，判红（后 20 日 -0.69%、"
               f"胜率 37%、20 日内最大回撤 -5.50%）；"
               f"{TH['rzjme5']['warn']:.0f}~{TH['rzjme5']['crit']:.0f} 亿 判黄。"
               f"净流出 ≤{TH['rzjme5_out']['crit']:.0f} 亿＝强平区，<b>只判黄不判红</b>——"
               "这之后 20 日平均是反弹（+2.4%），但回撤尾部更肥（p10 -10.2%）"),
    "融资买入占比": ("融资买入额 ÷ 全 A 成交额",
                f"短线的<b>流量</b>温度计，比存量占比灵敏得多。"
                f"&lt;7% 情绪冰点；≥{TH['rz_buy']['warn']:.1f}% 短线过热（p85）；"
                f"≥{TH['rz_buy']['crit']:.1f}% 属极值（p95）"),
    "涨停 / 跌停": ("当日涨停与跌停家数",
                f"涨停 ≥{TH['zt']['hot']} 家＝情绪亢奋（也可能是底部启动第一天，看位置）；"
                f"跌停 ≥{TH['dt']['crit']} 家＝流动性恐慌，别接飞刀"),
    "沪深300 ERP": ("盈利收益率 − 10Y 国债",
                 f"全历史分位 &lt;{TH['erp_pct']['crit']:.0f}% 视为赔率偏薄；"
                 f"近 3 年分位 &lt;{TH['erp_pct_3y']['crit']:.0f}% 说明连自己近三年都算贵。"
                 "A 股 ERP 常年高于美股，绝对阈值没有可比性"),
    "沪深300 PE 分位": ("滚动 PE 在自身历史的分位",
                   f"防「低利率麻痹」：10Y 塌到 2% 以下会让 ERP 长期停在高分位，"
                   f"但 PE 分位 ≥{TH['pe_pct']['crit']:.0f}% 说明贵的部分是估值不是利率。"
                   "两者背离 ≥25 个分位时，便宜是利率给的，不是盈利给的"),
    "中证1000 ERP": ("小盘盈利收益率 − 10Y 国债",
                  "小盘估值弹性大，与沪深300 可能完全背离——"
                  "银行红利压低沪深300 PE 的同时，小盘可能已经泡沫化。所以它参与评级，不只展示"),
    "均线广度": ("站上 MA20 / MA60 的成分股占比",
             f"MA60 跌破 {TH['ma60']['crit']:.0f}% 是趋势破坏；"
             "A 股换手高、周期短，20/60 比 50/200 更灵敏"),
    "大小盘相对": ("中证1000 ÷ 沪深300 的 20 日变化",
              f"&lt;{TH['style20']['warn']:.0f}% 说明资金在撤离小盘、抱团大盘；"
              "极端值往往是风格切换的起点而非终点"),
    "微盘相对": ("中证2000 ÷ 沪深300 的 20 日变化",
             f"两端都危险：&lt;{TH['micro20']['lo_crit']:.0f}% 是微盘流动性踩踏"
             "（2024-01 那波的真凶，两融占比当时并不高）；"
             f"&gt;+{TH['micro20']['hi_crit']:.1f}% 是拥挤（2015-05）。"
             "跌停潮是右侧确认，这个是左侧拥挤度"),
    "成交额强度": ("中证全指成交额 ÷ 20 日均值",
              f"用全 A 而非沪深300：国家队护盘扫货 ETF 会把沪深300 顶到 2x（那是见底信号，不是过热），"
              f"而微盘题材过热在沪深300 上完全看不见。"
              f"&gt;{TH['amt_ratio']['crit']:.2f}x 且涨停多＝情绪高潮；"
              f"&lt;{TH['amt_dry']['crit']:.2f}x 是地量，3–5 日内多半选择方向"),
}


# =========================================================
# 2. 样式（深色终端风；工具提示用已验证的 tip-b 结构）
# =========================================================
st.markdown("""
<style>
.stApp { background:#070b12; }
.block-container { padding-top: 2.2rem; max-width: 1500px; }
.term-top {
    display:flex; align-items:center; justify-content:space-between; gap:14px; flex-wrap:wrap;
    padding: 10px 14px; margin-bottom: 10px;
    background:linear-gradient(90deg,#0d1626 0%,#0c1422 100%);
    border:1px solid rgba(148,163,184,.20); border-radius:10px;
}
.term-title { font-size:1.02rem; font-weight:800; color:#f8fafc; letter-spacing:.02em; }
.term-sub { font-size:.72rem; color:#94a3b8; margin-top:2px; }
.clocks { display:flex; gap:8px; flex-wrap:wrap; }
.clock { font-family:ui-monospace,Consolas,monospace; font-size:.70rem; color:#cbd5e1;
    background:rgba(6,9,19,.65); border:1px solid rgba(148,163,184,.22);
    border-radius:6px; padding:3px 8px; }
.clock b { color:#60a5fa; font-weight:700; margin-right:5px; }

.action-bar {
    display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap;
    padding: 7px 13px; margin-bottom: 9px;
    background:linear-gradient(90deg,#0d1626 0%,#0c1422 100%);
    border:1px solid rgba(148,163,184,.22); border-left:4px solid var(--act,#f59e0b);
    border-radius:10px; box-shadow:0 6px 20px rgba(0,0,0,.30);
}
.act-left { display:flex; align-items:center; gap:9px; flex-wrap:wrap; min-width:0; }
.act-tag { font-size:.60rem; font-weight:800; letter-spacing:.06em;
    padding:2px 6px; border-radius:4px; background:rgba(59,130,246,.22); color:#93c5fd; }
.act-title { font-size:.92rem; font-weight:800; color:#f8fafc; }
.act-chips { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
.chip { font-size:.70rem; font-weight:700; padding:2px 8px; border-radius:999px;
    background:rgba(6,9,19,.65); border:1px solid rgba(148,163,184,.28); color:#e2e8f0; }
.chip.red { border-color:rgba(239,68,68,.55); color:#fca5a5; background:rgba(239,68,68,.14); }
.chip.amber { border-color:rgba(245,158,11,.55); color:#fcd34d; background:rgba(245,158,11,.14); }
.chip.green { border-color:rgba(16,185,129,.55); color:#6ee7b7; background:rgba(16,185,129,.14); }

.layer-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-bottom:6px; }
@media (max-width:1180px) { .layer-grid { grid-template-columns:1fr; } }
.layer-card {
    background:linear-gradient(180deg,#10182b 0%,#0b1120 100%);
    border:1px solid rgba(148,163,184,.14); border-radius:12px;
    padding:12px 14px; position:relative; overflow:visible;
}
.layer-card::before { content:""; position:absolute; top:0; left:0; right:0; height:2px;
    background:var(--acc,#3b82f6); border-radius:12px 12px 0 0; }
.layer-card:hover { z-index:30; }
.lay-name { font-size:.70rem; font-weight:700; color:#94a3b8;
    letter-spacing:.06em; margin-bottom:3px; }
.lay-verdict { font-size:1.02rem; font-weight:700; line-height:1.25; }
.lay-sub { font-size:.70rem; color:#94a3b8; margin-top:3px; }
.lay-items { margin-top:10px; display:flex; flex-direction:column; gap:8px; }
.li { display:flex; flex-direction:column; gap:2px; padding-top:6px;
    border-top:1px solid rgba(148,163,184,.08); font-size:.78rem; color:#e2e8f0; }
.li:first-child { padding-top:0; border-top:none; }
.li-top { display:flex; align-items:center; justify-content:space-between; gap:10px; }
.li-name { display:flex; align-items:center; gap:6px; white-space:nowrap; font-weight:600; }
.li-val { font-family:ui-monospace,Consolas,monospace; font-weight:700; color:#f8fafc; white-space:nowrap; }
.li-note { color:#94a3b8; font-size:.69rem; padding-left:14px; line-height:1.35; }
/* 5 日 / 20 日变化：语义色（变好=绿、变差=红、走平=灰），与红涨绿跌的行情色无关 */
.li-delta { font-size:.67rem; color:#7d8da5; padding-left:14px; line-height:1.3; margin-top:1px; }
.li-delta .lb { color:#64748b; }
.d-good { color:#10b981; font-weight:600; }
.d-bad  { color:#ef4444; font-weight:600; }
.d-flat { color:#94a3b8; font-weight:600; }
.led { width:8px; height:8px; border-radius:50%; flex-shrink:0; }
.led-green { background:#10b981; box-shadow:0 0 6px rgba(16,185,129,.6); }
.led-yellow { background:#f59e0b; box-shadow:0 0 6px rgba(245,158,11,.6); }
.led-red { background:#ef4444; box-shadow:0 0 6px rgba(239,68,68,.6); }
.led-unknown { background:#475569; }

.tip { position:relative; display:inline-flex; align-items:center; flex-shrink:0; }
.tip-i { display:inline-flex; align-items:center; justify-content:center;
    width:13px; height:13px; border-radius:50%;
    border:1px solid rgba(148,163,184,.42); color:#94a3b8;
    font-size:.56rem; font-weight:700; line-height:1; cursor:help;
    transition:all .12s ease; }
.li-name:hover .tip-i { border-color:#60a5fa; color:#bfdbfe; background:rgba(59,130,246,.20); }
.tip-b { position:absolute; left:-12px; top:calc(100% + 9px);
    width:276px; z-index:70; display:none;
    background:#070d18; color:#e2e8f0; border:1px solid rgba(148,163,184,.38);
    border-radius:8px; padding:9px 11px; font-size:.72rem; font-weight:500; line-height:1.56;
    white-space:normal; word-break:break-word;
    box-shadow:0 14px 34px rgba(0,0,0,.66); pointer-events:none; }
.tip-b b { color:#f8fafc; }
.tip-b .k { color:#93c5fd; font-weight:700; }
.li-name:hover .tip-b { display:block; animation:tin .13s ease-out; }
@keyframes tin { from{opacity:0;transform:translateY(4px)} to{opacity:1;transform:none} }

.kpi-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:9px; margin:12px 0; }
@media (max-width:1180px) { .kpi-grid { grid-template-columns:repeat(2,1fr); } }
.kpi { background:linear-gradient(180deg,#10182b 0%,#0b1120 100%);
    border:1px solid rgba(148,163,184,.14); border-radius:9px; padding:9px 11px; }
.kpi-lbl { font-size:.66rem; color:#94a3b8; letter-spacing:.04em; }
.kpi-val { font-family:"Consolas","Courier New",monospace; font-size:1.12rem;
    font-weight:700; color:#f8fafc; margin-top:3px; letter-spacing:-0.2px; }
.kpi-sub { font-size:.65rem; color:#94a3b8; margin-top:2px; }
.up { color:#d92b2b; } .down { color:#128a3f; }

.buf-wrap { margin-top:6px; }
.buf-title { font-size:.74rem; color:#94a3b8; margin-bottom:4px; }
table.buf { width:100%; border-collapse:collapse; font-size:.76rem; }
table.buf th { text-align:left; color:#94a3b8; font-weight:600; font-size:.70rem;
    padding:5px 8px; border-bottom:1px solid rgba(148,163,184,.18); }
table.buf td { padding:6px 8px; border-bottom:1px solid rgba(148,163,184,.07); color:#cbd5e1; }
table.buf td.mono { font-family:ui-monospace,Consolas,monospace; }
/* 行业名气泡：hover 与 click（:focus）都能触发。
   触屏没有 hover，只靠 hover 的话手机上永远看不到；加 tabindex 后点一下就能展开，
   再点别处失焦收起。刻意不用 title 属性：原生提示会晚 1 秒弹出，和自定义气泡重复。 */
.sec-tip { border-bottom:1px dotted rgba(148,163,184,.55); cursor:help;
    outline:none; position:relative; }
.sec-tip:hover::after, .sec-tip:focus::after {
    content:attr(data-tip); position:absolute; left:0; top:150%; z-index:80;
    width:max-content; max-width:260px; white-space:normal; text-align:left;
    background:#0b1220; color:#e2e8f0; border:1px solid rgba(148,163,184,.35);
    font-size:.70rem; font-weight:400; line-height:1.55; padding:7px 9px;
    border-radius:6px; box-shadow:0 8px 24px rgba(0,0,0,.5);
}
table.buf td { position:relative; }
.b-wide { color:#6ee7b7; font-weight:700; }
.b-tight { color:#fcd34d; font-weight:700; }
.b-crit { color:#fca5a5; font-weight:700; }
details.more { margin-top:6px; }
details.more > summary { cursor:pointer; font-size:.72rem; color:#60a5fa; list-style:none; }
details.more > summary::-webkit-details-marker { display:none; }

.ev-rail { display:flex; gap:7px; flex-wrap:wrap; margin:8px 0 10px; }
.ev { font-size:.70rem; padding:3px 9px; border-radius:999px;
    background:rgba(6,9,19,.6); border:1px solid rgba(148,163,184,.26); color:#cbd5e1; }
.ev.soon { border-color:rgba(239,68,68,.55); color:#fca5a5; background:rgba(239,68,68,.12); }
.ev.near { border-color:rgba(245,158,11,.55); color:#fcd34d; background:rgba(245,158,11,.12); }
.note { font-size:.72rem; color:#94a3b8; line-height:1.5; }
.stale-bar {
    font-size:.74rem; color:#fcd34d; line-height:1.5;
    background:rgba(245,158,11,.10); border:1px solid rgba(245,158,11,.38);
    border-left:3px solid #f59e0b; border-radius:8px;
    padding:6px 11px; margin:-4px 0 9px 0;
}
.stale-bar b { color:#fde68a; }
.lag-note {
    font-size:.72rem; color:#94a3b8; line-height:1.5;
    background:rgba(148,163,184,.07); border:1px solid rgba(148,163,184,.20);
    border-left:3px solid #64748b; border-radius:8px;
    padding:5px 10px; margin:-4px 0 9px 0;
}
.lag-note b { color:#cbd5e1; }

/* 实时行情条：只做展示，不参与判级 */
.rt-bar {
    display:flex; align-items:center; gap:14px; flex-wrap:wrap;
    padding:6px 12px; margin-bottom:9px;
    background:rgba(16,185,129,.055);
    border:1px solid rgba(16,185,129,.28); border-left:3px solid #10b981;
    border-radius:8px; font-size:.76rem; color:#cbd5e1;
}
.rt-tag { font-size:.60rem; font-weight:800; letter-spacing:.06em; padding:2px 6px;
    border-radius:4px; background:rgba(16,185,129,.20); color:#6ee7b7; }
.rt-item { display:flex; align-items:baseline; gap:5px; white-space:nowrap; }
.rt-item b { font-family:ui-monospace,Consolas,monospace; font-weight:700; color:#f8fafc; }
.rt-item span { font-family:ui-monospace,Consolas,monospace; font-size:.72rem; }
.rt-meta { margin-left:auto; font-size:.68rem; color:#94a3b8; white-space:nowrap; }
.rt-meta b { color:#cbd5e1; font-family:ui-monospace,Consolas,monospace; }
.rt-bar.close { background:rgba(59,130,246,.06); border-color:rgba(59,130,246,.30);
    border-left-color:#3b82f6; }
.rt-bar.close .rt-tag { background:rgba(59,130,246,.22); color:#93c5fd; }
.trans-bar {
    display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;
    background:rgba(15,23,42,.55); border:1px solid rgba(148,163,184,.20);
    border-left:3px solid var(--tr-color,#64748b); border-radius:9px;
    padding:7px 13px; margin:0 0 10px 0; font-size:.78rem; color:#e2e8f0;
}
.trans-bar.jump { background:rgba(245,158,11,.10); border-color:rgba(245,158,11,.42); }
.trans-tag {
    display:inline-block; font-size:.66rem; font-weight:800; letter-spacing:.05em;
    padding:1px 7px; border-radius:4px; margin-right:8px;
    background:rgba(148,163,184,.22); color:#e2e8f0;
}
.trans-tag.hot { background:rgba(239,68,68,.24); color:#fca5a5; }
.trans-tag.good { background:rgba(16,185,129,.22); color:#6ee7b7; }
.trans-tag.warn { background:rgba(245,158,11,.24); color:#fcd34d; }
.trans-meta { font-size:.70rem; color:#94a3b8; white-space:nowrap; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. 数据加载
# =========================================================
def _read_csv(name: str) -> pd.DataFrame | None:
    """读缓存 CSV，并强制「去重 + 按日期升序」。

    为什么必须在入口做：东方财富一类国内数据源常按日期倒序返回，
    一旦底层没排好序，rolling(5) 和 .iloc[-1] 会全部算反；
    索引里若有重复日期，pd.concat(..., axis=1) 会直接抛 InvalidIndexError。
    这两个坑都不报错、只算错，所以统一在读取处堵住。
    """
    p = CACHE / f"{name}.csv"
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p, parse_dates=["date"])
        if df.empty:
            return None
        df = (df.dropna(subset=["date"])
                .drop_duplicates("date", keep="last")
                .sort_values("date")
                .reset_index(drop=True))
        return df if not df.empty else None
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def load_data(force_refresh: bool = False) -> dict:
    """优先用仓库里已提交的快照（云端秒开）；连快照都没有时才现抓。

    为什么这么改：全量抓取实测 298s（广度 200 只就要 68s），
    若每次 TTL 过期都重抓，云端每 15 分钟就会有一个访客干等 5 分钟。
    现改为「GitHub Actions 每日生成快照 → 提交进仓库 → 页面直接读」，
    抓取时间挪到离线，访客永远等待 ~1s。

    TTL 取 300s 而不是更久：现在读的是本地文件，代价只有几毫秒，
    而 Actions 一天会提交两次快照。TTL 太长会出现「仓库已更新、页面还是旧数」，
    Streamlit Cloud 又不是每次 push 都立刻重启 —— 短 TTL 能让新快照在 5 分钟内自动生效。
    """
    snap = None if force_refresh else D.load_latest_snapshot()
    if snap is None:
        with st.spinner("首次运行：正在抓取数据（约 3–5 分钟，之后会走快照秒开）…"):
            snap = D.build_snapshot()
    idx = {k: _read_csv(f"idx_{k}") for k in ("hs300", "zz1000", "all_a", "zz2000", "div")}
    return {
        "snap": snap,
        "idx": idx,
        "y10": _read_csv("cn10y"),
        "margin": _read_csv("margin"),
        # 中证一级行业：只给「板块结构」那块用，不进判级。
        # SEC_CODES 可能是空的（见文件头的兜底说明），那时整块不渲染，其余照常。
        "sector": {c: _read_csv(f"sec_{c}") for c in SEC_CODES},
    }


# =========================================================
# 4. 判级与格式化（全部是纯函数，selftest_cn.py 直接断言）
# =========================================================
def grade_high_bad(v, key: str) -> str:
    """越高越差（杠杆占比、融资买入占比、成交额过热、跌停数、PE 分位）。"""
    if v is None:
        return "unknown"
    w, c = TH[key]["warn"], TH[key]["crit"]
    if v >= c:
        return "red"
    if v >= w:
        return "yellow"
    return "green"


def grade_low_bad(v, key: str) -> str:
    """越低越差（ERP 分位、广度、地量、去杠杆）。"""
    if v is None:
        return "unknown"
    w, c = TH[key]["warn"], TH[key]["crit"]
    if v <= c:
        return "red"
    if v <= w:
        return "yellow"
    return "green"


def grade_band(v, key: str) -> str:
    """两端都判（保留作通用函数；微盘相对已不再用它判级，见 TH 注释）。"""
    if v is None:
        return "unknown"
    t = TH[key]
    if v <= t["lo_crit"] or v >= t["hi_crit"]:
        return "red"
    if v <= t["lo_warn"] or v >= t["hi_warn"]:
        return "yellow"
    return "green"


def grade_rz5d(v) -> str:
    """两融 5 日净买入：只有「加杠杆追高」判红，极端去杠杆只判黄。

    2026-12 回测（2016 起 2650 个交易日，沪深300 前视 20 日）：
      · 净流入 ≥900 亿：后 20 日 **-0.69%**、胜率 37%、20 日内最大回撤 **-5.50%**
        （全样本最差，基准 -3.11%）→ 这才是真的追高，判红。
      · 净流出 ≤-900 亿：后 20 日 **+2.35%**（5 个独立事件，胜率 50%），
        但 20 日回撤的 p10 是 **-10.2%**（基准 -7.5%）—— 是**尾部风险**，不是方向。
        判黄不判红：拿它当红灯会喊出「别接飞刀」，而数据说这之后平均是反弹。
      · 温和流出（-900 ~ -500）：后 20 日 +0.83%、回撤与基准无异 → 不判（绿）。
      · 中间地带：无信息，绿。

    旧实现「净流出越多越差」在两端自相矛盾：2016 熔断期红灯后 20 日 -4.71%，
    2024-02 微盘踩踏 +2.38%、2025-04 +4.36%。方向不对的指标留在判级里会给出
    反向指令 —— 和之前被移出判级的成交额 / 大小盘是同一类错误。
    """
    if v is None:
        return "unknown"
    if v >= TH["rzjme5"]["crit"]:
        return "red"
    if v >= TH["rzjme5"]["warn"]:
        return "yellow"
    if v <= TH["rzjme5_out"]["crit"]:
        return "yellow"                 # 极端去杠杆：尾部风险，不判红
    return "green"


def worst_of(*lv: str) -> str:
    """取最差档；unknown 不参与比较（否则一个缺失就会掩盖真实风险）。

    注意：这意味着「同层其它项全绿 + 有一项 unknown」时该层仍显示绿色。
    这是刻意的——unknown 表达的是「看不见」，不是「有问题」。
    但行动条里的「三层共振偏多」分支额外要求零缺失，绝不把看不见当成没问题。
    """
    ok = [x for x in lv if x in LEVEL_RANK]
    return min(ok, key=lambda x: LEVEL_RANK[x]) if ok else "unknown"


def pct_rank(s: pd.Series, v: float) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty or v is None:
        return None
    return round(float((s <= v).mean() * 100), 1)


def fmt(v, unit: str = "", nd: int = 2, sign: bool = False) -> str:
    """所有进文案的数字都必须过这里：None → 「—」，绝不会 TypeError。"""
    if v is None:
        return "—"
    return f"{v:+.{nd}f}{unit}" if sign else f"{v:.{nd}f}{unit}"


def _pct_s(v, nd: int = 0) -> str:
    """分位文案：「85 分位」/「—」。"""
    return "—" if v is None else f"{v:.{nd}f} 分位"


def style_state(style20, micro20) -> str | None:
    """把「大小盘 / 微盘相对强度」翻译成该重哪个结构。

    A 股的结构其实只有三种有意义的状态：大盘占优、小盘占优、无一致方向。
    只在小盘与微盘**同向**时才敢下结论——一个 −6%、一个 +2% 是风格轮动进行中，
    这时说「减配小盘」等于追已经发生的事。任一侧缺失时退回无结论。
    """
    vals = [v for v in (style20, micro20) if v is not None]
    if not vals:
        return None
    if all(v < 0 for v in vals):
        return "large"
    if all(v > 0 for v in vals):
        return "small"
    return "mixed"


G_KEYS = {
    "leverage": ["rzyezb", "rz5d", "rz_buy", "dt"],
    "valuation": ["erp", "pe", "erp_s"],
    "trend": ["ma20_60"],
}
LEVEL_CN = {"green": "绿灯", "yellow": "黄灯", "red": "红灯", "unknown": "未知"}
ITEM_CN = {
    "rzyezb": "两融占比", "rz5d": "两融5日净买", "rz_buy": "融资买入占比",
    "dt": "跌停家数",
    "erp": "沪深300 ERP", "pe": "PE 分位", "erp_s": "中证1000 ERP",
    "ma20_60": "均线广度",
}


def fmt_dir(val, unit: str = "", digits: int = 0, high_is_bad: bool = False,
            flat_eps: float = 1e-9, neutral: bool = False) -> str:
    """把变化量格式化成带箭头与语义色的小字：变好=绿、变差=红、走平=灰。

    注意这是**语义色**，不是行情色：两融占比上升是「变差」（杠杆变热）→ 标红，
    与 A 股「红涨绿跌」的方向无关。

    neutral=True 用于**双向指标**（微盘相对、成交额强度）：涨跌本身没有好坏，
    只在极端时才由 band 判级。这类指标一旦套用单向语义色，会出现
    「成交额从 0.9x 掉到 0.45x（地量恶化）却标绿」的荒谬读法。
    """
    if val is None or val != val:          # None 或 NaN
        return ""
    if abs(val) <= flat_eps:
        return f'<span class="d-flat">→0{unit}</span>'
    is_up = val > 0
    arrow = "↑" if is_up else "↓"
    if neutral:
        cls = "d-flat"
    else:
        cls = ("d-bad" if is_up else "d-good") if high_is_bad else ("d-good" if is_up else "d-bad")
    return f'<span class="{cls}">{arrow}{val:+.{digits}f}{unit}</span>'


def join_deltas(d5: str, d20: str, lbl5: str = "较 5 日前", lbl20: str = "较 20 日前") -> str:
    parts = []
    if d5:
        parts.append(f'<span class="lb">{lbl5}</span> {d5}')
    if d20:
        parts.append(f'<span class="lb">{lbl20}</span> {d20}')
    return " ｜ ".join(parts)


def delta_n(series, n: int):
    """序列第 n 个观测之前到最新的绝对变化量。历史不足返回 None。"""
    try:
        if series is None or len(series) <= n:
            return None
        v = float(series.iloc[-1]) - float(series.iloc[-(n + 1)])
        return v if v == v else None          # 过滤 NaN
    except Exception:
        return None


def pct_rank_series(series):
    """全样本分位序列（0-100）。用它才能算「分位本身的变化」。

    直接对每个时点算「当时的分位」是 O(n²)；这里用全样本排名近似，
    含义是「该时点的值在全样本里排第几」——这正是卡片上那个分位的定义。
    """
    try:
        s = series.dropna()
        if s.empty:
            return None
        return s.rank(pct=True) * 100.0
    except Exception:
        return None


def build_deltas(idx: dict, mg, M: dict) -> dict:
    """每个判定项的 5 日 / 20 日变化（一律收盘口径，不吃实时价）。

    返回 {key: {"d5": str, "d20": str}}，值已是 HTML 片段；算不出来的项整段为空。
    key 与 G_KEYS 一一对应，render_layer 按名字取。
    """
    out: dict = {}

    def _put(key, d5, d20, unit="", digits=0, high_is_bad=False, eps=None, neutral=False):
        e = (10 ** -digits / 2) if eps is None else eps
        out[key] = {"d5": fmt_dir(d5, unit, digits, high_is_bad, e, neutral),
                    "d20": fmt_dir(d20, unit, digits, high_is_bad, e, neutral)}

    # --- 杠杆层 ---
    if mg is not None and not mg.empty and "rzyezb" in mg:
        s = pd.to_numeric(mg["rzyezb"], errors="coerce").dropna()
        _put("rzyezb", delta_n(s, 5), delta_n(s, 20), "pp", 2, high_is_bad=True)
    # 两融净买入本身就是 5 日累计，再取「5 日累计的 5 日变化」= 最近 5 日 vs 前 5 日
    if mg is not None and not mg.empty and "rzjme" in mg:
        s5 = (pd.to_numeric(mg["rzjme"], errors="coerce") / 1e8).rolling(5).sum().dropna()
        _put("rz5d", delta_n(s5, 5), delta_n(s5, 20), " 亿", 0, high_is_bad=True, eps=0.5)
    if (mg is not None and not mg.empty and "rzmre" in mg
            and idx.get("all_a") is not None and not idx["all_a"].empty):
        _amt = idx["all_a"].set_index("date")["amount"].astype(float)
        _amt = _amt[_amt > 0]
        _j = pd.concat([pd.to_numeric(mg.set_index("date")["rzmre"], errors="coerce") / 1e8,
                        _amt.rename("amt")], axis=1, sort=True).dropna()
        _j = _j[_j.index >= "2016-01-01"]
        if len(_j) > 21:
            _r = (_j["rzmre"] / _j["amt"] * 100).dropna()
            _put("rz_buy", delta_n(_r, 5), delta_n(_r, 20), "pp", 2, high_is_bad=True)
    # 成交额 / 大小盘 / 微盘 已移出判级（方向经不起回测），页脚也不展示变化量，
    # 所以这里不再计算它们的 Δ —— 留着只会白跑几次 concat。
    # 跌停家数同样不给变化量：它是「当日极值型」计数，点对点差分噪声远大于信息。

    # --- 估值层 ---
    _h = M.get("erp_h") or {}
    if _h.get("series") is not None and len(_h["series"]) > 21:
        _put("erp", (lambda v: v * 100 if v is not None else None)(delta_n(_h["series"], 5)),
             (lambda v: v * 100 if v is not None else None)(delta_n(_h["series"], 20)),
             "bp", 0, high_is_bad=False, eps=0.5)
    if _h.get("series_pe") is not None and len(_h["series_pe"]) > 21:
        _pp = pct_rank_series(_h["series_pe"])
        _put("pe", delta_n(_pp, 5), delta_n(_pp, 20), "pp", 1, high_is_bad=True, eps=0.05)
    _s = M.get("erp_s") or {}
    if _s.get("series") is not None and len(_s["series"]) > 21:
        _put("erp_s", (lambda v: v * 100 if v is not None else None)(delta_n(_s["series"], 5)),
             (lambda v: v * 100 if v is not None else None)(delta_n(_s["series"], 20)),
             "bp", 0, high_is_bad=False, eps=0.5)

    # --- 趋势层 ---
    # 均线广度没有历史序列，靠快照归档（见 _hist_val_delta），不在这里算。
    return out


# ---- 板块结构：中证一级行业的横截面读数（只观察，绝不判级）----
SECTOR_TIPS = {
    "000928": "煤炭、石油石化、油服。上游资源，跟着油价/煤价走。",
    "000929": "基础化工、钢铁、有色、建材、造纸。中游制造的上游原料。",
    "000930": "机械、电力设备（含光伏/锂电）、军工、交运、建筑。",
    "000931": "汽车、家电、纺服、零售、社服（酒店旅游）。景气跟居民可选支出走。",
    "000932": "食品饮料（含白酒）、农牧、日用消费品。防御属性最强的一档。",
    "000933": "化学制药、生物制品、医疗器械、医疗服务。",
    "000934": "银行、保险、证券、房地产。权重股集中，指数弹性小。",
    "000935": "造硬件、写软件：半导体（设计/制造/设备/材料）、电子（消费电子/元件/面板）、"
              "软件、IT 服务。前十大＝寒武纪、中芯国际、立讯精密、北方华创、中微、海光、"
              "澜起、京东方、工业富联、兆易创新。",
    "000936": "卖连接、卖内容：光模块与通信设备（中际旭创、新易盛、天孚、中兴）、"
              "三大运营商、传媒（分众）。官方一级行业名「通信服务」，旧称「电信业务」。"
              "注意：光模块在这里，不在信息技术。",
    "000937": "电力、燃气、水务、环保。现金流稳、股息高，利率敏感。",
}


def sector_table(sec: dict, idx: dict, names: dict) -> tuple[list, dict]:
    """中证一级行业横截面：相对强度 / 成交额份额 / 估值分位 / 位置。

    **刻意不进 decide()**，理由和成交额、大小盘被移出判级一样：行业相对强度是
    均值回复的（20 日强的行业，后 20 日往往跑输），拿它判方向会给出反向指令。
    这块只回答两个它答得准的问题：
      1) 钱在往哪去 —— 20 / 60 日相对沪深300 的强弱（**只展示，不做买卖结论**）
      2) 哪里挤了 —— 成交额份额处在自己近一年的什么分位（拥挤度才是真有信号的那列）

    份额用「占 10 个行业合计」而不是「占全A」：中证一级行业指数的成分只覆盖沪深
    部分样本，10 个加起来约当全 A 成交额的 47%，用全A 做分母会让每个数字都偏小，
    且"前 3 合计"永远到不了 60% 这种直觉阈值。

    返回 (rows, meta)。rows 按份额降序；meta 里是前 3 行业合计份额及其近一年分位。
    """
    hs = (idx or {}).get("hs300")
    if hs is None or hs.empty:
        return [], {}
    base = hs.set_index("date")["close"].astype(float)

    amts = {}
    for c, df in (sec or {}).items():
        if df is not None and not df.empty and "amount" in df.columns:
            amts[c] = df.set_index("date")["amount"].astype(float)

    rows = []
    for c, name in names.items():
        df = (sec or {}).get(c)
        if df is None or df.empty:
            continue
        s = df.set_index("date")
        px = s["close"].astype(float)
        rel20 = rel60 = None
        j = pd.concat([px.rename("px"), base.rename("base")], axis=1, sort=False).dropna()
        if len(j) > 61:
            r = j["px"] / j["base"]
            rel20 = float((r.iloc[-1] / r.iloc[-21] - 1) * 100)
            rel60 = float((r.iloc[-1] / r.iloc[-61] - 1) * 100)
        pe_pct = None
        if "pe" in s.columns:
            pp = s["pe"].astype(float)
            pp = pp[pp > 0].dropna()
            if len(pp) > 250:
                pe_pct = float((pp <= pp.iloc[-1]).mean() * 100)
        dd250 = (float((px.iloc[-1] / px.tail(250).max() - 1) * 100)
                 if len(px) >= 60 else None)
        rows.append({"code": c, "name": name, "rel20": rel20, "rel60": rel60,
                     "share": None, "share_pct": None,
                     "pe_pct": pe_pct, "dd250": dd250})

    meta = {}
    if amts:
        wide = pd.concat(amts, axis=1)
        ssum = wide.sum(axis=1, min_count=1)
        sh = wide.div(ssum, axis=0) * 100
        # 前 3 合计：按行排序取最大的三个，比 apply(axis=1) 快两个数量级
        arr = np.sort(sh.to_numpy(dtype=float), axis=1)
        t3 = pd.Series(np.nansum(arr[:, -3:], axis=1), index=sh.index).dropna()
        if not t3.empty:
            meta["top3"] = float(t3.iloc[-1])
            w = t3.tail(250)
            meta["top3_pct"] = float((w <= meta["top3"]).mean() * 100) if len(w) >= 60 else None
        for r in rows:
            if r["code"] not in amts:
                continue
            one = (amts[r["code"]] / ssum * 100).dropna()
            if one.empty:
                continue
            r["share"] = float(one.iloc[-1])
            w = one.tail(250)
            r["share_pct"] = float((w <= r["share"]).mean() * 100) if len(w) >= 60 else None
    rows.sort(key=lambda r: -(r["share"] or 0))
    return rows, meta


def sector_rows_html(rows: list, tips: dict | None = None) -> str:
    """板块表行。两种颜色语义必须分开，否则一眼读不出重点：

    · 相对强度 = **行情色**（红涨绿跌，它本质是涨跌幅）；
    · 份额分位 / PE 分位 = **风险色**（越极端越红，它是拥挤度/贵）。

    `tips` 传「代码 → 一句话定义」，行业名会变成可悬停的气泡。
    用 title 属性做兜底：触屏没有 hover，长按/点一下仍能看到原生提示。
    """
    tips = tips or {}

    def _name_cell(r) -> str:
        tip = tips.get(r.get("code") or "")
        if not tip:
            return f'<td>{r["name"]}</td>'
        # tabindex 让 span 可聚焦：点一下展开气泡（触屏唯一可行方式），点别处收起。
        return (f'<td><span class="sec-tip" tabindex="0" data-tip="{tip}">'
                f'{r["name"]}</span></td>')

    def _rel(v):
        if v is None:
            return '<td class="mono" style="color:#64748b;text-align:right">—</td>'
        col = "#d92b2b" if v > 0 else ("#128a3f" if v < 0 else "#94a3b8")
        return f'<td class="mono" style="color:{col};text-align:right">{v:+.1f}%</td>'

    def _risk(v, hi=95, mid=85):
        if v is None:
            return '<td class="mono" style="color:#64748b;text-align:right">—</td>'
        cls = "b-crit" if v >= hi else ("b-tight" if v >= mid else "")
        return f'<td class="mono {cls}" style="text-align:right">{v:.0f}</td>'

    out = []
    for r in rows:
        out.append(
            f'<tr>{_name_cell(r)}'
            f'<td class="mono" style="text-align:right">{r["share"]:.1f}%</td>'
            f'{_risk(r["share_pct"])}'
            f'{_rel(r["rel20"])}'
            f'{_rel(r["rel60"])}'
            f'{_risk(r["pe_pct"], 85, 70)}'
            f'<td class="mono" style="text-align:right">{r["dd250"]:+.0f}%</td></tr>'
            if r["share"] is not None else
            f'<tr>{_name_cell(r)}<td colspan="6" '
            f'style="color:#64748b">数据缺失</td></tr>'
        )
    return "".join(out)


def _hist_val_delta(hist: list, field: str, n: int):
    """从快照归档里取某字段 n 期前的变化量。归档不足 n+1 期时返回 None。

    跌停家数、均线广度这类「只有当日快照、没有免费历史序列」的指标只能走这条路：
    每多跑一天 Actions 就多一期，历史自然长出来，不需要额外维护。
    """
    vals = []
    for h in sorted([x for x in hist if isinstance(x, dict) and x.get("date")],
                    key=lambda x: str(x["date"])):
        v = (h.get("vals") or {}).get(field)
        if v is not None:
            vals.append(v)
    if len(vals) <= n:
        return None
    return vals[-1] - vals[-(n + 1)]


def diff_snapshots(prev: dict, cur: dict) -> dict:
    """比较两期状态快照：层跃迁 + 细项跃迁，并给出最差方向。"""
    layer_changes, item_changes, jump_map = [], [], []
    worst = "info"
    for lk in ("leverage", "valuation", "trend"):
        p_lv, c_lv = prev.get(lk), cur.get(lk)
        if p_lv != c_lv and p_lv in LEVEL_RANK and c_lv in LEVEL_RANK:
            d = "worse" if LEVEL_RANK[c_lv] < LEVEL_RANK[p_lv] else "better"
            layer_changes.append({"key": lk, "dir": d,
                                  "txt": f"{LAYER_META[lk]['cn']} {LEVEL_CN[p_lv]}→{LEVEL_CN[c_lv]}"})
            jump_map.append({"key": lk, "txt": f"{LEVEL_CN[p_lv]}→{LEVEL_CN[c_lv]}", "dir": d})
            if d == "worse":
                worst = "worse"
            elif worst != "worse":
                worst = "better"
    p_it = prev.get("items") or {}
    c_it = cur.get("items") or {}
    for ik, label in ITEM_CN.items():
        p_lv, c_lv = p_it.get(ik), c_it.get(ik)
        if p_lv != c_lv and p_lv in LEVEL_RANK and c_lv in LEVEL_RANK:
            d = "worse" if LEVEL_RANK[c_lv] < LEVEL_RANK[p_lv] else "better"
            item_changes.append({"key": ik, "dir": d,
                                 "txt": f"{label} {LEVEL_CN[p_lv]}→{LEVEL_CN[c_lv]}"})
            if d == "worse":
                worst = "worse"
            elif worst != "worse":
                worst = "better"
    return {"has_change": bool(layer_changes or item_changes),
            "layer_changes": layer_changes, "item_changes": item_changes,
            "layer_jump_map": jump_map, "dir": worst}


def _noise_masks(clean: list) -> dict:
    """标出「单期脉冲」的两端：A→B 的 B 与随后的 B→A 都算噪声。

    2026-12 把历史补到 2016 之后实测出来的：杠杆层 345 个灯段里 **42% 只有 1 天**、
    中位段长 2 天 —— 根源是「两融 5 日净买入」本身就在阈值附近来回抖。
    不滤掉这些单日脉冲，这条会永远显示「今天刚变」，真正的持续变化反而被淹掉。
    """
    keys = ["leverage", "valuation", "trend"] + [f"it:{k}" for k in ITEM_CN]
    masks: dict = {}
    n = len(clean)
    for k in keys:
        if k.startswith("it:"):
            vals = [(h.get("items") or {}).get(k[3:]) for h in clean]
        else:
            vals = [h.get(k) for h in clean]
        m = [False] * n
        for i in range(1, n - 1):
            if vals[i] != vals[i - 1] and vals[i + 1] == vals[i - 1]:
                m[i] = m[i + 1] = True
        masks[k] = m
    return masks


def _dir_of(*groups) -> str:
    """最差方向优先：只要有 worse 就是 worse。"""
    dirs = [c["dir"] for g in groups for c in (g or [])]
    if "worse" in dirs:
        return "worse"
    return "better" if "better" in dirs else "info"


def detect_state_transitions(history: list, ref_date) -> dict:
    """在历史状态序列里找「最近一次变化」，而不是只看今天是不是红的。

    三层灯常亮时人会麻木；这个条只回答两件事：最近一次跃迁发生在哪天、
    从那之后稳了多久。只闪一期的灯不算变化（见 _noise_masks）。
    """
    clean = sorted([h for h in history if isinstance(h, dict) and h.get("date")],
                   key=lambda x: str(x["date"]))
    n = len(clean)
    if not clean:
        return {"status": "empty", "last": None, "history_len": 0}
    masks = _noise_masks(clean)

    def masked(key: str, i: int) -> bool:
        return masks.get(key, [False] * n)[i]

    for i in range(n - 1, 0, -1):
        d = diff_snapshots(clean[i - 1], clean[i])
        if not d["has_change"]:
            continue
        lc = [c for c in d["layer_changes"] if not masked(c["key"], i)]
        ic = [c for c in d["item_changes"] if not masked("it:" + c["key"], i)]
        if not lc and not ic:
            continue                     # 这一期只有单日脉冲，不是状态变化
        try:
            days = max(0, (ref_date - date.fromisoformat(str(clean[i]["date"]))).days)
        except Exception:
            days = None
        return {"status": "latest" if i == n - 1 else "past",
                "last": {"date": str(clean[i]["date"]), "days_ago": days,
                         # 含变化当天：已持续 1 个交易日 = 就是今天刚变
                         "held": n - i,
                         "layer_changes": lc, "item_changes": ic,
                         "layer_jump_map": [m for m in d["layer_jump_map"]
                                            if not masked(m["key"], i)],
                         "dir": _dir_of(lc, ic), "has_change": True},
                "history_len": n}
    return {"status": "stable",
            "last": {"since": str(clean[0]["date"]), "latest": str(clean[-1]["date"])},
            "history_len": n}


def decide(M: dict) -> dict:
    """把指标翻译成「三层级别 + 一条可执行动作」。纯函数，不读任何全局状态。

    设计要点（2026-12 复盘）：
    1) 每个数字都走 fmt()，缺失一律输出「—」，绝不在 f-string 里直接格式化 None；
       此前 mg_v 为 None 时 `{mg_v['rzyezb']:.2f}` 会直接 TypeError 崩整页。
    2) 每个分支都记录 triggers，文案只描述真正触发的那一项——
       否则会出现「由 style20 触发红灯、文案却说 MA60 广度跌破」的自相矛盾。
    3) 放量涨停按位置分流：低位=启动（顺势试错），高位=高潮（兑现），不再一刀切喊兑现。
    4) 返回 n_unknown，供 UI 显示「判定项 N/M」以及拦截「三层共振偏多」。
    """
    G = {
        # ---- 判级口径（2026-12 实证修订）----
        # 三项被移出判级，因为回测证明它们的**方向是反的**，留在里面会给出反向指令：
        #   · 成交额强度：放量后 20 日 +3.14%（vs 全样本 +0.30%），20 次独立事件 15 次为正。
        #     去掉它，杠杆层「绿-红差」从 +0.30pp 升到 +1.88pp——它原本是噪音源。
        #   · 大小盘相对：极端弱（≤-10%）后 20 日相对 +5.29%，r=-0.044，是均值回复。
        #   · 微盘相对：≤-13% 后中证2000 自己 +8.18%（2024-02-05 那天判红，之后涨 37%）。
        # 三者仍保留为**读数**（卡片页脚 + 行动条辅助描述），只是不再决定灯色。
        "leverage": [
            grade_high_bad(M.get("rzyezb"), "rzyezb"),
            grade_rz5d(M.get("rz_5d")),
            grade_high_bad(M.get("rz_buy"), "rz_buy"),
            grade_high_bad(M.get("dt"), "dt"),
        ],
        # 估值层按「卡片上的 3 行」聚合，而不是按原始输入个数：
        # 否则 n_items 会比 UI 上看到的判定项多，出现「8/11」与「3/13」两套数字。
        "valuation": [
            worst_of(grade_low_bad(M.get("erp_pct"), "erp_pct"),
                     grade_low_bad(M.get("erp_pct_3y"), "erp_pct_3y")),
            grade_high_bad(M.get("pe_pct"), "pe_pct"),
            worst_of(grade_low_bad((M.get("erp_s") or {}).get("erp_pct"), "erp_pct"),
                     grade_low_bad((M.get("erp_s") or {}).get("erp_pct_3y"), "erp_pct_3y")),
        ],
        # 趋势层只剩广度：风格指标是均值回复的，用它判「趋势」方向天然相反。
        "trend": [
            worst_of(grade_low_bad(M.get("ma20"), "ma20"),
                     grade_low_bad(M.get("ma60"), "ma60")),
        ],
    }
    # 逐项等级（带稳定 key），给「状态跃迁追踪」做跨期比对用。
    # key 顺序必须与上面 G 里各层的表达式顺序严格一致——用 zip 而不是重算一遍，
    # 免得将来改了 G 却忘了同步这里的映射。
    _items = {k: lv for _lk, _lvs in G.items()
              for k, lv in zip(G_KEYS[_lk], _lvs)}
    level = {k: worst_of(*v) for k, v in G.items()}
    n_unknown = sum(1 for v in G.values() for x in v if x == "unknown")
    n_items = sum(len(v) for v in G.values())
    # 有缺失的层要按「哪一层缺」点名，而不是只看 level 是否等于 unknown——
    # 某层只要还有一项可见且偏红，level 就不是 unknown，缺失会被藏起来。
    miss_layers = [LAYER_META[k]["cn"] for k, v in G.items() if any(x == "unknown" for x in v)]

    dt, zt, amt = M.get("dt"), M.get("zt"), M.get("amt_ratio")
    dd = M.get("dd250")
    rz5, rzyezb, rzbuy = M.get("rz_5d"), M.get("rzyezb"), M.get("rz_buy")
    ma20, ma60, chg20 = M.get("ma20"), M.get("ma60"), M.get("idx20_chg")
    erp_pct, pe_pct, erp_pct_3y = M.get("erp_pct"), M.get("pe_pct"), M.get("erp_pct_3y")

    trig: list[str] = []
    chips: list[tuple[str, str]] = []
    cautions: list[str] = []

    _dt_panic = dt is not None and dt >= TH["dt"]["crit"]
    _delev = rz5 is not None and rz5 <= TH["rzjme5_out"]["crit"]
    _lev_hot = [
        n for n, cond in (
            ("rzyezb", rzyezb is not None and rzyezb >= TH["rzyezb"]["crit"]),
            ("rz5_in", rz5 is not None and rz5 >= TH["rzjme5"]["crit"]),
            ("rz_buy", rzbuy is not None and rzbuy >= TH["rz_buy"]["crit"]),
        ) if cond
    ]
    _zt_high = zt is not None and zt >= TH["zt"]["hot"]
    _amt_hot = amt is not None and amt >= TH["amt_ratio"]["crit"]
    _amt_dry = amt is not None and amt <= TH["amt_dry"]["crit"]

    # 位置过滤：低位放量是启动，高位才是派发。
    # 2026-12 回测：放量后 20 日，低位 +5.25%、中间 +5.81%、高位只有 +0.32%（60 日 -1.56%）。
    # 所以「放量」本身不构成看空理由，必须配上位置才成立。
    # dd（距一年高点）是最直接的「贵不贵」位置尺，比 MA60 广度更早可用。
    if ((ma60 is not None and ma60 >= 75) or (chg20 is not None and chg20 >= 8)
            or (dd is not None and dd >= -5)):
        _pos = "high"
    elif (ma60 is not None and ma60 < 50) or (chg20 is not None and chg20 < 2):
        _pos = "low"
    else:
        _pos = "mid"

    color, title, detail = "#3b82f6", "", ""

    if _dt_panic:
        # ---- 1. 踩踏（右侧确认）----
        color = "#ef4444"
        trig.append("dt_panic")
        parts = [f"跌停 {dt} 家（红线 {TH['dt']['crit']} 家）"]
        if rzyezb is not None:
            parts.append(f"两融占流通市值 {fmt(rzyezb, '%')}（{_pct_s(M.get('rzyezb_pct'))}）")
        if rz5 is not None:
            parts.append(f"5 日净买入 {fmt(rz5, ' 亿', 0, True)}")
        if rzbuy is not None:
            parts.append(f"融资买入占比 {fmt(rzbuy, '%')}")
        title = "市场杠杆踩踏 → 暂停低吸与加仓，防惯性杀跌，等跌停潮退去"
        detail = ("；".join(parts) + "。A 股这种组合下第二天常有惯性低开，此时补仓胜率极低。"
                  "守住宽基底仓不动，先看跌停家数是否连续两天回落，再考虑恢复低吸。")
        chips = [("暂停低吸", "red"), ("防惯性杀跌", "red"), ("底仓不动", "amber")]

    elif _delev:
        # ---- 2. 被动去杠杆（跌停潮还没来，但融资盘已在强平）----
        # 2026-12 回测：这种日子后 20 日均值 **+2.35%**（5 个独立事件，胜率 50%），
        # 但 20 日内回撤的 p10 是 **-10.2%**（基准 -7.5%）。方向不明、尾部更肥 ——
        # 所以是「别用杠杆接」，不是「清仓」，也不该挂红灯喊「不接飞刀」。
        color = "#f59e0b"
        trig.append("deleverage")
        title = "场内融资盘在强平区 → 不急抄底，若加仓只做宽基分批、绝不一把梭"
        detail = (f"5 日累计融资净买入 {fmt(rz5, ' 亿', 0, True)}，已越过 "
                  f"{TH['rzjme5_out']['crit']:.0f} 亿的强平区"
                  + (f"；跌停 {dt} 家。" if dt is not None else "。")
                  + "2016 以来 5 次同类情形：后 20 日均值 +2.4%、胜率 50%，"
                  "但 20 日内回撤的 p10 达 -10.2%（基准 -7.5%）——平均是反弹，尾部更肥。"
                  "不必恐慌割肉，但也别一次买满；拉长分批节奏，盯 5 日流出是否收敛。")
        chips = [("不急抄底", "amber"), ("宽基分批", "amber"), ("盯流出收敛", "amber")]

    elif _lev_hot:
        # ---- 3. 杠杆过热（左侧风险）----
        color = "#ef4444"
        trig.extend(_lev_hot)
        parts = []
        if rzyezb is not None:
            parts.append(f"两融占流通市值 {fmt(rzyezb, '%')}（{_pct_s(M.get('rzyezb_pct'))}，2015 峰值 4.70%）")
        if rzbuy is not None:
            parts.append(f"融资买入占全A成交额 {fmt(rzbuy, '%')}（{_pct_s(M.get('rz_buy_pct'))}）")
        if rz5 is not None:
            parts.append(f"5 日净买入 {fmt(rz5, ' 亿', 0, True)}")
        title = "场内杠杆过热 → 暂停追高加仓，高弹性行业可逢高兑现一部分"
        detail = ("；".join(parts) + "。场内杠杆推到历史高位后，任何一次回撤都会被强平盘放大。"
                  "宽基底仓可继续持有，但暂停新增买入，高波动行业指数可逢高落袋一部分。")
        chips = [("暂停追高", "red"), ("高弹行业减仓", "amber"), ("宽基守底仓", "amber")]

    elif _zt_high and _amt_hot:
        # ---- 4. 放量涨停：按位置分流（关键修订）----
        trig.append(f"zt_amt_hot_{_pos}")
        _where = []
        if ma60 is not None:
            _where.append(f"MA60 广度 {fmt(ma60, '%', 1)}")
        if chg20 is not None:
            _where.append(f"近 20 日涨幅 {fmt(chg20, '%', 1, True)}")
        _where_s = "、".join(_where) if _where else "位置数据缺失"
        if _pos == "low":
            color = "#10b981"
            title = "放量突破 / 情绪启动 → 恢复定投或右侧加一笔宽基/主线行业，别卖飞"
            detail = (f"涨停 {zt} 家、全A成交额 {fmt(amt, 'x')} 20 日均值，同时 {_where_s} 仍在低位。"
                      "A 股大级别反转的第一天（2024-09-24、重要会议超预期后的首根阳线）"
                      "必然同时出现百股涨停 + 巨量——这是启动形态，不是派发。"
                      "对指数持仓来说，真正的风险是把它当成顶过早止盈卖飞主升浪；可恢复定投或右侧加一笔底仓。")
            chips = [("恢复定投", "green"), ("右侧加底仓", "green"), ("别过早止盈", "amber")]
        elif _pos == "high":
            color = "#f59e0b"
            title = "高位情绪高潮 → 高位行业指数兑现部分浮盈，暂停新开仓"
            detail = (f"涨停 {zt} 家、全A成交额 {fmt(amt, 'x')} 20 日均值，且 {_where_s} 已在偏高位置。"
                      "同样的「百股涨停 + 巨量」，发生在高位才是派发特征，之后常见缩量回踩。"
                      "宽基留底仓，涨幅大的行业 ETF 可先落袋一部分。")
            chips = [("行业兑现浮盈", "amber"), ("暂停新开仓", "red"), ("宽基留底仓", "green")]
        else:
            color = "#f59e0b"
            title = "放量情绪升温 → 持有现有指数不追高，加仓等缩量回踩"
            detail = (f"涨停 {zt} 家、全A成交额 {fmt(amt, 'x')} 20 日均值，{_where_s} 处在中间位置——"
                      "既不是启动也不是高潮。这种位置追进去，容错率最低。")
            chips = [("持有不动", "green"), ("不追高", "amber"), ("等回踩再加", "amber")]

    elif _amt_hot and _pos == "high":
        # ---- 5. 高位放量、涨停不集中（唯一有派发风险的情形）----
        # 旧版这里是「只要放量就喊情绪高潮」，但回测显示放量后 20 日平均 +3.14%，
        # 20 次独立事件 15 次为正——放量本身是启动/护盘信号。只有「高位 + 放量」
        # 这一种组合才有派发含义（高位放量后 60 日 -1.56%）。
        color = "#f59e0b"
        trig.append("amt_hot_high")
        _where = []
        if dd is not None:
            _where.append(f"距一年高点 {fmt(dd, '%', 1, True)}")
        if ma60 is not None:
            _where.append(f"MA60 广度 {fmt(ma60, '%', 1)}")
        title = "高位放量 → 情绪偏热，高弹性行业落袋一部分，宽基不追高"
        detail = (f"全A成交额 {fmt(amt, 'x')} 20 日均值，且{'、'.join(_where) or '位置偏高'}——"
                  f"这是「高位 + 放量」的组合。涨停只有 {zt if zt is not None else '—'} 家"
                  f"（高潮门槛 {TH['zt']['hot']} 家），说明量能不是普涨带来的，"
                  "更像权重或题材单点发力。历史同类情形后 60 日偏负，兑现一部分行业浮盈比追高划算。")
        chips = [("高弹行业落袋", "amber"), ("不追高", "red"), ("留宽基底仓", "green")]

    elif level["valuation"] == "red":
        # ---- 6. 赔率偏薄 ----
        color = "#f59e0b"
        trig.append("valuation_red")
        _why = []
        if erp_pct is not None and erp_pct <= TH["erp_pct"]["crit"]:
            _why.append(f"ERP 全历史 {_pct_s(erp_pct)}")
        if erp_pct_3y is not None and erp_pct_3y <= TH["erp_pct_3y"]["crit"]:
            _why.append(f"ERP 近 3 年 {_pct_s(erp_pct_3y)}")
        if pe_pct is not None and pe_pct >= TH["pe_pct"]["crit"]:
            _why.append(f"PE {_pct_s(pe_pct)}")
        title = "赔率偏薄 → 暂停定投/网格加仓，守住底仓、把现金留给回撤"
        detail = ("；".join(_why) if _why else "估值分位偏薄") + \
                 f"。沪深300 ERP {fmt(M.get('erp'), '%', 2, True)}，" \
                 f"距近 3 年 20 分位只剩 {fmt(M.get('erp_gap_bp'), ' bp', 0, True)}。" \
                 "估值不便宜时，赚的是盈利的钱不是估值的钱，新钱不如等回撤。"
        chips = [("暂停定投加仓", "red"), ("守底仓", "amber"), ("留现金", "amber")]

    elif level["trend"] == "red":
        # ---- 7. 趋势转弱（趋势层现在只有广度一项判级）----
        color = "#ef4444"
        trig.append("trend_red")
        _why = []
        if ma60 is not None and ma60 <= TH["ma60"]["crit"]:
            _why.append(f"MA60 广度 {fmt(ma60, '%', 1)}（红线 {TH['ma60']['crit']:.0f}%）")
        if ma20 is not None and ma20 <= TH["ma20"]["crit"]:
            _why.append(f"MA20 广度 {fmt(ma20, '%', 1)}（红线 {TH['ma20']['crit']:.0f}%）")
        title = "趋势转弱 → 收缩高波行业仓位、暂停逆向加仓，等广度回到 40% 以上"
        detail = ("；".join(_why) if _why else "广度越线") + \
                 "。A 股广度破位后通常还有二次探底，别用「跌多了」当加仓理由，先守住宽基底仓。"
        chips = [("缩高波行业", "red"), ("暂停逆向加仓", "red"), ("等广度修复", "amber")]

    elif _amt_dry:
        # ---- 8. 地量 ----
        # 旧版说「别加仓、等方向选择」，但回测显示地量之后 20 日 +1.47%、60 日 +5.22%，
        # 都高于全样本（+0.29% / +1.04%）。地量是下跌末端特征，不是风险信号。
        color = "#10b981"
        trig.append("amt_dry")
        title = "地量区域 → 历史上偏底部区，可维持宽基定投/分批低吸，不必割肉"
        detail = (f"全A成交额只有 20 日均值的 {fmt(amt, 'x')}（地量线 {TH['amt_dry']['crit']:.2f}x）。"
                  "回测 2016 年以来：地量之后 20 日平均 +1.47%、60 日 +5.22%，"
                  "均高于全样本（+0.29% / +1.04%）。地量是多空双向衰竭，常出现在下跌末端。"
                  "但缩量阴跌可以拖很久，按定投或分批节奏买宽基，别一把梭。")
        chips = [("宽基分批低吸", "green"), ("不必割肉", "green"), ("控制节奏", "amber")]

    elif n_unknown >= 1 and all(v == "unknown" for v in level.values()):
        # ---- 9. 核心数据全缺 ----
        color = "#64748b"
        trig.append("all_unknown")
        title = "核心数据全部缺失 → 不做任何方向性动作"
        detail = "三层都没有可用输入。请检查 GitHub Actions 是否失败，或手动重新抓取。"
        chips = [("停止交易", "red"), ("检查数据源", "amber")]

    elif n_unknown >= 1:
        # ---- 10. 数据不足（有缺失就不喊共振）----
        color = "#f59e0b"
        trig.append("data_gap")
        title = f"{'、'.join(miss_layers) or '部分维度'}数据不足 → 维持现有仓位、暂停调仓，先补齐数据"
        detail = (f"共 {n_unknown}/{n_items} 个判定项缺失。"
                  "禁止把「看不见」当作「没问题」去加仓——这正是旧版会崩、也会误判的地方。")
        chips = [("暂停调仓", "red"), ("仓位不动", "amber"), ("待补数据", "amber")]

    elif all(v == "green" for v in level.values()):
        # ---- 11. 三层共振（要求零缺失）----
        color = "#10b981"
        trig.append("all_green")
        title = "三层共振偏多 → 持股待涨，可适度提高宽基与主线行业仓位"
        detail = (f"杠杆温和（两融 {fmt(rzyezb, '%')}）、"
                  f"赔率偏厚（ERP {_pct_s(erp_pct)}、PE {_pct_s(pe_pct)}）、"
                  f"趋势健康（MA60 广度 {fmt(ma60, '%', 1)}）。这是 A 股少见的舒适区，顺势持有即可。")
        chips = [("可提高仓位", "green"), ("持股待涨", "green"), ("顺势持有", "green")]

    else:
        # ---- 12. 结构分化：按「极端程度」给方向，而不是一律喊减配 ----
        # 2026-12 实证修订：风格指标是均值回复的（style20 与后续相对变化 r=-0.044，
        # micro20 r=-0.067）。极端弱之后反弹：style20≤-10% → 后续 20 日相对 +5.29%；
        # micro20≤-13% → 中证2000 自己 +8.18%（2024-02-05 判「踩踏」那天，之后涨 37%）。
        # 所以「减配小盘/微盘」是在底部卖出——旧文案方向错了。
        # 唯一有负超额的一端是「微盘拥挤」（≥+9% 后 60 日 -1.71%）。
        color = "#3b82f6"
        trig.append("mixed")
        _s, _m, _dv = M.get("style20"), M.get("micro20"), M.get("div20")
        _st = style_state(_s, _m)
        _ds = div_state(_dv)
        trig.append(f"mixed_{_st or 'none'}")
        _s_txt, _m_txt, _d_txt = fmt(_s, "%", 1, True), fmt(_m, "%", 1, True), fmt(_dv, "%", 1, True)
        _weak = ((_s is not None and _s <= TH["style20"]["crit"])
                 or (_m is not None and _m <= TH["micro20"]["lo_crit"]))
        _crowded = (_m is not None and _m >= TH["micro20"]["hi_warn"])

        _flow = {
            "strong": f"红利同时跑赢沪深300 {_d_txt}，资金在做防御性切换（高波动小盘 → 低波动红利）。",
            "weak": f"红利也在跑输沪深300 {_d_txt}，连防御资产都被卖，属于无差别降风险。",
            "flat": (f"红利相对沪深300 {_d_txt}，落在 ±{TH['div20']['band']:.1f}% 噪声带内，"
                     "没有证据表明资金在主动转向红利。"),
        }.get(_ds, "红利数据缺失，无法判断资金去向。")

        if _crowded:
            title = "微盘拥挤 → 防风格切换回撤，中小盘/主题行业落袋一部分、别再加仓"
            detail = (f"微盘（中证2000）近 20 日相对沪深300 {_m_txt}，已进入拥挤区"
                      f"（≥{TH['micro20']['hi_warn']:.0f}%）；小盘（中证1000）{_s_txt}。{_flow}"
                      "回测 2016 年以来：微盘相对强度 ≥+9% 之后 60 日平均 -1.71%"
                      "（全样本 +1.04%）——这是风格指标里唯一有负超额的一端。"
                      "所以这里该做的是把微盘浮盈落一部分、别追最后一段，而不是继续加。")
            chips = [("微盘拥挤", "amber"), ("落袋一部分", "amber"), ("别加仓", "red")]

        elif _weak:
            title = "小盘已过度跑输 → 别在底部割中小盘，历史上这是均值回复区"
            detail = (f"中证1000 近 20 日相对沪深300 {_s_txt}，微盘（中证2000）相对 {_m_txt}，"
                      f"已进入极端区（小盘 ≤{TH['style20']['crit']:.0f}% 或微盘 ≤"
                      f"{TH['micro20']['lo_crit']:.0f}%）。{_flow}"
                      "回测 2016 年以来：这种位置之后 20 日，小盘相对强度平均反弹 +5.29%、"
                      "微盘自己平均 +8.18%。2024-02-05 那次判「流动性踩踏」，之后中证2000 涨了 37%。"
                      "所以这里不是「减配」的位置——追跌才是风险；要减也等反弹回中性区再减。")
            chips = [("不追跌", "green"), ("等反弹再减", "amber"), ("仓位不动", "green")]

        elif _st == "small":
            title = "结构分化 → 小盘占优，但别在拥挤处加仓"
            detail = (f"中证1000 近 20 日相对沪深300 {_s_txt}，微盘（中证2000）相对 {_m_txt}。{_flow}"
                      f"MA60 广度 {fmt(ma60, '%', 1)}，扩散度有限——小盘占优却不普涨，"
                      "说明是存量资金在窄赛道里挤。可以持有，但别在已经涨上去的位置加仓。")
            chips = [("小盘占优", "green"), ("防拥挤", "amber"), ("仓位不动", "green")]

        elif _st == "large":
            title = "结构分化 → 小盘偏弱但未到极端，仓位不动、不追跌也不抢反弹"
            detail = (f"中证1000 近 20 日相对沪深300 {_s_txt}，微盘（中证2000）相对 {_m_txt}。{_flow}"
                      f"两者都跑输但都还没进极端区（小盘 ≤{TH['style20']['crit']:.0f}%、"
                      f"微盘 ≤{TH['micro20']['lo_crit']:.0f}% 才算）。"
                      "这个位置最难受：趋势上小盘在失血，但赔率上还没到均值回复的甜点。"
                      "所以既不该追跌减配，也不该抢反弹——等它走到极端再说。")
            chips = [("不追跌", "green"), ("不抢反弹", "amber"), ("仓位不动", "green")]

        elif _st == "mixed":
            title = "结构分化 → 大小盘无一致方向，别押单一风格，仓位不动"
            detail = (f"小盘 {_s_txt}、微盘 {_m_txt}，方向不一致——风格轮动正在进行中，"
                      "这时候押单一风格等于猜轮动节奏。等两者同向再调结构。")
            chips = [("中性仓位", "amber"), ("不押单一风格", "amber"), ("等方向一致", "amber")]

        else:
            title = "结构分化 → 维持中性仓位，宽基为主、不重仓押单一风格"
            detail = ("大小盘/微盘相对强度数据缺失，无法判断结构；"
                      "各层未见极端共振，按既定纪律执行。重点看下方缓冲表里最紧迫的那条线。")
            chips = [("中性仓位", "amber"), ("宽基为主", "green"), ("等数据补齐", "amber")]

        # 杠杆层黄灯时，标题必须点名它。否则卡片上写「杠杆偏热」、行动条却只说「结构分化」，
        # 两个结论对不上（2026-12-11 用户看到的正是这个：融资买入占比 11.26% 判黄，
        # 行动条却只在讲小盘失血）。极端风格两种情形不改标题——它们本身就是更强的信号。
        if level["leverage"] == "yellow" and not (_crowded or _weak):
            title = title.replace("结构分化 → ", "杠杆偏热 + ", 1)
            chips = [("别用融资加仓", "amber")] + list(chips)

    # ---- 黄灯不触发强制动作，但必须被看见 ----
    if level["leverage"] == "yellow":
        if rzyezb is not None and rzyezb >= TH["rzyezb"]["warn"]:
            cautions.append(f"场内杠杆偏热（两融 {fmt(rzyezb, '%')} · {_pct_s(M.get('rzyezb_pct'))}），追高需克制")
        elif rzbuy is not None and rzbuy >= TH["rz_buy"]["warn"]:
            cautions.append(f"融资买入占比 {fmt(rzbuy, '%')}，短线情绪偏热")
        elif rz5 is not None and rz5 >= TH["rzjme5"]["warn"]:
            cautions.append(f"5 日融资净买入 {fmt(rz5, ' 亿', 0, True)}，加杠杆在加速")
        elif rz5 is not None and rz5 <= TH["rzjme5_out"]["crit"]:
            # 只在「强平区」提示，且措辞不能是方向判断：这之后平均是反弹，风险在尾部。
            cautions.append(f"5 日融资净流出 {fmt(rz5, ' 亿', 0, True)}（强平区），"
                            "尾部风险上升、方向未定")
        elif dt is not None and dt >= TH["dt"]["warn"]:
            cautions.append(f"跌停 {dt} 家，已进警戒区")

    # 低利率伪便宜：ERP 高分位但 PE 只在中位数 —— 便宜是利率给的，不是盈利给的
    _div = (erp_pct is not None and pe_pct is not None and erp_pct - pe_pct >= 25)
    if _div:
        trig.append("erp_pe_divergence")
        cautions.append(
            f"ERP {_pct_s(erp_pct)} 但 PE 只有 {_pct_s(pe_pct)}——"
            f"便宜来自 10Y {fmt(M.get('y10'), '%')} 的低利率，不是盈利改善"
        )

    if level["trend"] == "yellow" and ma60 is not None:
        cautions.append(f"广度分化（MA60 {fmt(ma60, '%', 1)}），别把「指数没跌」当成持仓没亏")
    if level["valuation"] == "yellow" and erp_pct is not None:
        cautions.append(f"赔率转薄（ERP {_pct_s(erp_pct)}），追高容错率下降")

    if cautions:
        detail += " ｜ ⚠ " + "；".join(cautions) + "。"

    if n_unknown:
        chips = list(chips) + [(f"{n_unknown} 项缺失", "red")]

    return {
        "level": level, "color": color, "title": title, "detail": detail,
        "chips": chips, "triggers": trig, "cautions": cautions,
        "n_unknown": n_unknown, "n_items": n_items, "items": _items,
        "miss_layers": miss_layers, "position": _pos,
    }


# =========================================================
# 5. 计算全部指标
# =========================================================
data = load_data()
snap = data["snap"]
idx, y10_df, mg = data["idx"], data["y10"], data["margin"]
SEC = data.get("sector") or {}

def div_state(v) -> str | None:
    """红利相对强度的三分档：|x| < band 只算噪声。

    实测 p25 = -1.70%、p75 = +1.79%，所以「红利跑赢 0.9%」并不构成
    「资金转向红利」的证据——上一版把这种情形写成「红利/银行承接」，
    是把噪声当信号了。
    """
    if v is None:
        return None
    band = TH["div20"]["band"]
    if v >= band:
        return "strong"
    if v <= -band:
        return "weak"
    return "flat"


def compute_metrics(idx: dict, y10_df, mg, snap: dict) -> dict:
    """把「指标构建」做成纯函数——**传入的 4 个对象决定 as-of 日期**。

    同一段代码既能算"今天"，也能算历史某一天：把 idx/y10/mg 切到那一天、
    snap 换成当天的快照文件即可。状态跃迁追踪就是靠它重建历史判级的，
    否则只能从今天开始攒历史，永远没有"上次变化是哪天"。
    """
    # --- 5.1 ERP（沪深300 / 中证1000）---
    erp_info = {}
    for key in ("hs300", "zz1000"):
        df = idx.get(key)
        if df is None or y10_df is None or df.empty or y10_df.empty:
            erp_info[key] = None
            continue
        j = pd.concat([df.set_index("date")[["close", "pe"]].astype(float),
                       y10_df.set_index("date")[["y10"]].astype(float)],
                      axis=1, sort=False).dropna(subset=["pe", "y10"])
        j = j[j["pe"] > 0].sort_index()
        if j.empty:
            erp_info[key] = None
            continue
        j["erp"] = 100 / j["pe"] - j["y10"]
        cur = j.iloc[-1]
        s3 = j["erp"].tail(750)                     # 近 3 年（约 750 个交易日）
        _y10_med = float(j["y10"].median())
        # ERP 高到底来自「PE 低」还是「利率低」？把利率换成中位数重算一遍就能拆开。
        # 这一项是下面那张图说明文字的核心——不拆开，就没法说清"便宜"是谁给的。
        _erp_at_med = float(100 / cur["pe"] - _y10_med)
        erp_info[key] = {
            "pe": float(cur["pe"]), "y10": float(cur["y10"]), "erp": float(cur["erp"]),
            "erp_pct": pct_rank(j["erp"], float(cur["erp"])),
            "erp_pct_3y": pct_rank(s3, float(cur["erp"])),
            "pe_pct": pct_rank(j["pe"], float(cur["pe"])),
            # 近 3 年 ERP 的 40 / 20 分位（bp），给缓冲表当动态阈值用
            "warn_bp": round(float(s3.quantile(0.40)) * 100, 0),
            "floor_bp": round(float(s3.quantile(0.20)) * 100, 0),
            "series": j["erp"], "series_pe": j["pe"], "as_of": j.index[-1].date(),
            # 利率归中位后的 ERP 及其分位：用来回答"如果利率回到常态，这个估值还便宜吗"
            "y10_med": _y10_med, "erp_at_med_y10": _erp_at_med,
            "erp_pct_at_med_y10": pct_rank(j["erp"], _erp_at_med),
            "pe_med": float(j["pe"].median()),
            "n": len(j),
        }

    y10_now = float(y10_df["y10"].iloc[-1]) if y10_df is not None and not y10_df.empty else None
    erp_h = erp_info.get("hs300")
    erp_s = erp_info.get("zz1000")

    # 展示用的 10Y 必须与 ERP 实际使用的那一天一致。
    # 否则会出现"卡片写 12-07 的利率、ERP 却是拿 12-04 的利率算的"——两个 as-of 混在一行里，
    # 这正是我在美股版里指出过的那个毛病。国债序列通常比指数 PE 早更新一天，很容易踩到。
    if erp_h:
        y10_shown = float(erp_h["y10"])
        y10_asof = erp_h["as_of"]
    else:
        y10_shown = y10_now
        y10_asof = y10_df["date"].iloc[-1].date() if y10_df is not None and not y10_df.empty else None

    erp_gap_bp = (round((erp_h["erp"] * 100) - erp_h["floor_bp"], 0) if erp_h else None)

    # --- 5.2 两融 ---
    mg_v = None
    if mg is not None and not mg.empty:
        mm = mg[mg["date"] >= "2015-01-01"].dropna(subset=["rzyezb"]).copy()
        if not mm.empty:
            mm["rz_5d"] = mm["rzjme"].rolling(5).sum() / 1e8
            cur = mm.iloc[-1]
            rz5_last = float(mm["rz_5d"].iloc[-1]) if pd.notna(mm["rz_5d"].iloc[-1]) else None
            mg_v = {
                "rzyezb": float(cur["rzyezb"]),
                "rzyezb_pct": pct_rank(mm["rzyezb"], float(cur["rzyezb"])),
                "rzye_yi": float(cur["rzye"]) / 1e8,
                "rzjme_yi": float(cur["rzjme"]) / 1e8,
                "rz_5d": rz5_last,
                "rz_5d_pct": pct_rank(mm["rz_5d"].dropna(), rz5_last) if rz5_last is not None else None,
                "series_ratio": mm.set_index("date")["rzyezb"],
                "as_of": cur["date"].date(),
                "n": len(mm),
            }

    # --- 5.3 涨跌停 ---
    lim = snap.get("limits") or {}
    zt, dt = lim.get("zt"), lim.get("dt")

    # --- 5.4 广度 ---
    br = snap.get("breadth") or {}
    ma20, ma60 = br.get("ma20_pct"), br.get("ma60_pct")

    # --- 5.5 大小盘 / 微盘相对强度（20 日）---
    def _rel20(small_key: str):
        if idx.get("hs300") is None or idx.get(small_key) is None:
            return None
        r = pd.concat([idx[small_key].set_index("date")["close"].astype(float).rename("small"),
                       idx["hs300"].set_index("date")["close"].astype(float).rename("big")],
                      axis=1, sort=False).dropna()
        if len(r) <= 25:
            return None
        rel = r["small"] / r["big"]
        ch = ((rel / rel.shift(20) - 1) * 100).dropna()
        return ch if not ch.empty else None


    style_series = _rel20("zz1000")
    style20 = float(style_series.iloc[-1]) if style_series is not None else None
    micro_series = _rel20("zz2000")
    micro20 = float(micro_series.iloc[-1]) if micro_series is not None else None
    # 红利相对沪深300：与规模因子正交（实测相关 0.03），用来区分「防御性抱团」与「无差别抛售」
    div_series = _rel20("div")
    div20 = float(div_series.iloc[-1]) if div_series is not None else None



    # --- 5.6 成交额强度（中证全指 = 全 A 5100+ 只）---
    alla = idx.get("all_a")
    amt_ratio = amt_series = amt_yi = amt_pct = idx20_chg = None
    if alla is not None and not alla.empty and "amount" in alla.columns:
        a = alla.set_index("date")["amount"].astype(float)
        a = a[a > 0]
        if not a.empty:
            amt_yi = float(a.iloc[-1])
            ratio = (a / a.rolling(20).mean()).dropna()
            if not ratio.empty:
                amt_series = ratio
                amt_ratio = float(ratio.iloc[-1])
                amt_pct = pct_rank(ratio, amt_ratio)
        c = alla.set_index("date")["close"].astype(float)
        if len(c) > 21:
            idx20_chg = float((c.iloc[-1] / c.iloc[-21] - 1) * 100)

    # --- 5.65 距一年高点：判断放量发生在什么位置 ---
    # 回测结论：放量在低位/中间（距高点 < -5%）之后 20 日 +5.25%/+5.81%，
    # 在高位（> -5%）只有 +0.32%、60 日 -1.56%。所以「放量」本身不能判方向，
    # 必须配上位置。用沪深300 而不是全A：全A 指数受新股纳入影响，高点会漂移。
    dd250 = None
    try:
        _px = idx["hs300"].set_index("date")["close"].astype(float)
        if len(_px) >= 60:
            dd250 = float((_px.iloc[-1] / _px.tail(250).max() - 1) * 100)
    except Exception:
        dd250 = None

    # --- 5.7 融资买入额 ÷ 全A成交额（流量温度计）---
    rz_buy = rz_buy_pct = rz_buy_asof = None
    if mg is not None and not mg.empty and "rzmre" in mg.columns and amt_yi is not None:
        jb = pd.concat([mg.set_index("date")["rzmre"].astype(float) / 1e8,
                        alla.set_index("date")["amount"].astype(float).rename("amt")],
                       axis=1, sort=False).dropna()
        jb = jb[(jb["amt"] > 0) & (jb.index >= "2016-01-01")]
        if not jb.empty:
            rs = jb["rzmre"] / jb["amt"] * 100
            rz_buy = float(rs.iloc[-1])
            rz_buy_asof = rs.index[-1].date()
            rz_buy_pct = pct_rank(rs, rz_buy)

    # --- 5.8 汇总成 decide() 的输入 ---
    M = {
        "rzyezb": mg_v["rzyezb"] if mg_v else None,
        "rzyezb_pct": mg_v["rzyezb_pct"] if mg_v else None,
        "rz_5d": mg_v["rz_5d"] if mg_v else None,
        "rz_buy": rz_buy, "rz_buy_pct": rz_buy_pct,
        "zt": zt, "dt": dt,
        "amt_ratio": amt_ratio, "amt_pct": amt_pct, "dd250": dd250,
        "erp": erp_h["erp"] if erp_h else None,
        "erp_pct": erp_h["erp_pct"] if erp_h else None,
        "erp_pct_3y": erp_h["erp_pct_3y"] if erp_h else None,
        "pe_pct": erp_h["pe_pct"] if erp_h else None,
        "erp_gap_bp": erp_gap_bp,
        "y10": y10_shown,
        "erp_s": erp_s,
        "ma20": ma20, "ma60": ma60,
        "style20": style20, "micro20": micro20, "div20": div20,
        "idx20_chg": idx20_chg,
    }

    return {
        "erp_h": erp_h, "erp_s": erp_s,
        "y10_shown": y10_shown, "y10_asof": y10_asof, "erp_gap_bp": erp_gap_bp,
        "mg_v": mg_v, "zt": zt, "dt": dt, "lim": lim, "br": br,
        "ma20": ma20, "ma60": ma60,
        "style20": style20, "micro20": micro20, "div20": div20,
        "amt_ratio": amt_ratio, "amt_series": amt_series, "amt_yi": amt_yi,
        "amt_pct": amt_pct, "dd250": dd250,
        "rz_buy": rz_buy, "rz_buy_pct": rz_buy_pct, "rz_buy_asof": rz_buy_asof,
        "M": M,
    }


_M = compute_metrics(idx, y10_df, mg, snap)
(erp_h, erp_s, y10_shown, y10_asof, erp_gap_bp,
 mg_v, zt, dt, lim, br, ma20, ma60, style20, micro20, div20,
 amt_ratio, amt_series, amt_yi, amt_pct, dd250,
 rz_buy, rz_buy_pct, rz_buy_asof, M) = (
    _M["erp_h"], _M["erp_s"], _M["y10_shown"], _M["y10_asof"], _M["erp_gap_bp"],
    _M["mg_v"], _M["zt"], _M["dt"], _M["lim"], _M["br"], _M["ma20"], _M["ma60"],
    _M["style20"], _M["micro20"], _M["div20"],
    _M["amt_ratio"], _M["amt_series"], _M["amt_yi"], _M["amt_pct"], _M["dd250"],
    _M["rz_buy"], _M["rz_buy_pct"], _M["rz_buy_asof"], _M["M"])

DEC = decide(M)
layers = {k: {"level": v} for k, v in DEC["level"].items()}
all_lv = list(DEC["level"].values())


# ---- 5.9 状态跃迁追踪：用 CSV 回溯重建每一期的判级 ----
# compute_metrics 是纯函数：把 idx/y10/mg 切到那一天、snap 换成当天的快照，就能算出那天的三层。
# 所以历史**不用从今天开始攒**：三层判级用到的指标里，除了「涨跌停家数」与「均线广度」，
# 其余（指数 PE/成交额、10Y、两融）全部来自 CSV，而 CSV 覆盖 2016 至今 2600+ 个交易日。
#
# 为什么不在页面里现算：单期 27ms × 2657 期 ≈ 74s，每次缓存过期都要白等一分多钟。
# 拆成「离线建归档 + 页面读归档」：build_state_hist.py（cn_hist.py）每天收盘后落盘
# cache/state_hist.json，页面只读 JSON，再现场重算最近几天（快照可能比归档新一天）。
HIST_JSON = D.CACHE / "state_hist.json"
HIST_LIVE_TAIL = 5          # 尾部几天一律现场重算：吃进最新的涨跌停家数 / 均线广度
HIST_LIVE_FALLBACK = 120    # 归档还没生成时的兜底窗口（约半年），别让页面白等 74s


def _hist_dates() -> list:
    """交易日轴 = CSV 交易日 ∪ 快照日期。

    必须取并集：快照可能比 CSV 新一天（Actions 先写快照、CSV 次日补齐；本地也常见
    「指数停在昨天、快照已是今天」）。只按 CSV 取会把最新一期漏掉，而那正是跃迁追踪最需要的。
    """
    ds = set()
    try:
        a = idx.get("all_a")
        if a is not None and not a.empty:
            ds |= {d.date().isoformat() for d in a["date"]}
    except Exception:
        pass
    try:
        for f in D.CACHE.glob("snap_*.json"):
            d = f.stem.replace("snap_", "")
            if len(d) == 8 and d.isdigit():
                ds.add(f"{d[:4]}-{d[4:6]}-{d[6:8]}")
    except Exception:
        pass
    return sorted(ds)


def _load_hist_artifact() -> dict:
    """{日期: 已算好的那一期}。缺失/损坏一律当空，退化成现场重算。"""
    try:
        obj = json.loads(HIST_JSON.read_text(encoding="utf-8"))
        return {e["date"]: e for e in (obj.get("entries") or []) if e.get("date")}
    except Exception:
        return {}


def _snap_obj(ds: str) -> dict:
    try:
        return json.loads((D.CACHE / f"snap_{ds.replace('-', '')}.json")
                          .read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(ttl=1800, show_spinner=False)
def build_state_history(sig: str) -> list:
    dates = _hist_dates()
    if not dates:
        return []
    base = _load_hist_artifact()
    if base:
        # 归档之后的日子一律现场重算，而不是固定只算最后 5 天：
        # Actions 某天失败、归档落后一周时，固定窗口会在历史里留个洞，
        # 而"上次跃迁是哪天"恰恰要靠这段连续区间。
        _end = max(base)
        _gap = sum(1 for d in dates if d > _end)
        tail = dates[-min(len(dates), max(HIST_LIVE_TAIL, _gap + HIST_LIVE_TAIL)):]
    else:
        tail = dates[-HIST_LIVE_FALLBACK:]
    out = [base[d] for d in dates[:-len(tail)] if d in base]
    for ds in tail:
        ts = pd.Timestamp(ds)
        try:
            mm = compute_metrics(
                {k: (v[v["date"] <= ts] if v is not None and not v.empty else v)
                 for k, v in idx.items()},
                y10_df[y10_df["date"] <= ts] if y10_df is not None else None,
                mg[mg["date"] <= ts] if mg is not None else None,
                _snap_obj(ds),
            )
            dv = decide(mm["M"])
        except Exception:
            continue
        out.append({"date": ds,
                    **{k: dv["level"].get(k) for k in ("leverage", "valuation", "trend")},
                    "items": dv.get("items") or {},
                    # 存原始数值：跌停家数 / 均线广度 没有免费历史序列，只能一期一期归档，
                    # 才谈得上它们的 5 日 / 20 日变化。
                    "vals": {"zt": mm.get("zt"), "dt": mm.get("dt"),
                             "ma20": mm.get("ma20"), "ma60": mm.get("ma60")}})
    return out


def hist_known_layers(hist: list, window: int = 60) -> list:
    """最近 window 期里「整段都有值」的层。

    趋势层只剩均线广度一项，而广度没有历史序列 —— 2016 年以来的回溯里它恒为 unknown。
    不把这件事显式说出来，就会写出「三层状态稳定」这种不成立的结论。
    """
    tail = hist[-window:]
    return [k for k in ("leverage", "valuation", "trend")
            if tail and all(h.get(k) not in (None, "unknown") for h in tail)]


# sig 里带版本号：函数体改了但文件 mtime 不变时，旧缓存会一直返回（踩过）。
# 除了快照，还要带上 CSV 与归档的 mtime —— 现在历史是从它们重建的，漏一个就会出现
# 「CSV 已更新、历史还是旧的」。
def _hist_sig_files():
    fs = [HIST_JSON] if HIST_JSON.exists() else []
    fs += sorted(D.CACHE.glob("snap_*.json"))[-60:]
    fs += [D.CACHE / f"idx_{k}.csv" for k in ("hs300", "zz1000", "all_a", "zz2000", "div")]
    fs += [D.CACHE / "cn10y.csv", D.CACHE / "margin.csv"]
    return [f for f in fs if f.exists()]


_HIST_SIG = "v3|" + "|".join(f"{f.name}:{f.stat().st_mtime_ns}" for f in _hist_sig_files())
STATE_HIST = build_state_history(_HIST_SIG)
HIST_KNOWN = hist_known_layers(STATE_HIST)
TRANS = detect_state_transitions(STATE_HIST, datetime.now(CN_TZ).date())

# ---- 5.95 每个判定项的 5 日 / 20 日变化 ----
# 有免费历史序列的（两融/ERP/成交额/风格）直接从序列算；
# 均线广度只有当日快照，靠 STATE_HIST 归档一期期长出来，不足时不显示。
# 跌停家数不显示变化量：它本身是「当日极值型」计数（一天从 4 家跳到 70 家很常见），
# 点对点差分的噪声远大于信息，加了只会让人误以为趋势在恶化/好转。
DELTAS = build_deltas(idx, mg, _M)
_v5 = _hist_val_delta(STATE_HIST, "ma60", 5)
_v20 = _hist_val_delta(STATE_HIST, "ma60", 20)
if _v5 is not None or _v20 is not None:
    DELTAS["ma20_60"] = {"d5": fmt_dir(_v5, "pp", 1, False, 0.05),
                         "d20": fmt_dir(_v20, "pp", 1, False, 0.05)}

# =========================================================
# 5b. 实时行情条
#     刻意只做「展示」，绝不参与 decide() 判级。
#     理由：判级依赖的是收盘口径的分位与阈值，若让盘中价格进去，一根阳线就能把
#     三层刷绿、一根阴线就能刷红，看板会从「状态机」退化成「分时图」。
# =========================================================
RT_CODES = {
    "hs300": "s_sh000300", "a500": "s_sh000510", "zz1000": "s_sh000852",
    # 科创50：用户要的「科创板点位」。用 000688 而不是科创100（000698）——
    # 50 只是科创板里市值最大的一批，和沪深300/中证1000 并列读不会失真；
    # 100 只是更小的一档，和微盘重复度高。腾讯的 s_ 简版同样支持（实测有值）。
    "star": "s_sh000688",
    "all_a": "s_sh000985", "div": "s_sh000922",
}
RT_NAMES = {"hs300": "沪深300", "a500": "中证A500", "zz1000": "中证1000",
            "star": "科创50", "all_a": "中证全指", "div": "中证红利"}


def parse_tencent_quote(text: str) -> dict:
    """解析腾讯 `v_s_sh000300="1~名称~代码~现价~涨跌额~涨跌幅~成交量~成交额~..."`。

    只用这一个源是因为实测它是唯一**一次请求就能覆盖**沪深300/中证A500/中证1000/
    科创50/中证全指/中证红利 的免费接口（新浪对 000985、000922 返回全 0；东财 push2 可用但
    中证2000 返回 null）。字段按 ~ 分割：1=名称 3=现价 4=涨跌额 5=涨跌幅 7=成交额(万元)。
    """
    out = {}
    for line in text.split(";"):
        line = line.strip()
        if not line or "=" not in line:
            continue
        key = line.split("=")[0].replace("v_", "").strip()
        raw = line.split('="', 1)[-1].rstrip('"')
        f = raw.split("~")
        if len(f) < 8 or not f[3]:
            continue
        try:
            out[key] = {
                "name": f[1], "last": float(f[3]), "chg": float(f[4]),
                "pct": float(f[5]), "amount_yi": float(f[7]) / 1e4,
            }
        except (ValueError, IndexError):
            continue
    return out


@st.cache_data(ttl=25, show_spinner=False)
def fetch_rt_quotes() -> dict:
    """拉一次实时报价。失败返回空 dict，绝不抛异常。"""
    try:
        import requests as _rq
        r = _rq.get("https://qt.gtimg.cn/q=" + ",".join(RT_CODES.values()),
                    headers={"User-Agent": "Mozilla/5.0",
                             "Referer": "https://finance.qq.com"}, timeout=8)
        if r.status_code == 200:
            return parse_tencent_quote(r.content.decode("gbk", errors="ignore"))
    except Exception:
        pass
    return {}


@st.cache_data(ttl=120, show_spinner=False)
def fetch_rt_limits() -> dict | None:
    """当日涨跌停家数（TTL 120s）。

    两个用途：① 校验今天是不是交易日（日期不等于今天 → 按休市隐藏整条）；
    ② 行情条里报家数。盘中也在展示，所以 TTL 给 120s 而不是 900s ——
    家数一分钟内变化不大，但 15 分钟就太旧了，跟 60s 的报价刷新对不上。
    """
    try:
        lp = D.fetch_limit_pools(back=1)
        if lp:
            return {"date": lp.get("date"), "zt": lp.get("zt"), "dt": lp.get("dt")}
    except Exception:
        pass
    return None


def in_session(now: datetime) -> bool:
    """A 股连续竞价时段：9:30–11:30、13:00–15:00（工作日）。"""
    if now.weekday() >= 5:
        return False
    hm = now.hour * 100 + now.minute
    return (930 <= hm <= 1130) or (1300 <= hm <= 1500)


def rt_bar_html(q: dict, mode: str, lp: dict | None, ts: str) -> str:
    """行情条的 HTML。mode = "live"（盘中）或 "close"（当日已收盘）。

    收盘后不再叫「实时」——那时拿到的就是官方收盘价，叫实时反而让人以为还会变。
    """
    items = ""
    for k in ("hs300", "a500", "zz1000", "star", "all_a", "div"):
        v = q.get(RT_CODES[k])
        if not v:
            continue
        cls = "up" if v["pct"] > 0 else ("down" if v["pct"] < 0 else "")
        items += (f'<span class="rt-item">{RT_NAMES[k]}'
                  f'<b>{v["last"]:,.2f}</b>'
                  f'<span class="{cls}">{v["pct"]:+.2f}%</span></span>')
    meta = []
    if q.get(RT_CODES["all_a"]):
        # 盘中是「当日累计」，拿它比 20 日**全天**均值的倍数必然偏低（半天量当然小），
        # 会误读成地量。所以盘中只报累计额，倍数交给收盘后的判级去算。
        _sfx = "（盘中累计）" if mode == "live" else ""
        meta.append(f'全A成交额 <b>{q[RT_CODES["all_a"]]["amount_yi"]:,.0f} 亿</b>{_sfx}')
    if lp and lp.get("zt") is not None:
        # 盘中家数还在变（跌停常被撬板，盘中数往往高于收盘数），所以盘中只报家数、
        # 不并列阈值，并明说"还在变"。2026-12-09 曾把盘中家数整条藏掉，12-28 加回来。
        _lsfx = "（盘中，还在变）" if mode == "live" else ""
        meta.append(f'涨停 <b>{lp["zt"]}</b> / 跌停 <b>{lp["dt"] if lp["dt"] is not None else "—"}</b>{_lsfx}')
    meta.append(ts)
    tag = "实时" if mode == "live" else "今日收盘"
    tail = "仅展示，判级仍用收盘口径" if mode == "live" else "已收盘，判级仍用快照口径"
    return (f'<div class="rt-bar {mode}"><span class="rt-tag">{tag}</span>{items}'
            f'<span class="rt-meta">{" · ".join(meta)} ｜ {tail}</span></div>')


def rt_state(now: datetime) -> tuple[str | None, dict, dict | None]:
    """此刻该用哪种行情口径 -> (mode, quotes, limits)，mode ∈ {"live","close",None}。

    2026-12 修订：
    1) 消除 15:01–15:04 与午休 11:31–12:59 的真空期：9:30 起即展示实时行情，
       15:01 起无缝切到「今日收盘」，不再出现三点刚过行情条整条消失的情况。
    2) 东财涨停池接口偶发抽风返回 None 时，不连带隐藏腾讯已拿到的指数收盘价；
       仅当涨停池明确返回非今日日期时，才按节假日休市兜底隐藏。
    """
    if now.weekday() >= 5:
        return None, {}, None
    hm = now.hour * 100 + now.minute
    if hm < 930:
        return None, {}, None

    q = fetch_rt_quotes()
    if not q:
        return None, {}, None
    lp = fetch_rt_limits()
    # 节假日兜底：涨停池给的日期不是今天，说明今天没开盘
    # （腾讯此时返回的是上一交易日的快照，当「实时」展示就是假的）。
    if lp and lp.get("date") and lp["date"] != now.strftime("%Y%m%d"):
        return None, {}, None

    if hm <= 1500:
        return "live", q, lp
    return "close", q, lp


_now_rt = datetime.now(CN_TZ)
_rt_mode, _rt_q, _rt_lp = rt_state(_now_rt)


def rt_poll_window(now: datetime) -> bool:
    """行情条自动轮询的时间窗：工作日 09:25–15:05。

    两端各留 5 分钟缓冲：开盘前 5 分钟开始轮询，9:30 一到就有数；收盘后多刷 5 分钟，
    拿到 15:00 的定盘价再停。窗口外**不发请求**——收盘后每分钟刷到的都是同一个收盘价，
    纯属浪费。
    """
    if now.weekday() >= 5:
        return False
    hm = now.hour * 100 + now.minute
    return 925 <= hm <= 1505


@st.fragment(run_every="60s")
def render_realtime() -> None:
    """顶部行情条：**交易时段每 60 秒自己刷一次**，收盘后不请求。

    2026-12-10 改：之前是「只在页面加载时拉一次」，结果是页面挂久了行情条静默过期，
    而顶栏时钟还在走 —— 看起来像"价格一直没变"，比两者都冻结更误导。现在按用户选择
    改成盘中 60 秒轮询（一天约 340 次 GET，每次只拿 6 个指数，接口很轻）。

    窗口外不请求，**沿用窗口内最后一次取到的那份**（存在 session_state 里）。
    绝不能退回模块级的 `_rt_mode/_rt_q`：那是页面加载那一刻的口径 —— 14:00 打开的
    页面，15:06 窗口一关就会从「今日收盘」倒回「实时」，价格停在 14:00、时钟还在跳、
    涨跌停也不见了（2026-12-28 用户报的就是这个）。
    """
    now = datetime.now(CN_TZ)
    if rt_poll_window(now):
        mode, q, lp = rt_state(now)
        ts = now.strftime("%H:%M:%S") if mode == "live" else now.strftime("%H:%M")
        if mode:
            st.session_state["_rt_last"] = (mode, q, lp, ts)
    else:
        cached = st.session_state.get("_rt_last")
        if cached is not None:
            mode, q, lp, ts = cached
        else:
            # 页面本来就是收盘后（或开盘前）打开的：模块级那一次就是最新的，
            # 时间戳用加载时刻，别用 now —— 否则数据冻结、时间还在走。
            mode, q, lp = _rt_mode, _rt_q, _rt_lp
            ts = _now_rt.strftime("%H:%M") if mode == "close" else _now_rt.strftime("%H:%M:%S")
    if not mode:
        return
    st.markdown(rt_bar_html(q, mode, lp, ts), unsafe_allow_html=True)


# =========================================================
# 6. 顶栏 + 新鲜度
# =========================================================
now_cn = datetime.now(CN_TZ)
_idx_ok = snap.get("index_ok") or {}
_src_ok = sum(1 for v in _idx_ok.values() if v)
_src_n = len(_idx_ok) or 1
_fetch_at = snap.get("fetched_at", "—")


def _prev_weekday(d: date) -> date:
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def expected_snapshot_date(now: datetime) -> date:
    """「此刻应该已经有哪天的快照」。

    调度是「外部定时器 21:45 全量（22:00 / 22:30 各重试一次）+ 次日 08:35 / 08:45 补跑」
    （2026-12 改，原来 19:20/21:10 两班已合并），
    所以分界线在 **21:45**：那之后才要求当天的快照，之前只要求上一工作日的。
    旧版写的是 20:00，会让 20:00–21:45 之间误以为"今天的快照该有了"。

    更早的时段（含周一早盘、整个周末）应当有的是上一工作日的快照。
    旧版用「快照年龄 > 30 小时」，于是每周日、每周一早盘必然挂一条黄色过期警告，
    而它其实一点问题都没有。节假日仍可能误报——文案里已注明。
    """
    t = now.date()
    hm = now.hour * 100 + now.minute
    if now.weekday() < 5 and hm >= 2145:
        return t
    return _prev_weekday(t)


def freshness(now: datetime, idx_asof: date | None, trade_days: set | None = None) -> dict:
    """数据新鲜度：判级用的指数 as-of 落后了没有、此刻该不该报。

    抽成纯函数是因为它直接决定"要不要在页面顶部挂警告 + 给手动拉取入口"，
    是最该被断言的行为，而它原来散在模块级的四五行里，测不到。

    三个关键判断：
    1) 基准是**指数 as-of**，不是快照抓取时刻 —— 判级吃的是指数收盘，
       快照只是容器（2026-12 之前快照还按运行日命名，两者能差一天）。
    2) **宽限期**：21:45 那次可能还在跑（外部定时器还有 22:00 / 22:30 两轮重试），
       次日的补跑也还没到。
       宽限期内落后 1 天属正常流程，不报警；只有两道都没兜住才 stale。
    3) **休市**：法定节假日是工作日但不开市，指数 as-of 会停在节前最后一个交易日，
       按"落后 N 个工作日"去报就会整个假期挂着红条。判据是「日历里没有今天」，
       且必须等到 19:30 之后才判 —— 中证 18:00 后才发当日数据，太早会把正常交易日
       误判成休市。休市不是故障，所以 stale / soft 都要让位。
    """
    if idx_asof is None:
        return {"lag_days": None, "grace": False, "stale": False,
                "soft": False, "holiday": False}
    lag = weekdays_between(idx_asof, expected_snapshot_date(now))
    hm = now.hour * 100 + now.minute
    grace = (hm >= 2145) or (hm < 845)
    holiday = bool(trade_days and now.weekday() < 5 and hm >= 1930
                   and now.date() not in trade_days and lag >= 1)
    return {"lag_days": lag, "grace": grace, "holiday": holiday,
            "stale": lag >= 1 and not grace and not holiday,
            "soft": lag >= 1 and grace and not holiday}


def weekdays_between(a: date, b: date) -> int:
    """(a, b] 之间的工作日数（不含 a，含 b）。"""
    n, d = 0, a
    while d < b:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n += 1
    return n


try:
    _snap_dt = datetime.strptime(_fetch_at, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
    _snap_age_h = (now_cn - _snap_dt).total_seconds() / 3600
    _snap_day = _snap_dt.date()
except Exception:
    _snap_age_h, _snap_day = None, None

# 指数数据的 as-of：抓取日期天天变，指数 as-of 才是"这批行情走到哪一天"。
# 新鲜度、口径一致性、两融滞后三处都以它为准。
_idx_asof = max((df["date"].iloc[-1].date() for df in idx.values()
                 if df is not None and not df.empty), default=None)

# 落后判定用**指数 as-of**，不用快照抓取时刻。
# 判级真正吃的是指数收盘，快照只是容器；而且 2026-12-10 之前快照按运行日命名，
# 抓取时刻和里面的数据日能差一天（12-09 08:02 抓的那份装的是 12-08 的数据）。
# 用 as-of 判断"数据更没更新到最近交易日"，才和用户看到的数字对得上。
# 交易日历：六个宽基里出现过的日期。只用于"今天到底开没开市"，不参与判级。
_trade_days = set()
for _df in idx.values():
    try:
        if _df is not None and not _df.empty:
            _trade_days |= set(_df["date"].dt.date)
    except Exception:
        continue

_FRESH = freshness(now_cn, _idx_asof, _trade_days)
_lag_days = _FRESH["lag_days"]
_hm_now = now_cn.hour * 100 + now_cn.minute
_stale = _FRESH["stale"]
_lag_soft = _FRESH["soft"]

# 快照内部口径不一致：涨跌停池取的是"今天"，而指数/成交额要等中证 18:00 后才更新。
# 2026-12-08 10:56 那次手动触发就是典型（涨停 60 家是盘中数、指数还是 12-07）。
# 判据用**两个 as-of 谁更新**，而不是"抓取时刻是否在盘中"——15:05 抓的时候
# 涨跌停已经是收盘数，说"盘中数"就是错的，但"两者不是同一天"依然成立。
_lim_asof = None
try:
    _ld = str((snap.get("limits") or {}).get("date") or "")
    if len(_ld) == 8:
        _lim_asof = date(int(_ld[:4]), int(_ld[4:6]), int(_ld[6:8]))
except Exception:
    _lim_asof = None
_asof_gap = bool(_lim_asof and _idx_asof and _lim_asof > _idx_asof)
_intraday = False
try:
    _intraday = (_snap_dt.weekday() < 5
                 and (9, 30) <= (_snap_dt.hour, _snap_dt.minute) < (15, 0))
except Exception:
    _intraday = False

# 两融是 T+1 口径里最后落地的一项，页面上必须说清"杠杆层用的是哪天的数"。
# 口径用**交易日**差，不用日历天：周五→周一差 1 个交易日、日历上却是 3 天，
# 写「晚 3 天」会被读成"丢了三天数据"（2026-12-14 用户就是这么问的）。
_mg_asof = mg_v["as_of"] if mg_v else None
_mg_lag = (weekdays_between(_mg_asof, _idx_asof) if (_idx_asof and _mg_asof) else None)

def _admin_password() -> str:
    try:
        return str(st.secrets.get("ADMIN_PASSWORD", "") or "")
    except Exception:
        return ""


def pull_latest(key_suffix: str) -> None:
    """密码 + 按钮 + 现场抓取。侧边栏与正文横幅共用一份，避免两处逻辑漂移。

    为什么要密码：这是公开页面，任何访客都能触发一次 5 分钟的全量抓取，
    不设门槛等于给 Streamlit Cloud 的免费额度开了个后门。
    """
    exp = _admin_password()
    if not exp:
        st.caption("未配置 ADMIN_PASSWORD，页面内无法拉取；数据由 GitHub Actions 每日更新。")
        return
    pw = st.text_input("管理员密码", type="password", key=f"_adm_pw_{key_suffix}")
    if st.button("立即拉取最新数据（约 3–5 分钟）", key=f"_pull_{key_suffix}",
                 width="stretch"):
        if pw != exp:
            st.error("密码不对")
            return
        st.cache_data.clear()
        with st.spinner("正在抓取…请勿关闭页面"):
            load_data(force_refresh=True)
        st.success("已更新，正在刷新页面…")
        st.rerun()


def render_pull_entry(tag: str) -> None:
    """落后时的补救入口：有密码就现场抓，没有就指到 Actions 手动触发。

    原来无论有没有密码都摆一个「手动拉取一次」的展开器，点开却说「未配置
    ADMIN_PASSWORD，页面内无法拉取」—— 等于给了一个假按钮（2026-12-11 用户截图指出）。
    没配置密码时应该直接给一条能走的路，而不是先给希望再拒绝。
    """
    if not _admin_password():
        st.markdown(
            '<div class="lag-note" style="margin-top:4px;">快照由外部定时器（21:45 / 22:00 / 22:30）'
            '与 GitHub Actions 双重触发；两路都没成时这里会一直挂着。要立刻补，去 '
            '<b>Actions → Daily CN snapshot → Run workflow</b>（mode 留 auto），'
            '或本地跑 <code>python tools/dispatch_snapshot.py</code>；'
            '补某一天用 <code>python refresh_snapshot.py --asof YYYY-MM-DD</code>。</div>',
            unsafe_allow_html=True,
        )
        return
    with st.expander("数据没更新？手动拉取一次（约 3–5 分钟）", expanded=False):
        st.caption("补跑是次日 08:35 / 08:45 那两次；如果它也失败了（GitHub 定时任务会延迟数小时），"
                   "这里可以现场抓一次。抓到的快照按数据日命名，不会污染历史。")
        pull_latest(tag)


# ---- 侧边栏：数据来源与刷新（默认收起，不干扰访客）----
with st.sidebar:
    st.markdown("#### 数据")
    st.caption(f"快照时间 `{_fetch_at}`")
    if _snap_age_h is not None:
        st.caption(f"距今约 {_snap_age_h:.1f} 小时")
    if _lag_days is not None:
        st.caption(f"落后应到快照 {_lag_days} 个工作日" if _lag_days else "已是最新工作日快照")
    st.caption("指数 中证｜利率 中债｜杠杆 东财｜行情 新浪")
    pull_latest("side")

@st.fragment(run_every="30s")
def render_term_top(idx_asof, src_ok: int, src_n: int) -> None:
    """顶栏。**只重跑这一块**，每 30 秒刷新一次时间，不动下面的判级与图表。

    为什么用 fragment 而不是 JS 注入：项目里没有 CDN、没有客户端脚本，
    `<script>` 在 st.markdown 里根本不会执行；用 components.html 又要跨 iframe 改父页面
    DOM，脆且难测。fragment 是原生能力，代价只是一次极轻的重跑。

    为什么是 30 秒而不是 1 秒：只显示到分钟，秒针没有信息量；而 60 秒会让分钟数
    最多晚一整分钟才翻，30 秒把误差压到半分钟以内。

    「快照时刻」**故意不放在这里**：那是脚本跑的时刻，不是数据的时刻。
    用户要看的是「判级用的是哪一天的收盘」，所以这里给 as-of；精确的抓取时刻
    留在侧边栏和过期告警里（那两处才是它真正有用的地方）。
    """
    now = datetime.now(CN_TZ)
    _asof = f"{idx_asof:%m-%d} 收盘" if idx_asof else "—"
    st.markdown(
        f'<div class="term-top">'
        f'<div><div class="term-title">A 股状态与杠杆情绪看板</div>'
        f'<div class="term-sub">杠杆与情绪 · 估值与赔率 · 趋势与宽度 ｜ 政策与交割日历独立</div></div>'
        f'<div class="clocks">'
        f'<div class="clock"><b>CST</b>{now.strftime("%m-%d %H:%M")}</div>'
        f'<div class="clock"><b>判级</b>{_asof}</div>'
        f'<div class="clock"><b>指数源</b>{src_ok}/{src_n}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


render_term_top(_idx_asof, _src_ok, _src_n)

render_realtime()

# --- 数据新鲜度：按「应到快照的工作日」判断，不再用固定的 30 小时 ---
if _FRESH["holiday"]:
    # 休市不是故障：显示上一交易日的数据，并明确说明今天不开市，不要用"数据没更新"吓人。
    st.markdown(
        f'<div class="lag-note">今日休市（日历里没有今天的交易数据）· 判级仍用 '
        f'<b>{_idx_asof}</b> 收盘，也就是上一交易日 · 这不是数据缺失</div>',
        unsafe_allow_html=True,
    )
    render_pull_entry("hol")
elif _stale:
    _lim_note = (f"涨跌停取 {lim.get('date')}（{lim.get('stale_days', 0)} 天前）"
                 if lim.get("date") else "涨跌停数据缺失")
    _want = expected_snapshot_date(now_cn)
    st.markdown(
        f'<div class="stale-bar">⚠ 数据没更新到最近交易日：判级仍用 '
        f'<b>{_idx_asof}</b> 收盘，应到 <b>{_want}</b> 但没拿到（落后 {_lag_days} 个工作日）'
        f' · 最近一次快照 {_fetch_at} · {_lim_note} · '
        f'快照由外部定时器（工作日 21:45 / 22:00 / 22:30）与 GitHub Actions 双重触发；'
        f'若今天是法定节假日，19:30 之后这条会改成「今日休市」的说明</div>',
        unsafe_allow_html=True,
    )
    # 侧边栏默认收起，藏在里面的按钮等于没有 —— 落后时把入口摆到正文里。
    render_pull_entry("main")
elif _lag_soft:
    _soft = ("今晚 21:45 的全量任务可能还在跑（外部定时器还有 22:00 / 22:30 两轮重试）"
             if _hm_now >= 2145 else
             "次日 08:35 / 08:45 的补跑还没到；若它也失败，这里会变成可手动拉取的提示")
    st.markdown(
        f'<div class="lag-note">当前展示 <b>{_fetch_at}</b> 的收盘数据（{_idx_asof} 口径）'
        f' · {_soft} · 若今日休市则属正常</div>',
        unsafe_allow_html=True,
    )

if _mg_lag is not None and _mg_lag >= 1:
    st.markdown(
        f'<div class="lag-note">两融数据 as-of <b>{_mg_asof}</b>（比指数晚 {_mg_lag} 个交易日）——'
        f'两融是 T 日盘后才更新到东财，实测当晚 22:55 / 23:48 都还没出（12-11、12-14 两次），'
        f'通常次日清晨才落地；所以 21:45 那份快照的杠杆层先用最近一个已发布的交易日，'
        f'次日早晨的补跑会自动把当日两融补齐</div>',
        unsafe_allow_html=True,
    )


def action_tag_label(now: datetime, idx_asof: date | None, rt_mode: str | None) -> str:
    """按时段与快照日期动态标明纪律适用窗口，避免盘后/晚间语义错位。"""
    if idx_asof is not None and idx_asof >= now.date():
        return "明日纪律（今收定调）"
    if rt_mode == "close":
        return "昨日纪律（待今收快照）"
    if now.weekday() >= 5:
        return "下交易日纪律（上收定调）"
    return "今日纪律（昨收定调）"


_act_tag = action_tag_label(now_cn, _idx_asof, _rt_mode)

# --- 行动条：由 decide() 统一生成，文案与触发源严格对应 ---
st.markdown(
    f'<div class="action-bar" style="--act:{DEC["color"]};">'
    f'<div class="act-left"><span class="act-tag">{_act_tag}</span>'
    f'<span class="act-title">{DEC["title"]}</span></div>'
    f'<div class="act-chips">'
    + "".join(f'<span class="chip {c}">{t}</span>' for t, c in DEC["chips"]) +
    f'</div></div>',
    unsafe_allow_html=True,
)
st.markdown(f'<div class="note" style="margin:-2px 0 10px 4px;">{DEC["detail"]}</div>',
            unsafe_allow_html=True)

# 口径说明挂在行动条下面：它解释的是「判级为什么用的不是今天」，
# 放在实时行情条下面会被读成在解释那条行情（用户 2026-12-10 明确指出）。
if _rt_mode == "close":
    # 当日收盘价已经有了，就别说「口径不一致」这种吓人的话，直接讲清楚哪块更新了。
    # 涨跌停必须单独写它的 as-of：它是快照里的数，跟着 21:45 那次跑，不是跟着行情走。
    # 原来这里一句「行情与涨跌停已更新至今天收盘」，在快照还没到那天时是假话。
    _lim_txt = (f'、涨跌停 {_lim_asof.strftime("%m-%d")}' if _lim_asof else "")
    st.markdown(
        f'<div class="lag-note"><b>判级仍用 {_idx_asof} 收盘</b> —— 行情已到 '
        f'{_now_rt.strftime("%m-%d")} 收盘{_lim_txt}，但中证滚动 PE（ERP）与两融要等 18:00 后、'
        f'广度要等个股日线落盘，齐了由 21:45 的 Actions 统一进快照；'
        f'所以上面这条纪律按 <b>{_idx_asof}</b> 收盘定调</div>',
        unsafe_allow_html=True,
    )
elif _asof_gap:
    # 原来是 ⚠ 红色告警条（措辞是「口径不一致」）。降级成一行中性说明，原因有二：
    #   1) 这条只会在「盘中手动抓取」或「中证 18:00 后仍没更新」时出现，正常读者基本看不到；
    #   2) 「口径不一致」这种措辞会让人以为页面坏了，而事实只是两份数据的时间不同步。
    # 现在改成把两个 as-of 平铺说清，读者自己判断影响 —— 这比喊一句警告有用。
    #
    # 2026-12-10 用户把这句读成「12-09 12:05 抓的」—— 因为只写了时分、没写日期。
    # 快照时刻必须带**完整日期**，否则和左边的指数日期并排时，人会自动把两者串起来。
    _extra = (f"，生成时 A 股正在交易（涨停家数还会变）" if _intraday else "")
    st.markdown(
        f'<div class="lag-note"><b>判级仍用 {_idx_asof} 收盘</b> —— 涨跌停取 <b>{_lim_asof}</b>、'
        f'指数与成交额取 <b>{_idx_asof}</b>；这份快照是 <b>{_snap_dt.strftime("%m-%d %H:%M")}</b>'
        f'生成的{_extra}。中证指数 18:00 后才更新当日收盘，所以盘中的快照只能拿到前一天的指数</div>',
        unsafe_allow_html=True,
    )


# ---- 状态跃迁追踪条：只高亮「发生变化」的信号，解决常亮灯疲劳 ----
if TRANS["status"] in ("latest", "past"):
    _ls = TRANS["last"]
    _tr_dir = _ls["dir"]
    _tr_col = "#ef4444" if _tr_dir == "worse" else ("#10b981" if _tr_dir == "better" else "#f59e0b")
    _tag_cls = "hot" if _tr_dir == "worse" else ("good" if _tr_dir == "better" else "warn")
    _l_txt = " · ".join(c["txt"] for c in _ls["layer_changes"])
    _i_txt = "、".join(c["txt"] for c in _ls["item_changes"][:4])
    _body = (_l_txt + (f"（细项：{_i_txt}）" if _i_txt else "")) if _l_txt else f"细项变动：{_i_txt}"
    _days = (f"{_ls['days_ago']} 天前" if _ls["days_ago"] is not None else _ls["date"])
    _held = _ls.get("held")
    _held_txt = f'已持续 {_held} 个交易日 · ' if _held else ""
    if TRANS["status"] == "latest":
        st.markdown(
            f'<div class="trans-bar jump" style="--tr-color:{_tr_col};">'
            f'<div><span class="trans-tag {_tag_cls}">⚡ 最新一期状态跃迁</span><b>{_body}</b></div>'
            f'<span class="trans-meta">{_ls["date"]}（{_days}）· {_held_txt}'
            f'历史 {TRANS["history_len"]} 期</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="trans-bar" style="--tr-color:#64748b;">'
            f'<div><span class="trans-tag">状态跃迁追踪</span>上次变化：<b>{_days}</b>'
            f'（{_ls["date"]} · {_body}）｜ 此后各期无新跃迁</div>'
            f'<span class="trans-meta">{_held_txt}历史 {TRANS["history_len"]} 期</span></div>',
            unsafe_allow_html=True,
        )
elif TRANS["status"] == "stable":
    _ls = TRANS["last"]
    # 回溯出来的历史里趋势层是 unknown（均线广度没有历史序列），
    # 这时说「三层状态稳定」是假话，必须点明只有哪两层在比对。
    if len(HIST_KNOWN) == 3:
        _stable_txt = "三层状态保持稳定"
        _stable_sub = "（按既定策略执行）"
    else:
        _miss = "、".join(LAYER_META[k]["cn"] for k in
                         ("leverage", "valuation", "trend") if k not in HIST_KNOWN)
        _stable_txt = f'{"、".join(LAYER_META[k]["cn"] for k in HIST_KNOWN) or "各层"}保持稳定'
        _stable_sub = (f'（{_miss}层缺历史序列，回溯期为 unknown：'
                       f'趋势层只剩均线广度，涨跌停家数同理）')
    st.markdown(
        f'<div class="trans-bar" style="--tr-color:#3b82f6;">'
        f'<div><span class="trans-tag">状态跃迁追踪</span>'
        f'近 {TRANS["history_len"]} 期{_stable_txt}，无持续跃迁{_stable_sub}</div>'
        f'<span class="trans-meta">{_ls["since"]} ~ {_ls["latest"]}</span></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="trans-bar" style="--tr-color:#475569;">'
        '<div><span class="trans-tag">状态跃迁追踪</span>'
        '已启用 · 至少需要两期数据才能比对，等下一个交易日 Actions 写入后开始追踪</div>'
        '<span class="trans-meta">0 期</span></div>',
        unsafe_allow_html=True,
    )


# =========================================================
# 7. 三层状态卡
# =========================================================
def render_layer(key: str) -> str:
    meta = LAYER_META[key]
    lv = layers[key]["level"]
    items = []

    if key == "leverage":
        if mg_v:
            items.append(("rzyezb", "两融余额占比", fmt(mg_v["rzyezb"], "%"),
                          f"{fmt(mg_v['rzye_yi'], ' 亿', 0)} · {_pct_s(mg_v['rzyezb_pct'])}（2015 起）"
                          f" · as-of {str(mg_v['as_of'])[5:]}",
                          grade_high_bad(mg_v["rzyezb"], "rzyezb")))
            _d = "加杠杆追高" if (mg_v["rz_5d"] or 0) >= 0 else "去杠杆 / 强平"
            items.append(("rz5d", "两融净买入",
                          fmt(mg_v["rz_5d"], " 亿", 0, True),
                          f"5 日累计 · {_d} · 当日 {fmt(mg_v['rzjme_yi'], ' 亿', 0, True)}",
                          grade_rz5d(mg_v["rz_5d"])))
        else:
            items.append(("rzyezb", "两融余额占比", "—", "数据缺失", "unknown"))
            items.append(("rz5d", "两融净买入", "—", "数据缺失", "unknown"))
        items.append(("rz_buy", "融资买入占比", fmt(rz_buy, "%"),
                      (f"融资买入额 ÷ 全A成交额 · {_pct_s(rz_buy_pct)}"
                       + (f" · as-of {str(rz_buy_asof)[5:]}" if rz_buy_asof else "")),
                      grade_high_bad(rz_buy, "rz_buy")))
        items.append(("dt", "涨停 / 跌停", f"{zt if zt is not None else '—'} / {dt if dt is not None else '—'}",
                      f"涨停≥{TH['zt']['hot']} 亢奋 · 跌停≥{TH['dt']['crit']} 恐慌",
                      grade_high_bad(dt, "dt")))
    elif key == "valuation":
        if erp_h:
            items.append(("erp", "沪深300 ERP", fmt(erp_h["erp"], "%", 2, True),
                          f"PE {fmt(erp_h['pe'])} · 10Y {fmt(erp_h['y10'], '%')} · "
                          f"ERP {_pct_s(erp_h['erp_pct'])}（3年 {_pct_s(erp_h['erp_pct_3y'])}）",
                          worst_of(grade_low_bad(erp_h["erp_pct"], "erp_pct"),
                                   grade_low_bad(erp_h["erp_pct_3y"], "erp_pct_3y"))))
            items.append(("pe", "沪深300 PE 分位", _pct_s(erp_h["pe_pct"]),
                          f"PE {fmt(erp_h['pe'])} · 与 ERP 分位背离 "
                          f"{fmt((erp_h['erp_pct'] or 0) - (erp_h['pe_pct'] or 0), '', 0, True)} 个分位",
                          grade_high_bad(erp_h["pe_pct"], "pe_pct")))
        else:
            items.append(("erp", "沪深300 ERP", "—", "数据缺失", "unknown"))
            items.append(("pe", "沪深300 PE 分位", "—", "数据缺失", "unknown"))
        if erp_s:
            items.append(("erp_s", "中证1000 ERP", fmt(erp_s["erp"], "%", 2, True),
                          f"PE {fmt(erp_s['pe'])}（{_pct_s(erp_s['pe_pct'])}）· "
                          f"ERP {_pct_s(erp_s['erp_pct'])}（3年 {_pct_s(erp_s['erp_pct_3y'])}）",
                          worst_of(grade_low_bad(erp_s["erp_pct"], "erp_pct"),
                                   grade_low_bad(erp_s["erp_pct_3y"], "erp_pct_3y"))))
        else:
            items.append(("erp_s", "中证1000 ERP", "—", "数据缺失", "unknown"))
    else:
        # 趋势层只有广度参与判级。风格指标（大小盘/微盘相对）是均值回复的，
        # 拿它判「趋势」方向天然相反，已降级为页脚读数。
        items.append(("ma20_60", "均线广度",
                      f"{fmt(ma20, '%', 1)} / {fmt(ma60, '%', 1)}",
                      f"MA20 / MA60 · 样本 {br.get('valid60', '—')} 只 · as-of {br.get('as_of', '—')}",
                      worst_of(grade_low_bad(ma20, "ma20"), grade_low_bad(ma60, "ma60"))))

    rows = ""
    for _k, name, val, note, ilv in items:
        tip = TIP.get(name)
        tip_html = (f'<span class="tip"><span class="tip-i">?</span>'
                    f'<span class="tip-b"><b>{tip[0]}</b><br><span class="k">{tip[1]}</span></span></span>'
                    if tip else "")
        # 5 日 / 20 日变化：一律收盘口径，且**数据缺失时不显示**——
        # 否则会出现「两融余额占比 数据缺失，但变化量 ↑+0.05pp」这种自相矛盾。
        # 标签写「较 N 日前」而不是「Δ5d」：后者容易被读成「相较 5 日均线」，
        # 实际是**点对点差分**（第 N 个交易日前的值 → 今天），跟均线无关。
        _dd = DELTAS.get(_k) or {}
        _dline = ""
        if ilv != "unknown" and (_dd.get("d5") or _dd.get("d20")):
            _dtxt = join_deltas(_dd.get("d5", ""), _dd.get("d20", ""),
                                "较 5 日前", "较 20 日前")
            if _dtxt:
                _dline = f'<div class="li-delta">{_dtxt}</div>'
        # 均线广度没有免费历史序列，只能靠每日快照归档一期期长出来。
        # 归档不足时明说「还差几期」，而不是让这行莫名其妙地空着。
        elif ilv != "unknown" and _k == "ma20_60":
            _have = len([h for h in STATE_HIST
                         if (h.get("vals") or {}).get("ma60") is not None])
            _need = 6 - _have          # 6 期才够算 5 日变化（21 期才够 20 日）
            if _need > 0:
                note = note + f' · <span class="lb">变化量需 {_need} 期归档</span>'
        rows += (f'<div class="li"><div class="li-top">'
                 f'<span class="li-name"><span class="led led-{ilv}"></span>{name}{tip_html}</span>'
                 f'<span class="li-val">{val}</span></div>'
                 f'<div class="li-note">{note}</div>{_dline}</div>')

    # ---- 页脚读数：不进红黄绿，只做展示 ----
    # 三处都有一条共同理由：它们的「方向」经不起回测检验，进判级会给出反向指令。
    foot = ""
    _FOOT_CSS = ('padding-left:0;margin-top:9px;border-top:1px solid rgba(148,163,184,.08);'
                 'padding-top:7px;')

    if key == "leverage":
        # 成交额：放量后 20 日 +3.14%（20 次事件 15 次为正），地量后 60 日 +5.22%，
        # 都高于全样本。所以它只能描述「情绪温度」，不能判方向。
        _astate = ("高位放量" if (amt_ratio is not None and amt_ratio >= TH["amt_ratio"]["crit"]
                                  and dd250 is not None and dd250 >= -5)
                   else ("放量" if (amt_ratio is not None and amt_ratio >= TH["amt_ratio"]["crit"])
                         else ("地量" if (amt_ratio is not None and amt_ratio <= TH["amt_dry"]["crit"])
                               else "正常")))
        _ac = {"高位放量": "#f59e0b", "放量": "#94a3b8",
               "地量": "#10b981", "正常": "#94a3b8"}[_astate]
        foot = (f'<div class="li-note" style="{_FOOT_CSS}">'
                f'成交额强度 <b style="color:{_ac};">{fmt(amt_ratio, "x")}</b> · {_astate}'
                f' · 全A {fmt(amt_yi, " 亿", 0)} · {_pct_s(amt_pct)}'
                + (f' · 距一年高点 {fmt(dd250, "%", 1, True)}' if dd250 is not None else "")
                + ' <span class="lb">｜情绪读数，不判红黄绿</span></div>')

    elif key == "trend":
        # 风格 + 红利：两个都是均值回复/结果型指标，一并放在页脚。
        _ds = div_state(div20)
        _dtxt = fmt(div20, "%", 2, True)
        _dlabel = {"strong": "红利占优（防御）", "weak": "红利跑输（进攻）",
                   "flat": "噪声带内"}.get(_ds, "数据缺失")
        _dc = {"strong": "#f59e0b", "weak": "#10b981", "flat": "#94a3b8"}.get(_ds, "#64748b")
        _weak = ((style20 is not None and style20 <= TH["style20"]["crit"])
                 or (micro20 is not None and micro20 <= TH["micro20"]["lo_crit"]))
        _crowd = micro20 is not None and micro20 >= TH["micro20"]["hi_warn"]
        _slabel = ("微盘拥挤" if _crowd else
                   ("小盘极端弱·均值回复区" if _weak else "风格读数"))
        _sc = "#f59e0b" if (_crowd or _weak) else "#94a3b8"
        foot = (f'<div class="li-note" style="{_FOOT_CSS}">'
                f'小盘 <b style="color:{_sc};">{fmt(style20, "%", 2, True)}</b>'
                f' · 微盘 <b style="color:{_sc};">{fmt(micro20, "%", 2, True)}</b>'
                f' · {_slabel}<br>'
                f'红利相对沪深300（20日）<b style="color:{_dc};">{_dtxt}</b> · {_dlabel}'
                f' <span class="lb">｜风格读数，不判红黄绿'
                f'（红利 ±{TH["div20"]["band"]:.1f}% 内只算噪声）</span></div>')

    return (f'<div class="layer-card" style="--acc:{meta["accent"]};">'
            f'<div class="lay-name">{meta["cn"]}</div>'
            f'<div class="lay-verdict" style="color:{LEVEL_HEX[lv]};">{meta["labels"][lv]}</div>'
            f'<div class="lay-sub">{meta["q"]}</div>'
            f'<div class="lay-items">{rows}</div>{foot}</div>')


st.markdown(
    '<div class="layer-grid">'
    + "".join(render_layer(k) for k in ("leverage", "valuation", "trend"))
    + '</div>',
    unsafe_allow_html=True,
)
_n_items = DEC["n_items"]
_n_unk_items = DEC["n_unknown"]
st.markdown(
    f'<div class="note" style="margin:0 0 8px 4px;">'
    f'判定项 <b style="color:#e2e8f0;">{_n_items - _n_unk_items}/{_n_items}</b>'
    + (f' · 置灰 <b style="color:#94a3b8;">{_n_unk_items}</b> 项' if _n_unk_items else ' · 全部有效')
    + ' · 三层不设综合分：A 股「杠杆热」与「估值便宜」经常同时成立，平均掉就看不见风险</div>',
    unsafe_allow_html=True,
)


# =========================================================
# 8. 政策与交割日历（替代美股版的 Polymarket 停摆赔率）
# =========================================================
def _third_friday(y: int, m: int) -> date:
    d = date(y, m, 1)
    fridays = [d + timedelta(days=i) for i in range(31)
               if (d + timedelta(days=i)).month == m and (d + timedelta(days=i)).weekday() == 4]
    return fridays[2]


def upcoming_events(today: date) -> list[dict]:
    """A 股真正会扰动盘面的日历：交割、LPR、政策会议、数据发布。"""
    ev = []
    y, m = today.year, today.month
    for k in range(4):
        yy, mm = (y + (m - 1 + k) // 12), (m - 1 + k) % 12 + 1
        d = _third_friday(yy, mm)
        if d >= today:
            ev.append({"name": "期指交割", "date": d, "tier": "A"})
        lpr = date(yy, mm, 20)
        if lpr >= today:
            ev.append({"name": "LPR 报价", "date": lpr, "tier": "B"})
        pmi = (date(yy, mm + 1, 1) - timedelta(days=1)) if mm < 12 else date(yy, 12, 31)
        if pmi >= today:
            ev.append({"name": "PMI", "date": pmi, "tier": "B"})
        cpi = date(yy, mm, 9)
        if cpi >= today:
            ev.append({"name": "CPI/PPI", "date": cpi, "tier": "B"})
        if mm in (4, 7, 10, 12):
            pol = date(yy, mm, 25)
            if pol >= today:
                ev.append({"name": "政治局会议", "date": pol, "tier": "A"})
    for yy in (today.year, today.year + 1):
        for mm, dd, nm, tr in ((3, 5, "两会", "A"), (12, 15, "中央经济工作会议", "A")):
            d = date(yy, mm, dd)
            if d >= today and d <= today + timedelta(days=200):
                ev.append({"name": nm, "date": d, "tier": tr})
    ev.sort(key=lambda x: x["date"])
    out, seen = [], set()
    for e in ev:
        if e["name"] in seen and (e["date"] - today).days > 120:
            continue
        seen.add(e["name"])
        out.append({**e, "days": (e["date"] - today).days})
        if len(out) >= 6:
            break
    return out


_evs = upcoming_events(now_cn.date())
_ev_html = "".join(
    f'<span class="ev {"soon" if e["days"] <= 3 else ("near" if e["days"] <= 7 else "")}">'
    f'{e["name"]} {e["days"]}d</span>' for e in _evs)
st.markdown(
    f'<div class="ev-rail">{_ev_html}'
    f'<span class="ev" style="border-color:rgba(148,163,184,.18);color:#64748b;">'
    f'交割日与政策会议是 A 股短线波动的真实来源</span></div>',
    unsafe_allow_html=True,
)


# =========================================================
# 9. KPI 行
# =========================================================
def idx_last(key: str):
    df = idx.get(key)
    if df is None or df.empty:
        return None, None, None
    c = float(df["close"].iloc[-1])
    prev = float(df["close"].iloc[-2]) if len(df) >= 2 else None
    chg = (c / prev - 1) * 100 if prev else None
    return c, chg, df["date"].iloc[-1].date()


hs_c, hs_chg, hs_d = idx_last("hs300")
zz_c, zz_chg, zz_d = idx_last("zz1000")

# 当日已收盘时，指数点位与涨跌幅用**当日收盘**覆盖快照里的上一交易日收盘。
# 只覆盖这两个纯展示项，不碰成交额/广度/PE：
#   成交额牵动 decide() 判级、卡片数值与缓冲表三处，单独改一处会立刻口径打架；
#   而指数点位只出现在 KPI 一格，改了零副作用，且它是用户一眼就觉得「滞后」的那格。
_hs_sub = f"as-of {hs_d}" if hs_d else ""
_zz_sub = "小盘代表"
if _rt_mode == "live":
    # 盘中这两格仍是**昨收**（判级口径），必须显式说明，否则它和顶部行情条的
    # 实时点位并排就是两个数——用户只会读成「看板自己都算不清」。
    _hs_sub = f"昨收 {hs_d} · 实时见顶部" if hs_d else "实时见顶部"
    _zz_sub = "小盘代表 · 实时见顶部"
if _rt_mode == "close":
    _q_hs = _rt_q.get(RT_CODES["hs300"])
    _q_zz = _rt_q.get(RT_CODES["zz1000"])
    if _q_hs:
        hs_c, hs_chg = _q_hs["last"], _q_hs["pct"]
        _hs_sub = f"as-of {_now_rt.strftime('%m-%d')} 收盘"
    if _q_zz:
        zz_c, zz_chg = _q_zz["last"], _q_zz["pct"]
        _zz_sub = f"小盘代表 · as-of {_now_rt.strftime('%m-%d')} 收盘"

kpi = []
kpi.append(("沪深300", f"{hs_c:,.0f}" if hs_c else "—", hs_chg, _hs_sub))
kpi.append(("中证1000", f"{zz_c:,.0f}" if zz_c else "—", zz_chg, _zz_sub))
kpi.append(("10Y 国债", f"{y10_shown:.2f}%" if y10_shown is not None else "—", None,
            (f"as-of {y10_asof}" if y10_asof else "")
            + (" · 历史极低区" if y10_shown is not None and y10_shown < 2.0 else "")))
kpi.append(("两融占流通市值", fmt(mg_v["rzyezb"], "%") if mg_v else "—", None,
            (f"{_pct_s(mg_v['rzyezb_pct'])}" if mg_v else "数据缺失")
            + (f" · as-of {str(_mg_asof)[5:]}" if _mg_asof else "")))
kpi.append(("融资买入占比", fmt(rz_buy, "%"), None,
            f"{_pct_s(rz_buy_pct)} · 情绪流量" if rz_buy is not None else "数据缺失"))
_lim_date = (snap.get("limits") or {}).get("date") or ""
_lim_sub = (f"as-of {_lim_date[4:6]}-{_lim_date[6:8]}" if len(_lim_date) == 8 else "日期未知")
kpi.append(("涨停 / 跌停", f"{zt}/{dt}" if zt is not None else "—", None, _lim_sub))
kpi.append(("全A成交额", f"{amt_yi:,.0f} 亿" if amt_yi is not None else "—", None,
            (f"{fmt(amt_ratio, 'x')} 20日均值 · {_pct_s(amt_pct)}"
             # 收盘后指数已换成当日、成交额仍是快照，两者并排会被看成矛盾，所以标 as-of
             + (f" · as-of {_idx_asof}" if _rt_mode == "close" else "")
             if amt_ratio is not None else "数据缺失")))
kpi.append(("沪深300 ERP", fmt(erp_h["erp"], "%", 2, True) if erp_h else "—", None,
            f"{_pct_s(erp_h['erp_pct'])} · PE {_pct_s(erp_h['pe_pct'])}" if erp_h else ""))

_kpi_html = ""
for lbl, val, chg, sub in kpi:
    if chg is None:
        sub_html = f'<div class="kpi-sub">{sub}</div>'
    else:
        cls = "up" if chg > 0 else ("down" if chg < 0 else "")
        arrow = "▲" if chg > 0 else ("▼" if chg < 0 else "—")
        sub_html = f'<div class="kpi-sub"><span class="{cls}">{arrow} {chg:+.2f}%</span> · {sub}</div>'
    _kpi_html += (f'<div class="kpi"><div class="kpi-lbl">{lbl}</div>'
                  f'<div class="kpi-val">{val}</div>{sub_html}</div>')
st.markdown(f'<div class="kpi-grid">{_kpi_html}</div>', unsafe_allow_html=True)


# =========================================================
# 10. 距阈值缓冲表（A 股关键位）
# =========================================================
buf_rows = []


def add_row(name, cur, target, gap_txt, urg, meaning, tone):
    buf_rows.append({"name": name, "cur": cur, "target": target, "gap": gap_txt,
                     "urg": urg, "meaning": meaning, "tone": tone})


def tone_of(u: float) -> str:
    if u >= 1.0:
        return "b-crit"
    if u >= 0.55:
        return "b-tight"
    return "b-wide"


if mg_v:
    w, c = TH["rzyezb"]["warn"], TH["rzyezb"]["crit"]
    gap = c - mg_v["rzyezb"]
    add_row("两融占比 → 过热线", fmt(mg_v["rzyezb"], "%"), fmt(c, "%"),
            fmt(gap, " pp", 2, True), 1 - gap / (c - w),
            "推到这里融资盘极易被强平放大回撤", tone_of(1 - gap / (c - w)))

if rz_buy is not None:
    w, c = TH["rz_buy"]["warn"], TH["rz_buy"]["crit"]
    gap = c - rz_buy
    add_row("融资买入占比 → 过热", fmt(rz_buy, "%"), fmt(c, "%"),
            fmt(gap, " pp", 2, True), 1 - gap / (c - w),
            "短线情绪到这条线，之后多为缩量回踩", tone_of(1 - gap / (c - w)))

if dt is not None:
    c = TH["dt"]["crit"]
    gap = c - dt
    add_row("跌停家数 → 恐慌线", fmt(dt, "", 0), fmt(c, "", 0), fmt(gap, " 家", 0, True),
            1 - gap / c, "超过这条线通常还有二次探底", tone_of(1 - gap / c))

if erp_h and erp_gap_bp is not None:
    # 阈值改成「近 3 年 ERP 的 20 分位」，不再是写死的 0 bp / 80 bp
    w_bp, c_bp = erp_h["warn_bp"], erp_h["floor_bp"]
    erp_bp = erp_h["erp"] * 100
    add_row("ERP → 3年20分位", fmt(erp_bp, " bp", 0, True), fmt(c_bp, " bp", 0),
            fmt(erp_gap_bp, " bp", 0, True),
            1 - (erp_bp - c_bp) / (w_bp - c_bp) if w_bp > c_bp else 0.0,
            "跌破就是近三年最贵的 20% 时段，赔率红线", 
            tone_of(1 - (erp_bp - c_bp) / (w_bp - c_bp) if w_bp > c_bp else 0.0))

if ma60 is not None:
    w, c = TH["ma60"]["warn"], TH["ma60"]["crit"]
    gap = ma60 - c
    add_row("MA60 广度 → 趋势线", fmt(ma60, "%", 1), fmt(c, "%", 0), fmt(gap, " pp", 1, True),
            1 - gap / (w - c), "跌破这条线，趋势型资金会系统性减仓", tone_of(1 - gap / (w - c)))

if amt_ratio is not None:
    w, c = TH["amt_ratio"]["warn"], TH["amt_ratio"]["crit"]
    gap = c - amt_ratio
    add_row("全A成交额 → 过热线", fmt(amt_ratio, "x"), fmt(c, "x"), fmt(gap, "x", 2, True),
            1 - gap / (c - w), "放量到这条线多为情绪高潮", tone_of(1 - gap / (c - w)))

if amt_ratio is not None:
    w, c = TH["amt_dry"]["warn"], TH["amt_dry"]["crit"]
    gap = amt_ratio - c
    add_row("全A成交额 → 地量线", fmt(amt_ratio, "x"), fmt(c, "x"), fmt(gap, "x", 2, True),
            1 - gap / (w - c), "缩到这里 3–5 日内多半选方向", tone_of(1 - gap / (w - c)))

buf_rows.sort(key=lambda r: -r["urg"])
_top, _rest = buf_rows[:3], buf_rows[3:]


def _rows_html(rows):
    return "".join(
        f'<tr><td>{r["name"]}</td><td class="mono">{r["cur"]}</td>'
        f'<td class="mono">{r["target"]}</td>'
        f'<td class="mono {r["tone"]}" style="text-align:right;">{r["gap"]}</td>'
        f'<td style="color:#94a3b8;font-size:.70rem;">{r["meaning"]}</td></tr>' for r in rows)


st.markdown(
    '<div class="buf-wrap"><div class="buf-title">'
    '距下一档阈值的缓冲 —— 按紧迫度排序，比红绿灯更适合定挂单和减仓计划</div>'
    '<table class="buf"><thead><tr><th>关键位</th><th>当前</th><th>阈值</th>'
    '<th style="text-align:right;">缓冲</th><th>含义</th></tr></thead>'
    f'<tbody>{_rows_html(_top)}</tbody></table>'
    + (f'<details class="more"><summary>查看全部 {len(buf_rows)} 项阈值缓冲 ▾</summary>'
       f'<table class="buf"><tbody>{_rows_html(_rest)}</tbody></table></details>'
       if _rest else "")
    + '</div>',
    unsafe_allow_html=True,
)


# =========================================================
# 10b. 板块结构（中证一级行业）——只观察，不判级
# =========================================================
# 为什么不并进三层：行业相对强度和大小盘/微盘是同一个毛病 —— 均值回复。
# 20 日最强的行业，后 20 日往往跑输；拿它判方向会给出反向指令。
# 所以这块只回答两个它答得准的问题：钱在往哪去、哪里挤了（拥挤度那列才有信号）。
SEC_ROWS, SEC_META = sector_table(SEC, idx, SEC_CODES)

if SEC_ROWS:
    _sec_asof = max((df["date"].iloc[-1].date() for df in SEC.values()
                     if df is not None and not df.empty), default=None)
    _hot = [r for r in SEC_ROWS if (r["share_pct"] or 0) >= 95]
    _lead = max(SEC_ROWS, key=lambda r: r["rel20"] if r["rel20"] is not None else -1e9)
    _lag = min(SEC_ROWS, key=lambda r: r["rel20"] if r["rel20"] is not None else 1e9)
    _t3, _t3p = SEC_META.get("top3"), SEC_META.get("top3_pct")

    _conc = ""
    if _t3 is not None and _t3p is not None:
        _conc = (f'前 3 行业合计成交额 <b>{_t3:.1f}%</b>（近一年 {_t3p:.0f} 分位）'
                 + ("，资金集中度偏高" if _t3p >= 85 else "，集中度正常"))

    st.markdown(
        '<div class="buf-wrap"><div class="buf-title">'
        f'板块结构 · 中证一级行业（10 个，中证800 行业指数） · as-of {_sec_asof} '
        '｜ 只描述结构，不给买卖结论</div>'
        '<table class="buf"><thead><tr>'
        '<th>行业</th><th style="text-align:right">份额</th>'
        '<th style="text-align:right">分位</th>'
        '<th style="text-align:right">20日</th><th style="text-align:right">60日</th>'
        '<th style="text-align:right">PE分位</th><th style="text-align:right">距高点</th>'
        '</tr></thead>'
        f'<tbody>{sector_rows_html(SEC_ROWS, SECTOR_TIPS)}</tbody></table>'
        + (f'<div class="note" style="margin:6px 0 0 2px;">{_conc}</div>' if _conc else "")
        + '<div class="note" style="margin:4px 0 0 2px;color:#94a3b8;">'
          '<b>信息技术 ≠ 通信服务</b>：前者「造」——半导体、电子、软件；'
          '后者「连」——光模块与通信设备、三大运营商、传媒。'
          '<b>光模块（中际旭创、新易盛）算通信服务，不算信息技术</b>，这是最容易看错的一处。'
          '把鼠标停在行业名上（手机上点一下）有定义气泡。'
          '</div>'
        + '</div>',
        unsafe_allow_html=True,
    )

    _hot_txt = ("；".join(f"{r['name']} {r['share']:.1f}%（{r['share_pct']:.0f} 分位）"
                          for r in sorted(_hot, key=lambda r: -(r["share_pct"] or 0))[:3])
                if _hot else "没有行业处在近一年最挤的 5% 以内")
    st.caption(
        f"**钱在往哪去**：20 日相对沪深300 最强 {_lead['name']} "
        f"{_lead['rel20']:+.1f}%、最弱 {_lag['name']} {_lag['rel20']:+.1f}%。"
        f"**哪里挤了**：{_hot_txt}。"
        "**怎么读**：份额分位是「该行业成交额份额在自己近一年里的位置」，"
        "≥95 表示资金明显向它集中；相对强度只用来确认方向，**别当买入信号**——"
        "行业相对强弱和大小盘一样是均值回复的，追最强的那两个往往买在阶段顶。"
    )


# =========================================================
# 11. 图表
# =========================================================
# 四张图共用同一个 X 轴区间，才能横向对照（成交额高峰 / 两融陡升 / ERP 低点是否同时出现）。
# 区间由顶部分段控件统一控制。换算用**交易日个数**而不是自然日：
# 按自然日算"近一月"遇到春节/国庆会被截成两三个交易日，区间就失真了。
# 注意：**分位线与阈值仍按 2016 起全历史算**，这里只截显示区间——
# 否则窗口一变，ERP 的 20 分位线会从 3.71% 悄悄漂走，和卡片上的"全历史分位"口径打架。
RANGE_OPTS = {"近一周": 5, "近一月": 21, "近三月": 63, "近半年": 126, "近一年": 250}
_pick = st.segmented_control("时间区间（同步四张图）", list(RANGE_OPTS),
                             default="近半年") or "近半年"

_td = (pd.DatetimeIndex(sorted(set(idx["hs300"]["date"])))
       if idx.get("hs300") is not None and not idx["hs300"].empty else None)
if _td is None or len(_td) == 0:
    _x_lo = _x_hi = None
else:
    _x_hi = _td.max()
    _x_lo = _td[max(0, len(_td) - RANGE_OPTS[_pick])]

_COMMON = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94a3b8", size=11),
    margin=dict(l=8, r=8, t=34, b=8),
    legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
)
_GRID = dict(gridcolor="rgba(148,163,184,.10)", zeroline=False)
_LAYOUT = dict(**_COMMON, height=290, xaxis=_GRID, yaxis=_GRID)
_CFG = {"displayModeBar": False}


def _clip(sr):
    """只截显示区间。分位线/阈值必须用**全序列**算，否则窗口一变参照线就漂移。"""
    if sr is None or len(sr) == 0 or _x_lo is None:
        return sr
    return sr[sr.index >= _x_lo]


def _fix_axis(fig):
    if _x_lo is not None and _x_hi is not None:
        fig.update_xaxes(range=[_x_lo, _x_hi])
    return fig


if _x_lo is not None:
    st.caption(f"当前区间 **{_pick}**（{_x_lo:%Y-%m-%d} ~ {_x_hi:%Y-%m-%d}，"
               f"{RANGE_OPTS[_pick]} 个交易日）· 按 ①→④ 顺序读")

st.markdown('<div style="height:2px"></div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

# ---- 1. 成交额强度：先确认「有没有钱」 ----
with c1:
    if amt_series is not None and not amt_series.empty:
        _a = _clip(amt_series)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=_a.index, y=_a.values, mode="lines", name="成交额/20日均值",
                                 line=dict(color="#a78bfa", width=1.4)))
        fig.add_hline(y=TH["amt_ratio"]["crit"], line=dict(color="#ef4444", width=1, dash="dash"))
        fig.add_hline(y=TH["amt_dry"]["crit"], line=dict(color="#10b981", width=1, dash="dot"))
        fig.update_layout(title=dict(text="① 全A成交额强度（中证全指 ÷ 20 日均值）",
                                     font=dict(size=12, color="#e2e8f0")), **_LAYOUT)
        fig.update_yaxes(ticksuffix="x")
        st.plotly_chart(_fix_axis(fig), width="stretch", config=_CFG)
        _amt_head = (f"当前 {fmt(amt_ratio, 'x')}（{_pct_s(amt_pct)}，成交额 {amt_yi:,.0f} 亿）。"
                     if amt_yi is not None
                     else f"当前 {fmt(amt_ratio, 'x')}（{_pct_s(amt_pct)}）。")
        st.caption(_amt_head
                   + f"**看什么**：红虚线 {TH['amt_ratio']['crit']:.2f}x 以上是情绪高潮、"
                   f"绿点线 {TH['amt_dry']['crit']:.2f}x 以下是地量，中间全是存量博弈——"
                   "没有增量资金，指数级别的行情推不动。用全 A 而不是沪深300："
                   "国家队护盘扫 ETF 会把沪深300 顶到 2x，那是见底不是过热。")
    else:
        st.info("全A成交额数据不足（中证全指行情缺失）。")

# ---- 2. 风格走势：再看「钱去哪了」 ----
with c2:
    if idx.get("hs300") is not None and idx.get("zz1000") is not None:
        _h = idx["hs300"].set_index("date")["close"].astype(float)
        _z = idx["zz1000"].set_index("date")["close"].astype(float)
        _cols = {"hs300": _h, "zz1000": _z}
        if idx.get("zz2000") is not None:
            _cols["zz2000"] = idx["zz2000"].set_index("date")["close"].astype(float)
        _j = pd.concat(_cols, axis=1, sort=True).dropna()
        _j = _clip(_j)
        if _j is not None and not _j.empty:
            _norm = _j / _j.iloc[0] * 100
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=_norm.index, y=_norm["hs300"], name="沪深300",
                                     line=dict(color="#60a5fa", width=1.5)))
            fig.add_trace(go.Scatter(x=_norm.index, y=_norm["zz1000"], name="中证1000",
                                     line=dict(color="#f59e0b", width=1.5)))
            if "zz2000" in _norm.columns:
                fig.add_trace(go.Scatter(x=_norm.index, y=_norm["zz2000"], name="中证2000（微盘）",
                                         line=dict(color="#a78bfa", width=1.2, dash="dot")))
            fig.update_layout(title=dict(text="② 大小盘 / 微盘走势（区间起点归一 100）",
                                         font=dict(size=12, color="#e2e8f0")), **_LAYOUT)
            st.plotly_chart(_fix_axis(fig), width="stretch", config=_CFG)
            st.caption(f"20 日：小盘 {fmt(style20, '%', 1, True)}、微盘 {fmt(micro20, '%', 1, True)}。"
                       "**看什么**：只看三条线有没有张开、谁在下面——分叉=风格在切换，"
                       "收敛=同涨同跌。小盘与微盘同时跑输时，「指数没跌」不代表持仓没亏；"
                       "微盘单独塌陷往往是流动性危机的先行信号。起点归一 100 会让"
                       "「最近涨得多」看着像「一直强」，所以别读绝对高度，读张口方向。")
    else:
        st.info("大小盘指数缺失，无法画风格走势。")

c3, c4 = st.columns(2)

# ---- 3. 两融：再看「杠杆在加还是在撤」 ----
with c3:
    if mg_v and not mg_v["series_ratio"].empty:
        _sr = _clip(mg_v["series_ratio"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=_sr.index, y=_sr.values, mode="lines", name="两融占流通市值",
                                 line=dict(color="#f59e0b", width=1.6)))
        fig.add_hline(y=TH["rzyezb"]["warn"], line=dict(color="#f59e0b", width=0.9, dash="dot"))
        fig.update_layout(title=dict(text="③ 融资余额 ÷ 流通市值（存量杠杆）",
                                     font=dict(size=12, color="#e2e8f0")), **_LAYOUT)
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(_fix_axis(fig), width="stretch", config=_CFG)
        _mg_head = (f"存量占比 {fmt(mg_v['rzyezb'], '%')}（{_pct_s(mg_v['rzyezb_pct'])}）；"
                    if mg_v else "")
        st.caption(_mg_head
                   + f"流量温度计 融资买入占比 {fmt(rz_buy, '%')}（{_pct_s(rz_buy_pct)}，"
                     f"{TH['rz_buy']['warn']:.1f}/{TH['rz_buy']['crit']:.1f} 为偏高/过热）。"
                     "**看什么**：看斜率不看高度——连续陡升=情绪升温，缓降=去杠杆。"
                     f"橙点线 {TH['rzyezb']['warn']:.2f}%（p90）是当下可比的偏高线。"
                     "存量占比很钝，想知道「今天有没有人在加杠杆」请看融资买入占比。")
    else:
        st.info("两融数据不足。")

# ---- 4. ERP：最后看「这个价值不值」 ----
with c4:
    if erp_h and not erp_h["series"].empty:
        _e_all = erp_h["series"]
        q20 = float(_e_all.quantile(0.2))          # 全历史 20 分位，不随显示窗口变化
        _e = _clip(_e_all)
        _pe = _clip(erp_h["series_pe"])
        # 上下两行、各自独立纵轴，共用 x 轴。之前"左轴 ERP + 右轴 PE"叠在一张图上，
        # PE 线（13.1 倍）和 ERP 20 分位线（3.71%）像素上几乎同高，会被读成
        # "PE 正好落在橙线上"——纯属两套刻度的巧合，所以拆成两行。
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            vertical_spacing=0.10, row_heights=[0.62, 0.38])
        fig.add_trace(go.Scatter(x=_e.index, y=_e.values, mode="lines", name="ERP（上行，%）",
                                 line=dict(color="#60a5fa", width=1.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=_pe.index, y=_pe.values, mode="lines", name="PE（下行，倍）",
                                 line=dict(color="#94a3b8", width=1.2)), row=2, col=1)
        fig.add_hline(y=q20, line=dict(color="#f59e0b", width=0.8, dash="dot"), row=1, col=1)
        fig.update_layout(**{**_COMMON, "height": 330,
                             "title": dict(text=f"④ 沪深300 ERP 与 PE（10Y 国债 {y10_shown:.2f}%）",
                                           font=dict(size=12, color="#e2e8f0"))})
        fig.update_xaxes(**_GRID)
        fig.update_yaxes(**_GRID, ticksuffix="%", row=1, col=1)
        fig.update_yaxes(**_GRID, ticksuffix="x", row=2, col=1)
        st.plotly_chart(_fix_axis(fig), width="stretch", config=_CFG)
        _rate_gap = erp_h["erp"] - erp_h["erp_at_med_y10"]
        st.caption(
            f"当前 ERP {erp_h['erp']:+.2f}%（全历史 {_pct_s(erp_h['erp_pct'])}、"
            f"近 3 年 {_pct_s(erp_h['erp_pct_3y'])}）；PE {erp_h['pe']:.2f} 倍"
            f"（{_pct_s(erp_h['pe_pct'])}，中位 {erp_h['pe_med']:.2f}）。"
            "**看什么**：蓝线往下走 = 相对债券变贵，即赔率变差——它说的是"
            "「新钱买股票不如买债券划算」，**不是卖出信号**，也不等于看空。"
            f"橙点线 = ERP 全历史 20 分位 {q20:.2f}%（2016 起算，不随窗口变）——"
            "跌破它意味着赔率进入历史上最贵的 1/5。"
            f"**为什么高 ERP 不算真便宜**：这 {erp_h['erp']:.2f} 个点里有 {_rate_gap:.2f} 个点"
            f"是 10Y {y10_shown:.2f}% 低于中位 {erp_h['y10_med']:.2f}% 给的；"
            f"若利率回到中位、PE 不变，ERP 只有 {erp_h['erp_at_med_y10']:+.2f}%"
            f"（约 {_pct_s(erp_h['erp_pct_at_med_y10'])}）。"
            f"**上下两行各有纵轴，别横向比高低**：橙点线换算成 PE 是 "
            f"{100 / (q20 + y10_shown):.1f} 倍（PE = 100 ÷ (ERP + 10Y)），"
            f"已高于 2016 年以来 PE 最高 19.09——利率越低这条线对应的 PE 越高，"
            "所以它在低利率环境里几乎不可能被触发。下行 PE 才是判断贵贱的主指标；"
            "ERP 只回答相对债券划不划算。只有 ERP 高分位 **且** PE 低分位，才是真便宜。")
    else:
        st.info("ERP 数据不足（指数 PE 或国债收益率缺失）。")


# =========================================================
# 12. 页脚
# =========================================================
_asof_idx = hs_d or "—"
st.markdown(
    f'<div class="note" style="margin-top:14px;padding-top:10px;'
    f'border-top:1px solid rgba(148,163,184,.14);">'
    f'数据：中证指数官网（沪深300 / 中证1000 / 中证全指 / 中证2000 行情+滚动 PE）· '
    f'中债估值中心（10Y 国债）· 东方财富（两融余额 / 融资买入额 / 涨跌停池）· '
    f'新浪财经（全 A 列表 / 个股日线）<br>'
    f'指数 as-of <b style="color:#cbd5e1;">{_asof_idx}</b> · '
    f'广度 as-of <b style="color:#cbd5e1;">{br.get("as_of", "—")}</b> · '
    f'两融 as-of <b style="color:#cbd5e1;">{_mg_asof or "—"}</b> · '
    f'快照 {_fetch_at}<br>'
    f'阈值按 2016 年以来实测分位标定（两融 2015 起，成交额/融资买入占比用中证全指口径）。'
    f'本页为状态仪表盘，不构成投资建议。</div>',
    unsafe_allow_html=True,
)
