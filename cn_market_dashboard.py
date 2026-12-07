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
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cn_data as D

BASE = Path(__file__).resolve().parent
CACHE = BASE / "cache"
CN_TZ = ZoneInfo("Asia/Shanghai")
CONFIG_FILE = BASE / "cn_config.json"

st.set_page_config(page_title="A 股状态与杠杆情绪看板", page_icon="🇨🇳",
                   layout="wide", initial_sidebar_state="collapsed")

# =========================================================
# 1. 阈值真源
#    标定依据：本地实测分位（2016-01 起，两融用 2015 起）
#      ERP      p10 +3.08 / p25 +4.03 / p50 +5.08 / p75 +5.71 / p90 +6.28
#      两融占比  p50 2.29 / p75 2.41 / p90 2.70 / p99 4.01（max 4.70，2015 牛市）
#      两融净买5d p5 -434 / p50 +16 / p95 +560（亿元）
#      成交额比  p10 0.76 / p50 0.97 / p90 1.31 / p99 1.78
#      大小盘20d p10 -5.79% / p50 -0.35% / p90 +5.84%
# =========================================================
TH = {
    # ---- L1 杠杆与情绪 ----
    "rzyezb":      {"warn": 2.70,  "crit": 3.20},   # 融资余额/流通市值 %（p90 / 近 p99）
    "rzjme5":      {"warn": 560.0, "crit": 900.0},  # 融资净买入 5 日累计 亿元
    "zt":          {"hot": 100,    "warm": 60},     # 涨停家数（情绪极值）
    "dt":          {"warn": 30,    "crit": 60},     # 跌停家数（恐慌）
    # ---- L2 估值与赔率 ----
    "erp_pct":     {"warn": 35.0,  "crit": 20.0},   # 分位，越低越贵
    "erp_buffer":  {"warn": 150.0, "crit": 80.0},   # ERP 归零前 10Y 可上行 bp
    # ---- L3 趋势与宽度 ----
    "ma20":        {"warn": 55.0,  "crit": 40.0},   # 站上 MA20 占比 %
    "ma60":        {"warn": 50.0,  "crit": 35.0},
    "style20":     {"warn": -6.0,  "crit": -10.0},  # 小盘相对大盘 20 日变化 %
    "amt_ratio":   {"warn": 1.50,  "crit": 1.85},   # 成交额 / 20 日均值
}

LAYER_META = {
    "leverage": {
        "cn": "杠杆与情绪", "q": "杠杆加没加到危险位置", "accent": "#f59e0b",
        "labels": {"green": "杠杆温和", "yellow": "杠杆偏热", "red": "杠杆过热 / 踩踏",
                   "unknown": "数据不足"},
    },
    "valuation": {
        "cn": "估值与赔率", "q": "值不值得买、能不能加杠杆", "accent": "#3b82f6",
        "labels": {"green": "赔率偏厚", "yellow": "赔率中性", "red": "赔率偏薄",
                   "unknown": "数据不足"},
    },
    "trend": {
        "cn": "趋势与宽度", "q": "顺势还是逆向", "accent": "#10b981",
        "labels": {"green": "趋势健康", "yellow": "结构分化", "red": "趋势转弱",
                   "unknown": "数据不足"},
    },
}

LEVEL_RANK = {"green": 3, "yellow": 2, "red": 1}
LEVEL_HEX = {"green": "#10b981", "yellow": "#f59e0b", "red": "#ef4444", "unknown": "#64748b"}

# 指标悬停释义（阈值全部从 TH 取，不另写数字）
TIP = {
    "两融余额占比": ("融资余额 ÷ 流通市值",
                 f"场内杠杆的绝对水位。&lt;{TH['rzyezb']['warn']:.1f}% 温和；"
                 f"≥{TH['rzyezb']['crit']:.1f}% 接近历史极值（2015 峰值 4.70%），踩踏风险高"),
    "两融净买入": ("5 日累计融资净买入（亿元）",
               f">+{TH['rzjme5']['warn']:.0f} 亿属加速流入；连续大额流入后常伴短期见顶"),
    "涨停 / 跌停": ("当日涨停与跌停家数",
                f"涨停 ≥{TH['zt']['hot']} 家＝情绪亢奋（也常是短期顶）；"
                f"跌停 ≥{TH['dt']['crit']} 家＝流动性恐慌，别接飞刀"),
    "沪深300 ERP": ("盈利收益率 − 10Y 国债",
                 f"分位 &lt;{TH['erp_pct']['crit']:.0f}% 视为赔率偏薄、禁止加杠杆；"
                 ">50 分位才谈得上便宜。注意 A 股 ERP 常年高于美股"),
    "中证1000 ERP": ("小盘盈利收益率 − 10Y 国债",
                  "小盘估值弹性大。PE 分位低但 ERP 分位高，说明是利率塌下来的便宜，不是盈利变好"),
    "10Y 利率缓冲": ("ERP 归零前 10Y 还能上行多少 bp",
                 f"&lt;{TH['erp_buffer']['crit']:.0f}bp 说明长端一上行，股票相对债券就没吸引力了"),
    "均线广度": ("站上 MA20 / MA60 的成分股占比",
             f"MA60 跌破 {TH['ma60']['crit']:.0f}% 是趋势破坏；"
             "A 股换手高、周期短，20/60 比 50/200 更灵敏"),
    "大小盘相对": ("中证1000 ÷ 沪深300 的 20 日变化",
              "&lt;-6% 说明资金在撤离小盘、抱团大盘；极端值往往是风格切换的起点而非终点"),
    "成交额强度": ("成交额 ÷ 20 日均值",
              f">1.5x 属放量；>1.85x 且涨停多＝情绪高潮，注意兑现"),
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

.kpi-grid { display:grid; grid-template-columns:repeat(6,1fr); gap:9px; margin:12px 0; }
@media (max-width:1180px) { .kpi-grid { grid-template-columns:repeat(3,1fr); } }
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
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. 数据加载
# =========================================================
def _read_csv(name: str) -> pd.DataFrame | None:
    p = CACHE / f"{name}.csv"
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p, parse_dates=["date"])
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
    idx = {k: _read_csv(f"idx_{k}") for k in ("hs300", "zz500", "zz1000")}
    return {
        "snap": snap,
        "idx": idx,
        "y10": _read_csv("cn10y"),
        "margin": _read_csv("margin"),
        "lst": _read_csv("all_list"),
    }


def grade_high_bad(v, key: str) -> str:
    """越高越差（杠杆占比、跌停数、成交额过热）。"""
    if v is None:
        return "unknown"
    w, c = TH[key]["warn"], TH[key]["crit"]
    if v >= c:
        return "red"
    if v >= w:
        return "yellow"
    return "green"


def grade_low_bad(v, key: str) -> str:
    """越低越差（ERP 分位、广度、缓冲）。"""
    if v is None:
        return "unknown"
    w, c = TH[key]["warn"], TH[key]["crit"]
    if v <= c:
        return "red"
    if v <= w:
        return "yellow"
    return "green"


def worst_of(*lv: str) -> str:
    ok = [x for x in lv if x in LEVEL_RANK]
    return min(ok, key=lambda x: LEVEL_RANK[x]) if ok else "unknown"


def pct_rank(s: pd.Series, v: float) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty or v is None:
        return None
    return round(float((s <= v).mean() * 100), 1)


def fmt(v, unit: str = "", nd: int = 2, sign: bool = False) -> str:
    if v is None:
        return "—"
    return f"{v:+.{nd}f}{unit}" if sign else f"{v:.{nd}f}{unit}"


# =========================================================
# 4. 计算全部指标
# =========================================================
data = load_data()
snap = data["snap"]
idx, y10_df, mg, lst = data["idx"], data["y10"], data["margin"], data["lst"]

# --- 4.1 ERP（沪深300 / 中证1000）---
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
    erp_info[key] = {
        "pe": float(cur["pe"]), "y10": float(cur["y10"]), "erp": float(cur["erp"]),
        "erp_pct": pct_rank(j["erp"], float(cur["erp"])),
        "pe_pct": pct_rank(j["pe"], float(cur["pe"])),
        "series": j["erp"], "as_of": j.index[-1].date(),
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

erp_buffer_bp = round(erp_h["erp"] * 100, 0) if erp_h else None

# --- 4.2 两融 ---
mg_v = None
if mg is not None and not mg.empty:
    mm = mg[mg["date"] >= "2015-01-01"].dropna(subset=["rzyezb"]).copy()
    if not mm.empty:
        mm["rz_5d"] = mm["rzjme"].rolling(5).sum() / 1e8
        cur = mm.iloc[-1]
        mg_v = {
            "rzyezb": float(cur["rzyezb"]),
            "rzyezb_pct": pct_rank(mm["rzyezb"], float(cur["rzyezb"])),
            "rzye_yi": float(cur["rzye"]) / 1e8,
            "rzjme_yi": float(cur["rzjme"]) / 1e8,
            "rz_5d": float(mm["rz_5d"].iloc[-1]) if pd.notna(mm["rz_5d"].iloc[-1]) else None,
            "rz_5d_pct": pct_rank(mm["rz_5d"].dropna(), float(mm["rz_5d"].iloc[-1]))
            if pd.notna(mm["rz_5d"].iloc[-1]) else None,
            "series_ratio": mm.set_index("date")["rzyezb"],
            "as_of": cur["date"].date(),
            "n": len(mm),
        }

# --- 4.3 涨跌停 ---
lim = snap.get("limits") or {}
zt, dt = lim.get("zt"), lim.get("dt")

# --- 4.4 广度 ---
br = snap.get("breadth") or {}
ma20, ma60 = br.get("ma20_pct"), br.get("ma60_pct")

# --- 4.5 大小盘相对强度（20 日）---
style20 = None
style_series = None
if idx.get("hs300") is not None and idx.get("zz1000") is not None:
    r = pd.concat([idx["zz1000"].set_index("date")["close"].astype(float).rename("small"),
                   idx["hs300"].set_index("date")["close"].astype(float).rename("big")],
                  axis=1, sort=False).dropna()
    if len(r) > 25:
        rel = r["small"] / r["big"]
        ch = (rel / rel.shift(20) - 1) * 100
        style_series = ch.dropna()
        style20 = float(style_series.iloc[-1])

# --- 4.6 成交额强度 ---
amt_ratio = None
amt_series = None
if idx.get("hs300") is not None and not idx["hs300"].empty and "amount" in idx["hs300"].columns:
    a = idx["hs300"].set_index("date")["amount"].astype(float)
    a = a[a > 0]
    ma20a = a.rolling(20).mean()
    ratio = (a / ma20a).dropna()
    amt_series = ratio
    if not ratio.empty:
        amt_ratio = float(ratio.iloc[-1])

# --- 4.7 分级 ---
lv_leverage = worst_of(
    grade_high_bad(mg_v["rzyezb"] if mg_v else None, "rzyezb"),
    grade_high_bad(abs(mg_v["rz_5d"]) if mg_v and mg_v["rz_5d"] is not None else None, "rzjme5"),
    grade_high_bad(dt, "dt"),
)
lv_valuation = worst_of(
    grade_low_bad(erp_h["erp_pct"] if erp_h else None, "erp_pct"),
    grade_low_bad(erp_buffer_bp, "erp_buffer"),
)
lv_trend = worst_of(
    grade_low_bad(ma20, "ma20"),
    grade_low_bad(ma60, "ma60"),
    grade_low_bad(style20, "style20"),
)
layers = {
    "leverage": {"level": lv_leverage},
    "valuation": {"level": lv_valuation},
    "trend": {"level": lv_trend},
}
all_lv = [lv_leverage, lv_valuation, lv_trend]
n_unknown = sum(1 for x in all_lv if x == "unknown")

# =========================================================
# 5. 顶栏 + 行动条
# =========================================================
now_cn = datetime.now(CN_TZ)
_src_ok = sum(1 for k, v in (snap.get("index_ok") or {}).items() if v)
_fetch_at = snap.get("fetched_at", "—")

# 快照年龄：数据是"哪天的"比"什么时候抓的"更重要，这里只用来提示新鲜度
try:
    _snap_dt = datetime.strptime(_fetch_at, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
    _snap_age_h = (now_cn - _snap_dt).total_seconds() / 3600
except Exception:
    _snap_age_h = None
# 工作日 15:00 收盘后才算"当日新数据"，其余时段的昨日快照是正常的
_stale = bool(_snap_age_h is not None and _snap_age_h > 30)

# ---- 侧边栏：数据来源与刷新（默认收起，不干扰访客）----
with st.sidebar:
    st.markdown("#### 数据")
    st.caption(f"快照时间 `{_fetch_at}`")
    if _snap_age_h is not None:
        st.caption(f"距今约 {_snap_age_h:.1f} 小时" + ("（已过期）" if _stale else ""))
    st.caption("指数 中证｜利率 中债｜杠杆 东财｜行情 新浪")
    _pw_expected = ""
    try:
        _pw_expected = str(st.secrets.get("ADMIN_PASSWORD", "") or "")
    except Exception:
        _pw_expected = ""
    if _pw_expected:
        _pw = st.text_input("管理员密码（重新抓取）", type="password", key="_adm_pw")
        if _pw and _pw == _pw_expected:
            if st.button("立即抓取最新数据（约 3–5 分钟）", width="stretch"):
                st.cache_data.clear()
                with st.spinner("正在抓取…请勿关闭页面"):
                    load_data(force_refresh=True)
                st.success("已更新，正在刷新页面…")
                st.rerun()
    else:
        st.caption("未配置 ADMIN_PASSWORD，抓取按钮已禁用；数据由 GitHub Actions 每日更新。")

st.markdown(
    f'<div class="term-top">'
    f'<div><div class="term-title">A 股状态与杠杆情绪看板</div>'
    f'<div class="term-sub">杠杆与情绪 · 估值与赔率 · 趋势与宽度 ｜ 政策与交割日历独立</div></div>'
    f'<div class="clocks">'
    f'<div class="clock"><b>CST</b>{now_cn.strftime("%Y-%m-%d %H:%M")}</div>'
    f'<div class="clock"><b>快照</b>{_fetch_at[5:16] if len(_fetch_at) > 16 else _fetch_at}</div>'
    f'<div class="clock"><b>指数源</b>{_src_ok}/3</div>'
    f'</div></div>',
    unsafe_allow_html=True,
)

# --- 数据新鲜度提示：过期时明确标注，不把旧数据显示成"实时" ---
if _stale:
    _lim = snap.get("limits") or {}
    _lim_note = (f"涨跌停取 {_lim.get('date')}（{_lim.get('stale_days', 0)} 天前）"
                 if _lim.get("date") else "涨跌停数据缺失")
    st.markdown(
        f'<div class="stale-bar">⚠ 快照为 <b>{_fetch_at}</b>（约 {_snap_age_h:.0f} 小时前），'
        f'不一定是最新交易日的最新数据 · {_lim_note} · '
        f'数据由 GitHub Actions 每日 17:35 自动更新</div>',
        unsafe_allow_html=True,
    )

# --- 行动条：把三层状态翻译成 A 股可执行的动作 ---
act_color = "#10b981"
act_title = ""
act_detail = ""
chips = []

_zt_high = (zt is not None and zt >= TH["zt"]["hot"])
_amt_hot = (amt_ratio is not None and amt_ratio >= TH["amt_ratio"]["crit"])
_dt_panic = (dt is not None and dt >= TH["dt"]["crit"])
_lev_hot = (mg_v is not None and mg_v["rzyezb"] >= TH["rzyezb"]["crit"])

if lv_leverage == "red" and _dt_panic:
    act_color = "#ef4444"
    act_title = "杠杆踩踏 → 停低吸、降融资仓、等跌停潮退去再谈抄底"
    act_detail = (f"跌停 {dt} 家已达恐慌区，同时两融占流通市值 {mg_v['rzyezb']:.2f}%（"
                  f"{mg_v['rzyezb_pct']:.0f} 分位）。A 股这种组合下，第二天常有惯性低开，"
                  "接飞刀的胜率极低。先看跌停家数是否连续两天回落。")
    chips = [("停低吸", "red"), ("降融资仓", "red"), ("不接飞刀", "red")]
elif lv_leverage == "red":
    act_color = "#ef4444"
    act_title = "杠杆过热 → 不新增融资、逐步降杠杆，涨不追"
    act_detail = (f"两融占流通市值 {mg_v['rzyezb']:.2f}%（{mg_v['rzyezb_pct']:.0f} 分位，"
                  f"2015 峰值 4.70%），5 日净买入 {mg_v['rz_5d']:+.0f} 亿。"
                  "杠杆推到历史高位后，任何一次回撤都会被强制平仓放大。")
    chips = [("禁新增融资", "red"), ("逐步降杠杆", "amber"), ("涨不追", "amber")]
elif _zt_high and _amt_hot:
    act_color = "#f59e0b"
    act_title = "情绪高潮 → 涨停家数 + 放量共振，兑现部分浮盈、别再追高"
    act_detail = (f"涨停 {zt} 家、成交额 {amt_ratio:.2f}x 20 日均值。A 股这种组合多为短期顶部区域的"
                  "特征，之后常见缩量回踩。")
    chips = [("部分兑现", "amber"), ("不追高", "red"), ("留底仓", "green")]
elif lv_valuation == "red":
    act_color = "#f59e0b"
    act_title = "赔率偏薄 → 禁加杠杆、只做 T 不加仓，把风险预算留给利率"
    act_detail = (f"沪深300 ERP {erp_h['erp']:+.2f}% 仅处 {erp_h['erp_pct']:.0f} 分位，"
                  f"距归零只剩 {erp_buffer_bp:.0f} bp。估值不便宜，赚的是盈利的钱不是估值的钱。")
    chips = [("禁加杠杆", "red"), ("只做T不加仓", "amber"), ("留现金", "amber")]
elif lv_trend == "red":
    act_color = "#ef4444"
    act_title = "趋势转弱 → 降仓位、停逆向低吸，等广度回到 40% 以上"
    act_detail = (f"MA60 广度 {ma60:.1f}%、MA20 广度 {ma20:.1f}%，已跌破趋势线。"
                  "A 股广度破位后通常还有二次探底，别用'跌多了'当买入理由。")
    chips = [("降仓位", "red"), ("停低吸", "red"), ("等广度修复", "amber")]
elif "unknown" in all_lv:
    _miss = [LAYER_META[k]["cn"] for k, v in layers.items() if v["level"] == "unknown"]
    act_color = "#f59e0b"
    act_title = f"{'、'.join(_miss)}数据不足 → 维持仓位但禁用杠杆，先补齐数据"
    act_detail = "核心维度存在缺失，禁止把'看不见'当作'没问题'去加仓。"
    chips = [("禁加杠杆", "red"), ("仓位不动", "amber"), ("待补数据", "amber")]
elif all(v == "green" for v in all_lv):
    act_color = "#10b981"
    act_title = "三层共振偏多 → 可持股待涨、适度提高仓位，但融资仍要克制"
    act_detail = (f"杠杆温和（{mg_v['rzyezb']:.2f}%）、赔率偏厚（ERP {erp_h['erp_pct']:.0f} 分位）、"
                  f"趋势健康（MA60 广度 {ma60:.1f}%）。这是 A 股少见的舒适区。")
    chips = [("可加仓", "green"), ("持股待涨", "green"), ("融资克制", "amber")]
else:
    act_color = "#3b82f6"
    act_title = "结构分化 → 维持中性仓位，重结构轻指数，别用杠杆赌方向"
    act_detail = "各层未见极端共振，按既定纪律执行。重点看下方缓冲表里最窄的那条线。"
    chips = [("中性仓位", "amber"), ("重结构", "green"), ("轻指数", "amber")]

if n_unknown >= 2:
    chips.append((f"{n_unknown} 项缺失", "red"))

# 黄灯不触发强制动作，但必须被看见——否则"杠杆偏热"只是卡片上一行黄字
_cautions = []
if lv_leverage == "yellow" and mg_v:
    _cautions.append(f"杠杆偏热（两融 {mg_v['rzyezb']:.2f}% · {mg_v['rzyezb_pct']:.0f} 分位），不新增融资")
if lv_trend == "yellow" and ma60 is not None:
    _cautions.append(f"广度分化（MA60 {ma60:.1f}%），别把'指数没跌'当成持仓没亏")
if lv_valuation == "yellow" and erp_h:
    _cautions.append(f"赔率转薄（ERP {erp_h['erp_pct']:.0f} 分位），追高容错率下降")
if _cautions:
    act_detail += " ｜ ⚠ " + "；".join(_cautions) + "。"
    for _c in _cautions:
        chips.append(("⚠ " + _c.split("（")[0], "amber"))

st.markdown(
    f'<div class="action-bar" style="--act:{act_color};">'
    f'<div class="act-left"><span class="act-tag">今日操作</span>'
    f'<span class="act-title">{act_title}</span></div>'
    f'<div class="act-chips">'
    + "".join(f'<span class="chip {c}">{t}</span>' for t, c in chips) +
    f'</div></div>',
    unsafe_allow_html=True,
)
st.markdown(f'<div class="note" style="margin:-2px 0 10px 4px;">{act_detail}</div>',
            unsafe_allow_html=True)


# =========================================================
# 6. 三层状态卡
# =========================================================
def _not(v: str, txt: str) -> str:
    return txt


LAYER_ITEMS: dict[str, list] = {}


def render_layer(key: str) -> str:
    meta = LAYER_META[key]
    lv = layers[key]["level"]
    items = []

    if key == "leverage":
        if mg_v:
            items.append(("两融余额占比", f"{mg_v['rzyezb']:.2f}%",
                          f"{mg_v['rzye_yi']:.0f} 亿 · {mg_v['rzyezb_pct']:.0f} 分位（2015 起）"
                          f" · as-of {str(mg_v['as_of'])[5:]}",
                          grade_high_bad(mg_v["rzyezb"], "rzyezb")))
            items.append(("两融净买入", f"{mg_v['rz_5d']:+.0f} 亿" if mg_v["rz_5d"] is not None else "—",
                          f"5 日累计 · 当日 {mg_v['rzjme_yi']:+.0f} 亿",
                          grade_high_bad(abs(mg_v["rz_5d"]) if mg_v["rz_5d"] is not None else None,
                                         "rzjme5")))
        else:
            items.append(("两融余额占比", "—", "数据缺失", "unknown"))
        items.append(("涨停 / 跌停", f"{zt if zt is not None else '—'} / {dt if dt is not None else '—'}",
                      f"涨停≥{TH['zt']['hot']} 亢奋 · 跌停≥{TH['dt']['crit']} 恐慌",
                      grade_high_bad(dt, "dt")))
    elif key == "valuation":
        if erp_h:
            items.append(("沪深300 ERP", f"{erp_h['erp']:+.2f}%",
                          f"PE {erp_h['pe']:.2f}（{erp_h['pe_pct']:.0f} 分位）· "
                          f"10Y {erp_h['y10']:.2f}% · ERP {erp_h['erp_pct']:.0f} 分位",
                          grade_low_bad(erp_h["erp_pct"], "erp_pct")))
            items.append(("10Y 利率缓冲", f"{erp_buffer_bp:+.0f} bp",
                          "10Y 再上行这么多，ERP 归零",
                          grade_low_bad(erp_buffer_bp, "erp_buffer")))
        else:
            items.append(("沪深300 ERP", "—", "数据缺失", "unknown"))
        if erp_s:
            items.append(("中证1000 ERP", f"{erp_s['erp']:+.2f}%",
                          f"PE {erp_s['pe']:.2f}（{erp_s['pe_pct']:.0f} 分位）· "
                          f"ERP {erp_s['erp_pct']:.0f} 分位",
                          grade_low_bad(erp_s["erp_pct"], "erp_pct")))
        else:
            items.append(("中证1000 ERP", "—", "数据缺失", "unknown"))
    else:
        items.append(("均线广度", f"{ma20:.1f}% / {ma60:.1f}%" if ma20 is not None and ma60 is not None else "—",
                      f"MA20 / MA60 · 样本 {br.get('valid60', '—')} 只 · as-of {br.get('as_of', '—')}",
                      grade_low_bad(ma60, "ma60") if ma60 is not None else "unknown"))
        items.append(("大小盘相对", f"{style20:+.2f}%" if style20 is not None else "—",
                      "中证1000 ÷ 沪深300 · 20 日变化",
                      grade_low_bad(style20, "style20")))
        items.append(("成交额强度", f"{amt_ratio:.2f}x" if amt_ratio is not None else "—",
                      "沪深300 成交额 ÷ 20 日均值",
                      grade_high_bad(amt_ratio, "amt_ratio")))

    LAYER_ITEMS[key] = items
    rows = ""
    for name, val, note, ilv in items:
        tip = TIP.get(name)
        tip_html = (f'<span class="tip"><span class="tip-i">?</span>'
                    f'<span class="tip-b"><b>{tip[0]}</b><br><span class="k">{tip[1]}</span></span></span>'
                    if tip else "")
        rows += (f'<div class="li"><div class="li-top">'
                 f'<span class="li-name"><span class="led led-{ilv}"></span>{name}{tip_html}</span>'
                 f'<span class="li-val">{val}</span></div>'
                 f'<div class="li-note">{note}</div></div>')

    return (f'<div class="layer-card" style="--acc:{meta["accent"]};">'
            f'<div class="lay-name">{meta["cn"]}</div>'
            f'<div class="lay-verdict" style="color:{LEVEL_HEX[lv]};">{meta["labels"][lv]}</div>'
            f'<div class="lay-sub">{meta["q"]}</div>'
            f'<div class="lay-items">{rows}</div></div>')


st.markdown(
    '<div class="layer-grid">'
    + "".join(render_layer(k) for k in ("leverage", "valuation", "trend"))
    + '</div>',
    unsafe_allow_html=True,
)
_n_items = sum(len(v) for v in LAYER_ITEMS.values())
_n_unk_items = sum(1 for v in LAYER_ITEMS.values() for it in v if it[3] == "unknown")
st.markdown(
    f'<div class="note" style="margin:0 0 8px 4px;">'
    f'判定项 <b style="color:#e2e8f0;">{_n_items - _n_unk_items}/{_n_items}</b>'
    + (f' · 置灰 <b style="color:#94a3b8;">{_n_unk_items}</b> 项' if _n_unk_items else ' · 全部有效')
    + ' · 三层不设综合分：A 股「杠杆热」与「估值便宜」经常同时成立，平均掉就看不见风险</div>',
    unsafe_allow_html=True,
)


# =========================================================
# 7. 政策与交割日历（替代美股版的 Polymarket 停摆赔率）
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
# 8. KPI 行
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
kpi = []
kpi.append(("沪深300", f"{hs_c:,.0f}" if hs_c else "—", hs_chg, f"as-of {hs_d}" if hs_d else ""))
kpi.append(("中证1000", f"{zz_c:,.0f}" if zz_c else "—", zz_chg, f"小盘代表" ))
kpi.append(("10Y 国债", f"{y10_shown:.2f}%" if y10_shown is not None else "—", None,
            (f"as-of {y10_asof}" if y10_asof else "")
            + (" · 历史极低区" if y10_shown is not None and y10_shown < 2.0 else "")))
kpi.append(("两融占流通市值", f"{mg_v['rzyezb']:.2f}%" if mg_v else "—", None,
            f"{mg_v['rzyezb_pct']:.0f} 分位" if mg_v else "数据缺失"))
_lim_date = (snap.get("limits") or {}).get("date") or ""
_lim_sub = (f"as-of {_lim_date[4:6]}-{_lim_date[6:8]}" if len(_lim_date) == 8 else "日期未知")
kpi.append(("涨停 / 跌停", f"{zt}/{dt}" if zt is not None else "—", None, _lim_sub))
kpi.append(("沪深300 ERP", f"{erp_h['erp']:+.2f}%" if erp_h else "—", None,
            f"{erp_h['erp_pct']:.0f} 分位" if erp_h else ""))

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
# 9. 距阈值缓冲表（A 股关键位）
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
    add_row("两融占比 → 过热线", f"{mg_v['rzyezb']:.2f}%", f"{c:.2f}%",
            f"{gap:+.2f} pp", 1 - gap / (c - w),
            "推到这里融资盘极易被强平放大回撤", tone_of(1 - gap / (c - w)))

if dt is not None:
    c = TH["dt"]["crit"]
    gap = c - dt
    add_row("跌停家数 → 恐慌线", f"{dt}", f"{c}", f"{gap:+.0f} 家", 1 - gap / c,
            "超过这条线通常还有二次探底", tone_of(1 - gap / c))

if erp_h:
    w, c = TH["erp_pct"]["warn"], TH["erp_pct"]["crit"]
    gap = erp_h["erp_pct"] - c
    add_row("ERP 分位 → 赔率红线", f"{erp_h['erp_pct']:.0f} 分位", f"{c:.0f} 分位",
            f"{gap:+.0f} 分位", 1 - gap / (w - c),
            "跌破这条线就是历史上最贵的 20% 时段", tone_of(1 - gap / (w - c)))

if erp_buffer_bp is not None:
    w, c = TH["erp_buffer"]["warn"], TH["erp_buffer"]["crit"]
    add_row("ERP → 归零", f"{erp_buffer_bp:+.0f} bp", "0 bp", f"{erp_buffer_bp:+.0f} bp",
            1 - (erp_buffer_bp - c) / (w - c),
            "10Y 上行这么多，股票相对债券就没补偿了", tone_of(1 - (erp_buffer_bp - c) / (w - c)))

if ma60 is not None:
    w, c = TH["ma60"]["warn"], TH["ma60"]["crit"]
    gap = ma60 - c
    add_row("MA60 广度 → 趋势线", f"{ma60:.1f}%", f"{c:.0f}%", f"{gap:+.1f} pp",
            1 - gap / (w - c), "跌破这条线，趋势型资金会系统性减仓", tone_of(1 - gap / (w - c)))

if amt_ratio is not None:
    w, c = TH["amt_ratio"]["warn"], TH["amt_ratio"]["crit"]
    gap = c - amt_ratio
    add_row("成交额 → 过热线", f"{amt_ratio:.2f}x", f"{c:.2f}x", f"{gap:+.2f}x",
            1 - gap / (c - w), "放量到这条线多为情绪高潮", tone_of(1 - gap / (c - w)))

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
# 10. 图表
# =========================================================
_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94a3b8", size=11),
    margin=dict(l=8, r=8, t=34, b=8), height=290,
    xaxis=dict(gridcolor="rgba(148,163,184,.10)", zeroline=False),
    yaxis=dict(gridcolor="rgba(148,163,184,.10)", zeroline=False),
    legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
)

st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    if erp_h and not erp_h["series"].empty:
        s = erp_h["series"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="沪深300 ERP",
                                 line=dict(color="#60a5fa", width=1.6)))
        fig.add_hline(y=0, line=dict(color="#ef4444", width=1, dash="dash"))
        fig.add_hline(y=float(s.quantile(0.2)), line=dict(color="#f59e0b", width=0.8, dash="dot"))
        fig.update_layout(title=dict(text=f"沪深300 股权风险溢价（10Y 国债 {y10_shown:.2f}% · as-of {y10_asof}）",
                                     font=dict(size=12, color="#e2e8f0")), **_LAYOUT)
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(f"ERP = 100 ÷ PE − 10Y。当前 {erp_h['erp']:+.2f}%（{erp_h['erp_pct']:.0f} 分位）。"
                   f"虚线为 0%，点线为 20 分位（赔率红线）。样本 {erp_h['n']} 个交易日。")
    else:
        st.info("ERP 数据不足（指数 PE 或国债收益率缺失）。")

with c2:
    if mg_v and not mg_v["series_ratio"].empty:
        s = mg_v["series_ratio"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="两融占流通市值",
                                 line=dict(color="#f59e0b", width=1.6)))
        fig.add_hline(y=TH["rzyezb"]["crit"], line=dict(color="#ef4444", width=1, dash="dash"))
        fig.update_layout(title=dict(text="融资余额 / 流通市值（2015 起）",
                                     font=dict(size=12, color="#e2e8f0")), **_LAYOUT)
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(f"当前 {mg_v['rzyezb']:.2f}%（{mg_v['rzyezb_pct']:.0f} 分位）。"
                   f"红虚线 {TH['rzyezb']['crit']:.2f}% 为过热线，2015 牛市峰值 4.70%。")
    else:
        st.info("两融数据不足。")

if idx.get("hs300") is not None and idx.get("zz1000") is not None:
    a = idx["hs300"].set_index("date")["close"].astype(float)
    b = idx["zz1000"].set_index("date")["close"].astype(float)
    j = pd.concat([a.rename("hs300"), b.rename("zz1000")], axis=1, sort=False).dropna().tail(500)
    if not j.empty:
        norm = j / j.iloc[0] * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=norm.index, y=norm["hs300"], name="沪深300",
                                 line=dict(color="#60a5fa", width=1.5)))
        fig.add_trace(go.Scatter(x=norm.index, y=norm["zz1000"], name="中证1000",
                                 line=dict(color="#f59e0b", width=1.5)))
        fig.update_layout(title=dict(text="大小盘走势（近 2 年，起点归一 100）"
                                          f" · 20 日相对强度 {style20:+.2f}%" if style20 is not None else
                                     "大小盘走势（近 2 年，起点归一 100）",
                                     font=dict(size=12, color="#e2f0e0")), **_LAYOUT)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("两条线背离说明风格切换。小盘持续跑输时，'指数没跌'不代表持仓没亏。")


# =========================================================
# 11. 页脚
# =========================================================
_asof_idx = hs_d or "—"
st.markdown(
    f'<div class="note" style="margin-top:14px;padding-top:10px;'
    f'border-top:1px solid rgba(148,163,184,.14);">'
    f'数据：中证指数官网（指数行情+滚动 PE）· 中债估值中心（10Y 国债）· '
    f'东方财富（两融 / 涨跌停池）· 新浪财经（全 A 列表 / 个股日线）<br>'
    f'指数 as-of <b style="color:#cbd5e1;">{_asof_idx}</b> · '
    f'广度 as-of <b style="color:#cbd5e1;">{br.get("as_of", "—")}</b> · '
    f'两融 as-of <b style="color:#cbd5e1;">{mg_v["as_of"] if mg_v else "—"}</b> · '
    f'快照 {_fetch_at}<br>'
    f'阈值按 2016 年以来实测分位标定（两融 2015 起）。'
    f'本页为状态仪表盘，不构成投资建议。</div>',
    unsafe_allow_html=True,
)
