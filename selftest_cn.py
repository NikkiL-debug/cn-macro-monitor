"""
selftest_cn.py — 纯逻辑回归断言（不联网、不启 Streamlit）

做法：从 cn_market_dashboard.py 里用 AST 抽出纯函数与常量，在桩环境里执行后断言。
看板一改阈值、分级或行动条文案，这里立刻红。

重点守三类回归（都是 2026-12 复盘里真实踩到的）：
  A. 判级/文案遇到 None 不许崩 —— 旧版 mg_v 缺失 + 跌停潮会在 line 518 TypeError；
  B. 两融净买入不许用 abs() —— 净流出 950 亿是踩踏，不是过热；
  C. 放量涨停必须按位置分流 —— 低位是启动，高位才是高潮。

跑：py selftest_cn.py
"""
from __future__ import annotations

import ast
import io
import itertools
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent / "cn_market_dashboard.py"

WANT_FUNCS = {"grade_high_bad", "grade_low_bad", "grade_band", "grade_rz5d", "worst_of",
              "pct_rank", "fmt", "_pct_s", "decide", "style_state", "div_state",
              "parse_tencent_quote", "in_session", "rt_bar_html", "rt_state",
              "rt_poll_window",
              "diff_snapshots", "detect_state_transitions", "_noise_masks", "_dir_of",
              "fmt_dir", "join_deltas", "delta_n", "pct_rank_series", "_hist_val_delta",
              "hist_known_layers", "sector_table", "sector_rows_html",
              "_third_friday", "upcoming_events",
              "_prev_weekday", "expected_snapshot_date", "weekdays_between",
              "freshness"}
WANT_ASSIGN = {"TH", "LEVEL_RANK", "LAYER_META", "LEVEL_HEX",
               "G_KEYS", "LEVEL_CN", "ITEM_CN", "SECTOR_TIPS",
               "RT_CODES", "RT_NAMES"}

tree = ast.parse(io.open(SRC, encoding="utf-8").read())

body_nodes = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in WANT_FUNCS:
        body_nodes.append(node)
    elif isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id in WANT_ASSIGN:
                body_nodes.append(node)

mod = ast.Module(body=body_nodes, type_ignores=[])
ns: dict = {"pd": pd, "np": np, "date": date, "datetime": datetime, "timedelta": timedelta}
exec(compile(mod, "<extract>", "exec"), ns)

missing = WANT_FUNCS - set(ns)
if missing:
    raise SystemExit(f"✗ 抽取失败，看板里找不到这些函数：{sorted(missing)}")

fails, total = [], 0


def check(name, got, want):
    global total
    total += 1
    ok = got == want
    if not ok:
        fails.append((name, got, want))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {got!r}" + ("" if ok else f"  (期望 {want!r})"))


def check_true(name, cond, hint=""):
    check(name + (f"  [{hint}]" if hint else ""), bool(cond), True)


TH = ns["TH"]
gh, gl, gb, grz = ns["grade_high_bad"], ns["grade_low_bad"], ns["grade_band"], ns["grade_rz5d"]
wo, fmt, ps, decide = ns["worst_of"], ns["fmt"], ns["_pct_s"], ns["decide"]

print("=" * 64)
print("[1] 阈值真源完整性")
print("=" * 64)
for k in ("rzyezb", "rzjme5", "rzjme5_out", "rz_buy", "zt", "dt",
          "erp_pct", "erp_pct_3y", "pe_pct", "ma20", "ma60", "style20",
          "micro20", "amt_ratio", "amt_dry", "div20"):
    check(f"TH 含 {k}", k in TH, True)

LOW_BAD = {"erp_pct", "erp_pct_3y", "ma20", "ma60", "style20", "amt_dry", "rzjme5_out"}
bad_dir = []
for k, v in TH.items():
    if "warn" in v and "crit" in v:
        w, c = v["warn"], v["crit"]
        if k in LOW_BAD:
            if w <= c:
                bad_dir.append(k)
        elif w >= c:
            bad_dir.append(k)
check("所有阈值 warn/crit 方向一致", bad_dir, [])
check("erp_buffer 已移除（旧版 80bp 死阈值）", "erp_buffer" in TH, False)

print()
print("=" * 64)
print("[2] 越高越差（杠杆占比 / 融资买入占比 / 跌停 / 成交额过热 / PE 分位）")
print("=" * 64)
check("两融 2.49% < warn 2.70", gh(2.49, "rzyezb"), "green")
check("两融 2.75% 进黄区", gh(2.75, "rzyezb"), "yellow")
check("两融 3.30% 越红线", gh(3.30, "rzyezb"), "red")
check("融资买入 9.36% 温和", gh(9.36, "rz_buy"), "green")
check("融资买入 10.9% 进黄区", gh(10.9, "rz_buy"), "yellow")
check("融资买入 11.8% 越红线", gh(11.8, "rz_buy"), "red")
check("跌停 20 家 < warn 30", gh(20, "dt"), "green")
check("跌停 45 家 进黄区", gh(45, "dt"), "yellow")
check("跌停 70 家 越红线", gh(70, "dt"), "red")
check("全A成交额 0.96x < warn 1.25", gh(0.96, "amt_ratio"), "green")
check("全A成交额 1.30x 进黄区", gh(1.30, "amt_ratio"), "yellow")
check("全A成交额 1.50x 越过热线", gh(1.50, "amt_ratio"), "red")
check("PE 分位 50 温和", gh(50, "pe_pct"), "green")
check("PE 分位 78 进黄区", gh(78, "pe_pct"), "yellow")
check("PE 分位 90 越红线", gh(90, "pe_pct"), "red")
check("缺失 -> unknown", gh(None, "dt"), "unknown")

print()
print("=" * 64)
print("[3] 越低越差（ERP 分位 / 广度 / 地量）")
print("=" * 64)
check("ERP 85 分位 > warn 35", gl(85, "erp_pct"), "green")
check("ERP 30 分位 进黄区", gl(30, "erp_pct"), "yellow")
check("ERP 15 分位 越红线", gl(15, "erp_pct"), "red")
check("ERP 3年 61 分位 健康", gl(60.7, "erp_pct_3y"), "green")
check("ERP 3年 30 分位 进黄区", gl(30, "erp_pct_3y"), "yellow")
check("ERP 3年 12 分位 越红线", gl(12, "erp_pct_3y"), "red")
check("MA60 48% 进黄区（warn 50）", gl(48.0, "ma60"), "yellow")
check("MA60 30% 越红线", gl(30.0, "ma60"), "red")
check("小盘 -5.56% 仍绿（warn -6）", gl(-5.56, "style20"), "green")
check("小盘 -7% 进黄区", gl(-7.0, "style20"), "yellow")
check("小盘 -12% 越红线", gl(-12.0, "style20"), "red")
check("成交额 0.96x 非地量", gl(0.96, "amt_dry"), "green")
check("成交额 0.75x 进地量黄区", gl(0.75, "amt_dry"), "yellow")
check("成交额 0.60x 越地量红线", gl(0.60, "amt_dry"), "red")

print()
print("=" * 64)
print("[4] 两端都差（微盘相对：暴跌=踩踏 / 暴涨=拥挤）")
print("=" * 64)
check("微盘 -3% 正常", gb(-3.0, "micro20"), "green")
check("微盘 -9% 进黄区", gb(-9.0, "micro20"), "yellow")
check("微盘 -14% 踩踏红线", gb(-14.0, "micro20"), "red")
check("微盘 +10% 进黄区（拥挤）", gb(10.0, "micro20"), "yellow")
check("微盘 +13% 拥挤红线", gb(13.0, "micro20"), "red")
check("微盘缺失 -> unknown", gb(None, "micro20"), "unknown")

print()
print("=" * 64)
print("[5] 两融净买入：只有追高判红，极端去杠杆只判黄")
print("=" * 64)
check("净流入 300 亿 温和", grz(300.0), "green")
check("净流入 600 亿 进黄区", grz(600.0), "yellow")
check("净流入 950 亿 过热红线", grz(950.0), "red")
check("净流出 -300 亿 不判（温和流出无信息）", grz(-300.0), "green")
check("净流出 -600 亿 不判（回测 +0.83%，与基准无异）", grz(-600.0), "green")
check("净流出 -950 亿 只判黄（强平区是尾部风险，不是方向）", grz(-950.0), "yellow")
check("两侧不再对称：+950 红 / -950 黄", (grz(950.0), grz(-950.0)), ("red", "yellow"))
check("缺失 -> unknown", grz(None), "unknown")

print()
print("=" * 64)
print("[6] worst_of 取最差 + unknown 不掩盖")
print("=" * 64)
check("绿黄 -> 黄", wo("green", "yellow"), "yellow")
check("绿黄红 -> 红", wo("green", "yellow", "red"), "red")
check("红+unknown -> 红（unknown 不遮蔽真实风险）", wo("red", "unknown"), "red")
check("全 unknown -> unknown", wo("unknown", "unknown"), "unknown")
check("全绿 -> 绿", wo("green", "green", "green"), "green")

print()
print("=" * 64)
print("[7] 文案格式化：None 一律「—」，绝不抛异常")
print("=" * 64)
check("fmt(None)", fmt(None), "—")
check("fmt(None, '%')", fmt(None, "%"), "—")
check("fmt(2.5, '%')", fmt(2.5, "%"), "2.50%")
check("fmt(-6.56, '%', 2, True)", fmt(-6.56, "%", 2, True), "-6.56%")
check("fmt(165, ' 亿', 0, True)", fmt(165, " 亿", 0, True), "+165 亿")
check("fmt(0.9555, 'x')", fmt(0.9555, "x"), "0.96x")
check("_pct_s(None)", ps(None), "—")
check("_pct_s(85.8)", ps(85.8), "86 分位")

print()
print("=" * 64)
print("[8] 分位计算")
print("=" * 64)
pr = ns["pct_rank"]
s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
check("值 5 在 1..10 的分位 = 50%", pr(s, 5), 50.0)
check("值 10 = 100%", pr(s, 10), 100.0)
check("值 0.5 低于全部 = 0%", pr(s, 0.5), 0.0)
check("空序列 -> None", pr(pd.Series([], dtype=float), 1), None)
check("值 None -> None", pr(s, None), None)

print()
print("=" * 64)
print("[9] A 股日历（期指交割 = 每月第三个周五）")
print("=" * 64)
tf = ns["_third_friday"]
check("2026-12 第三个周五", tf(2026, 12), date(2026, 12, 18))
check("2026-01 第三个周五", tf(2026, 1), date(2026, 1, 16))
check("2026-06 第三个周五", tf(2026, 6), date(2026, 6, 19))
for y, m in ((2026, 2), (2026, 8), (2026, 11)):
    d = tf(y, m)
    check(f"{y}-{m:02d} 落在周五", d.weekday(), 4)
    check(f"{y}-{m:02d} 在 15..21 日", 15 <= d.day <= 21, True)

ue = ns["upcoming_events"]
evs = ue(date(2026, 12, 7))
names = [e["name"] for e in evs]
check("含期指交割", "期指交割" in names, True)
check("含 LPR", "LPR 报价" in names, True)
check("事件按日期升序", evs == sorted(evs, key=lambda x: x["date"]), True)
check("天数非负", all(e["days"] >= 0 for e in evs), True)
check("最多 6 条", len(evs) <= 6, True)
check("12 月含中央经济工作会议", "中央经济工作会议" in names, True)

print()
print("=" * 64)
print("[10] 快照新鲜度：周末 / 周一早盘不再误报过期")
print("=" * 64)
_prev, _exp, _wbd = ns["_prev_weekday"], ns["expected_snapshot_date"], ns["weekdays_between"]
TZ = None
check("周一的前一个工作日是周五", _prev(date(2026, 12, 7)), date(2026, 12, 4))
check("周三的前一个工作日是周二", _prev(date(2026, 12, 9)), date(2026, 12, 8))
# 周日 14:00 -> 应到快照 = 上周五
check("周日应到快照 = 周五",
      _exp(datetime(2026, 12, 6, 14, 0)), date(2026, 12, 4))
# 周一 09:00 -> 应到快照 = 上周五（旧版这里会误报 30h 过期）
check("周一早盘应到快照 = 上周五",
      _exp(datetime(2026, 12, 7, 9, 0)), date(2026, 12, 4))
# 周二 14:00 -> 应到快照 = 周一
check("周二盘中应到快照 = 周一",
      _exp(datetime(2026, 12, 8, 14, 0)), date(2026, 12, 7))
# 周二 21:30 -> 应到快照仍是周一（21:40 那班还没跑完，分界线在 21:45）
check("周二 21:30 应到快照 = 周一",
      _exp(datetime(2026, 12, 8, 21, 30)), date(2026, 12, 7))
check("周二 21:44 仍算周一（全量任务刚起跑）",
      _exp(datetime(2026, 12, 8, 21, 44)), date(2026, 12, 7))
# 21:45 起才要求当天的快照（2026-12 调度改成 21:40 全量 + 次日 08:45 补跑）
check("周二 21:45 应到快照 = 今天",
      _exp(datetime(2026, 12, 8, 21, 45)), date(2026, 12, 8))
check("周二 23:00 应到快照 = 今天",
      _exp(datetime(2026, 12, 8, 23, 0)), date(2026, 12, 8))
check("周一早盘拿周五快照：落后 0 个工作日",
      _wbd(date(2026, 12, 4), date(2026, 12, 4)), 0)
check("周二 21:30 仍拿周一快照：落后 1 个工作日",
      _wbd(date(2026, 12, 7), date(2026, 12, 8)), 1)
check("跨周末只数工作日（周五->周一 = 1）",
      _wbd(date(2026, 12, 4), date(2026, 12, 7)), 1)

# 新鲜度合成：决定"要不要挂警告 + 给手动拉取入口"，是本轮改动的核心行为
_fr = ns["freshness"]
# 12-11 09:00（周四早盘）：应到 12-10，手上只有 12-09 → 该报警，且给手动入口
_r = _fr(datetime(2026, 12, 11, 9, 0), date(2026, 12, 9))
check("早盘落后 1 天 → stale（两道都没兜住）", (_r["lag_days"], _r["stale"], _r["soft"]), (1, True, False))
# 12-10 22:00：21:40 那次可能还在跑 → 宽限，只给软提示
_r = _fr(datetime(2026, 12, 10, 22, 0), date(2026, 12, 9))
check("22:00 落后 1 天 → 宽限（任务可能还在跑）", (_r["lag_days"], _r["stale"], _r["soft"]), (1, False, True))
# 12-11 06:00：08:45 补跑还没到 → 宽限
_r = _fr(datetime(2026, 12, 11, 6, 0), date(2026, 12, 9))
check("06:00 落后 → 宽限（补跑还没到）", (_r["soft"], _r["stale"]), (True, False))
# 12-10 16:00：应到 12-09，手上就是 12-09 → 不报
_r = _fr(datetime(2026, 12, 10, 16, 0), date(2026, 12, 9))
check("收盘后数据已到 → 不报警", (_r["lag_days"], _r["stale"], _r["soft"]), (0, False, False))
# 12-11 08:45 之后补跑失败 → 12-11 09:00 必报（同上），周末也应报
_r = _fr(datetime(2026, 12, 12, 10, 0), date(2026, 12, 9))
check("周六仍落后 2 天 → stale", (_r["lag_days"], _r["stale"]), (2, True))
check("as-of 缺失 → 全部不报（不编造）",
      _fr(datetime(2026, 12, 11, 9, 0), None),
      {"lag_days": None, "grace": False, "stale": False, "soft": False, "holiday": False})

# 休市：工作日但日历里没有今天，且已过 19:30（中证 18:00 后才发当日数据，
# 判早了会把正常交易日误判成休市）。休市不是故障，stale / soft 都要让位。
_td_hol = {date(2026, 12, 9)}
_r = _fr(datetime(2026, 12, 10, 21, 50), date(2026, 12, 9), _td_hol)
check("休市日 21:50 -> holiday，不报 stale/soft",
      (_r["holiday"], _r["stale"], _r["soft"]), (True, False, False))
_r = _fr(datetime(2026, 12, 10, 19, 0), date(2026, 12, 9), _td_hol)
check("19:00 不判休市（中证当日数据可能还没发）", _r["holiday"], False)
_r = _fr(datetime(2026, 12, 10, 21, 50), date(2026, 12, 9),
         {date(2026, 12, 9), date(2026, 12, 10)})
check("日历里有今天 -> 不是休市（真落后，该给软提示）",
      (_r["holiday"], _r["soft"]), (False, True))
_r = _fr(datetime(2026, 12, 10, 21, 50), date(2026, 12, 9), None)
check("没给日历 -> 不猜休市（宁可报落后）", _r["holiday"], False)

print()
print("=" * 64)
print("[11] decide()：缺失数据不许崩，也不许喊共振")
print("=" * 64)

BASE = dict(
    rzyezb=2.40, rzyezb_pct=60.0, rz_5d=100.0, rz_buy=9.0, rz_buy_pct=50.0,
    zt=40, dt=8, amt_ratio=1.00, amt_pct=50.0,
    erp=6.0, erp_pct=80.0, erp_pct_3y=65.0, pe_pct=50.0, erp_gap_bp=90.0, y10=1.55,
    erp_s={"erp": 2.6, "erp_pct": 90.0, "erp_pct_3y": 80.0, "pe": 24.0, "pe_pct": 33.0},
    ma20=62.0, ma60=58.0, style20=0.0, micro20=0.0, idx20_chg=1.0,
    dd250=-10.0,
)


def mk(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


r = decide(mk())
check("零缺失全绿 -> all_green", "all_green" in r["triggers"], True)
check("零缺失全绿 -> 三层皆绿", set(r["level"].values()), {"green"})
check("零缺失 -> n_unknown = 0", r["n_unknown"], 0)
check("零缺失 -> n_items = 8", r["n_items"], 8)

r = decide({})
check("全空输入不抛异常", isinstance(r, dict), True)
check("全空 -> 三层 unknown", set(r["level"].values()), {"unknown"})
check("全空 -> 文案里没有 None", "None" in (r["title"] + r["detail"]), False)
check("全空 -> 触发 all_unknown", "all_unknown" in r["triggers"], True)

# 旧版 P0：mg_v 为 None + 跌停 70 家 -> line 518 TypeError
r = decide(mk(rzyezb=None, rzyezb_pct=None, rz_5d=None, rz_buy=None, rz_buy_pct=None, dt=70))
check("两融缺失 + 跌停 70：不崩且判踩踏", "dt_panic" in r["triggers"], True)
check("两融缺失 + 跌停 70：文案无 None", "None" in r["detail"], False)
check("两融缺失 + 跌停 70：不出现「两融占流通市值 —」", "两融占流通市值 —" in r["detail"], False)

# 旧版 P0：mg_v 缺失 + 其余健康 -> 会掉进 all-green 分支并 TypeError
r = decide(mk(rzyezb=None, rzyezb_pct=None, rz_5d=None, rz_buy=None, rz_buy_pct=None))
check("两融缺失 + 其余健康：不得喊三层共振", "all_green" in r["triggers"], False)
check("两融缺失 + 其余健康：判数据不足", "data_gap" in r["triggers"], True)
check("两融缺失 + 其余健康：点名缺失层", "杠杆与情绪" in r["title"], True)
check("两融缺失 + 其余健康：n_unknown = 3", r["n_unknown"], 3)

print()
print("=" * 64)
print("[12] decide()：两融净买入方向")
print("=" * 64)
r = decide(mk(rz_5d=950.0))
check("净流入 950 亿 -> 杠杆过热", "rz5_in" in r["triggers"], True)
check_true("过热文案说「过热」", "过热" in r["title"])

r = decide(mk(rz_5d=-950.0))
check("净流出 950 亿 -> 去杠杆（不是过热）", "deleverage" in r["triggers"], True)
check("净流出文案不说「过热」", "过热" in r["title"], False)
# 强平区不再是红灯：回测后 20 日均值 +2.4%，所以文案必须说「别用杠杆」而不是「不接飞刀」。
check_true("强平区文案说「强平」", "强平" in r["title"])
check("强平区不再喊「不接飞刀」", "不接飞刀" in r["title"], False)
check("强平区不再用红灯", r["color"], "#f59e0b")

print()
print("=" * 64)
print("[13] decide()：放量涨停按位置分流")
print("=" * 64)
r = decide(mk(zt=120, amt_ratio=1.60, ma60=42.0, idx20_chg=-1.0))
check("低位放量涨停 -> 判为启动", "zt_amt_hot_low" in r["triggers"], True)
check_true("低位文案说「启动」", "启动" in r["title"])
check("低位文案不喊「兑现」", "兑现" in r["title"], False)
check("低位 -> 绿色", r["color"], "#10b981")

r = decide(mk(zt=120, amt_ratio=1.60, ma60=82.0, idx20_chg=10.0))
check("高位放量涨停 -> 判为高潮", "zt_amt_hot_high" in r["triggers"], True)
check_true("高位文案说「高潮」", "高潮" in r["title"])
check_true("高位文案说「兑现」", "兑现" in r["title"])

r = decide(mk(zt=120, amt_ratio=1.60, ma60=62.0, idx20_chg=4.0))
check("中间位置 -> 中性放量", "zt_amt_hot_mid" in r["triggers"], True)

print()
print("=" * 64)
print("[14] decide()：地量 / 单纯放量 / 低利率伪便宜")
print("=" * 64)
r = decide(mk(amt_ratio=0.62))
check("成交额 0.62x -> 地量", "amt_dry" in r["triggers"], True)
check_true("地量文案说「地量」", "地量" in r["title"])
check("地量不许把杠杆层判红（情绪冰点≠杠杆风险）", r["level"]["leverage"], "green")

# 2026-12 修订：放量本身不是看空理由（放量后 20 日 +3.14%，20 次事件 15 次为正）。
# 只有「高位 + 放量」才警示，而且它不再计入杠杆层判级。
r = decide(mk(zt=40, amt_ratio=1.60, dd250=-2.0))
check("高位放量 -> 走 amt_hot_high", "amt_hot_high" in r["triggers"], True)
check_true("标题说「高位放量」", "高位放量" in r["title"])
check("放量不再计入杠杆层判级（1.60x 仍绿灯）", r["level"]["leverage"], "green")
check("放量不许走「趋势转弱」文案", "trend_red" in r["triggers"], False)

r = decide(mk(zt=40, amt_ratio=1.60, dd250=-20.0, ma60=45.0, idx20_chg=-3.0))
check("低位放量 -> 不喊高潮", "amt_hot_high" in r["triggers"], False)

r = decide(mk(amt_ratio=2.50))
check("极端放量但位置未知也不判级", r["level"]["leverage"], "green")

r = decide(mk(erp_pct=86.0, pe_pct=51.0))
check("ERP 86 但 PE 51 -> 标记伪便宜", "erp_pe_divergence" in r["triggers"], True)
check_true("伪便宜提示提到低利率", any("低利率" in c for c in r["cautions"]))

r = decide(mk(erp_pct=86.0, pe_pct=80.0))
check("ERP 86 且 PE 80 -> 不算背离", "erp_pe_divergence" in r["triggers"], False)

print()
print("=" * 64)
print("[15] decide()：估值层参与评级（中证1000 不再只展示）")
print("=" * 64)
r = decide(mk(erp_s={"erp": 1.0, "erp_pct": 8.0, "erp_pct_3y": 5.0, "pe": 40.0, "pe_pct": 90.0}))
check("小盘 ERP 8 分位 -> 估值层转红", r["level"]["valuation"], "red")
r = decide(mk(erp_s={"erp": 1.0, "erp_pct": 95.0, "erp_pct_3y": 90.0, "pe": 20.0, "pe_pct": 30.0}))
check("小盘便宜 -> 估值层仍绿", r["level"]["valuation"], "green")

print()
print("=" * 64)
print("[16] 结构分化分支：必须说清「重哪个结构」，不留行话")
print("=" * 64)
ss = ns["style_state"]
check("小盘 -6.5 / 微盘 -7.9 -> 大盘占优", ss(-6.5, -7.9), "large")
check("小盘 +2 / 微盘 +3 -> 小盘占优", ss(2.0, 3.0), "small")
check("小盘 -6 / 微盘 +3 -> 方向不一致", ss(-6.0, 3.0), "mixed")
check("只有一侧为负 -> 不硬下结论", ss(-6.0, None), "large")
check("两侧都缺 -> 无结论", ss(None, None), None)
check("0 值不当作负（0 是持平）", ss(0.0, -7.9), "mixed")

# 2026-12 修订：风格指标是均值回复的，「减配小盘」等于在底部卖。
# 现在按极端程度分流：未到极端 → 不追跌不抢反弹；到极端 → 明确说别追跌。
r = decide(mk(style20=-6.56, micro20=-7.90, ma60=48.0))
check("双弱但未到极端 -> mixed_large", "mixed_large" in r["triggers"], True)
check_true("标题说「未到极端」", "未到极端" in r["title"])
check("不再喊「减配小盘」", "减配小盘" in r["title"], False)
check("不再说行话「重结构轻指数」", "重结构轻指数" in r["title"], False)

r = decide(mk(style20=-12.0, micro20=-15.0, ma60=48.0))
check("双弱且到极端 -> 仍走 mixed_large", "mixed_large" in r["triggers"], True)
check_true("极端弱时标题说「别在底部割」（2026-12 改文案：指数持仓不看个股止损）",
           "别在底部割" in r["title"])
check_true("标题/说明点出「均值回复」", "均值回复" in (r["title"] + r["detail"]))
check("极端弱时 chips 不出现「减配」", any("减配" in c[0] for c in r["chips"]), False)

r = decide(mk(style20=3.0, micro20=10.0, ma60=48.0))
check_true("微盘 >=9% 走拥挤分支", "微盘拥挤" in r["title"])
check_true("拥挤时给出负超额证据", "-1.71" in r["detail"] or "负超额" in r["detail"])

# 注意：style20/micro20 双强时三层会全绿 -> 走 all_green；所以要把 MA60 压低，
# 让趋势层停在黄灯，才能真正落到「结构分化」分支里。
r = decide(mk(style20=3.0, micro20=4.0, ma60=48.0))
check("小盘/微盘双强 -> 走 mixed_small", "mixed_small" in r["triggers"], True)
check_true("标题提示「小盘占优」", "小盘占优" in r["title"])
check_true("同时提示防拥挤", "拥挤" in r["title"] + r["detail"])

r = decide(mk(style20=-6.0, micro20=3.0, ma60=48.0))
check("方向不一致 -> 走 mixed_mixed", "mixed_mixed" in r["triggers"], True)
check_true("标题说「别押单一风格」", "别押单一风格" in r["title"])

# 2026-12-11：杠杆层黄灯（融资买入占比 11.26% 进黄区）时，行动条却只说「结构分化」，
# 和卡片上的「杠杆偏热」对不上。黄灯必须被标题点名。
r = decide(mk(style20=-6.56, micro20=-7.90, ma60=48.0, rz_buy=11.0, rz_buy_pct=93.0))
check("杠杆黄 + 小盘偏弱 -> 仍走 mixed_large", "mixed_large" in r["triggers"], True)
check_true("杠杆黄时标题点名「杠杆偏热」", "杠杆偏热" in r["title"])
check("杠杆黄时标题不再只说「结构分化」", r["title"].startswith("结构分化"), False)
check_true("杠杆黄时给「别用融资加仓」chip",
           any("别用融资加仓" == c[0] for c in r["chips"]))
check_true("杠杆黄时仍保留风格读数（未到极端）", "未到极端" in r["title"])
# 极端风格两种情形不改标题：它们本身是更强的信号，杠杆只进 cautions
r = decide(mk(style20=-12.0, micro20=-15.0, ma60=48.0, rz_buy=11.0, rz_buy_pct=93.0))
check_true("极端弱时标题仍说「别在底部割」", "别在底部割" in r["title"])
check_true("极端弱时杠杆提示进 cautions",
           any("融资买入占比" in c for c in r["cautions"]))
# 杠杆绿灯时不受影响
r = decide(mk(style20=-6.56, micro20=-7.90, ma60=48.0))
check_true("杠杆绿时标题仍以「结构分化」开头", r["title"].startswith("结构分化"))

# 两侧都缺时 trend 层有 2 项 unknown -> 会走 data_gap 而不是「结构分化」。
# 这才是对的：没有大小盘数据就不该硬给结构建议。
print()
print("=" * 64)
print("[16b] 红利相对强度：只做风格读数，且必须识别噪声带")
print("=" * 64)
ds = ns["div_state"]
check("+3.0% -> 红利占优", ds(3.0), "strong")
check("+0.92% -> 噪声带内（不能叫占优）", ds(0.92), "flat")
check("0 -> 噪声带内", ds(0.0), "flat")
check("-3.0% -> 红利跑输", ds(-3.0), "weak")
check("-1.7% 边界算跑输", ds(-1.7), "weak")
check("+1.69% 仍是噪声", ds(1.69), "flat")
check("缺失 -> None", ds(None), None)

r = decide(mk(style20=-6.56, micro20=-7.90, div20=3.2, ma60=48.0))
check_true("小盘双弱 + 红利占优 -> 说「防御性切换」", "防御性切换" in r["detail"])
check("红利占优 -> 不出现「无差别」", "无差别" in r["detail"], False)

r = decide(mk(style20=-6.56, micro20=-7.90, div20=-3.2, ma60=48.0))
check_true("小盘双弱 + 红利也弱 -> 说「无差别降风险」", "无差别" in r["detail"])
check_true("红利也弱时说明「连防御资产都被卖」", "防御资产" in r["detail"])

r = decide(mk(style20=-6.56, micro20=-7.90, div20=0.92, ma60=48.0))
check_true("红利在噪声带 -> 明说没有证据", "没有证据" in r["detail"])
check("噪声带不许断言「资金在转向红利」", "资金是在做" in r["detail"], False)
check_true("噪声带要明说「没有证据」", "没有证据" in r["detail"])

r = decide(mk(style20=-6.56, micro20=-7.90, div20=None, ma60=48.0))
check_true("红利缺失 -> 坦白说无法判断", "无法判断" in r["detail"])

# 移出判级后，风格缺失不再影响灯色（这正是「不把看不见当有问题」的边界：
# 它已经不影响判级了，就不该再把整层判成数据不足）。
r = decide(mk(style20=None, micro20=None))
check("风格双缺不再触发 data_gap", "data_gap" in r["triggers"], False)
check("风格双缺时三层仍全绿", set(r["level"].values()), {"green"})

r = decide(mk(style20=None, micro20=None, ma60=48.0))
check("风格双缺 + 趋势黄灯 -> mixed_none", "mixed_none" in r["triggers"], True)
check_true("坦白说无法判断结构", "数据缺失" in r["detail"])

# 移出判级的回归：三项无论多极端都不许改灯色
_base_lv = decide(mk())["level"]
for _kw in ({"amt_ratio": 3.0}, {"style20": -30.0}, {"micro20": -30.0}, {"micro20": 30.0}):
    check(f"{list(_kw)[0]} 极端值不改判级", decide(mk(**_kw))["level"], _base_lv)

print()
print("=" * 64)
print("[16c] 实时行情：解析与交易时段判断")
print("=" * 64)
pq = ns["parse_tencent_quote"]
_raw = ('v_s_sh000300="1~沪深300~000300~4013.84~19.73~0.49~174472626~39734868~~509606.38~ZS~";'
        'v_s_sh000985="1~中证全指~000985~4995.25~92.10~1.88~992650030~148893260~~930987.02~ZS~";'
        'v_s_sh000922="";'
        'v_s_sh000852="1~中证1000~000852~6175.06~194.81~3.26~2089775~30777892~~0~ZS~";')
_q = pq(_raw)
check("解析出 3 条（空串跳过）", len(_q), 3)
check("现价", _q["s_sh000300"]["last"], 4013.84)
check("涨跌幅", _q["s_sh000300"]["pct"], 0.49)
check("成交额 万元->亿元", round(_q["s_sh000985"]["amount_yi"]), 14889)
check("中证1000 成交额量级正确", round(_q["s_sh000852"]["amount_yi"]), 3078)
check("空字符串不产生条目", "s_sh000922" in _q, False)
check("脏输入不抛异常", pq("garbage;;v_x=;"), {})
check("缺字段不抛异常", pq('v_s_a="1~A~000000"'), {})

# 行情条的代码表从看板里抽（不再本地复制一份）：之前是复制的，
# 加科创50 时两边会悄悄漂移，而断言永远绿。
RT_CODES, RT_NAMES = ns["RT_CODES"], ns["RT_NAMES"]
rb = ns["rt_bar_html"]
check("RT_CODES 与 RT_NAMES 的键一一对应", sorted(RT_CODES), sorted(RT_NAMES))
check("科创50 已进实时条", RT_CODES.get("star"), "s_sh000688")
check("科创50 的中文名", RT_NAMES.get("star"), "科创50")
check("实时条共 6 个指数", len(RT_CODES), 6)
_q2 = {"s_sh000300": {"name": "沪深300", "last": 4013.84, "chg": 19.73, "pct": 0.49, "amount_yi": 3973.5},
       "s_sh000688": {"name": "科创50", "last": 1455.71, "chg": 74.71, "pct": 5.41, "amount_yi": 700.9},
       "s_sh000985": {"name": "中证全指", "last": 4995.25, "chg": 92.10, "pct": 1.88, "amount_yi": 14889.3}}
_h_live = rb(_q2, "live", {"zt": 108, "dt": 4}, "10:30:00")
_h_close = rb(_q2, "close", {"zt": 108, "dt": 4}, "15:36")
check_true("盘中标签是「实时」", ">实时<" in _h_live)
check("盘中不提「今日收盘」", "今日收盘" in _h_live, False)
check_true("收盘后标签是「今日收盘」", ">今日收盘<" in _h_close)
check_true("收盘后带 close 样式", 'rt-bar close' in _h_close)
check("收盘后不叫「实时」", ">实时<" in _h_close, False)
check_true("涨用 up 类（红涨）", 'class="up"' in _h_close)
check_true("科创50 出现在行情条里", "科创50" in _h_close)
check_true("科创50 的点位与涨幅都在", "1,455.71" in _h_close and "+5.41%" in _h_close)
check("行情条顺序：沪深300 < 科创50 < 中证全指",
      _h_close.index("沪深300") < _h_close.index("科创50") < _h_close.index("中证全指"), True)
check_true("成交额已换算成亿元", "14,889 亿" in _h_close)
check_true("涨停家数带进条里", "涨停 <b>108</b>" in _h_close)
check("空报价不崩", rb({}, "close", None, "15:36") != "", True)
# 盘中：成交额是当日累计，必须自己标出来，否则会被当成收盘口径读。
# 2026-12-09 曾把盘中涨跌停家数藏掉，12-28 用户要求加回来（它就在成交额旁边）。
# 盘中报家数但不并列阈值，并明说"还在变"（跌停常被撬板，盘中数往往高于收盘数）。
check_true("盘中成交额标「盘中累计」", "盘中累计" in _h_live)
check("收盘口径不标「盘中累计」", "盘中累计" in _h_close, False)
check_true("盘中展示涨跌停家数（加回来了）", "涨停 <b>108</b>" in _h_live)
check_true("盘中标注「还在变」", "还在变" in _h_live)
check("收盘口径不标「还在变」", "还在变" in _h_close, False)
check("涨跌停排在成交额之后、时间戳之前",
      _h_live.index("全A成交额") < _h_live.index("涨停 <b>") < _h_live.index("10:30:00"), True)
check("无涨跌停数据时只少这一项，不崩", "涨停 <b>" in rb(_q2, "live", None, "10:30:00"), False)

print()
print("=" * 64)
print("[16d] rt_state()：口径切换与节假日兜底")
print("=" * 64)
rs = ns["rt_state"]
ns["fetch_rt_quotes"] = lambda: _q2
ns["fetch_rt_limits"] = lambda: {"date": "20261208", "zt": 108, "dt": 4}
check("周六 10:00 -> None", rs(datetime(2026, 12, 5, 10, 0))[0], None)
check("周日 10:00 -> None", rs(datetime(2026, 12, 6, 10, 0))[0], None)
check("09:29 未开盘 -> None", rs(datetime(2026, 12, 8, 9, 29))[0], None)
check("10:30 -> live", rs(datetime(2026, 12, 8, 10, 30))[0], "live")
# 2026-12 修订：午休不再整条消失（11:31–12:59 保持显示 11:30 的最后一笔），
# 15:00 之后直接给「今日收盘」，不再等 15:05 的定盘价——收盘价 15:00 就定了。
check("午休 12:00 -> live（保持显示上午最后一笔，不再整条消失）",
      rs(datetime(2026, 12, 8, 12, 0))[0], "live")
check("15:00 收盘竞价 -> live", rs(datetime(2026, 12, 8, 15, 0))[0], "live")
check("15:04 -> close（收盘价已定，直接给收盘口径）",
      rs(datetime(2026, 12, 8, 15, 4))[0], "close")
check("15:05 -> close", rs(datetime(2026, 12, 8, 15, 5))[0], "close")
check("20:00 -> close", rs(datetime(2026, 12, 8, 20, 0))[0], "close")
check("live 模式带回报价", bool(rs(datetime(2026, 12, 8, 10, 30))[1]), True)

# 2026-12-10：行情条改成交易时段 60 秒轮询。窗口外不发请求，否则收盘后每分钟
# 刷到的都是同一个收盘价，白烧接口。
_rpw = ns["rt_poll_window"]
check("09:24 未进窗口（不轮询）", _rpw(datetime(2026, 12, 8, 9, 24)), False)
check("09:25 进窗口（开盘前 5 分钟起）", _rpw(datetime(2026, 12, 8, 9, 25)), True)
check("11:00 盘中在窗口", _rpw(datetime(2026, 12, 8, 11, 0)), True)
check("15:05 收盘后仍刷一次拿定盘价", _rpw(datetime(2026, 12, 8, 15, 5)), True)
check("15:06 出窗口（停止请求）", _rpw(datetime(2026, 12, 8, 15, 6)), False)
check("20:00 夜间不请求", _rpw(datetime(2026, 12, 8, 20, 0)), False)
check("周六不请求", _rpw(datetime(2026, 12, 5, 10, 0)), False)

# 2026-12-28：窗口一关（15:06）不能再退回模块级 _rt_mode/_rt_q —— 那是页面加载那一刻的
# 口径。14:00 打开的页面会在 15:06 从「今日收盘」倒回「实时」：价格停在 14:00、时钟还在
# 跳、涨跌停也没了。窗口内最后一次的结果必须存起来沿用。
_DS = SRC.read_text(encoding="utf-8")
check_true("窗口内最后一次结果存进 session_state", 'st.session_state["_rt_last"]' in _DS)
check_true("窗口外读 session_state 那份（不直接用模块级）",
           'st.session_state.get("_rt_last")' in _DS)
check_true("窗口外时间戳用加载时刻，不用 now（否则数据冻结、时间还在走）",
           'ts = _now_rt.strftime("%H:%M") if mode == "close"' in _DS)

print()
print("=" * 64)
print("[16e] 快照按「数据日」命名（补跑的前提）")
print("=" * 64)
# 2026-12-10：12:05 那次跑出来的文件叫 snap_20261210.json，装的是 12-09 的数据。
# 补跑发生在第二天早上，按运行日命名必然错位 —— 所以取名改用指数 as-of。
import cn_data as _D3  # noqa: E402
_f1 = pd.DataFrame({"date": pd.to_datetime(["2026-12-08", "2026-12-09"])})
_f2 = pd.DataFrame({"date": pd.to_datetime(["2026-12-05", "2026-12-09"])})
check("as-of 取所有指数里最晚那天", _D3.snapshot_asof({"a": _f1, "b": _f2}), date(2026, 12, 9))
check("单个指数也能判", _D3.snapshot_asof({"a": _f1}), date(2026, 12, 9))
check("全空返回 None（不编造日期）", _D3.snapshot_asof({"a": None, "b": pd.DataFrame()}), None)
check("空字典返回 None", _D3.snapshot_asof({}), None)
_RS_SRC = (SRC.parent / "refresh_snapshot.py").read_text(encoding="utf-8")
check_true("补跑模式存在", "--ensure-last" in _RS_SRC)
check_true("补跑会核对数据日与目标日是否一致",
           'data_asof' in _RS_SRC and "里装的是 {da} 的数据" in _RS_SRC)
# 2026-12-11：GitHub 把 12-10 21:40 与 12-11 08:45 两班整班跳过，数据停在 12-09。
# 盘中补抓必须能"按日期"取涨跌停与广度，否则会把今天的半成品当成昨天收盘写进去。
check_true("补抓模式存在（--asof）", "--asof" in _RS_SRC)
_D_SRC = (SRC.parent / "cn_data.py").read_text(encoding="utf-8")
check_true("build_snapshot 支持 asof（涨跌停按日期取）", "fetch_limit_pools(d=_want" in _D_SRC)
check_true("build_snapshot 支持 asof（广度截到那天）", "fetch_ma_breadth(top[\"symbol\"].tolist(), asof=_want)" in _D_SRC)
# 2026-12-11：数据日默认钉在指数 as-of 上。不钉的话，被 GitHub 拖到次日中午才跑的任务
# 会把「今天上午的涨停池」配「昨天收盘的指数」写成缝合快照。
check_true("不传 asof 时数据日钉在指数 as-of 上", "if _want is None:" in _D_SRC and "_want = _latest" in _D_SRC)

print()
print("=" * 64)
print("[16f] --auto：定时任务入口（幂等，该建才建）")
print("=" * 64)
import refresh_snapshot as _RS  # noqa: E402

check_true("--auto 模式存在", "--auto" in _RS_SRC)
# 旧版 08:45 那班其实是空转：_build() 拿到 as-of=昨天 → 判定"今日没有新交易数据" → 不写。
# 补往日必须显式放开这个守卫。
check_true("_build 支持补往日（allow_prev）", "allow_prev" in _RS_SRC)

_ed = _RS.expected_day
check("周五 21:44 → 还是要周四的", _ed(datetime(2026, 12, 11, 21, 44)), date(2026, 12, 10))
check("周五 21:45 → 要当天的", _ed(datetime(2026, 12, 11, 21, 45)), date(2026, 12, 11))
check("周五 10:00 → 要周四的（盘中不许建今天的）", _ed(datetime(2026, 12, 11, 10, 0)), date(2026, 12, 10))
check("周六 22:00 → 要周五的", _ed(datetime(2026, 12, 12, 22, 0)), date(2026, 12, 11))
check("周日 10:00 → 要周五的", _ed(datetime(2026, 12, 13, 10, 0)), date(2026, 12, 11))
check("周一 08:35 → 要上周五的", _ed(datetime(2026, 12, 14, 8, 35)), date(2026, 12, 11))
# 与看板必须同分界：脚本在 21:45 之前就去建今天的，页面却还在催昨天的 → 自相矛盾
_esd = ns["expected_snapshot_date"]
_mismatch = [f"{d} {h:02d}:{m:02d}"
             for d in (date(2026, 12, 11), date(2026, 12, 12), date(2026, 12, 14))
             for h, m in ((0, 0), (8, 45), (12, 35), (19, 30), (21, 44), (21, 45), (23, 59))
             if _ed(datetime(d.year, d.month, d.day, h, m))
             != _esd(datetime(d.year, d.month, d.day, h, m))]
check("与看板 expected_snapshot_date 分界一致", _mismatch, [])

# snap_state：文件在 + 名字里的日期与 data_asof 一致 + checks 全过，三条缺一不可
import shutil as _sh  # noqa: E402
import tempfile as _tf  # noqa: E402

_tmp = Path(_tf.mkdtemp())
_GOOD = {"index_ok": {k: True for k in ("hs300", "zz500", "zz1000", "all_a")},
         "y10_ok": True, "margin_ok": True, "list_ok": True,
         "breadth": {"ok": 200, "tried": 200},
         "limits": {"zt": 50, "dt": 3}, "data_asof": "2026-12-10"}
_T = date(2026, 12, 10)


class _StubD:
    CACHE = _tmp


_orig_d = _RS.D
_RS.D = _StubD
try:
    check("缺文件 → 不完整", _RS.snap_state(_T)[0], False)
    (_tmp / "snap_20261210.json").write_text(json.dumps(_GOOD), encoding="utf-8")
    check("文件在且 checks 全过 → 可以收工", _RS.snap_state(_T), (True, "snap_20261210.json 已完整"))
    _bad_name = dict(_GOOD, data_asof="2026-12-09")
    (_tmp / "snap_20261210.json").write_text(json.dumps(_bad_name), encoding="utf-8")
    check("名字对但里面是别的日子 → 不完整", _RS.snap_state(_T)[0], False)
    _bad_ck = dict(_GOOD, margin_ok=False)
    (_tmp / "snap_20261210.json").write_text(json.dumps(_bad_ck), encoding="utf-8")
    check("checks 有失败项 → 不完整", _RS.snap_state(_T)[0], False)
    (_tmp / "snap_20261210.json").write_text("{坏 json", encoding="utf-8")
    check("文件读不了 → 不完整（不许崩）", _RS.snap_state(_T)[0], False)
finally:
    _RS.D = _orig_d
    _sh.rmtree(_tmp, ignore_errors=True)

# 工作流：三种触发必须都走同一个幂等入口，别又退回"按 schedule 分叉两个 step"
_WF = (SRC.parent / ".github" / "workflows" / "daily_snapshot.yml").read_text(encoding="utf-8")
check_true("工作流调用 --auto", "refresh_snapshot.py --auto" in _WF)
check_true("工作流不再靠 IS_ENSURE_LAST 分叉", "env.IS_ENSURE_LAST" not in _WF)
check_true("dispatch 默认 auto（外部定时器可只传 ref）", 'default: "auto"' in _WF)
check_true("盘后那班不早于 21:45", '"45 13 * * 1-5"' in _WF)
_TOOL = SRC.parent / "tools" / "dispatch_snapshot.py"
check_true("本地触发脚本存在", _TOOL.exists())
check_true("触发地址指向 dispatches 接口",
           "/actions/workflows/{WORKFLOW}/dispatches" in _TOOL.read_text(encoding="utf-8"))

# build_snapshot 不传 asof 时，涨跌停池与个股广度必须都按「指数 as-of」取。
# 这条是 2026-12-11 修复的核心：以前按"今天"取，被拖到次日中午跑就会把今天上午的
# 涨停池配昨天收盘的指数写成缝合快照。这里把联网函数全换成桩，只验参数传对了没。
import cn_data as _D4  # noqa: E402

_NAMES = ("fetch_index_history", "fetch_cn10y", "fetch_margin", "fetch_all_list",
          "fetch_limit_pools", "fetch_ma_breadth")
_orig_fn = {k: getattr(_D4, k) for k in _NAMES}
_orig_cache = _D4.CACHE
_tmp2 = Path(_tf.mkdtemp())
_seen: dict = {}
try:
    _idx_df = pd.DataFrame({"date": pd.to_datetime(["2026-12-09", "2026-12-10"]),
                            "close": [4000.0, 4010.0], "pe": [12.0, 12.1],
                            "amount": [1e8, 2e8]})
    _lst_df = pd.DataFrame({"symbol": ["sh600000"], "nmc": [1e11]})

    def _fake_limit(d=None, **kw):
        _seen["limit_d"] = d
        return {"date": "20261210", "zt": 50, "dt": 3}

    def _fake_breadth(symbols, asof=None, **kw):
        _seen["breadth_asof"] = asof
        return {"ma20_pct": 60.0, "ma60_pct": 55.0, "ok": 1, "tried": 1,
                "as_of": str(asof)}

    _D4.CACHE = _tmp2
    _D4.fetch_index_history = lambda code, **kw: _idx_df.copy()
    _D4.fetch_cn10y = lambda *a, **k: None
    _D4.fetch_margin = lambda *a, **k: None
    _D4.fetch_all_list = lambda *a, **k: _lst_df.copy()
    _D4.fetch_limit_pools = _fake_limit
    _D4.fetch_ma_breadth = _fake_breadth

    _snap = _D4.build_snapshot(write=False)
    check("不传 asof：涨跌停按指数 as-of 取", _seen.get("limit_d"), date(2026, 12, 10))
    check("不传 asof：广度也截到指数 as-of", _seen.get("breadth_asof"), date(2026, 12, 10))
    check("不传 asof：data_asof 就是指数 as-of", _snap.get("data_asof"), "2026-12-10")

    _seen.clear()
    _err = ""
    try:
        _D4.build_snapshot(write=False, asof="2026-12-09")
    except ValueError as e:
        _err = str(e)
    check_true("显式 asof 与指数最新日不一致 → 报错（不许悄悄写错日子）", "不一致" in _err)
finally:
    _D4.CACHE = _orig_cache
    for _k, _v in _orig_fn.items():
        setattr(_D4, _k, _v)
    _sh.rmtree(_tmp2, ignore_errors=True)

print()
print("=" * 64)
print("[16g] 两融 T 日值当晚拿不到 → 次日早晨补（2026-12-15）")
print("=" * 64)
# 12-11 快照 fetched_at 23:48 时 margin.csv 还停在 12-10；12-14 快照 22:55 时停在 12-11。
# 所以「21:45 两融已落地」这个前提两次都不成立 —— 只能次日早晨轻量补。
check_true("--auto 里调用了两融补偿", "_maybe_refresh_margin" in _RS_SRC)
check_true("补偿用 min_new 版本（源没更新时什么都不写）",
           "refresh_margin_only(min_new=target)" in _RS_SRC)

_tmp3 = Path(_tf.mkdtemp())
_orig_mc = _D4.CACHE
_orig_fm = _D4.fetch_margin
try:
    _D4.CACHE = _tmp3
    _mdl = pd.DataFrame({"date": pd.to_datetime(["2026-12-09", "2026-12-10"]),
                         "rzye": [1.0, 2.0], "rzjme": [1.0, 2.0], "rzyezb": [2.4, 2.5],
                         "ltsz": [1.0, 2.0], "rzmre": [1.0, 2.0]})
    _D4.fetch_margin = lambda *a, **k: _mdl.copy()

    _r = _D4.refresh_margin_only(min_new=date(2026, 12, 11))
    check("源只到 T-1 而要求 T → 标记 skipped", bool(_r.get("skipped")), True)
    check("skipped 时不写 margin.csv（不刷无意义的提交）", (_tmp3 / "margin.csv").exists(), False)

    _r2 = _D4.refresh_margin_only(min_new=date(2026, 12, 10))
    check("源已到 T → 正常写盘", bool(_r2.get("skipped")), False)
    check("margin.csv 已落盘", (_tmp3 / "margin.csv").exists(), True)
    check("不传 min_new → 行为不变（手动 --margin-only 照常写）",
          bool(_D4.refresh_margin_only().get("skipped")), False)
finally:
    _D4.CACHE = _orig_mc
    _D4.fetch_margin = _orig_fm
    _sh.rmtree(_tmp3, ignore_errors=True)

# 页面口径：交易日差，不是日历天（周五→周一 = 1 个交易日，写「晚 3 天」会被读成丢了三天）
check_true("两融滞后按交易日计", "weekdays_between(_mg_asof, _idx_asof)" in
           SRC.read_text(encoding="utf-8"))

# 节假日：涨停池给的是上一交易日 -> 不能拿上一交易日收盘冒充今天
ns["fetch_rt_limits"] = lambda: {"date": "20261207", "zt": 51, "dt": 42}
check("节假日盘中 -> None", rs(datetime(2026, 12, 8, 10, 30))[0], None)
check("节假日收盘后 -> None", rs(datetime(2026, 12, 8, 16, 0))[0], None)

# 报价源挂掉
ns["fetch_rt_quotes"] = lambda: {}
ns["fetch_rt_limits"] = lambda: {"date": "20261208", "zt": 108, "dt": 4}
check("报价为空 -> None", rs(datetime(2026, 12, 8, 10, 30))[0], None)

# 涨停池挂掉时不该连带把行情条也藏了（涨停家数是加分项，不是前提）
ns["fetch_rt_quotes"] = lambda: _q2
ns["fetch_rt_limits"] = lambda: None
check("涨停池缺失仍给 live", rs(datetime(2026, 12, 8, 10, 30))[0], "live")

IS = ns["in_session"]
for hh, mm, want in ((9, 29, False), (9, 30, True), (11, 30, True), (11, 31, False),
                     (12, 0, False), (13, 0, True), (15, 0, True), (15, 1, False), (20, 0, False)):
    check(f"{hh:02d}:{mm:02d} 是否交易时段", IS(datetime(2026, 12, 8, hh, mm)), want)
check("周六不算交易时段", IS(datetime(2026, 12, 5, 10, 0)), False)
check("周日不算交易时段", IS(datetime(2026, 12, 6, 10, 0)), False)

print()
print("=" * 64)
print("[16e] 状态跃迁：逐项映射与跨期比对")
print("=" * 64)
r = decide(mk())
check("items 项数与 n_items 必须一致（G_KEYS 与 G 对不上会静默截断）",
      len(r["items"]), r["n_items"])
check("8 个判定项", len(r["items"]), 8)
check("leverage 4 项 / valuation 3 项 / trend 1 项",
      [len(ns["G_KEYS"][k]) for k in ("leverage", "valuation", "trend")], [4, 3, 1])

ds = ns["diff_snapshots"]
_a = {"leverage": "yellow", "valuation": "green", "trend": "green",
      "items": {"dt": "yellow", "pe": "green"}}
_b = {"leverage": "green", "valuation": "green", "trend": "green",
      "items": {"dt": "green", "pe": "green"}}
d = ds(_a, _b)
check("识别出 1 处层跃迁", len(d["layer_changes"]), 1)
check("方向判为 better", d["dir"], "better")
check("识别出 1 处细项跃迁", len(d["item_changes"]), 1)
check_true("文案带箭头", "→" in d["layer_changes"][0]["txt"])
check("完全相同 -> 无变化", ds(_b, _b)["has_change"], False)
check("unknown 不参与比对（不把看不见当变化）",
      ds({"leverage": "unknown"}, {"leverage": "red"})["has_change"], False)
check("更差的方向优先", ds({"leverage": "green", "trend": "red"},
                           {"leverage": "yellow", "trend": "green"})["dir"], "worse")

dtr = ns["detect_state_transitions"]
check("空历史 -> empty", dtr([], date(2026, 12, 8))["status"], "empty")
_h = [{"date": "2026-12-01", "leverage": "green"},
      {"date": "2026-12-02", "leverage": "green"}]
check("全期不变 -> stable", dtr(_h, date(2026, 12, 8))["status"], "stable")
_r = dtr(_h + [{"date": "2026-12-08", "leverage": "red"}], date(2026, 12, 8))
check("末期变化 -> latest", _r["status"], "latest")
check("latest 的 days_ago", _r["last"]["days_ago"], 0)
_r = dtr(_h + [{"date": "2026-12-03", "leverage": "red"},
               {"date": "2026-12-08", "leverage": "red"}], date(2026, 12, 8))
check("变化在中间 -> past", _r["status"], "past")
check("past 的 days_ago", _r["last"]["days_ago"], 5)
_r = dtr([{"date": "2026-12-08", "leverage": "red"},
          {"date": "2026-12-01", "leverage": "green"}], date(2026, 12, 8))
check("乱序输入也能正确排序", _r["status"], "latest")

# 去抖：只闪一期的灯不算状态变化。实测杠杆层 42% 的灯段只有 1 天（两融 5 日净买入
# 在阈值附近抖），不滤掉这条会永远显示「今天刚变」。
_blip = [{"date": "2026-12-01", "leverage": "green"},
         {"date": "2026-12-02", "leverage": "green"},
         {"date": "2026-12-03", "leverage": "red"},      # 只闪一天
         {"date": "2026-12-04", "leverage": "green"},
         {"date": "2026-12-08", "leverage": "green"}]
check("A→B→A 的单日脉冲不算跃迁", dtr(_blip, date(2026, 12, 8))["status"], "stable")
_hold = _blip[:2] + [{"date": "2026-12-03", "leverage": "red"},
                     {"date": "2026-12-04", "leverage": "red"},
                     {"date": "2026-12-08", "leverage": "red"}]
check("持续两期以上的变化仍算跃迁",
      dtr(_hold, date(2026, 12, 8))["last"]["date"], "2026-12-03")
check("held 记「已持续几个交易日」", dtr(_hold, date(2026, 12, 8))["last"]["held"], 3)
check("末期刚变 held=1", dtr(_hold[:4] + [{"date": "2026-12-08", "leverage": "green"}],
                            date(2026, 12, 8))["last"]["held"], 1)

print()
print("=" * 64)
print("[16f] 5 日 / 20 日变化：方向语义与边界")
print("=" * 64)
fd = ns["fmt_dir"]
check("越高越差 + 上升 -> d-bad", 'class="d-bad"' in fd(0.09, "pp", 2, True), True)
check("越高越差 + 下降 -> d-good", 'class="d-good"' in fd(-0.09, "pp", 2, True), True)
check("越高越好 + 上升 -> d-good", 'class="d-good"' in fd(18, "bp", 0, False), True)
check("越高越好 + 下降 -> d-bad", 'class="d-bad"' in fd(-18, "bp", 0, False), True)
check("中性模式一律 d-flat（双向指标不许判好坏）",
      'class="d-flat"' in fd(-0.45, "x", 2, True, neutral=True), True)
check("走平 -> 箭头为 →0", fd(0.0, "pp", 2), '<span class="d-flat">→0pp</span>')
check("NaN 与 None 都返回空串", (fd(None), fd(float("nan"))), ("", ""))
check("符号与单位", fd(1.234, "%", 2, False), '<span class="d-good">↑+1.23%</span>')

jd = ns["join_deltas"]
check("两段都空 -> 空串", jd("", ""), "")
check("只有 d5 -> 不带分隔符", "｜" in jd('<span>a</span>', ""), False)
check_true("两段都有 -> 带分隔符", "｜" in jd('<span>a</span>', '<span>b</span>'))
check_true("标签可换（两融净买入用「较前 5 日」）", "较前 5 日" in jd("<b>1</b>", "", "较前 5 日", "较 20 日前"))

dn = ns["delta_n"]
check("历史不足 n+1 个 -> None", dn(pd.Series([1.0, 2.0, 3.0]), 5), None)
check("正常差分", dn(pd.Series([1.0, 2.0, 4.0]), 1), 2.0)
check("空序列 -> None", dn(pd.Series([], dtype=float), 1), None)
check("None 输入 -> None", dn(None, 1), None)
check("含 NaN 的最新值 -> None（不能拿 NaN 当变化量）",
      dn(pd.Series([1.0, 2.0, float("nan")]), 1), None)

ps = ns["pct_rank_series"]
_r = ps(pd.Series([1.0, 2.0, 3.0, 4.0]))
check("分位序列末值 = 100（最大值）", round(float(_r.iloc[-1]), 1), 100.0)
check("分位序列首值 = 25（四等分）", round(float(_r.iloc[0]), 1), 25.0)
check("全空 -> None", ps(pd.Series([], dtype=float)), None)

hv = ns["_hist_val_delta"]
_h2 = [{"date": "2026-12-01", "vals": {"dt": 10}},
       {"date": "2026-12-02", "vals": {"dt": 40}}]
check("归档不足 -> None", hv(_h2, "dt", 5), None)
check("刚好够 -> 差值", hv(_h2, "dt", 1), 30)
_h6 = [{"date": f"2026-12-0{i}", "vals": {"dt": i * 10}} for i in range(1, 7)]
check("6 期 -> Δ5d 正确", hv(_h6, "dt", 5), 50)
check("乱序归档也能算对",
      hv([_h6[3], _h6[0], _h6[5], _h6[1], _h6[4], _h6[2]], "dt", 5), 50)
check("字段缺失的期被跳过（不参与对齐）",
      hv(_h6[:5] + [{"date": "2026-12-06", "vals": {}}], "dt", 5), None)
check("vals 整个缺失也不崩", hv([{"date": "2026-12-01"}], "dt", 1), None)

print()
print("=" * 64)
print("[17] decide()：任意 None 组合都不许抛异常")
print("=" * 64)
keys = [k for k in BASE]
errs = []
for n in range(0, 3):
    for combo in itertools.combinations(keys, n):
        m = mk()
        for k in combo:
            m[k] = None
        try:
            decide(m)
        except Exception as e:  # noqa: BLE001
            errs.append((combo, repr(e)))
check("单/双指标置 None 的 67 种组合全部不抛异常", errs[:3], [])

print()
print("=" * 64)
print("[18] 分级方向自洽（文档级断言）")
print("=" * 64)
check("LAYER_META 三层齐全", set(ns["LAYER_META"].keys()), {"leverage", "valuation", "trend"})
check("每层四态齐全",
      all(set(m["labels"].keys()) == {"green", "yellow", "red", "unknown"}
          for m in ns["LAYER_META"].values()), True)
check("LEVEL_RANK 绿>黄>红", ns["LEVEL_RANK"]["green"] > ns["LEVEL_RANK"]["yellow"]
      > ns["LEVEL_RANK"]["red"], True)

print()
print("=" * 64)
print("[19] 历史判级归档（cache/state_hist.json）")
print("=" * 64)
# 归档是「CSV 回溯出来的历史判级」，页面读它来回答「上次跃迁是哪天」。
# 这里守两件事：① 结构完整、② 它确实覆盖了 CSV 的整段历史（不是只剩最近几天）。
hkl = ns["hist_known_layers"]
check("趋势层 unknown → 只认另外两层",
      hkl([{"leverage": "green", "valuation": "red", "trend": "unknown"}] * 3),
      ["leverage", "valuation"])
check("三层都有值 → 三层全认",
      hkl([{"leverage": "green", "valuation": "red", "trend": "yellow"}] * 3),
      ["leverage", "valuation", "trend"])
check("空历史 → 空列表", hkl([]), [])

HIST = SRC.parent / "cache" / "state_hist.json"
check_true("归档文件存在", HIST.exists(), "先跑 py cn_hist.py")
if HIST.exists():
    import json as _json
    _doc = _json.loads(HIST.read_text(encoding="utf-8"))
    _es = _doc.get("entries") or []
    check("n 与 entries 条数一致", _doc.get("n"), len(_es))
    _ds = [e.get("date") for e in _es]
    check("日期严格升序且不重复", _ds == sorted(set(_ds)), True)
    check_true("覆盖到 2016 年初（不是只剩最近几天）", len(_es) >= 2000, f"实际 {len(_es)} 期")
    check_true("end 不晚于今天", (_doc.get("end") or "9999") <= date.today().isoformat(),
               str(_doc.get("end")))
    _bad = [e["date"] for e in _es
            if any(e.get(k) not in ("green", "yellow", "red", "unknown")
                   for k in ("leverage", "valuation", "trend"))]
    check("每期三层都是合法等级", _bad[:3], [])
    check("n_snap 与「有均线广度的期数」一致",
          _doc.get("n_snap"), sum(1 for e in _es if (e.get("vals") or {}).get("ma60") is not None))
    # 归档落后是运维问题（Actions 失败），不该让逻辑自测变红，只提示。
    _csv_end = None
    try:
        _csv_end = pd.read_csv(SRC.parent / "cache" / "idx_all_a.csv")["date"].iloc[-1]
    except Exception:
        pass
    if _csv_end and (_doc.get("end") or "") < str(_csv_end)[:10]:
        print(f"  WARN  归档 end={_doc.get('end')} 落后于 CSV {str(_csv_end)[:10]}"
              f"（页面会现场补算最近几期，但建议重跑 py cn_hist.py）")

# cn_hist.py 靠 AST 从看板里抽纯函数重建历史；函数一旦改名/挪走，重建就会静默失败，
# 所以这里直接断言「它要的符号在看板里都还在」。
import cn_hist  # noqa: E402
_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
_names |= {t.id for n in tree.body if isinstance(n, ast.Assign)
           for t in n.targets if isinstance(t, ast.Name)}
check("cn_hist 需要的符号在看板里齐全",
      sorted((cn_hist.PURE_FUNCS | cn_hist.PURE_ASSIGN) - _names), [])

print()
print("=" * 64)
print("[20] 涨跌停池的日期口径（2026-12-10 复核：date 有效，qdate 只是查询日）")
print("=" * 64)
# 实测：20261208→108/4、20261209→53/7、20261210→59/1、周末→0。
# 上一版误判成"接口不理会 date、只有 qdate 可信"—— 那是因为我们永远在请求今天，
# 而 qdate 恰好也等于今天。拿 qdate 当日期戳，按日期回补时就会把历史数据打成今天。
import cn_data as _D  # noqa: E402

_TZ = _D.CN_TZ
_rl = _D.resolve_limit_date
check("收盘后请求今天 -> 今天",
      _rl(date(2026, 12, 10), datetime(2026, 12, 10, 21, 40, tzinfo=_TZ)), date(2026, 12, 10))
check("开盘前请求今天 -> 上一交易日（那时今天的池子还不存在）",
      _rl(date(2026, 12, 10), datetime(2026, 12, 10, 8, 2, tzinfo=_TZ)), date(2026, 12, 9))
check("盘中请求今天 -> 今天（未完成数如实标注，不假装是收盘）",
      _rl(date(2026, 12, 10), datetime(2026, 12, 10, 11, 11, tzinfo=_TZ)), date(2026, 12, 10))
check("按日期回补历史某天 -> 就是那天（不被 qdate 改成今天）",
      _rl(date(2026, 12, 9), datetime(2026, 12, 10, 16, 40, tzinfo=_TZ)), date(2026, 12, 9))
check("周末日期原样返回（跳过交给日历，不在这里猜）",
      _rl(date(2026, 12, 6), datetime(2026, 12, 10, 16, 40, tzinfo=_TZ)), date(2026, 12, 6))

# 交易日历：节假日拦截靠它（工作日但休市，接口给 0/0，dt=0 会让杠杆层偏乐观）
_td = _D.cached_trade_days()
check_true("交易日历读得到（>2000 天）", len(_td) > 2000)
check("日历里 12-09 是交易日", date(2026, 12, 9) in _td, True)
check("日历里 12-06（周日）不是交易日", date(2026, 12, 6) in _td, False)

# 归档里的快照不能再出现「涨跌停日期比指数新一天」这种自相矛盾
# （2026-12-10 回补：12-09 那份原来装的是 12-08 的数据）
_p09 = SRC.parent / "cache" / "snap_20261209.json"
if _p09.exists():
    _s09 = json.loads(_p09.read_text(encoding="utf-8"))
    check("12-09 快照：数据日就是 12-09", _s09.get("data_asof"), "2026-12-09")
    check("12-09 快照：涨跌停日期与数据日一致",
          _s09["limits"]["date"], "20261209")
    check_true("12-09 快照：涨跌停是收盘数（53/7），不是 12-08 的 108/4",
               (_s09["limits"]["zt"], _s09["limits"]["dt"]) == (53, 7))
    check("12-09 快照：广度 as-of 也必须是 12-09",
          _s09["breadth"].get("as_of"), "2026-12-09")
_p08 = SRC.parent / "cache" / "snap_20261208.json"
if _p08.exists():
    _s08 = json.loads(_p08.read_text(encoding="utf-8"))
    check("12-08 快照：广度 as-of 已修正为 12-08（原值是 12-07）",
          _s08["breadth"].get("as_of"), "2026-12-08")

print()
print("=" * 64)
print("[21] 板块结构：横截面读数只观察、不判级")
print("=" * 64)
# 造两条走势相反的行业 + 一条基准：A 涨得比基准快，B 跌。
_d = pd.date_range("2024-01-01", periods=300, freq="B")
_base = pd.DataFrame({"date": _d, "close": np.linspace(100, 110, 300)})
_sec = {
    "A": pd.DataFrame({"date": _d, "close": np.linspace(100, 120, 300),
                       "pe": np.linspace(10, 30, 300), "amount": np.full(300, 100.0)}),
    "B": pd.DataFrame({"date": _d, "close": np.linspace(100, 80, 300),
                       "pe": np.linspace(40, 20, 300), "amount": np.full(300, 300.0)}),
}
_st = ns["sector_table"]
_rows, _meta = _st(_sec, {"hs300": _base}, {"A": "甲", "B": "乙"})
check("两只行业都算出来", len(_rows), 2)
check("份额按「占行业合计」而非占全A（合计 100%）",
      round(sum(r["share"] for r in _rows), 1), 100.0)
_by = {r["name"]: r for r in _rows}
check_true("跑赢基准的行业 20 日相对为正", _by["甲"]["rel20"] > 0)
check_true("跑输基准的行业 20 日相对为负", _by["乙"]["rel20"] < 0)
check("PE 分位：末值最高 -> 100", round(_by["甲"]["pe_pct"]), 100)
check("PE 分位：末值最低 -> 0", round(_by["乙"]["pe_pct"]), 0)
check("份额大的排前面", _rows[0]["name"], "乙")
check("基准缺失 -> 空表（不崩）", _st(_sec, {}, {"A": "甲"}), ([], {}))
check("单只行业缺失 -> 跳过它", len(_st({"A": _sec["A"]}, {"hs300": _base},
                                        {"A": "甲", "B": "乙"})[0]), 1)

_sh = ns["sector_rows_html"]
_html = _sh(_rows)
check_true("相对强度用行情色：正=红 #d92b2b", "#d92b2b" in _html)
check_true("相对强度用行情色：负=绿 #128a3f", "#128a3f" in _html)
check_true("拥挤度极值标红（b-crit）", "b-crit" in _sh([{**_rows[0], "share_pct": 99}]))
check_true("拥挤度中等标黄（b-tight）", "b-tight" in _sh([{**_rows[0], "share_pct": 88}]))
check_true("缺失行不崩", "数据缺失" in _sh([{"name": "丙", "share": None}]))
check("板块不进判级：G_KEYS 里没有行业项",
      any("sector" in k or "sec_" in k for k in ns["G_KEYS"]), False)

import cn_data as _D2  # noqa: E402
check("中证一级行业 10 个", len(_D2.SECTOR_CODES), 10)
_missing = [c for c in _D2.SECTOR_CODES if not (SRC.parent / "cache" / f"sec_{c}.csv").exists()]
check("10 个行业的 CSV 都已落盘", _missing, [])

# 行业名要与中证官方口径一致：000936 一级行业叫「通信服务」，旧称「电信业务」。
# 2026-12 用户就是被旧名误导，问「信息技术和电信业务有什么区别」。
check("000936 用官方名「通信服务」", _D2.SECTOR_CODES["000936"], "通信服务")
check("000929 用官方名「原材料」", _D2.SECTOR_CODES["000929"], "原材料")

# 气泡：10 个行业必须一一对应，且内容里不许有双引号（会截断 HTML 属性）
_TIPS = ns["SECTOR_TIPS"]
check("气泡覆盖全部行业", sorted(_TIPS), sorted(_D2.SECTOR_CODES))
check("气泡里没有双引号（会破坏 data-tip 属性）",
      [k for k, v in _TIPS.items() if '"' in v], [])
check("气泡里没有换行（HTML 属性里会被压平）",
      [k for k, v in _TIPS.items() if "\n" in v], [])
_tip_html = _sh([{**_rows[0], "code": "000936", "name": "通信服务"}], _TIPS)
check_true("行业名渲染成气泡（data-tip）", "data-tip=" in _tip_html)
check_true("气泡可聚焦（触屏靠点击展开）", 'tabindex="0"' in _tip_html)
check("不用 title 属性（会和自定义气泡重复）", _tip_html.count("title="), 0)
check_true("气泡文案进到了属性里", "光模块" in _tip_html)
check("没有气泡数据时不崩，退回纯文本",
      _sh([{**_rows[0], "code": "999999"}], _TIPS).count("data-tip"), 0)

# 2026-12-09 线上事故：Streamlit Cloud 重跑脚本但不重新 import 模块，
# 进程里的 cn_data 是旧版（无 SECTOR_CODES）→ 整页 AttributeError。
# 所以看板运行时**不许**直接碰 D.SECTOR_CODES，只能走文件头的 getattr 兜底。
_DASH_SRC = (SRC.parent / "cn_market_dashboard.py").read_text(encoding="utf-8")
check("看板运行时不再直接引用 D.SECTOR_CODES",
      _DASH_SRC.count("D.SECTOR_CODES"), 0)
check_true("兜底用 getattr，旧模块下也不会崩",
           'getattr(D, "SECTOR_CODES", None) or {}' in _DASH_SRC)

# 顶栏（2026-12 改）：时间自刷新、主指标从「快照时刻」换成「判级 as-of」、
# 去掉吓人的「口径不一致」告警条。这三条都是刻意的产品决定，锁住防回退。
check("顶栏不再以「快照时刻」为主指标", "<b>快照</b>" in _DASH_SRC, False)
check_true("顶栏给的是判级 as-of", "<b>判级</b>" in _DASH_SRC)
check("不再有「快照口径不一致」告警条", "快照口径不一致" in _DASH_SRC, False)
check_true("顶栏时间靠 fragment 自刷新", '@st.fragment(run_every="30s")' in _DASH_SRC)
# 2026-12-10 用户把「（抓取时刻 12:05…）」读成「12-09 12:05 抓的」——只写时分不写日期，
# 和左边的指数日期并排时人会自动串起来。快照时刻必须带完整日期。
check("快照时刻带日期（不能只写时分）",
      '_snap_dt.strftime("%m-%d %H:%M")' in _DASH_SRC, True)
# 口径说明挂在行动条**下面**：它解释的是「判级为什么用的不是今天」。
# 原来放在实时行情条下面，被读成在解释那条行情（2026-12-10 用户明确指出）。
check_true("口径说明排在行动条之后（不是行情条之后）",
           _DASH_SRC.find('所以上面这条纪律按') > _DASH_SRC.find('class="action-bar"') > 0)
check_true("口径说明点明「上面这条纪律」按哪天定调",
           "所以上面这条纪律按" in _DASH_SRC)

print()
print("=" * 64)
if fails:
    print(f"✗ {len(fails)} 条失败 / 共 {total} 条")
    for n, g, w in fails:
        print(f"   - {n}: 得到 {g!r}，期望 {w!r}")
    raise SystemExit(1)
print(f"✓ 全部断言通过（{total} 条）")
print("=" * 64)
