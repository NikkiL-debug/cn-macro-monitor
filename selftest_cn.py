"""
selftest_cn.py — 纯逻辑回归断言（不联网、不启 Streamlit）

做法：从 cn_market_dashboard.py 里用 AST 抽出纯函数与常量，在桩环境里执行后断言。
看板一改阈值或分级，这里立刻红。

跑：py selftest_cn.py
"""
from __future__ import annotations

import ast
import io
from datetime import date
from pathlib import Path

SRC = Path(__file__).resolve().parent / "cn_market_dashboard.py"

WANT_FUNCS = {"grade_high_bad", "grade_low_bad", "worst_of", "pct_rank",
              "_third_friday", "upcoming_events", "limit_stats"}
WANT_ASSIGN = {"TH", "LEVEL_RANK", "LAYER_META", "LEVEL_HEX"}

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
# 注入依赖
ns: dict = {}
import pandas as pd  # noqa: E402

ns["pd"] = pd
ns["date"] = date
ns["timedelta"] = __import__("datetime").timedelta
exec(compile(mod, "<extract>", "exec"), ns)

fails, total = [], 0


def check(name, got, want):
    global total
    total += 1
    ok = got == want
    if not ok:
        fails.append((name, got, want))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {got!r}" + ("" if ok else f"  (期望 {want!r})"))


print("=" * 64)
print("[1] 阈值真源完整性")
print("=" * 64)
TH = ns["TH"]
for k in ("rzyezb", "rzjme5", "zt", "dt", "erp_pct", "erp_buffer", "ma20", "ma60", "style20", "amt_ratio"):
    check(f"TH 含 {k}", k in TH, True)
# 方向一致性：所有 warn/crit 必须同向（warn 比 crit 宽松）
bad_dir = []
for k, v in TH.items():
    if "warn" in v and "crit" in v:
        w, c = v["warn"], v["crit"]
        if k in ("erp_pct", "erp_buffer", "ma20", "ma60", "style20"):
            if w <= c:
                bad_dir.append(k)
        else:
            if w >= c:
                bad_dir.append(k)
check("所有阈值 warn/crit 方向一致", bad_dir, [])

print()
print("=" * 64)
print("[2] 越高越差（杠杆占比 / 跌停 / 成交额）")
print("=" * 64)
gh = ns["grade_high_bad"]
check("两融 2.49% < warn 2.70", gh(2.49, "rzyezb"), "green")
check("两融 2.75% 进黄区", gh(2.75, "rzyezb"), "yellow")
check("两融 3.30% 越红线", gh(3.30, "rzyezb"), "red")
check("跌停 20 家 < warn 30", gh(20, "dt"), "green")
check("跌停 45 家 进黄区", gh(45, "dt"), "yellow")
check("跌停 70 家 越红线", gh(70, "dt"), "red")
check("成交额 1.15x < warn", gh(1.15, "amt_ratio"), "green")
check("成交额 1.90x 越过热线", gh(1.90, "amt_ratio"), "red")
check("缺失 -> unknown", gh(None, "dt"), "unknown")

print()
print("=" * 64)
print("[3] 越低越差（ERP 分位 / 缓冲 / 广度）")
print("=" * 64)
gl = ns["grade_low_bad"]
check("ERP 85 分位 > warn 35", gl(85, "erp_pct"), "green")
check("ERP 30 分位 进黄区", gl(30, "erp_pct"), "yellow")
check("ERP 15 分位 越红线", gl(15, "erp_pct"), "red")
check("缓冲 606bp > warn 150", gl(606, "erp_buffer"), "green")
check("缓冲 100bp 进黄区", gl(100, "erp_buffer"), "yellow")
check("缓冲 60bp 越红线", gl(60, "erp_buffer"), "red")
check("MA60 48% 进黄区（warn 50）", gl(48.0, "ma60"), "yellow")
check("MA60 30% 越红线", gl(30.0, "ma60"), "red")
check("小盘 -5.56% 仍绿（warn -6）", gl(-5.56, "style20"), "green")
check("小盘 -7% 进黄区", gl(-7.0, "style20"), "yellow")
check("小盘 -12% 越红线", gl(-12.0, "style20"), "red")

print()
print("=" * 64)
print("[4] worst_of 取最差 + unknown 不掩盖")
print("=" * 64)
wo = ns["worst_of"]
check("绿黄 -> 黄", wo("green", "yellow"), "yellow")
check("绿黄红 -> 红", wo("green", "yellow", "red"), "red")
check("红+unknown -> 红（unknown 不遮蔽真实风险）", wo("red", "unknown"), "red")
check("全 unknown -> unknown", wo("unknown", "unknown"), "unknown")
check("全绿 -> 绿", wo("green", "green", "green"), "green")

print()
print("=" * 64)
print("[5] 分位计算")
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
print("[6] A 股日历（期指交割 = 每月第三个周五）")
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
# 12 月必有政治局会议与中央经济工作会议
check("12 月含中央经济工作会议", "中央经济工作会议" in names, True)

print()
print("=" * 64)
print("[7] 分级方向自洽（文档级断言）")
print("=" * 64)
check("LAYER_META 三层齐全", set(ns["LAYER_META"].keys()), {"leverage", "valuation", "trend"})
check("每层四态齐全",
      all(set(m["labels"].keys()) == {"green", "yellow", "red", "unknown"} for m in ns["LAYER_META"].values()),
      True)
check("LEVEL_RANK 绿>黄>红", ns["LEVEL_RANK"]["green"] > ns["LEVEL_RANK"]["yellow"]
      > ns["LEVEL_RANK"]["red"], True)

print()
print("=" * 64)
if fails:
    print(f"✗ {len(fails)} 条失败 / 共 {total} 条")
    for n, g, w in fails:
        print(f"   - {n}: 得到 {g!r}，期望 {w!r}")
    raise SystemExit(1)
print(f"✓ 全部断言通过（{total} 条）")
print("=" * 64)
