"""refresh_snapshot.py — 离线生成一份快照，并校验完整度。

两种模式
--------
`python refresh_snapshot.py`               盘后全量：抓取并生成当日（数据日）快照
`python refresh_snapshot.py --ensure-last` 次日盘前补跑：只确认"上一个交易日"的快照完整，
                                           完整就直接退出，缺/残才重建
`python refresh_snapshot.py --asof DATE`   补抓最新可用那天的缺口（定时任务被 GitHub
                                           延迟/跳过时手动用），按日期取涨跌停与广度

为什么要补跑
------------
2026-12-10 实测：GitHub 的定时任务延迟可达 **15 小时**（12-09 晚间的两次盘后任务拖到
12-10 上午才跑）。所以"晚上一定产出快照"这个假设不成立，必须在次日开盘前兜一次。
补跑放在 **08:45**（开盘前）而不是 09:30：09:30 之后涨停池已经是当天的了，而跌停家数是
杠杆层判级项，开盘瞬间"跌停 0 家"会直接把杠杆层刷绿。

为什么要有校验
--------------
Actions 跑在海外机房，访问中证/中债/新浪可能偶发超时。若不校验就把残缺快照提交上去，
页面会悄悄变成"全是灰灯"而没人发现。所以这里只在核心源齐全时才返回 0（允许提交）；
否则返回 1，让工作流变红并保留上一份好数据 —— 页面会显示"数据过期"而不是假装正常。

退出码：0 可提交 / 1 数据不完整
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta

import cn_data as D

MIN_BREADTH = 120          # 广度样本低于此值视为不可用（目标 200）


def _margin_asof() -> str:
    """两融是当晚最后一个落地的源，日志里必须打出来，否则看不出"今天到底有没有两融"。

    2026-12-07 实测：19:15 两融仍停在 12-04，而中证 PE 已到 12-07 ——
    两者差一天，页面若不标 as-of 就会被当成同一天数据读。
    """
    try:
        import pandas as pd
        s = pd.read_csv(D.CACHE / "margin.csv")["date"]
        return str(s.iloc[-1])
    except Exception:
        return "读取失败"


def _checks(snap: dict) -> dict:
    """核心源完整度。**只有全 True 才允许提交**，加分项缺失只告警。"""
    idx_ok = snap.get("index_ok") or {}
    br = snap.get("breadth") or {}
    lim = snap.get("limits") or {}
    return {
        # all_a（中证全指）必须齐：成交额强度与融资买入占比都依赖它，
        # 缺了它趋势层会静默掉到 unknown，而不是报错。
        "指数(中证)": all(idx_ok.get(k) for k in ("hs300", "zz500", "zz1000", "all_a")),
        "10Y国债(中债)": bool(snap.get("y10_ok")),
        "两融(东财)": bool(snap.get("margin_ok")),
        "全A列表(新浪)": bool(snap.get("list_ok")),
        f"均线广度≥{MIN_BREADTH}只": int(br.get("ok") or 0) >= MIN_BREADTH,
        "涨跌停池": lim.get("zt") is not None or lim.get("dt") is not None,
    }


def _report(snap: dict, elapsed: float) -> list:
    """打印一份人能读的体检报告，返回失败项。"""
    idx_ok = snap.get("index_ok") or {}
    br = snap.get("breadth") or {}
    lim = snap.get("limits") or {}
    checks = _checks(snap)

    # zz2000（微盘）/ div（红利）只是加分项：缺了分别只影响「微盘相对」与「红利读数」，
    # 不该让整份快照作废
    for _k, _what in (("zz2000", "微盘相对强度"), ("div", "红利相对强度")):
        if not idx_ok.get(_k):
            print(f"  WARN  指数 {_k} 缺失 —— {_what} 将置灰")

    # 中证一级行业（板块结构块）：缺了只让那一块置灰，不影响三层判级，所以只告警
    _sec = snap.get("sector_ok") or {}
    _sec_bad = [c for c, v in _sec.items() if not v]
    if _sec_bad:
        print(f"  WARN  行业指数缺失 {len(_sec_bad)}/{len(_sec)} —— 板块结构块会缺行")
    else:
        print(f"  OK    行业指数 {len(_sec)}/{len(_sec)}")

    print("=" * 56)
    print(f"快照完成，耗时 {elapsed:.1f}s   数据日 {snap.get('data_asof')}")
    print(f"  指数 as-of     {idx_ok}")
    print(f"  广度           {br.get('ma20_pct')}% / {br.get('ma60_pct')}%  "
          f"样本 {br.get('ok')}/{br.get('tried')}  as-of {br.get('as_of')}")
    print(f"  涨跌停         {lim.get('date')}  涨停 {lim.get('zt')} / 跌停 {lim.get('dt')}")
    print(f"  两融 as-of     {_margin_asof()}")
    print("-" * 56)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'FAIL'}  {k}")
    print("=" * 56)
    return [k for k, v in checks.items() if not v]


def _build(asof: str | None = None) -> int:
    t0 = time.time()
    # 先不落盘：要判断「今天到底有没有新交易数据」再决定写不写。
    snap = D.build_snapshot(write=False, asof=asof)
    bad = _report(snap, time.time() - t0)
    if bad:
        print(f"\n数据不完整：{', '.join(bad)}")
        print("不提交快照，保留上一份可用数据（页面会显示数据过期提示）。")
        return 1

    # 显式指定日期：绕过休市判断，直接写那天的快照（补缺口用）
    if asof:
        D.save_snapshot(snap, date.fromisoformat(asof))
        print(f"\n已按指定数据日 {asof} 写入快照（补抓模式，不判断休市）。")
        return 0

    # 休市日（法定节假日）的坑：各源都返回上一交易日的重复数据，指数 as-of 停在昨天。
    # 若照写不误，快照会按 as-of 命名 → 覆盖掉上一交易日那份，并把 fetched_at 刷成今天，
    # 让「今天到底跑没跑成」变得看不出来。所以直接不写、退出 0（休市不该让工作流变红）。
    today = D.today_cn()
    asof_day = snap.get("data_asof")
    if asof_day and asof_day != today.isoformat() and today.weekday() < 5:
        print(f"\n今日（{today}）没有新的交易数据：指数 as-of 仍是 {asof_day}。")
        print("  若今日是法定节假日 → 属正常，不生成快照（页面会显示上一交易日 + 休市说明）。")
        print(f"  若今日本该交易 → 说明中证/两融当日数据没更新，可手动补抓："
              f"python refresh_snapshot.py --asof {asof_day}")
        return 0
    D.save_snapshot(snap, date.fromisoformat(asof_day) if asof_day else None)
    print(f"已写入 {asof_day} 的快照。")
    return 0


def _prev_weekday(d: date) -> date:
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _ensure_last() -> int:
    """次日盘前补跑：上一个交易日的快照完整就什么都不做。

    判据是**文件是否存在 + 内部 checks 是否全过**，不是"跑没跑过"——
    因为文件可能来自一次中途失败的运行，存在但不完整。
    """
    target = _prev_weekday(D.today_cn())
    p = D.CACHE / f"snap_{target:%Y%m%d}.json"
    if p.exists():
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
            # 光有文件不够：文件名的日期必须和里面的数据日一致。
            # 2026-12-10 之前快照按运行日命名，snap_20261209.json 里装的其实是 12-08 的数据，
            # 只查 checks 会放行这种错位的文件。
            da = str(snap.get("data_asof") or "")
            if da and da != target.isoformat():
                print(f"{p.name} 的数据日是 {da}，不是 {target} → 重建")
                return _build()
            bad = [k for k, v in _checks(snap).items() if not v]
            if not bad:
                print(f"{target} 的快照已完整（{p.name}），补跑无需重建。")
                return 0
            print(f"{p.name} 存在但不完整：{', '.join(bad)} → 重建")
        except Exception as e:
            print(f"{p.name} 读取失败（{e}）→ 重建")
    else:
        print(f"缺 {p.name}（{target} 的快照没生成）→ 重建")
    return _build()


def main() -> int:
    if "--asof" in sys.argv:
        i = sys.argv.index("--asof")
        if i + 1 >= len(sys.argv):
            print("用法：python refresh_snapshot.py --asof YYYY-MM-DD")
            return 2
        return _build(asof=sys.argv[i + 1])
    if "--ensure-last" in sys.argv:
        return _ensure_last()
    return _build()


if __name__ == "__main__":
    sys.exit(main())
