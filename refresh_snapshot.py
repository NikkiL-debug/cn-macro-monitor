"""refresh_snapshot.py — 离线生成一份快照，并校验完整度。

四种模式
--------
`python refresh_snapshot.py --auto`          **定时任务入口**（默认）：按此刻该有哪天快照，
                                           已完整就秒退，缺/残才重建。幂等，重复触发安全。
`python refresh_snapshot.py`               盘后全量：抓取并生成当日（数据日）快照
`python refresh_snapshot.py --ensure-last` 只确认"上一个交易日"的快照完整，缺/残才重建
`python refresh_snapshot.py --asof DATE`   补抓最新可用那天的缺口（手动用），按日期取涨跌停与广度

为什么要有 --auto
-----------------
GitHub 的定时任务不可靠：2026-12-09 那班延迟 **15 小时**（晚上 21:40 的任务拖到次日上午才跑），
2026-12-10 21:40 与 12-11 08:45 两班**整班跳过**，数据直接停在 12-09。而延迟本身还会制造
第二种错：次日中午才跑的任务会把「今天上午的涨停池」配「昨天收盘的指数」写成一份缝合快照。

所以触发方式改成「外部定时器（cron-job.org）准点调 workflow_dispatch，GitHub 自带 schedule
当兜底」，并且**所有触发都跑同一个入口 `--auto`**：
  1) 按此刻算出「应该已经有哪天的快照」（21:45 之后要今天的，之前要上一工作日的）；
  2) 那天已经完整 → 立刻退出，一个数据源都不碰（所以一晚上触发五次只会有一次真抓取）；
  3) 缺/残 → 重建。重建时数据日由指数 as-of 决定（见 cn_data.build_snapshot），
     涨跌停和个股广度都按那一天取，所以无论几点跑都不会串味。

为什么要有校验
--------------
Actions 跑在海外机房，访问中证/中债/新浪可能偶发超时。若不校验就把残缺快照提交上去，
页面会悄悄变成"全是灰灯"而没人发现。所以这里只在核心源齐全时才返回 0（允许提交）；
否则返回 1，让工作流变红并保留上一份好数据 —— 页面会显示"数据过期"而不是假装正常。

退出码：0 可提交（含"已完整，无需抓取"）/ 1 数据不完整
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta

import cn_data as D

MIN_BREADTH = 120          # 广度样本低于此值视为不可用（目标 200）

# 「此刻该有今天快照」的分界线，与看板 expected_snapshot_date 的 21:45 必须一致：
# 页面在 21:45 之后才开始催当天的快照，脚本要是在 21:45 之前就去建今天的，
# 就会出现「页面说还该是昨天的、仓库里却已经有今天的」这种自相矛盾。
SETTLED_HM = 2145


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


def _build(asof: str | None = None, allow_prev: bool = False) -> int:
    """抓一次全量并决定要不要落盘。

    **allow_prev**：允许写「数据日早于今天」的快照。盘后全量时它必须为 False ——
    节假日各源都返回上一交易日的重复数据，照写会覆盖掉上一交易日那份、把 fetched_at
    刷成今天，让「今天到底跑没成」变得看不出来。但**补往日**时它必须为 True：
    08:45 的补跑拿到的 as-of 一定是昨天，不放开就永远写不进去（旧版就卡在这里，
    所谓的"盘前补跑"其实一行都没写过，只在日志里说"今日没有新的交易数据"）。
    """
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
    if asof_day and asof_day != today.isoformat() and today.weekday() < 5 and not allow_prev:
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


def expected_day(now: datetime) -> date:
    """「此刻应该已经有哪天的快照」。与看板 expected_snapshot_date 同一分界（21:45）。

    21:45 之后要当天的；其余时刻（含整个周末、周一早盘）要上一工作日的。
    分界不能提前到"数据落地时刻"（中证 18:00、两融 20:00）：那会让页面和脚本对
    「今天该不该有快照」给出不同答案，一个催、一个不建。
    """
    hm = now.hour * 100 + now.minute
    if now.weekday() < 5 and hm >= SETTLED_HM:
        return now.date()
    return _prev_weekday(now.date())


def snap_state(target: date) -> tuple[bool, str]:
    """目标日的快照是否「可以收工」。返回 (是否完整, 人话原因)。

    判据是**文件在 + 文件名的日期与内部 data_asof 一致 + checks 全过**，不是"跑没跑过"——
    文件可能来自一次中途失败的运行，存在但不完整；也可能名字对、里面装的是别的日子
    （2026-12-10 之前按运行日命名的老毛病）。
    """
    p = D.CACHE / f"snap_{target:%Y%m%d}.json"
    if not p.exists():
        return False, f"缺 {p.name}"
    try:
        snap = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"{p.name} 读取失败（{e}）"
    da = str(snap.get("data_asof") or "")
    if da and da != target.isoformat():
        return False, f"{p.name} 里装的是 {da} 的数据"
    bad = [k for k, v in _checks(snap).items() if not v]
    if bad:
        return False, f"{p.name} 不完整：{', '.join(bad)}"
    return True, f"{p.name} 已完整"


def _margin_last() -> date | None:
    """cache/margin.csv 里最后一天是哪天（读不到就 None）。"""
    try:
        import pandas as pd
        s = pd.read_csv(D.CACHE / "margin.csv")["date"]
        return pd.to_datetime(s).max().date()
    except Exception:
        return None


def _maybe_refresh_margin(target: date) -> None:
    """快照齐了、但两融还停在 target 之前 → 轻量补两融。

    2026-12-15 发现：两融 T 日值在当晚 21:45 根本拿不到（12-11 23:48、12-14 22:55
    两次实测东财都还停在 T-1），一般次日清晨才落地。于是每晚产出的快照，杠杆层必然
    比指数晚一个交易日 —— 得靠次日早晨那次触发把当天的两融补进来。

    代价只有几秒（只拉两融，不重抓 200 只个股），而且幂等：源还没更新时
    refresh_margin_only(min_new=...) 什么都不写，不会刷出没有数据变化的提交。
    """
    ml = _margin_last()
    if ml is None or ml >= target:
        return
    print(f"  快照已齐，但两融只到 {ml}（目标 {target}）→ 轻量补两融…")
    res = D.refresh_margin_only(min_new=target)
    if not res:
        print("  两融接口没返回，跳过（下轮再试）")
    elif res.get("skipped"):
        print(f"  两融源仍停在 {res.get('margin_as_of')}：当日值还没发布，本轮不动")
    else:
        print(f"  两融已补到 {res.get('margin_as_of')}（margin.csv 已更新，"
              f"{res.get('snapshot_file')} 记了 margin_refreshed_at）")


def _run_for(target: date, now: datetime) -> int:
    """目标日的快照齐了就不抓；不齐就重建。--auto 与 --ensure-last 共用这一段。"""
    ok, why = snap_state(target)
    if ok:
        print(f"目标数据日 {target}：{why} → 本轮不抓取（{now:%m-%d %H:%M}）。")
        _maybe_refresh_margin(target)
        return 0
    print(f"目标数据日 {target}：{why} → 重建（{now:%m-%d %H:%M}）。")
    # 目标日早于今天 = 补往日：必须允许写"数据日 != 今天"的快照，否则永远写不进去。
    return _build(allow_prev=(target != now.date()))


def _auto() -> int:
    """定时任务入口：按此刻该有的快照日决定做什么，幂等。

    一个晚上触发五次也只会有一次真抓取：第一次建成之后，后面四次都在
    `snap_state` 那一关就退出了，不碰指数/广度。唯一例外是两融：
    T 日晚 21:45 拿不到当日两融（常次日清晨才落地），所以次日早晨那次
    会单独轻量补一次两融（几秒），补完才真正收工。
    """
    now = datetime.now(D.CN_TZ)
    target = expected_day(now)
    print(f"[auto] 触发时刻 {now:%Y-%m-%d %H:%M} CST   目标数据日 {target}")
    return _run_for(target, now)


def _ensure_last() -> int:
    """只补上一个交易日（手动兜底；定时任务已改走 --auto）。"""
    now = datetime.now(D.CN_TZ)
    return _run_for(_prev_weekday(now.date()), now)


def main() -> int:
    if "--asof" in sys.argv:
        i = sys.argv.index("--asof")
        if i + 1 >= len(sys.argv):
            print("用法：python refresh_snapshot.py --asof YYYY-MM-DD")
            return 2
        return _build(asof=sys.argv[i + 1])
    if "--ensure-last" in sys.argv:
        return _ensure_last()
    if "--auto" in sys.argv:
        return _auto()
    return _build()


if __name__ == "__main__":
    sys.exit(main())
