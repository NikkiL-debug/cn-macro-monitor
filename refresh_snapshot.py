"""refresh_snapshot.py — 离线生成一份快照，并校验完整度。

用途
----
GitHub Actions 每天收盘后跑一次，产出 cache/ 下的快照与 CSV 并提交进仓库；
页面上线后直接读这份快照，访客不用等 5 分钟的抓取。

为什么要有校验
--------------
Actions 跑在海外机房，访问中证/中债/新浪可能偶发超时。若不校验就把残缺快照提交上去，
页面会悄悄变成"全是灰灯"而没人发现。所以这里只在核心源齐全时才返回 0（允许提交）；
否则返回 1，让工作流变红并保留上一份好数据 —— 页面会显示"数据过期"而不是假装正常。

退出码：0 可提交 / 1 数据不完整
"""
from __future__ import annotations

import sys
import time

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


def main() -> int:
    t0 = time.time()
    snap = D.build_snapshot()
    el = time.time() - t0

    idx_ok = snap.get("index_ok") or {}
    br = snap.get("breadth") or {}
    lim = snap.get("limits") or {}

    checks = {
        # all_a（中证全指）必须齐：成交额强度与融资买入占比都依赖它，
        # 缺了它趋势层会静默掉到 unknown，而不是报错。
        "指数(中证)": all(idx_ok.get(k) for k in ("hs300", "zz500", "zz1000", "all_a")),
        "10Y国债(中债)": bool(snap.get("y10_ok")),
        "两融(东财)": bool(snap.get("margin_ok")),
        "全A列表(新浪)": bool(snap.get("list_ok")),
        f"均线广度≥{MIN_BREADTH}只": int(br.get("ok") or 0) >= MIN_BREADTH,
        "涨跌停池": lim.get("zt") is not None or lim.get("dt") is not None,
    }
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
    print(f"快照完成，耗时 {el:.1f}s")
    print(f"  指数 as-of     {idx_ok}")
    print(f"  广度           {br.get('ma20_pct')}% / {br.get('ma60_pct')}%  "
          f"样本 {br.get('ok')}/{br.get('tried')}  as-of {br.get('as_of')}")
    print(f"  涨跌停         {lim.get('date')}  涨停 {lim.get('zt')} / 跌停 {lim.get('dt')}")
    print(f"  两融 as-of     {_margin_asof()}")
    print("-" * 56)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'FAIL'}  {k}")
    print("=" * 56)

    bad = [k for k, v in checks.items() if not v]
    if bad:
        print(f"\n数据不完整：{', '.join(bad)}")
        print("不提交快照，保留上一份可用数据（页面会显示数据过期提示）。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
