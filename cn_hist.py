"""cn_hist.py — 用 CSV 把「历史判级」重建出来，落成 cache/state_hist.json。

为什么要有这个东西
------------------
状态跃迁追踪要回答「上次变化是哪天」，但归档里原本只有 snap_*.json，一期一天地攒，
现在只有 2 期，等于没有历史。而三层判级用到的指标里，**除了涨跌停家数与均线广度**，
其余全部来自 CSV（指数收盘/PE/成交额、中债 10Y、两融），CSV 覆盖 2016 至今 2656 个交易日
—— 历史完全可以回溯重建，不必等。

为什么不在页面里算
------------------
compute_metrics 单期实测 27ms，2656 期要 74s。放在页面里，每次缓存过期都要白等一分多钟。
所以拆成「离线建归档 + 页面读归档」：Actions 每天收盘后跑 build_state_hist.py 落盘，
页面只读 JSON，再现场重算最近几天（快照可能比归档新）。

怎么保证和页面同一套逻辑
------------------------
**不复制代码**。这里用 AST 从 cn_market_dashboard.py 里抽出纯函数与常量，
exec 到独立命名空间里执行 —— 和 selftest_cn.py 是同一个套路。
看板改了阈值/判级，重建出来的历史立刻跟着变，不会出现「归档按旧口径、页面按新口径」。
抽出失败（函数改名、被挪走）会直接抛异常，而不是静默产出错数据。

口径上的一个差别（有意为之）
----------------------------
页面算「今天的分位」用的是全样本排名；这里重建历史时把序列切到当天，
所以历史分位是**当日可见的时点分位**（point-in-time），没有用到未来数据。
两者在最近一期几乎一致（差 0～1 个百分点），越往前差得越多 —— 这是正确的方向：
历史状态应当按「当时能看到的分布」判，而不是按「今天回看」判。
"""
from __future__ import annotations

import ast
import io
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
SRC = BASE / "cn_market_dashboard.py"
CACHE = BASE / "cache"
OUT = CACHE / "state_hist.json"

# 只抽纯函数：不碰 streamlit、不读文件、不依赖页面里的全局变量。
PURE_FUNCS = {
    "grade_high_bad", "grade_low_bad", "grade_band", "grade_rz5d", "worst_of",
    "pct_rank", "pct_rank_series", "fmt", "_pct_s",
    "fmt_dir", "join_deltas", "delta_n", "_hist_val_delta",
    "style_state", "div_state", "decide", "compute_metrics",
    "diff_snapshots", "detect_state_transitions", "_noise_masks", "_dir_of",
}
PURE_ASSIGN = {"TH", "LEVEL_RANK", "LAYER_META", "LEVEL_HEX",
               "G_KEYS", "LEVEL_CN", "ITEM_CN"}

LAYERS = ("leverage", "valuation", "trend")


def load_logic(src: Path = SRC) -> dict:
    """把看板里的纯逻辑抽出来，在独立命名空间里执行。"""
    tree = ast.parse(io.open(src, encoding="utf-8").read())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in PURE_FUNCS:
            nodes.append(node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in PURE_ASSIGN:
                    nodes.append(node)
    ns: dict = {"pd": pd, "date": date, "datetime": datetime, "timedelta": timedelta}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<cn_hist>", "exec"), ns)
    missing = (PURE_FUNCS | PURE_ASSIGN) - set(ns)
    if missing:
        raise RuntimeError(f"从 {src.name} 抽不出这些符号：{sorted(missing)}")
    return ns


def _read_csv(name: str) -> pd.DataFrame | None:
    """与页面 _read_csv 同口径：去重 + 升序，否则 rolling / iloc[-1] 会算反。"""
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


def load_data() -> tuple[dict, pd.DataFrame | None, pd.DataFrame | None]:
    idx = {k: _read_csv(f"idx_{k}") for k in ("hs300", "zz1000", "all_a", "zz2000", "div")}
    return idx, _read_csv("cn10y"), _read_csv("margin")


def load_snaps() -> dict:
    """{日期字符串: 快照对象}。只有这些日子才有涨跌停家数与均线广度。"""
    out = {}
    for f in sorted(CACHE.glob("snap_*.json")):
        d = f.stem.replace("snap_", "")
        if len(d) != 8 or not d.isdigit():
            continue
        try:
            out[f"{d[:4]}-{d[4:6]}-{d[6:8]}"] = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
    return out


def date_axis(idx: dict, snaps: dict) -> list:
    """交易日轴 = CSV 里的交易日 ∪ 快照日期。

    必须取并集：快照可能比 CSV 新一天（Actions 先写快照、CSV 次日才补齐；
    本地也常出现「指数停在昨天、快照已是今天」），只按 CSV 取会漏掉最新一期，
    而最新一期正是跃迁追踪最需要的。
    """
    ds = set()
    a = idx.get("all_a")
    if a is not None and not a.empty:
        ds |= {d.date().isoformat() for d in a["date"]}
    ds |= set(snaps.keys())
    return sorted(ds)


def build(start: str = "2016-01-01", verbose: bool = True) -> dict:
    """重建整段历史判级。返回可直接落盘的 dict。"""
    logic = load_logic()
    cm, dec = logic["compute_metrics"], logic["decide"]
    idx, y10, mg = load_data()
    snaps = load_snaps()
    axis = [d for d in date_axis(idx, snaps) if d >= start]
    if not axis:
        raise RuntimeError("没有可用交易日，检查 cache/ 下的 CSV")

    entries = []
    for ds in axis:
        ts = pd.Timestamp(ds)
        try:
            mm = cm(
                {k: (v[v["date"] <= ts] if v is not None and not v.empty else v)
                 for k, v in idx.items()},
                y10[y10["date"] <= ts] if y10 is not None else None,
                mg[mg["date"] <= ts] if mg is not None else None,
                snaps.get(ds) or {},
            )
            dv = dec(mm["M"])
        except Exception as e:                      # 单期失败不该毁掉整段历史
            if verbose:
                print(f"  WARN {ds} 跳过：{type(e).__name__}: {e}")
            continue
        entries.append({
            "date": ds,
            **{k: dv["level"].get(k) for k in LAYERS},
            "items": dv.get("items") or {},
            # 只存「CSV 里没有」的那两个读数：跌停家数、均线广度。
            # 其余指标随时能从 CSV 重算，没必要在归档里存一份快照副本。
            "vals": {k: mm.get(k) for k in ("zt", "dt", "ma20", "ma60")},
        })

    doc = {
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "start": entries[0]["date"] if entries else None,
        "end": entries[-1]["date"] if entries else None,
        "n": len(entries),
        "n_snap": sum(1 for e in entries if (e["vals"] or {}).get("ma60") is not None),
        "entries": entries,
    }
    if verbose:
        _report(doc, logic, entries)
    return doc


def _report(doc: dict, logic: dict, entries: list) -> None:
    from collections import Counter
    print("=" * 60)
    print(f"历史判级重建：{doc['n']} 期  {doc['start']} → {doc['end']}")
    print(f"  含均线广度的期数：{doc['n_snap']}（其余期趋势层为 unknown，属预期）")
    for lk in LAYERS:
        c = Counter(e.get(lk) for e in entries)
        print(f"  {lk:<10} " + "  ".join(f"{k}={v}" for k, v in
                                        sorted(c.items(), key=lambda x: str(x[0]))))
    tr = logic["detect_state_transitions"](entries, date.fromisoformat(doc["end"]))
    last = tr.get("last") or {}
    if tr["status"] in ("latest", "past"):
        print(f"  最近一次跃迁：{last.get('date')}  "
              + "；".join(c["txt"] for c in last.get("layer_changes") or [])
              + (f"  [细项] {'、'.join(c['txt'] for c in last.get('item_changes') or [])}"
                 if last.get("item_changes") else ""))
    else:
        print(f"  最近一次跃迁：{tr['status']}  {last}")
    print("=" * 60)


def dump(doc: dict, path: Path = OUT) -> None:
    """一条记录一行的 JSON。

    不用 json.dumps(indent=None) 一把压缩：那样整个文件是一行，每天新增一天就会
    把 700KB 全量重写进 git 历史（一年 ~250MB）。一行一记录时，日常提交的 diff
    只有末尾新增的那一条。
    """
    head = {k: v for k, v in doc.items() if k != "entries"}
    lines = ["{",
             ",".join(f'"{k}":{json.dumps(v, ensure_ascii=False)}' for k, v in head.items()) + ",",
             '"entries":[']
    body = [json.dumps(e, ensure_ascii=False, sort_keys=True) for e in doc["entries"]]
    lines.append(",\n".join(body))
    lines += ["]", "}"]
    # 显式 newline="\n"：Windows 上默认会把 \n 翻成 \r\n，本地写一次、Actions 写一次，
    # 两边行尾不一致会在 git 里制造无意义的整文件改动。
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    doc = build()
    dump(doc)
    kb = OUT.stat().st_size / 1024
    print(f"已写入 {OUT.name}  {doc['n']} 期  {kb:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
