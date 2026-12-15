"""
cn_data.py — A 股宏观状态看板的数据层（独立可测，不依赖 Streamlit）

设计原则
--------
1. 每个源都实测过；失败一律返回 None 或空，由上层判 unknown，绝不静默填默认值。
2. 全局限速 + 重试：东财 push2 曾因 60 页连续请求被封 IP（HTTP 000），
   所以这里所有批量请求都带间隔，且不做无缓存的高频循环。
3. 数据一律带 as-of：指标是"哪天的"，比"什么时候抓的"更重要。

数据源（2026-12 实测）
---------------------
  中证指数官网 index-perf      → 指数行情 + 滚动 PE，10 年历史
  中债 cbweb-pbc-web/historyQuery → 10Y 国债收益率，10 年历史
  东财 datacenter RPTA_RZRQ   → 两融余额 / 净买入 / 占流通市值
  东财 push2ex getTopicZTPool → 当日涨停池（push2 行情接口已封，此域名仍可用）
  新浪 Market_Center          → 全 A 列表（价格/涨跌幅/PE/PB/流通市值/换手率）
  腾讯 web.ifzq.gtimg.cn      → 个股日线（前复权），用于均线广度
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
CACHE = BASE / "cache"
CACHE.mkdir(exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
CN_TZ = ZoneInfo("Asia/Shanghai")

# 全局节流：任何两个请求之间至少间隔 MIN_GAP 秒（跨线程共享）
# 2026-12-07 教训：腾讯 fqkline 300 只 / 并发 10 直接把 IP 打到 501 WAF；
# 东财 push2 60 页连发也被封（HTTP 000）。所以这里宁可慢，也不并发猛冲。
_MIN_GAP = 0.2
_lock = Lock()
_last_req = [0.0]


def _throttle() -> None:
    with _lock:
        wait = _MIN_GAP - (time.time() - _last_req[0])
        if wait > 0:
            time.sleep(wait)
        _last_req[0] = time.time()


def _get(url: str, params: dict | None = None, *, headers: dict | None = None,
         timeout: int = 20, retries: int = 3, encoding: str | None = None):
    """带节流与指数退避的 GET。全部失败返回 None。"""
    h = dict(UA)
    if headers:
        h.update(headers)
    for i in range(retries):
        try:
            _throttle()
            r = requests.get(url, params=params, headers=h, timeout=timeout)
            if r.status_code != 200:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            if encoding:
                return r.content.decode(encoding, errors="ignore")
            return r
        except Exception:
            if i == retries - 1:
                return None
            time.sleep(1.2 * (2 ** i))
    return None


def today_cn() -> date:
    return datetime.now(CN_TZ).date()


# =========================================================
# 1. 指数行情 + 滚动 PE（中证官网）
# =========================================================
# all_a = 中证全指（000985），5100+ 只，是「全 A 成交额」最干净的公开口径：
#   上证综指只有沪市、深证成指只有 500 只，都没法代表全市场；
#   而沪深300 会被国家队 ETF 扫货顶到 2x，用它判情绪高潮会系统性误判。
# zz2000 = 中证2000（932000），微盘代表，用于捕捉 2024-01 那种微盘流动性踩踏。
# div = 中证红利（000922）。它和规模因子的相关性只有 0.03（实测 20 日相对强度），
#   是**正交**的一维：回答"资金是去做防御了，还是无差别抛售"，规模因子回答不了。
#   不要拿它当分母——波动率 14.7%，是六条里最低的，做基准会把信号放大到失真。
INDEX_CODES = {"hs300": "000300", "zz500": "000905", "zz1000": "000852",
               "all_a": "000985", "zz2000": "932000", "div": "000922"}
INDEX_NAMES = {"hs300": "沪深300", "zz500": "中证500", "zz1000": "中证1000",
               "all_a": "中证全指", "zz2000": "中证2000", "div": "中证红利"}

# 中证一级行业（10 个）——板块维度只做「结构观察」，绝不进三层判级。
# 选它而不是申万一级（31 个）的原因：同一套 index-perf 接口就能拿到 2016 起的
# close/pe/amount，零新依赖、零反爬；申万官网反爬、东财 push2 从本机取不到（实测空返回）。
SECTOR_CODES = {
    "000928": "能源", "000929": "原材料", "000930": "工业", "000931": "可选消费",
    "000932": "主要消费", "000933": "医药卫生", "000934": "金融地产",
    # 000936 官方一级行业名是「通信服务」（中证行业分类 2021 版），旧称「电信业务」。
    # 它装的不只是运营商：光模块/光器件（中际旭创、新易盛、天孚）和传媒（分众）都在这里，
    # 光模块反而不在「信息技术」里 —— 这是最容易被误读的一处，页面加了气泡说明。
    "000935": "信息技术", "000936": "通信服务", "000937": "公用事业",
}


def fetch_index_history(code: str, start: str = "20160101", end: str | None = None) -> pd.DataFrame | None:
    """返回 DataFrame[date, close, pe, amount]。中证官网的 `peg` 字段即滚动市盈率。"""
    end = end or today_cn().strftime("%Y%m%d")
    r = _get("https://www.csindex.com.cn/csindex-home/perf/index-perf",
             {"indexCode": code, "startDate": start, "endDate": end}, timeout=30)
    if r is None:
        return None
    try:
        rows = (r.json() or {}).get("data") or []
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["tradeDate"], format="%Y%m%d")
        for c in ("close", "peg", "tradingValue"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[["date", "close", "peg", "tradingValue"]].rename(
            columns={"peg": "pe", "tradingValue": "amount"})
        df = df.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date")
        return df.reset_index(drop=True)
    except Exception:
        return None


# =========================================================
# 2. 10Y 国债收益率（中债，按年分段，单次跨度须 < 1 年）
# =========================================================
def fetch_cn10y(years: range | None = None) -> pd.DataFrame | None:
    """返回 DataFrame[date, y10]，单位 %。"""
    years = years or range(2016, today_cn().year + 1)
    frames = []
    for y in years:
        s, e = f"{y}-01-01", f"{y}-12-31"
        if y == today_cn().year:
            e = today_cn().isoformat()
        r = _get("https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery",
                 {"startDate": s, "endDate": e, "gjqx": "0", "qxId": "ycqx", "locale": "cn_ZH"},
                 timeout=25)
        if r is None:
            continue
        try:
            import io
            raw = r.text.replace("&nbsp", "")
            t = pd.read_html(io.StringIO(raw), header=0)[1]
            t = t[t["曲线名称"].astype(str).str.contains("国债")]
            t["date"] = pd.to_datetime(t["日期"], errors="coerce")
            t["y10"] = pd.to_numeric(t["10年"], errors="coerce")
            frames.append(t[["date", "y10"]].dropna())
        except Exception:
            continue
    if not frames:
        return None
    g = pd.concat(frames).drop_duplicates("date").sort_values("date")
    return g.reset_index(drop=True)


# =========================================================
# 3. 两融（东财 datacenter，2010 至今）
# =========================================================
def fetch_margin(pages: int = 12, page_size: int = 500) -> pd.DataFrame | None:
    """返回 DataFrame[date, rzye, rzjme, rzyezb, ltsz, rzmre]，金额单位：元。

    rzmre = 融资买入额。存量占比（rzyezb）2016 年后被流通市值扩容摊平在 2.0–2.6%，
    几乎摸不到过热线；rzmre ÷ 全A成交额才是灵敏的短线情绪流量指标。
    """
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    rows = []
    for p in range(1, pages + 1):
        r = _get(url, {
            "reportName": "RPTA_RZRQ_LSHJ", "columns": "ALL", "source": "WEB", "client": "WEB",
            "sortColumns": "DIM_DATE", "sortTypes": "-1", "pageNumber": p, "pageSize": page_size,
        }, timeout=20)
        if r is None:
            break
        try:
            d = (r.json() or {}).get("result") or {}
            data = d.get("data") or []
        except Exception:
            break
        if not data:
            break
        rows.extend(data)
        if len(rows) >= (d.get("count") or 0):
            break
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["DIM_DATE"])
    for c in ("RZYE", "RZJME", "RZYEZB", "LTSZ", "RZMRE"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = pd.NA
    df = df[["date", "RZYE", "RZJME", "RZYEZB", "LTSZ", "RZMRE"]].rename(
        columns={"RZYE": "rzye", "RZJME": "rzjme", "RZYEZB": "rzyezb",
                 "LTSZ": "ltsz", "RZMRE": "rzmre"})
    return df.dropna(subset=["date"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)


# =========================================================
# 4. 全 A 列表（新浪，按流通市值降序，单页上限 100）
# =========================================================
def fetch_all_list(pages: int = 8) -> pd.DataFrame | None:
    """返回 DataFrame[symbol, code, name, price, chg, nmc, pe, pb, turnover, amount]。
    nmc = 流通市值（万元）。pages=8 → 约 800 只（流通市值最大）。"""
    url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData"
    hdr = {"Referer": "https://finance.sina.com.cn"}
    out = []
    for p in range(1, pages + 1):
        txt = _get(url, {"page": p, "num": 100, "sort": "nmc", "asc": 0, "node": "hs_a"},
                   headers=hdr, timeout=20, encoding="gbk")
        if not txt:
            break
        try:
            rows = json.loads(txt)
        except Exception:
            break
        if not rows:
            break
        out.extend(rows)
    if not out:
        return None
    df = pd.DataFrame(out)
    keep = ["symbol", "code", "name", "trade", "changepercent", "nmc", "per", "pb", "turnoverratio", "amount"]
    df = df[[c for c in keep if c in df.columns]].rename(columns={
        "trade": "price", "changepercent": "chg", "per": "pe", "pb": "pb",
        "turnoverratio": "turnover", "amount": "amount"})
    for c in ("price", "chg", "nmc", "pe", "pb", "turnover", "amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["price", "chg", "nmc"])
    return df.reset_index(drop=True)


# =========================================================
# 5. 涨停池（东财 push2ex）
# =========================================================
def _limit_pool_one(api: str, extra: dict, day: date) -> tuple[int | None, str | None]:
    """返回 (家数, 接口的 qdate)。

    `date` 参数**是有效的**（2026-12-10 复核：20261208→108/4、20261209→53/7、
    20261210→59/1、周末→0），qdate 只是"查询日"（恒等于今天），不能当数据日期用。
    见 resolve_limit_date。
    """
    params = {"ut": "7eea3edcaed734bea9cbfc24409ed989", "dpt": "wz.ztzt",
              "Pageindex": 0, "pagesize": 5, "date": day.strftime("%Y%m%d")}
    params.update(extra)
    r = _get(f"https://push2ex.eastmoney.com/{api}", params, timeout=15, retries=2)
    if r is None:
        return None, None
    try:
        d2 = (r.json() or {}).get("data") or {}
        tc = d2.get("tc")
        return (None if tc is None else int(tc)), (str(d2.get("qdate")) if d2.get("qdate") else None)
    except Exception:
        return None, None


def _prev_weekday(d: date) -> date:
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def resolve_limit_date(requested: date, now: datetime) -> date:
    """把「请求日期 / 此刻」收敛成可信的数据日期。**不看 qdate**。

    2026-12-10 复核推翻了上一版结论。实测 `date` 参数是有效的：
        20261208 → 108/4（与已知 12-08 收盘一致）
        20261209 → 53/7（连查两次一致）
        20261210 → 59/1
        20261205 / 20261206（周末）→ 0，20261203 → 88
    之前看着像"接口不理会 date"，是因为我们**永远在请求今天**，而响应里的 `qdate`
    恰好也等于今天。qdate 是查询日，不是数据日 —— 拿它当日期戳必然把历史数据记成今天。

    唯一需要修正的情形：**09:30 之前请求"今天"**。那时今天的池子还不存在，接口回退给
    上一交易日的收盘池，所以要归到上一交易日 —— 旧版漏了这一步，把 12-08 的 108 家
    记成了 12-09，页面因此挂出一条假的「涨停取 12-09、指数取 12-08」告警。
    """
    real = requested
    if real == now.date() and (now.hour, now.minute) < (9, 30):
        real = _prev_weekday(real)
    return real


def fetch_limit_pools(d: date | None = None, back: int = 4,
                      trade_days: set | None = None) -> dict | None:
    """涨停池 + 跌停池（东财 push2ex）。已按板块规则判定，比用涨跌幅近似准。

    push2ex 会间歇性抽风（实测同一天可返回 data=None），且周末/节假日请求当日必然空。
    所以按「今天 → 往前逐个工作日」回退，最多 back 个交易日；拿到就锁定那一天并标注，
    绝不把「抓不到」填成 0 —— 0 家涨停和「没有数据」在信号上是相反的。

    **trade_days**：可选的交易日集合。给了才拦得住**法定节假日**这个坑 ——
    节假日是工作日但休市，接口对那天返回 0/0，旧版把 0 当有效值收下，快照就会记
    「涨停 0、跌停 0」，而跌停家数是杠杆层判级项，dt=0 会让杠杆层偏乐观。
    周末有 weekday<5 挡着，节假日没有，只能靠日历。判据要同时满足「接口给 0/0」+
    「日历里没有这天」，只满足一条都不拦（真实交易日也可能出现 0 涨停）。
    """
    cur = d or today_cn()
    tried = []
    for _ in range(back):
        if cur.weekday() < 5:
            zt, _q1 = _limit_pool_one("getTopicZTPool", {"sort": "fbt:asc"}, cur)
            dt, _q2 = _limit_pool_one("getTopicDTPool", {"sort": "fund:asc"}, cur)
            tried.append(cur.isoformat())
            if zt is not None or dt is not None:
                _empty = not zt and not dt
                _off_cal = trade_days is not None and cur not in trade_days
                if not (_empty and _off_cal):
                    real = resolve_limit_date(cur, datetime.now(CN_TZ))
                    return {"date": real.strftime("%Y%m%d"), "zt": zt, "dt": dt,
                            "tried": tried,
                            "stale_days": max(0, (today_cn() - real).days)}
        cur -= timedelta(days=1)
    return None


# =========================================================
# 6. 个股日线 → 均线状态（腾讯，前复权）
# =========================================================
def _one_ma(symbol: str, bars: int = 65, asof: date | None = None) -> dict | None:
    """新浪日线（不复权）。除权日会造成跳空，200 只里同日除权极少，对占比影响可忽略。

    **asof**：把 K 线截到某一天收盘，用来回溯补算历史广度。新浪只给"最近 N 根"，
    所以 asof 越往前需要越多 bars（补算时自动放宽到 70 根，够 MA60 用）。
    """
    if asof is not None:
        bars = max(bars, 70)
    r = _get("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
             {"symbol": symbol, "scale": 240, "ma": "no", "datalen": bars},
             headers={"Referer": "https://finance.sina.com.cn"}, timeout=12, retries=2)
    if r is None:
        return None
    try:
        rows = json.loads(r.text)
        if asof is not None:
            _cut = asof.isoformat()[:10]
            rows = [x for x in rows if str(x.get("day") or "")[:10] <= _cut]
        if not rows:
            return None
        closes = [float(x["close"]) for x in rows if x.get("close")]
        if len(closes) < 20:
            return None
        last = closes[-1]
        ma20 = sum(closes[-20:]) / 20
        ma60 = sum(closes[-60:]) / 60 if len(closes) >= 60 else None
        return {"symbol": symbol, "last": last, "ma20": ma20, "ma60": ma60,
                "above20": last > ma20,
                "above60": (last > ma60) if ma60 is not None else None,
                "bars": len(closes), "last_date": rows[-1].get("day")}
    except Exception:
        return None


def fetch_ma_breadth(symbols: list[str], workers: int = 4,
                     asof: date | None = None) -> dict:
    """对给定 symbol 列表算 MA20 / MA60 上方占比。失败标的单独计数，不进分母。

    asof 用于回溯补算某一天的广度（见 _one_ma）。**不传就是"最新一根"**，
    这在 15:05 抓快照时会踩坑：那天个股日线还没落定，算出来的广度是前一天的，
    却盖着今天的戳。2026-12-08 的 47.59% 就是这么来的（真值 59.5%）。
    """
    t0 = time.time()
    _fn = (lambda s: _one_ma(s, asof=asof)) if asof is not None else _one_ma
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(_fn, symbols))
    ok = [r for r in res if r]
    if not ok:
        return {"error": "全部失败", "tried": len(symbols), "ok": 0}
    a20 = [r for r in ok if r["above20"] is not None]
    a60 = [r for r in ok if r["above60"] is not None]
    dates = [r["last_date"] for r in ok if r.get("last_date")]
    return {
        "ma20_pct": round(sum(1 for r in a20 if r["above20"]) / len(a20) * 100, 2) if a20 else None,
        "ma60_pct": round(sum(1 for r in a60 if r["above60"]) / len(a60) * 100, 2) if a60 else None,
        "valid20": len(a20), "valid60": len(a60),
        "tried": len(symbols), "ok": len(ok),
        "as_of": max(dates) if dates else None,
        "elapsed": round(time.time() - t0, 1),
    }


# =========================================================
# 7. 涨跌停统计（用全 A 列表的涨跌幅 + 板块涨跌幅限制推算）
# =========================================================
def limit_stats(all_df: pd.DataFrame) -> dict:
    """按板块涨跌幅限制判定涨停/跌停。ST 5%、创业板/科创板 20%、北交所 30%、其余 10%。"""
    if all_df is None or all_df.empty:
        return {"zt": None, "dt": None, "up": None, "down": None, "median_chg": None}
    df = all_df.copy()
    code = df["code"].astype(str)
    cap = pd.Series(10.0, index=df.index)
    cap[code.str.startswith(("300", "301", "688"))] = 20.0
    cap[code.str.startswith(("8", "4", "9"))] = 30.0
    if "name" in df.columns:
        cap[df["name"].astype(str).str.contains("ST")] = 5.0
    chg = df["chg"]
    zt = int((chg >= cap - 0.6).sum())
    dt = int((chg <= -(cap - 0.6)).sum())
    return {
        "zt": zt, "dt": dt,
        "up": int((chg > 0).sum()), "down": int((chg < 0).sum()),
        "median_chg": round(float(chg.median()), 2),
        "total": int(len(df)),
    }


# =========================================================
# 8. 一次性快照（带本地缓存，当日只抓一次）
# =========================================================
def _cache_path(name: str, d: date | None = None) -> Path:
    return CACHE / f"{name}_{(d or today_cn()).strftime('%Y%m%d')}.json"


def save_snapshot(snap: dict, d: date | None = None) -> None:
    p = _cache_path("snap", d)
    try:
        p.write_text(json.dumps(snap, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass


def snapshot_asof(idx: dict) -> date | None:
    """快照该按**数据日**命名，不按运行日。

    2026-12-10 踩到的：12:05 跑了一次（GitHub 定时任务延迟 15 小时补跑），
    指数还是 12-09 收盘，文件却叫 snap_20261210.json。后果有两个：
      1) `_hist_dates()` 会把 12-10 当成"有快照的交易日"，归档里多一条与 12-09 完全相同的状态；
      2) "今天有没有快照"的判断被它骗过 —— 明明装的是昨天数据，却不报"数据落后"。
    更根本的是：**补跑必然发生在第二天早上**，按运行日命名就一定会错位。

    所以取名用指数 as-of（六个宽基里最新的那天），拿不到才退回运行日。
    """
    ds = []
    for df in (idx or {}).values():
        try:
            if df is not None and not df.empty:
                ds.append(df["date"].iloc[-1].date())
        except Exception:
            continue
    return max(ds) if ds else None


def cached_trade_days(name: str = "idx_hs300") -> set:
    """从本地 CSV 读交易日历（不联网）。

    两个用途：① 节假日判定（休市日接口给 0/0，见 fetch_limit_pools）；
    ② 回溯补算历史广度（见 fetch_ma_breadth 的 asof）。读不到就返回空集，
    调用方必须把空集当"不知道"，不能当"没有交易日"。
    """
    try:
        df = pd.read_csv(CACHE / f"{name}.csv", parse_dates=["date"])
        return set(df["date"].dt.date)
    except Exception:
        return set()


def load_snapshot(d: date | None = None) -> dict | None:
    p = _cache_path("snap", d)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_latest_snapshot() -> dict | None:
    """读最近一份快照（不限当日）。

    云端容器重启后文件系统是干净的，所以仓库里提交的 cache/snap_*.json 就是"第一屏"的数据源：
    有它才能做到秒开；没有它，第一个访客要等约 5 分钟的全量抓取。
    """
    files = sorted(CACHE.glob("snap_*.json"))
    for p in reversed(files):
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(snap, dict) and snap.get("done"):
                snap.setdefault("snapshot_file", p.name)
                return snap
        except Exception:
            continue
    return None


def build_snapshot(breadth_n: int = 200, write: bool = True,
                   asof: str | None = None) -> dict:
    """抓取一次全量快照。任何子项失败 → 该字段为 None（上层判 unknown），不编造。

    write=False 时不落盘：`refresh_snapshot.py` 要先判断「今天到底有没有新交易数据」
    再决定写不写 —— 法定节假日跑出来的是上一交易日的重复数据，写下去等于凭空多一期。

    asof="YYYY-MM-DD"：**补抓最新可用那天的缺口**。定时任务被 GitHub 延迟/跳过时用。
    它会按日期取涨跌停、把个股 K 线截到那天算广度 —— 否则盘中补抓会把「今天半成品」
    当成收盘数写进去（2026-12-10 就是这么把 12-09 的池子丢掉的）。

    **asof 不传 = 自动钉在指数 as-of 上**（2026-12-11 起）。以前不传就按「今天」去取涨跌停
    和个股日线，而这两样在盘中都是半成品：涨停池是实时快照、个股日线只走了一半。
    定时任务被 GitHub 拖到次日中午才跑时（实测 15 小时延迟），写出来的快照就是
    「指数取昨天收盘、涨跌停取今天上午」的缝合体。钉在指数 as-of 上之后，
    数据日只有一个来源，延迟多久都不会串味。
    """
    snap: dict = {"fetched_at": datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")}

    idx = {}
    for k, code in INDEX_CODES.items():
        idx[k] = fetch_index_history(code)
    snap["index_ok"] = {k: (v is not None and not v.empty) for k, v in idx.items()}
    for k, v in idx.items():
        if v is not None and not v.empty:
            v.to_csv(CACHE / f"idx_{k}.csv", index=False)

    y = fetch_cn10y()
    if y is not None and not y.empty:
        y.to_csv(CACHE / "cn10y.csv", index=False)
    snap["y10_ok"] = y is not None and not y.empty

    m = fetch_margin()
    if m is not None and not m.empty:
        m.to_csv(CACHE / "margin.csv", index=False)
    snap["margin_ok"] = m is not None and not m.empty

    lst = fetch_all_list(pages=4)
    if lst is not None and not lst.empty:
        lst.to_csv(CACHE / "all_list.csv", index=False)
    snap["list_ok"] = lst is not None and not lst.empty

    # 涨跌停池：把刚抓到的指数日期当交易日历传进去，拦住「节假日接口返回 0/0」那个坑。
    _td = set()
    for _v in idx.values():
        try:
            if _v is not None and not _v.empty:
                _td |= set(_v["date"].dt.date)
        except Exception:
            continue
    # asof：显式指定数据日（补抓历史缺口用）。不传则钉在指数 as-of 上（见函数头注释）。
    _want = date.fromisoformat(asof) if asof else None
    _latest = snapshot_asof(idx)
    if _want is None:
        _want = _latest
    if _want and _latest and _want != _latest:
        raise ValueError(f"指定的数据日 {_want} 与指数最新日 {_latest} 不一致："
                         f"补抓只能补「最新可用那天」，更早的缺口需要单独处理")
    snap["limits"] = fetch_limit_pools(d=_want, trade_days=_td or None)

    # 中证一级行业：板块结构观察用。缺一两个不影响主判级，所以只记录 ok 状态。
    sec_ok = {}
    for code in SECTOR_CODES:
        df = fetch_index_history(code)
        sec_ok[code] = df is not None and not df.empty
        if sec_ok[code]:
            df.to_csv(CACHE / f"sec_{code}.csv", index=False)
    snap["sector_ok"] = sec_ok

    if lst is not None and not lst.empty:
        top = lst.nlargest(min(breadth_n, len(lst)), "nmc")
        # 盘中跑时新浪日线可能已经带出今天那根半成品，所以显式 asof 必须传下去。
        snap["breadth"] = fetch_ma_breadth(top["symbol"].tolist(), asof=_want)
    else:
        snap["breadth"] = {"error": "无股票列表"}

    snap["done"] = True
    # 按数据日命名（见 snapshot_asof 的注释）。拿不到 as-of 时退回运行日，
    # 但那种情况下上面的 checks 也会失败、不会提交，所以不会把错位的文件留在仓库里。
    asof_day = _want or _latest
    snap["data_asof"] = asof_day.isoformat() if asof_day else None
    if write:
        save_snapshot(snap, asof_day)
    return snap


def refresh_margin_only(min_new: date | None = None) -> dict | None:
    """只重拉两融 CSV，不重跑 200 只个股广度。

    **2026-12 起不再是定时任务**：19:20/21:10 两班合并成 21:45 一班。
    保留这个函数给两处用：① 手动救急 `python cn_data.py --margin-only`；
    ② 次日早晨的 `--auto` 发现「快照齐了但两融仍停在 T-1」时自动补一次（见 refresh_snapshot）。

    为什么早晨必须补：两融 T 日值在当晚 21:45 拿不到（2026-12-11 23:48、12-14 22:55
    两次实测东财都还停在 T-1），一般次日清晨才落地。所以 21:45 那份快照的杠杆层必然
    是 T-1 口径，得靠早晨这一下把 T 日两融补进来。

    关键约束：
    1) 绝不生成当日新的 snap_YYYYMMDD.json，也不改原快照的 fetched_at——
       否则盘前就会把「今天」写进 _hist_dates()，导致看板误判今天已有收盘快照。
    2) 只更新 cache/margin.csv，并在原最新快照里记录 margin_refreshed_at；
       看板的 _HIST_SIG 监听了 margin.csv 的 mtime，刷新后会自动重算尾部 5 天状态。
    3) **min_new**：只要「不早于这一天」的新行。源还没更新到那天时什么都不写 ——
       否则每轮补跑都会改一次快照里的 margin_refreshed_at，刷出一堆没有数据变化的提交。
    """
    m = fetch_margin()
    if m is None or m.empty:
        return None
    latest = m["date"].max().date()
    if min_new is not None and latest < min_new:
        return {"margin_ok": True, "margin_as_of": latest.isoformat(), "rows": int(len(m)),
                "refreshed_at": None, "snapshot_file": None, "skipped": True}
    m.to_csv(CACHE / "margin.csv", index=False)

    now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    snap = load_latest_snapshot()
    snap_file = None
    if snap and snap.get("snapshot_file"):
        snap_file = snap["snapshot_file"]
        p = CACHE / snap_file
        if p.exists():
            snap_to_save = {k: v for k, v in snap.items() if k != "snapshot_file"}
            snap_to_save["margin_ok"] = True
            snap_to_save["margin_refreshed_at"] = now_s
            try:
                p.write_text(json.dumps(snap_to_save, ensure_ascii=False, indent=2, default=str),
                             encoding="utf-8")
            except Exception:
                pass

    return {
        "margin_ok": True,
        "margin_as_of": m["date"].max().date().isoformat(),
        "rows": int(len(m)),
        "refreshed_at": now_s,
        "snapshot_file": snap_file,
    }


if __name__ == "__main__":
    import sys

    t0 = time.time()
    if "--margin-only" in sys.argv:
        res = refresh_margin_only()
        if not res:
            print("ERROR: fetch_margin() 返回为空，未更新 cache/margin.csv", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"\n两融轻量刷新完成，总耗时 {time.time()-t0:.1f}s")
    else:
        s = build_snapshot()
        print(json.dumps({k: v for k, v in s.items() if k != "zt_pool"}, ensure_ascii=False, indent=2, default=str)[:2200])
        print(f"\n总耗时 {time.time()-t0:.1f}s")
