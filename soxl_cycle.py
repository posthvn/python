"""1분봉에서 N% 이상 되돌림(ZigZag)으로 고점/저점을 찾고 평균 주기를 계산한다.

사용법: python soxl_cycle.py [--symbol SOXL] [--pct 2] [--price close|hl] [--csv 저장경로]
주기 = 고점→다음 고점(또는 저점→다음 저점)까지의 정규장 거래시간(분). 장 마감 시간은 제외.
"""
import argparse
import json
import time
import urllib.request

import pandas as pd

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1m&period1={}&period2={}"
DAY = 86400


def fetch(symbol, days=29):
    """Yahoo 1분봉은 최근 30일, 요청당 최대 8일만 제공하므로 7일씩 나눠 받는다."""
    now = int(time.time())
    frames = []
    start = now - days * DAY
    while start < now:
        end = min(start + 7 * DAY, now)
        req = urllib.request.Request(URL.format(symbol, start, end),
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            res = json.load(r)["chart"]["result"][0]
        if res.get("timestamp"):
            q = res["indicators"]["quote"][0]
            idx = pd.to_datetime(res["timestamp"], unit="s", utc=True)
            frames.append(pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=idx))
        start = end
        time.sleep(1)
    df = pd.concat(frames).dropna()
    df = df[~df.index.duplicated()].sort_index().tz_convert("America/New_York")
    return df.between_time("09:30", "15:59")


def trading_minutes(index):
    """장 마감 시간을 뺀 누적 거래 분. 빠진 봉이 있어도 실제 경과 분을 센다."""
    s = pd.Series(index, index=index)
    day = s.dt.normalize()
    minute = (s - day).dt.total_seconds() // 60 - 570  # 570분 = 09:30
    length = (minute.groupby(day).max() + 1).cumsum().shift(fill_value=0)
    return (minute + day.map(length)).to_numpy()


def zigzag(highs, lows, pct):
    """확정된 전환점 [(위치, 'H'|'L', 가격)]을 반환. 시작점과 미확정 마지막 극값은 제외."""
    t = pct / 100
    pivots, trend = [], 0
    hi = lo = 0  # 현재 후보 고점/저점 위치
    for i in range(1, len(highs)):
        if trend >= 0 and highs[i] > highs[hi]:
            hi = i
        elif trend >= 0 and lows[i] <= highs[hi] * (1 - t):
            if trend or hi > 0:
                pivots.append((hi, "H", highs[hi]))
            trend, lo = -1, i
            continue
        if trend <= 0 and lows[i] < lows[lo]:
            lo = i
        elif trend <= 0 and highs[i] >= lows[lo] * (1 + t):
            if trend or lo > 0:
                pivots.append((lo, "L", lows[lo]))
            trend, hi = 1, i
    return pivots


def pivot_table(df, pct, price):
    h, l = (df.high, df.low) if price == "hl" else (df.close, df.close)
    piv = zigzag(h.to_numpy(), l.to_numpy(), pct)
    out = pd.DataFrame(piv, columns=["pos", "type", "price"])
    out.insert(0, "time", df.index[out.pos.astype(int)])
    out["tmin"] = trading_minutes(df.index)[out.pos.astype(int)]
    out["leg_min"] = out.tmin.diff()
    out["cycle_min"] = out.tmin.diff(2)  # 같은 종류의 직전 전환점과의 간격
    out["move_pct"] = out.price.pct_change() * 100
    return out


def report(p, title):
    c = p.cycle_min.dropna()
    print(f"\n[{title}] 전환점 {len(p)}개")
    if c.empty:
        print("  주기를 계산할 전환점이 부족합니다.")
        return
    print(f"  주기: 평균 {c.mean():.1f}분, 중앙값 {c.median():.1f}분, 최소 {c.min():.0f}, 최대 {c.max():.0f} (n={len(c)})")
    for k, name in (("H", "고점→고점"), ("L", "저점→저점")):
        print(f"  {name}: 평균 {p[p.type == k].cycle_min.mean():.1f}분")
    for k, name in (("H", "상승(저→고)"), ("L", "하락(고→저)")):
        x = p[p.type == k]
        print(f"  {name}: 평균 {x.leg_min.mean():.1f}분, 변동폭 {x.move_pct.mean():+.2f}%")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--symbol", default="SOXL")
    a.add_argument("--pct", type=float, default=2)
    a.add_argument("--price", choices=("close", "hl"), default="close")
    a.add_argument("--csv", help="전환점 목록을 저장할 경로")
    o = a.parse_args()
    df = fetch(o.symbol)
    days = df.groupby(df.index.date).size()
    print(f"{o.symbol} {df.index[0]} ~ {df.index[-1]}, {len(days)}거래일, {len(df)}봉")
    print("일별 봉 수:", {str(k): int(v) for k, v in days.items()})
    p = pivot_table(df, o.pct, o.price)
    report(p, f"전체 연속, {o.pct}%, {o.price}")
    daily = [pivot_table(g, o.pct, o.price) for _, g in df.groupby(df.index.date)]
    report(pd.concat([d for d in daily if len(d)] or [p.iloc[:0]]), f"당일 내(밤사이 갭 제외), {o.pct}%, {o.price}")
    if o.csv:
        p.drop(columns="pos").to_csv(o.csv, index=False)


if __name__ == "__main__":
    main()
