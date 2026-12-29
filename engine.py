import json
import math
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TZ_TW = timezone(timedelta(hours=8))

# 格式：(代號, 名稱, 產業, 市場別 "TW"=上市 / "TWO"=上櫃)
STOCK_POOL = [
    # AI 伺服器 & 電腦品牌
    ("2376", "技嘉", "AI/PC", "TW"), ("2357", "華碩", "AI/PC", "TW"),
    ("2382", "廣達", "AI/PC", "TW"), ("3231", "緯創", "AI/PC", "TW"),
    ("6669", "緯穎", "AI/PC", "TW"), ("2317", "鴻海", "AI/PC", "TW"),
    ("2356", "英業達", "AI/PC", "TW"), ("2308", "台達電", "AI/PC", "TW"),
    ("2301", "光寶科", "AI/PC", "TW"), ("3017", "奇鋐", "AI/PC", "TW"),
    # 半導體核心（含上櫃 3105 穩懋）
    ("2330", "台積電", "半導體", "TW"), ("2454", "聯發科", "半導體", "TW"),
    ("2303", "聯電", "半導體", "TW"), ("3711", "日月光投控", "半導體", "TW"),
    ("3034", "聯詠", "半導體", "TW"), ("2379", "瑞昱", "半導體", "TW"),
    ("3661", "世芯-KY", "半導體", "TW"), ("3105", "穩懋", "半導體", "TWO"),
    # 網通、重電與零組件
    ("2345", "智邦", "網通/重電", "TW"), ("2383", "台光電", "網通/重電", "TW"),
    ("1519", "華城", "網通/重電", "TW"), ("1513", "中興電", "網通/重電", "TW"),
    ("2327", "國巨", "網通/重電", "TW"), ("3037", "欣興", "網通/重電", "TW"),
    # 航運與航空（含 2646 星宇航空）
    ("2603", "長榮", "航運/航空", "TW"), ("2609", "陽明", "航運/航空", "TW"),
    ("2618", "長榮航", "航運/航空", "TW"), ("2646", "星宇航空", "航運/航空", "TW"),
    # 金融防禦
    ("2881", "富邦金", "金融", "TW"), ("2882", "國泰金", "金融", "TW"),
    ("2891", "中信金", "金融", "TW"), ("2886", "兆豐金", "金融", "TW"),
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}


def parse_num(val, default=None):
    if val is None:
        return default
    s = str(val).replace(",", "").replace("+", "").replace("%", "").strip()
    if not s or s in ("-", "--", "－", "N/A", "nan", "None"):
        return default
    try:
        v = float(s)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except ValueError:
        return default


def pick_key(row, keywords):
    for kw in keywords:
        if kw in row:
            return row[kw]
    for k, v in row.items():
        lk = k.lower()
        for kw in keywords:
            if kw.lower() in lk:
                return v
    return None


def safe_round(val, digits=2):
    if val is None or pd.isna(val):
        return None
    v = float(val)
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, digits)


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 4)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def extract_ticker_df(raw_df, ticker):
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    try:
        if isinstance(raw_df.columns, pd.MultiIndex):
            if ticker in raw_df.columns.get_level_values(0):
                df = raw_df[ticker].copy()
            elif ticker in raw_df.columns.get_level_values(1):
                df = raw_df.xs(ticker, level=1, axis=1).copy()
            else:
                return pd.DataFrame()
        else:
            df = raw_df.copy()
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        if len(cols) < 5:
            return pd.DataFrame()
        df = df[cols].dropna(subset=["Close"])
        df = df[df["Close"] > 0]
        return df
    except Exception:
        return pd.DataFrame()


def fetch_finmind_revenue_fallback(sess, missing_codes, revenue):
    """Fallback to FinMind TaiwanStockMonthRevenue for OTC or missing monthly revenue."""
    now = datetime.now(TZ_TW)
    start_str = (now - timedelta(days=520)).strftime("%Y-%m-%d")
    for c in missing_codes:
        try:
            r = sess.get(
                "https://api.finmindtrade.com/api/v4/data",
                params={
                    "dataset": "TaiwanStockMonthRevenue",
                    "data_id": c,
                    "start_date": start_str,
                },
                timeout=12,
            )
            if not r.ok:
                continue
            rows = r.json().get("data", [])
            if not rows:
                continue
            cleaned = []
            for row in rows:
                yr = parse_num(row.get("revenue_year"))
                mo = parse_num(row.get("revenue_month"))
                rev = parse_num(row.get("revenue"))
                if yr and mo and rev is not None:
                    cleaned.append((int(yr), int(mo), float(rev)))
            if not cleaned:
                continue
            cleaned.sort()
            rev_map = {(yr, mo): val for yr, mo, val in cleaned}
            lat_yr, lat_mo, lat_rev = cleaned[-1]

            prev_yr, prev_mo = (lat_yr - 1, 12) if lat_mo == 1 else (lat_yr, lat_mo - 1)
            prev_rev = rev_map.get((prev_yr, prev_mo))
            yoy_rev = rev_map.get((lat_yr - 1, lat_mo))

            mom_pct = ((lat_rev - prev_rev) / prev_rev * 100) if (prev_rev and prev_rev > 0) else None
            yoy_pct = ((lat_rev - yoy_rev) / yoy_rev * 100) if (yoy_rev and yoy_rev > 0) else None

            cur_cum = sum(val for (yr, mo), val in rev_map.items() if yr == lat_yr and mo <= lat_mo)
            prev_cum = sum(val for (yr, mo), val in rev_map.items() if yr == lat_yr - 1 and mo <= lat_mo)
            cum_yoy_pct = ((cur_cum - prev_cum) / prev_cum * 100) if prev_cum > 0 else None

            revenue[c] = {
                "ym": f"{lat_yr}/{lat_mo:02d}",
                "yoy_pct": safe_round(yoy_pct, 2),
                "mom_pct": safe_round(mom_pct, 2),
                "cum_yoy_pct": safe_round(cum_yoy_pct, 2),
            }
            time.sleep(0.18)
        except Exception as e:
            print(f"[WARN] FinMind revenue {c} failed: {e}")


def fetch_tw_fundamentals(pool):
    """Fetch TWSE (上市) + TPEx (上櫃) Valuation, Monthly Revenue (with FinMind fallback), and Margin."""
    valuation, revenue, margin = {}, {}, {}
    sess = requests.Session()
    sess.headers.update(HEADERS)

    # 1. Valuation: TWSE + TPEx
    try:
        r = sess.get("https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL", timeout=20)
        if r.ok:
            for row in r.json():
                code = str(row.get("Code", "")).strip()
                if code:
                    valuation[code] = {
                        "pe": parse_num(row.get("PEratio")),
                        "yield_pct": parse_num(row.get("DividendYield")),
                        "pb": parse_num(row.get("PBratio")),
                    }
    except Exception as e:
        print(f"[WARN] TWSE BWIBBU_ALL failed: {e}")

    try:
        r = sess.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis", timeout=20)
        if r.ok:
            for row in r.json():
                code = str(pick_key(row, ["SecuritiesCompanyCode", "Code", "股票代號"]) or "").strip()
                if code and code not in valuation:
                    valuation[code] = {
                        "pe": parse_num(pick_key(row, ["PriceEarningRatio", "PEratio", "本益比"])),
                        "yield_pct": parse_num(pick_key(row, ["YieldRatio", "DividendYield", "殖利率"])),
                        "pb": parse_num(pick_key(row, ["PriceBookRatio", "PBratio", "股價淨值比"])),
                    }
    except Exception as e:
        print(f"[WARN] TPEx peratio failed: {e}")

    # 2. Monthly Revenue: TWSE + TPEx + FinMind fallback
    rev_urls = [
        ("TWSE", "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"),
        ("TPEx", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"),
    ]
    for label, url in rev_urls:
        try:
            r = sess.get(url, timeout=20)
            if r.ok:
                for row in r.json():
                    code = str(pick_key(row, ["公司代號", "SecuritiesCompanyCode", "Code"]) or "").strip()
                    if code:
                        yoy = parse_num(pick_key(row, ["營業收入-去年同月增減(%)", "去年同月增減(%)"]))
                        mom = parse_num(pick_key(row, ["營業收入-上月比較增減(%)", "上月比較增減(%)"]))
                        cum = parse_num(pick_key(row, ["累計營業收入-前期比較增減(%)", "前期比較增減(%)"]))
                        ym_raw = str(pick_key(row, ["資料年月", "年月"]) or "").strip()
                        if yoy is not None or mom is not None:
                            revenue[code] = {
                                "ym": ym_raw,
                                "yoy_pct": yoy,
                                "mom_pct": mom,
                                "cum_yoy_pct": cum,
                            }
        except Exception as e:
            print(f"[WARN] {label} monthly revenue failed: {e}")

    missing_rev = [c for c, _, _, _ in pool if revenue.get(c, {}).get("yoy_pct") is None]
    if missing_rev:
        print(f"[INFO] Fetching FinMind monthly revenue fallback for {len(missing_rev)} stocks: {missing_rev}")
        fetch_finmind_revenue_fallback(sess, missing_rev, revenue)

    # 3. Margin Trading: TWSE MI_MARGN
    try:
        r = sess.get("https://openapi.twse.com.tw/v1/exchangeReport/MI_MARGN", timeout=20)
        if r.ok:
            for row in r.json():
                code = str(row.get("股票代號", "")).strip()
                if not code:
                    continue
                m_today = parse_num(next((v for k, v in row.items() if "融資今日餘額" in k), None))
                m_prev = parse_num(next((v for k, v in row.items() if "融資前日餘額" in k), None))
                s_today = parse_num(next((v for k, v in row.items() if "融券今日餘額" in k), None))
                chg_pct = ((m_today - m_prev) / m_prev * 100) if (m_today is not None and m_prev) else 0.0
                margin[code] = {
                    "margin_balance": m_today,
                    "margin_diff": (m_today - m_prev) if (m_today is not None and m_prev is not None) else 0,
                    "margin_chg_pct": chg_pct,
                    "short_balance": s_today,
                }
    except Exception as e:
        print(f"[WARN] TWSE MI_MARGN failed: {e}")

    return valuation, revenue, margin


def fetch_finmind_chips_for_codes(sess, target_codes, chips, trust_daily):
    now = datetime.now(TZ_TW)
    start_str = (now - timedelta(days=14)).strftime("%Y-%m-%d")
    for c in target_codes:
        try:
            r = sess.get(
                "https://api.finmindtrade.com/api/v4/data",
                params={
                    "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
                    "data_id": c,
                    "start_date": start_str,
                },
                timeout=12,
            )
            if not r.ok:
                continue
            rows = r.json().get("data", [])
            if not rows:
                continue
            df_c = pd.DataFrame(rows)
            dates = sorted(df_c["date"].unique())[-5:]
            df_c = df_c[df_c["date"].isin(dates)]
            df_c["net"] = (df_c["buy"] - df_c["sell"]) / 1000.0
            by_name = df_c.groupby("name")["net"].sum()
            f_l = round(by_name.get("Foreign_Investor", 0) + by_name.get("Foreign_Dealer_Self", 0))
            t_l = round(by_name.get("Investment_Trust", 0))
            d_l = round(by_name.get("Dealer_self", 0) + by_name.get("Dealer_Hedging", 0))
            chips[c] = {
                "foreign_5d": f_l,
                "trust_5d": t_l,
                "dealer_5d": d_l,
                "total_5d": f_l + t_l + d_l,
                "trust_streak": 0,
                "days": len(dates),
                "source": "FinMind",
            }
            t_rows = df_c[df_c["name"] == "Investment_Trust"].set_index("date")["net"]
            trust_daily[c] = [round(t_rows.get(d, 0)) for d in reversed(dates)]
            time.sleep(0.18)
        except Exception as e:
            print(f"[WARN] FinMind {c} failed: {e}")


def fetch_institutional_chips(pool):
    codes = [c for c, _, _, _ in pool]
    tw_codes = [c for c, _, _, m in pool if m == "TW"]
    two_codes = [c for c, _, _, m in pool if m == "TWO"]

    chips = {
        c: {"foreign_5d": 0, "trust_5d": 0, "dealer_5d": 0, "total_5d": 0, "trust_streak": 0, "days": 0, "source": "TWSE"}
        for c in codes
    }
    sess = requests.Session()
    sess.headers.update(HEADERS)
    trust_daily = {c: [] for c in codes}

    found_days = 0
    now = datetime.now(TZ_TW)
    for offset in range(0, 14):
        if found_days >= 5:
            break
        dt = now - timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        ymd = dt.strftime("%Y%m%d")
        try:
            url = f"https://www.twse.com.tw/rwd/zh/fund/T86?response=json&date={ymd}&selectType=ALLBUT0999"
            r = sess.get(url, timeout=15)
            if not r.ok:
                continue
            payload = r.json()
            if payload.get("stat") != "OK" or "fields" not in payload or "data" not in payload:
                continue

            fields = payload["fields"]
            idx_foreign = next((i for i, f in enumerate(fields) if "外陸資買賣超股數" in f), None)
            idx_trust = next((i for i, f in enumerate(fields) if "投信買賣超股數" in f), None)
            idx_dealer = next((i for i, f in enumerate(fields) if f.strip() == "自營商買賣超股數"), None)
            idx_total = next((i for i, f in enumerate(fields) if "三大法人買賣超股數" in f), None)
            if idx_foreign is None or idx_trust is None or idx_total is None:
                continue

            day_map = {}
            for row in payload["data"]:
                c = str(row[0]).strip()
                if c in tw_codes:
                    f_lots = round((parse_num(row[idx_foreign], 0) or 0) / 1000)
                    t_lots = round((parse_num(row[idx_trust], 0) or 0) / 1000)
                    d_lots = round((parse_num(row[idx_dealer], 0) or 0) / 1000) if idx_dealer is not None else 0
                    tot_lots = round((parse_num(row[idx_total], 0) or 0) / 1000)
                    day_map[c] = (f_lots, t_lots, d_lots, tot_lots)

            if day_map:
                found_days += 1
                for c in tw_codes:
                    f_l, t_l, d_l, tot_l = day_map.get(c, (0, 0, 0, 0))
                    chips[c]["foreign_5d"] += f_l
                    chips[c]["trust_5d"] += t_l
                    chips[c]["dealer_5d"] += d_l
                    chips[c]["total_5d"] += tot_l
                    chips[c]["days"] = found_days
                    trust_daily[c].append(t_l)
            time.sleep(1.1)
        except Exception as e:
            print(f"[WARN] TWSE T86 {ymd} failed: {e}")
            break

    finmind_targets = list(two_codes)
    if found_days == 0:
        print("[INFO] TWSE T86 unavailable; falling back to FinMind for all stocks...")
        finmind_targets = list(codes)
    if finmind_targets:
        fetch_finmind_chips_for_codes(sess, finmind_targets, chips, trust_daily)

    for c in codes:
        streak = 0
        for val in trust_daily[c]:
            if val > 0:
                streak += 1
            else:
                break
        chips[c]["trust_streak"] = streak

    return chips


def fetch_news(code, name):
    try:
        q = urllib.parse.quote(f"{name} {code} 台股")
        url = f"https://news.google.com/rss/search?q={q}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
        r = requests.get(url, headers=HEADERS, timeout=10)
        if not r.ok:
            return []
        root = ET.fromstring(r.content)
        items = []
        for item in root.findall(".//item")[:3]:
            title = item.findtext("title", "").strip()
            link = item.findtext("link", "").strip()
            pub = item.findtext("pubDate", "").strip()
            if title:
                items.append({"title": title, "link": link, "date": pub[:16]})
        return items
    except Exception:
        return []


def compute_indicators(df):
    d = df.copy()
    d["MA5"] = d["Close"].rolling(5).mean()
    d["MA20"] = d["Close"].rolling(20).mean()
    d["MA60"] = d["Close"].rolling(60).mean()
    d["MA120"] = d["Close"].rolling(120).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI14"] = 100 - (100 / (1 + rs))

    prev_close = d["Close"].shift(1)
    tr = pd.concat(
        [
            d["High"] - d["Low"],
            (d["High"] - prev_close).abs(),
            (d["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    d["Vol5"] = d["Volume"].rolling(5).mean()
    d["Vol20"] = d["Volume"].rolling(20).mean()
    d["VolRatio"] = d["Vol5"] / d["Vol20"].replace(0, np.nan)
    d["Turnover20_M"] = (d["Close"] * d["Volume"]).rolling(20).mean() / 1e6

    d["Ret20"] = d["Close"].pct_change(20) * 100
    d["Ret60"] = d["Close"].pct_change(60) * 100
    d["Ret120"] = d["Close"].pct_change(120) * 100
    d["Bias20"] = (d["Close"] - d["MA20"]) / d["MA20"] * 100
    return d


def assess_market_regime(twii_df):
    d = compute_indicators(twii_df)
    last = d.iloc[-1]
    prev = d.iloc[-2]
    close = float(last["Close"])
    chg_pct = (close - float(prev["Close"])) / float(prev["Close"]) * 100
    ma20, ma60, ma120 = float(last["MA20"]), float(last["MA60"]), float(last["MA120"])
    vol_20 = float(d["Close"].pct_change().rolling(20).std().iloc[-1] * math.sqrt(252) * 100)

    if close > ma20 and ma20 > ma60 and close > ma120:
        regime, label, max_exp = "BULL", "多頭進攻", 90
        advice = "大盤站穩月、季、半年線之上，可依評級積極布局強勢波段股，並嚴守 ATR 動態停損。"
    elif close < ma60 and ma20 < ma60:
        regime, label, max_exp = "BEAR", "空頭警戒（Kill Switch）", 25
        advice = "大盤跌破季線且月線下彎，系統啟動風控鎖定，壓抑新進追買訊號，優先保留現金與控管停損。"
    else:
        regime, label, max_exp = "NEUTRAL", "震盪整理", 55
        advice = "大盤處於多空拉鋸區間，不追乖離過大的急漲股，改以低基期拉回與投信連買股分批應對。"

    return {
        "date": str(d.index[-1].date()),
        "close": round(close, 2),
        "change_pct": round(chg_pct, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "ma120": round(ma120, 2),
        "annual_vol_pct": round(vol_20, 2),
        "regime": regime,
        "label": label,
        "max_exposure_pct": max_exp,
        "advice": advice,
    }, d


def score_stock(code, name, sector, market, df_ind, twii_ind, val_info, rev_info, marg_info, chip_info, regime):
    last = df_ind.iloc[-1]
    prev = df_ind.iloc[-2]
    close = float(last["Close"])
    chg_pct = (close - float(prev["Close"])) / float(prev["Close"]) * 100
    ma20, ma60 = float(last["MA20"]), float(last["MA60"])
    ma20_prev5 = float(df_ind["MA20"].iloc[-6])
    rsi = float(last["RSI14"])
    atr = float(last["ATR14"])
    bias20 = float(last["Bias20"])
    vol_ratio = float(last["VolRatio"]) if not pd.isna(last["VolRatio"]) else 1.0
    turnover_m = float(last["Turnover20_M"])

    twii_ret20 = float(twii_ind["Ret20"].iloc[-1])
    twii_ret60 = float(twii_ind["Ret60"].iloc[-1])
    rs20 = float(last["Ret20"]) - twii_ret20
    rs60 = float(last["Ret60"]) - twii_ret60

    reasons, risks = [], []

    # 1. 基本面與估值 (滿分 30)
    f_score = 12.0
    yoy = rev_info.get("yoy_pct")
    cum_yoy = rev_info.get("cum_yoy_pct")
    pe = val_info.get("pe")
    dy = val_info.get("yield_pct")

    if yoy is not None:
        if yoy >= 25:
            f_score += 9
            reasons.append(f"最新月營收年增 +{yoy:.1f}%，成長動能強勁")
        elif yoy >= 10:
            f_score += 6
            reasons.append(f"最新月營收年增 +{yoy:.1f}%，穩健擴張")
        elif yoy >= 0:
            f_score += 2
        elif yoy <= -15:
            f_score -= 6
            risks.append(f"最新月營收年減 {yoy:.1f}%，基本面承壓")
        else:
            f_score -= 2

    if cum_yoy is not None:
        if cum_yoy >= 15:
            f_score += 4
        elif cum_yoy < -10:
            f_score -= 3

    if pe is not None and pe > 0:
        if 8 <= pe <= 22:
            f_score += 5
        elif pe <= 32:
            f_score += 2
        elif pe > 45:
            f_score -= 4
            risks.append(f"本益比達 {pe:.1f} 倍，估值偏高需留意回檔")
    if dy is not None and dy >= 4.0:
        f_score += 2
        reasons.append(f"現金殖利率約 {dy:.1f}%，具下檔保護")
    f_score = max(0.0, min(30.0, f_score))

    # 2. 籌碼面 (滿分 30)
    c_score = 14.0
    f5 = chip_info.get("foreign_5d", 0)
    t5 = chip_info.get("trust_5d", 0)
    tot5 = chip_info.get("total_5d", 0)
    t_streak = chip_info.get("trust_streak", 0)

    if t_streak >= 3 and t5 > 0:
        c_score += 9
        reasons.append(f"投信連買 {t_streak} 日（近5日 +{t5:,} 張），內資波段認養")
    elif t5 > 300:
        c_score += 5
        reasons.append(f"投信近5日買超 +{t5:,} 張")
    elif t5 < -500:
        c_score -= 6
        risks.append(f"投信近5日賣超 {t5:,} 張，留意結帳賣壓")

    if f5 > 1000:
        c_score += 6
        reasons.append(f"外資近5日買超 +{f5:,} 張，資金回流")
    elif f5 < -2000:
        c_score -= 5
        risks.append(f"外資近5日賣超 {f5:,} 張")

    if tot5 > 0 and f5 > 0 and t5 > 0:
        c_score += 3

    m_chg = marg_info.get("margin_chg_pct", 0.0)
    if m_chg >= 5.0 and tot5 < 0:
        c_score -= 5
        risks.append(f"單日融資暴增 +{m_chg:.1f}% 且法人倒貨，籌碼凌亂")
    c_score = max(0.0, min(30.0, c_score))

    # 3. 技術趨勢與相對強度 (滿分 25)
    t_score = 8.0
    if close > ma20 and ma20 > ma60 and ma20 > ma20_prev5:
        t_score += 8
        reasons.append("均線多頭排列（站上月季線且月線上彎）")
    elif close > ma20:
        t_score += 4
    elif close < ma60:
        t_score -= 6
        risks.append("股價跌破季線，中期趨勢偏弱")

    if rs20 > 3 and rs60 > 5:
        t_score += 6
        reasons.append(f"強於大盤（近20日超額報酬 +{rs20:.1f}%）")
    elif rs20 > 0:
        t_score += 2
    elif rs20 < -5:
        t_score -= 3

    if 50 <= rsi <= 70:
        t_score += 3
    elif rsi > 78:
        t_score -= 4
        risks.append(f"RSI 達 {rsi:.1f} 短線過熱，勿盲目追價")
    elif rsi < 35:
        t_score -= 2

    if vol_ratio >= 1.25 and chg_pct > 0:
        t_score += 2
    t_score = max(0.0, min(25.0, t_score))

    # 4. 風控與進場位置品質 (滿分 15)
    r_score = 10.0
    if turnover_m < 100:
        r_score -= 6
        risks.append("日均成交值偏低，流動性風險較高")
    else:
        r_score += 2

    if -2 <= bias20 <= 6:
        r_score += 3
    elif bias20 > 12:
        r_score -= 6
        risks.append(f"月線正乖離達 +{bias20:.1f}%，短線追高風險大")
    elif bias20 < -10:
        r_score -= 3
    r_score = max(0.0, min(15.0, r_score))

    total_score = round(f_score + c_score + t_score + r_score, 1)

    stop_loss = round(max(close - 2.2 * atr, close * 0.86), 2)
    take_profit = round(close + 3.8 * atr, 2)
    entry_low = round(min(close, max(ma20 * 0.99, close - 0.6 * atr)), 2)
    entry_high = round(min(close * 1.015, ma20 * 1.06) if close > ma20 else close * 1.01, 2)
    if entry_low > entry_high:
        entry_low, entry_high = round(close * 0.97, 2), round(close * 1.01, 2)

    risk_per_share = max(close - stop_loss, close * 0.03)
    stop_pct = round(risk_per_share / close * 100, 1)
    reward_pct = round((take_profit - close) / close * 100, 1)
    rr_ratio = round(reward_pct / max(stop_pct, 0.1), 2)
    pos_size_pct = round(min(20.0, (1.5 / max(stop_pct, 1.0)) * 100), 1)

    # 先判定純個股評級，再套用大盤 Kill Switch（修正空頭觀望標籤）
    if total_score >= 74 and bias20 <= 12 and close > ma20:
        action, action_label = "STRONG_BUY", "偏多進場"
    elif total_score >= 62:
        action, action_label = "WATCH_BUY", "拉回留意"
    elif total_score >= 46:
        action, action_label = "HOLD", "區間觀望"
    elif total_score >= 34:
        action, action_label = "REDUCE", "逢高減碼"
    else:
        action, action_label = "SELL", "轉弱避開"

    suppressed = False
    if regime == "BEAR" and action in ("STRONG_BUY", "WATCH_BUY"):
        suppressed = True
        action, action_label = "HOLD", "空頭觀望"
        risks.insert(0, "大盤處於空頭警戒（Kill Switch），系統強制壓抑買進訊號")

    spark = [round(float(x), 2) for x in df_ind["Close"].tail(30).tolist()]

    # 近 60 交易日完整 K 線資料：[日期, 開, 高, 低, 收, 量(張), MA5, MA20, MA60]
    ohlcv = []
    for idx_dt, r in df_ind.tail(60).iterrows():
        ohlcv.append([
            str(idx_dt.date()),
            safe_round(r["Open"], 2),
            safe_round(r["High"], 2),
            safe_round(r["Low"], 2),
            safe_round(r["Close"], 2),
            int(round(float(r["Volume"]) / 1000.0)) if not pd.isna(r["Volume"]) else 0,
            safe_round(r["MA5"], 2),
            safe_round(r["MA20"], 2),
            safe_round(r["MA60"], 2),
        ])

    return {
        "code": code,
        "name": name,
        "sector": sector,
        "market": "上櫃" if market == "TWO" else "上市",
        "price": round(close, 2),
        "change_pct": round(chg_pct, 2),
        "score": total_score,
        "suppressed": suppressed,
        "scores": {
            "fundamental": round(f_score, 1),
            "chip": round(c_score, 1),
            "technical": round(t_score, 1),
            "risk": round(r_score, 1),
        },
        "action": action,
        "action_label": action_label,
        "plan": {
            "entry_low": entry_low,
            "entry_high": entry_high,
            "stop_loss": stop_loss,
            "stop_pct": stop_pct,
            "take_profit": take_profit,
            "reward_pct": reward_pct,
            "rr_ratio": rr_ratio,
            "position_pct": pos_size_pct,
        },
        "metrics": {
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "rsi14": round(rsi, 1),
            "atr14": round(atr, 2),
            "bias20_pct": round(bias20, 1),
            "rs20_pct": round(rs20, 1),
            "vol_ratio": round(vol_ratio, 2),
            "turnover_m": round(turnover_m, 1),
            "pe": val_info.get("pe"),
            "pb": val_info.get("pb"),
            "yield_pct": val_info.get("yield_pct"),
            "rev_yoy_pct": yoy,
            "rev_mom_pct": rev_info.get("mom_pct"),
            "rev_ym": rev_info.get("ym"),
            "foreign_5d": f5,
            "trust_5d": t5,
            "dealer_5d": chip_info.get("dealer_5d", 0),
            "total_5d": tot5,
            "trust_streak": t_streak,
            "margin_chg_pct": round(m_chg, 2),
        },
        "reasons": reasons[:4] or ["各項指標維持中性水準"],
        "risks": risks[:3] or ["無顯著異常警訊，仍需嚴守停損紀律"],
        "sparkline": spark,
        "ohlcv": ohlcv,
    }


def run_portfolio_backtest(stock_dfs, twii_ind, bench_df):
    """
    Optimized Realistic Taiwan Portfolio Backtest:
    - Monthly rebalance (every 20 trading days) to eliminate tax/fee drag
    - Rank buffer (hysteresis): Buy Top 5, retain existing holdings if still in Top 10 & > MA60
    - Tiered Market Filter: >MA60 => 5 slots (100%); MA120~MA60 => 2 slots (40%); <MA120 & MA20<MA60 => 0 slots (cash)
    - Daily trailing stop: max(Peak - 3.0*ATR14, Peak * 0.85)
    - Real TW costs: Buy 0.0855% fee + 0.1% slippage; Sell 0.0855% fee + 0.3% tax + 0.1% slippage
    """
    BUY_COST = 0.000855 + 0.001
    SELL_COST = 0.000855 + 0.003 + 0.001

    common_dates = twii_ind.index.intersection(bench_df.index)
    if len(common_dates) < 160:
        return {}

    dates = common_dates[120:]
    capital = 1_000_000.0
    cash = capital
    holdings = {}
    trades_pnl = []
    curve = []

    bench_start = float(bench_df.loc[dates[0], "Close"])

    def sell_position(c, price):
        nonlocal cash
        pos = holdings.pop(c)
        cash += pos["shares"] * price * (1 - SELL_COST)
        ret = (price * (1 - SELL_COST)) / (pos["entry_price"] * (1 + BUY_COST)) - 1
        trades_pnl.append(ret)

    for i, dt in enumerate(dates):
        # 1. Daily ATR trailing stop check
        to_sell = []
        for c, pos in holdings.items():
            df = stock_dfs.get(c)
            if df is None or dt not in df.index:
                continue
            row = df.loc[dt]
            price = float(row["Close"])
            atr = float(row["ATR14"]) if not pd.isna(row["ATR14"]) else price * 0.03
            pos["peak_price"] = max(pos["peak_price"], price)
            trail_stop = max(pos["peak_price"] - 3.0 * atr, pos["peak_price"] * 0.85)
            pos["stop_price"] = max(pos["stop_price"], trail_stop)
            if price <= pos["stop_price"]:
                to_sell.append((c, price))

        for c, price in to_sell:
            sell_position(c, price)

        # 2. Monthly Rebalance (every 20 trading days) with Rank Buffer
        if i % 20 == 0:
            twii_row = twii_ind.loc[dt]
            tw_c = float(twii_row["Close"])
            tw_ma20 = float(twii_row["MA20"])
            tw_ma60 = float(twii_row["MA60"])
            tw_ma120 = float(twii_row["MA120"]) if not pd.isna(twii_row["MA120"]) else tw_ma60

            if tw_c > tw_ma60:
                target_slots, target_invest_ratio = 5, 1.0
            elif tw_c > tw_ma120 or tw_ma20 >= tw_ma60:
                target_slots, target_invest_ratio = 2, 0.45
            else:
                target_slots, target_invest_ratio = 0, 0.0

            if target_slots == 0:
                for c in list(holdings.keys()):
                    df = stock_dfs.get(c)
                    if df is not None and dt in df.index:
                        sell_position(c, float(df.loc[dt, "Close"]))
            else:
                tw_r20 = float(twii_row["Ret20"]) if not pd.isna(twii_row["Ret20"]) else 0.0
                tw_r60 = float(twii_row["Ret60"]) if not pd.isna(twii_row["Ret60"]) else 0.0
                tw_r120 = float(twii_row["Ret120"]) if not pd.isna(twii_row["Ret120"]) else tw_r60

                ranked = []
                for c, df in stock_dfs.items():
                    if dt not in df.index:
                        continue
                    r = df.loc[dt]
                    if pd.isna(r["MA60"]) or pd.isna(r["RSI14"]) or pd.isna(r["ATR14"]):
                        continue
                    close = float(r["Close"])
                    if close > float(r["MA60"]):
                        r20 = float(r["Ret20"]) if not pd.isna(r["Ret20"]) else 0.0
                        r60 = float(r["Ret60"]) if not pd.isna(r["Ret60"]) else 0.0
                        r120 = float(r["Ret120"]) if not pd.isna(r["Ret120"]) else r60
                        mom = (r20 - tw_r20) * 0.25 + (r60 - tw_r60) * 0.45 + (r120 - tw_r120) * 0.30
                        bias = float(r["Bias20"])
                        entry_ok = (close > float(r["MA20"]) and float(r["MA20"]) > float(r["MA60"]) and bias <= 18 and 42 <= float(r["RSI14"]) <= 80)
                        ranked.append((mom, c, close, float(r["ATR14"]), entry_ok))

                ranked.sort(reverse=True)
                keep_buffer = {x[1] for x in ranked[:10]}
                rank_pos = {x[1]: idx for idx, x in enumerate(ranked)}

                # Sell holdings that broke MA60 or dropped out of Top 10
                for c in list(holdings.keys()):
                    if c not in keep_buffer:
                        df = stock_dfs.get(c)
                        if df is not None and dt in df.index:
                            sell_position(c, float(df.loc[dt, "Close"]))

                # Trim excess slots if market shifted to defensive
                if len(holdings) > target_slots:
                    held_sorted = sorted(holdings.keys(), key=lambda c: rank_pos.get(c, 999))
                    for c in held_sorted[target_slots:]:
                        df = stock_dfs.get(c)
                        if df is not None and dt in df.index:
                            sell_position(c, float(df.loc[dt, "Close"]))

                # Buy new entries from Top candidates up to target_slots
                total_eq = cash + sum(
                    pos["shares"] * float(stock_dfs[c].loc[dt, "Close"])
                    for c, pos in holdings.items()
                    if c in stock_dfs and dt in stock_dfs[c].index
                )
                target_per_slot = (total_eq * target_invest_ratio) / target_slots
                slots_left = target_slots - len(holdings)

                if slots_left > 0:
                    buy_candidates = [x for x in ranked if x[4] and x[1] not in holdings]
                    for _, c, price, atr, _ in buy_candidates[:slots_left]:
                        alloc = min(cash, target_per_slot)
                        if alloc > 15_000:
                            shares = (alloc * (1 - BUY_COST)) / price
                            cash -= alloc
                            holdings[c] = {
                                "shares": shares,
                                "entry_price": price,
                                "peak_price": price,
                                "stop_price": max(price - 3.0 * atr, price * 0.85),
                            }

        # 3. Mark to market
        equity = cash
        for c, pos in holdings.items():
            df = stock_dfs.get(c)
            if df is not None and dt in df.index:
                equity += pos["shares"] * float(df.loc[dt, "Close"])
            else:
                equity += pos["shares"] * pos["entry_price"]

        bench_val = capital * (float(bench_df.loc[dt, "Close"]) / bench_start)
        if i % 5 == 0 or i == len(dates) - 1:
            curve.append({
                "date": str(dt.date()),
                "strategy": round(equity / capital * 100, 2),
                "benchmark": round(bench_val / capital * 100, 2),
            })

    eq_series = pd.Series([p["strategy"] for p in curve])
    bm_series = pd.Series([p["benchmark"] for p in curve])
    years = max((dates[-1] - dates[0]).days / 365.25, 0.5)

    tot_ret = (eq_series.iloc[-1] / 100.0 - 1) * 100
    bm_ret = (bm_series.iloc[-1] / 100.0 - 1) * 100
    cagr = ((eq_series.iloc[-1] / 100.0) ** (1 / years) - 1) * 100
    bm_cagr = ((bm_series.iloc[-1] / 100.0) ** (1 / years) - 1) * 100

    rolling_max = eq_series.cummax()
    mdd = float(((eq_series - rolling_max) / rolling_max * 100).min())

    weekly_ret = eq_series.pct_change().dropna()
    sharpe = float((weekly_ret.mean() / weekly_ret.std()) * math.sqrt(52)) if weekly_ret.std() > 0 else 0.0

    wins = [x for x in trades_pnl if x > 0]
    losses = [abs(x) for x in trades_pnl if x <= 0]
    win_rate = (len(wins) / len(trades_pnl) * 100) if trades_pnl else 0.0
    profit_factor = (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else 0.0

    return {
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "years": round(years, 2),
        "total_return_pct": round(tot_ret, 2),
        "benchmark_0050_return_pct": round(bm_ret, 2),
        "cagr_pct": round(cagr, 2),
        "benchmark_0050_cagr_pct": round(bm_cagr, 2),
        "alpha_cagr_pct": round(cagr - bm_cagr, 2),
        "max_drawdown_pct": round(mdd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "total_trades": len(trades_pnl),
        "strategy_note": "月頻輪動（前5強買進、前10強續抱緩衝）＋3x ATR 移動停損＋階梯式大盤風控",
        "cost_note": "已扣除台股 6 折手續費、0.3% 證交稅與單邊 0.1% 滑價",
        "equity_curve": curve,
    }


def write_markdown_report(payload):
    m = payload["market"]
    bt = payload["backtest"]
    stocks = payload["stocks"]

    lines = [
        "# 台股多因子量化戰情報告",
        f"> 更新時間：{payload['updated_at']}（台北時間）｜追蹤標的：{len(stocks)} 檔上市櫃主流股",
        "",
        "## 1. 大盤體溫計（加權指數 `^TWII`）",
        f"- **燈號判定**：**{m['label']}**（建議最高總持股上限：`{m['max_exposure_pct']}%`）",
        f"- **收盤點位**：`{m['close']}`（{m['change_pct']:+.2f}%）｜月線 `{m['ma20']}`｜季線 `{m['ma60']}`",
        f"- **操作策略**：{m['advice']}",
        "",
        "## 2. 今日多因子總排行（含建議進場與 ATR 動態停損）",
        "| 排名 | 股票 | 市場/產業 | 收盤 | 漲跌 | 總分 | 評級 | 參考進場區 | 動態停損 | 目標停利 | 建議倉位 | 投信5日(張) | 營收YoY |",
        "|---:|---|---|---:|---:|---:|---|---|---|---|---:|---:|---:|",
    ]
    for i, s in enumerate(stocks, 1):
        p = s["plan"]
        mt = s["metrics"]
        yoy_str = f"{mt['rev_yoy_pct']:+.1f}%" if mt["rev_yoy_pct"] is not None else "—"
        lines.append(
            f"| {i} | **{s['code']} {s['name']}** | {s['market']}·{s['sector']} | {s['price']} | {s['change_pct']:+.1f}% | **{s['score']}** | {s['action_label']} | {p['entry_low']}~{p['entry_high']} | {p['stop_loss']} (-{p['stop_pct']}%) | {p['take_profit']} (+{p['reward_pct']}%) | {p['position_pct']}% | {mt['trust_5d']:+,} | {yoy_str} |"
        )

    lines.extend(["", "## 3. 重點 Top 5 深度拆解"])
    for s in stocks[:5]:
        lines.append(f"### {s['code']} {s['name']}（{s['market']}）— {s['action_label']}（{s['score']} 分）")
        lines.append(f"- **細項評分**：基本面 `{s['scores']['fundamental']}/30`｜籌碼 `{s['scores']['chip']}/30`｜技術 `{s['scores']['technical']}/25`｜風控 `{s['scores']['risk']}/15`")
        lines.append(f"- **看多依據**：{'；'.join(s['reasons'])}")
        lines.append(f"- **風險提醒**：{'；'.join(s['risks'])}")
        if s.get("news"):
            lines.append("- **近期新聞**：")
            for n in s["news"]:
                lines.append(f"  - [{n['title']}]({n['link']})")
        lines.append("")

    if bt:
        lines.extend([
            "## 4. 策略歷史回測驗證（vs 0050）",
            f"- **策略規則**：{bt.get('strategy_note', '')}",
            f"- **回測期間**：`{bt['start_date']}` ～ `{bt['end_date']}`（約 {bt['years']} 年）",
            f"- **策略累積報酬 / 年化**：**{bt['total_return_pct']:+.2f}%**（年化 **{bt['cagr_pct']:+.2f}%**）",
            f"- **0050 同期累積 / 年化**：{bt['benchmark_0050_return_pct']:+.2f}%（年化 {bt['benchmark_0050_cagr_pct']:+.2f}%）",
            f"- **超額報酬 (Alpha)**：{bt['alpha_cagr_pct']:+.2f}% / 年",
            f"- **最大回撤 (MDD)**：`{bt['max_drawdown_pct']:.2f}%`｜**夏普比率**：`{bt['sharpe_ratio']}`",
            f"- **勝率**：`{bt['win_rate_pct']}%`｜**賺賠比 (Profit Factor)**：`{bt['profit_factor']}`｜**總交易次數**：`{bt['total_trades']}`",
            f"- *{bt['cost_note']}*",
            "",
            "> 本報告由公開市場數據透過量化規則自動運算產出，僅供個人研究與紀律輔助，不構成投資建議。",
        ])

    with open("REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    print("[1/5] Downloading 3Y price history from Yahoo Finance (TWSE + TPEx)...")
    tickers = [f"{c}.{m}" for c, _, _, m in STOCK_POOL] + ["^TWII", "0050.TW"]
    raw = yf.download(tickers, period="3y", auto_adjust=True, group_by="ticker", progress=False, threads=True)

    twii_df = extract_ticker_df(raw, "^TWII")
    bench_df = extract_ticker_df(raw, "0050.TW")
    if twii_df.empty or bench_df.empty:
        raise RuntimeError("Failed to download ^TWII or 0050.TW benchmark data.")

    market_info, twii_ind = assess_market_regime(twii_df)

    print("[2/5] Fetching TWSE + TPEx OpenAPI fundamentals & FinMind fallback...")
    valuation, revenue, margin = fetch_tw_fundamentals(STOCK_POOL)

    print("[3/5] Fetching 5-day institutional chips (TWSE T86 + FinMind)...")
    chips = fetch_institutional_chips(STOCK_POOL)

    print("[4/5] Scoring stocks & running optimized 3Y portfolio backtest...")
    stock_dfs = {}
    results = []
    for code, name, sector, market in STOCK_POOL:
        df = extract_ticker_df(raw, f"{code}.{market}")
        if len(df) < 80:
            print(f"[SKIP] {code} {name}: insufficient history ({len(df)} rows)")
            continue
        df_ind = compute_indicators(df)
        stock_dfs[code] = df_ind
        item = score_stock(
            code, name, sector, market, df_ind, twii_ind,
            valuation.get(code, {}), revenue.get(code, {}),
            margin.get(code, {}), chips.get(code, {}),
            market_info["regime"],
        )
        results.append(item)

    results.sort(key=lambda x: x["score"], reverse=True)

    print("[5/5] Fetching Google News headlines for Top 10 & generating outputs...")
    for item in results[:10]:
        item["news"] = fetch_news(item["code"], item["name"])
        time.sleep(0.2)
    for item in results[10:]:
        item["news"] = []

    backtest = run_portfolio_backtest(stock_dfs, twii_ind, bench_df)

    payload = clean_json({
        "updated_at": datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M"),
        "market": market_info,
        "backtest": backtest,
        "stocks": results,
    })

    os.makedirs("data", exist_ok=True)
    with open("data/signals.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    write_markdown_report(payload)
    print(f"Done! Analyzed {len(results)} stocks. Top pick: {results[0]['code']} {results[0]['name']} ({results[0]['score']})")


if __name__ == "__main__":
    main()
