import os
import re
import json
import time
import datetime
import pytz
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==========================================
# 1. 核心配置與 CCASS 席位分類
# ==========================================
PINNED_NAMES = {
    "00700": "騰訊控股", "03690": "美團-W", "01810": "小米集團-W",
    "09988": "阿里巴巴-W", "00941": "中國移動", "00883": "中國海洋石油",
    "01024": "快手-W", "02015": "理想汽車-W", "09868": "小鵬汽車-W",
    "00981": "中芯國際", "02382": "舜宇光學", "09660": "地平線機械人",
    "01686": "新意網集團", "02858": "易鑫集團", "09880": "優必選",
    "02276": "康耐特光學", "06082": "壁仞科技", "06166": "劍橋科技",
    "00388": "香港交易所", "01211": "比亞迪股份"
}
PINNED_CODES = set(PINNED_NAMES.keys())
MAX_DEEP_SCAN = 95
UNIVERSE_CACHE = "ggt_universe.csv"

NORTHBOUND_IDS = {"A00003", "A00004"}
LONG_ONLY_IDS = {"C00010", "C00019", "C00100", "C00039", "C00018"}
RETAIL_IDS = {"B01955", "B01491", "B01590", "B02153", "B01274"}

MUTUAL_URL = "https://www3.hkexnews.hk/sdw/search/mutualmarket_c.aspx?t=hk"
CCASS_URL = "https://www3.hkexnews.hk/sdw/search/searchsdw_c.aspx"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": CCASS_URL,
    "Origin": "https://www3.hkexnews.hk",
}


def code_to_yf(code: str) -> str:
    return f"{int(code):04d}.HK"


def extract_cell(row, css_class):
    td = row.select_one(f"td.{css_class}")
    if not td:
        return ""
    body = td.select_one("div.mobile-list-body")
    return body.get_text(strip=True) if body else td.get_text(strip=True)


# ==========================================
# 2. 大市方向 (M)
# ==========================================
def get_hsi_market_status():
    hsi = yf.download("^HSI", period="1y", progress=False, auto_adjust=True)
    if isinstance(hsi.columns, pd.MultiIndex):
        hsi.columns = hsi.columns.get_level_values(0)
    hsi = hsi.dropna()

    close, vol = hsi["Close"], hsi["Volume"]
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    last_close = float(close.iloc[-1])

    pct = close.pct_change()
    dist_days = int(((pct <= -0.002) & (vol > vol.shift(1))).tail(25).sum())

    if last_close > sma50 and last_close > sma200 and dist_days <= 4:
        status, signal = "確認上升趨勢 (Confirmed Uptrend)", "GREEN"
    elif last_close > sma200:
        status, signal = "上升趨勢受壓 (Uptrend Under Pressure)", "YELLOW"
    else:
        status, signal = "大市調整中 (Market in Correction)", "RED"

    now_hkt = datetime.datetime.now(pytz.timezone("Asia/Hong_Kong")).strftime("%Y-%m-%d %H:%M HKT")
    return {
        "updated_at": now_hkt,
        "hsi_close": round(last_close, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        "dist_days_25d": dist_days,
        "status": status,
        "signal": signal,
    }


# ==========================================
# 3. 全港股通名單與北水總表（港交所 + 本地快取 + 備援）
# ==========================================
def parse_mutual_table(html):
    soup = BeautifulSoup(html, "lxml")
    rows = (
        soup.select("table#mutualmarket-result tbody tr")
        or soup.select("table.table tbody tr")
        or soup.select("table tbody tr")
    )
    result = {}
    for row in rows:
        tds = row.find_all("td")
        if len(tds) < 4:
            continue
        vals = [
            (td.select_one("div.mobile-list-body") or td).get_text(" ", strip=True)
            for td in tds[:4]
        ]
        digits = "".join(ch for ch in vals[0] if ch.isdigit())
        if not digits:
            continue
        code = digits.zfill(5)
        if len(code) != 5 or code.startswith("8"):
            continue
        name = PINNED_NAMES.get(code) or re.sub(r"^股份名稱[:：]\s*", "", vals[1]).strip()
        m_pct = re.search(r"([\d\.]+)\s*%", vals[3])
        result[code] = {"name": name, "nb_pct": float(m_pct.group(1)) if m_pct else 0.0}
    return result


def load_universe_cache():
    """讀取本地快取（兼容 code/name/nb_pct 及舊版 Ticker/Name/Southbound_% 格式）"""
    cached = {}
    if not os.path.exists(UNIVERSE_CACHE):
        return cached
    try:
        df = pd.read_csv(UNIVERSE_CACHE, dtype=str)
        code_col = "code" if "code" in df.columns else ("Ticker" if "Ticker" in df.columns else None)
        name_col = "name" if "name" in df.columns else ("Name" if "Name" in df.columns else None)
        pct_col = "nb_pct" if "nb_pct" in df.columns else ("Southbound_%" if "Southbound_%" in df.columns else None)
        if not code_col:
            return cached
        for _, r in df.iterrows():
            digits = "".join(ch for ch in str(r[code_col]) if ch.isdigit())
            if not digits:
                continue
            c = digits.zfill(5)
            if len(c) != 5 or c.startswith("8"):
                continue
            name = PINNED_NAMES.get(c) or (str(r[name_col]).strip() if name_col and pd.notna(r[name_col]) else f"{c}.HK")
            try:
                pct = float(r[pct_col]) if pct_col and pd.notna(r[pct_col]) else 0.0
            except ValueError:
                pct = 0.0
            cached[c] = {"name": name, "nb_pct": pct}
    except Exception as e:
        print(f"讀取快取 {UNIVERSE_CACHE} 失敗: {e}", flush=True)
    return cached


def fetch_eastmoney_southbound():
    """最後備援：東方財富分頁接口（加延遲防限流）"""
    url = "https://push2.eastmoney.com/api/qt/clist/get"
    result = {}
    for page in range(1, 9):
        params = {
            "pn": page, "pz": 100, "po": 1, "np": 1,
            "ut": "bd1d9ddb04089700cf9c27f6f7426281", "fltt": 2, "invt": 2,
            "fid": "f3", "fs": "b:MK0144,b:MK0146", "fields": "f12,f14",
        }
        try:
            r = requests.get(url, params=params, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=12)
            diff = r.json().get("data", {}).get("diff", [])
            if isinstance(diff, dict):
                diff = list(diff.values())
            if not diff:
                break
            for item in diff:
                code = str(item.get("f12", "")).zfill(5)
                if len(code) == 5 and code.isdigit() and not code.startswith("8"):
                    result[code] = {"name": PINNED_NAMES.get(code) or str(item.get("f14", code)).strip(), "nb_pct": 0.0}
            time.sleep(0.6)
        except Exception as e:
            print(f"東方財富第 {page} 頁讀取失敗: {e}", flush=True)
            break
    return result


def get_southbound_universe(recent_dates, date_20d_str):
    session = requests.Session()
    headers = {"User-Agent": HEADERS["User-Agent"], "Referer": MUTUAL_URL}
    r_get = session.get(MUTUAL_URL, headers=headers, timeout=20)
    r_get.encoding = "utf-8"
    latest_map = parse_mutual_table(r_get.text)

    soup = BeautifulSoup(r_get.text, "lxml")
    vs = soup.find("input", {"id": "__VIEWSTATE"})
    gen = soup.find("input", {"id": "__VIEWSTATEGENERATOR"})
    val = soup.find("input", {"id": "__EVENTVALIDATION"})

    # 1. 若港交所初始 GET 不足 450 隻，帶入最近交易日 POST 重試
    if len(latest_map) < 450 and vs and gen:
        for d_try in reversed(recent_dates[-5:]):
            payload = {
                "__EVENTTARGET": "btnSearch", "__EVENTARGUMENT": "",
                "__VIEWSTATE": vs["value"], "__VIEWSTATEGENERATOR": gen["value"],
                "today": datetime.datetime.now().strftime("%Y%m%d"),
                "txtShareholdingDate": d_try,
            }
            if val:
                payload["__EVENTVALIDATION"] = val["value"]
            try:
                r_post = session.post(MUTUAL_URL, data=payload, headers=headers, timeout=20)
                r_post.encoding = "utf-8"
                tmp = parse_mutual_table(r_post.text)
                if len(tmp) > len(latest_map):
                    latest_map = tmp
                if len(latest_map) >= 450:
                    print(f"透過港交所 POST ({d_try}) 取得 {len(latest_map)} 隻港股通", flush=True)
                    break
            except Exception:
                continue

    # 2. 若成功抓到全量 (>= 450 隻)，更新本地快取 ggt_universe.csv
    if len(latest_map) >= 450:
        pd.DataFrame([
            {"code": k, "name": v["name"], "nb_pct": v["nb_pct"]}
            for k, v in sorted(latest_map.items())
        ]).to_csv(UNIVERSE_CACHE, index=False, encoding="utf-8-sig")
        print(f"已更新全量快取 {UNIVERSE_CACHE}（{len(latest_map)} 隻）", flush=True)
    else:
        # 3. 不足 450 隻時，優先從本地快取補齊
        cached_map = load_universe_cache()
        if cached_map:
            for k, v in cached_map.items():
                if k not in latest_map:
                    latest_map[k] = v
            print(f"已從本地快取 {UNIVERSE_CACHE} 補齊至 {len(latest_map)} 隻", flush=True)

        # 4. 若仍不足 450 隻，嘗試東方財富分頁備援
        if len(latest_map) < 450:
            print(f"目前僅 {len(latest_map)} 隻，啟動東方財富備援補齊...", flush=True)
            for k, v in fetch_eastmoney_southbound().items():
                if k not in latest_map:
                    latest_map[k] = v

    print(f"最終取得全港股通名單：共 {len(latest_map)} 隻", flush=True)

    prev20_map = {}
    if date_20d_str and vs and gen:
        try:
            payload = {
                "__EVENTTARGET": "btnSearch", "__EVENTARGUMENT": "",
                "__VIEWSTATE": vs["value"], "__VIEWSTATEGENERATOR": gen["value"],
                "today": datetime.datetime.now().strftime("%Y%m%d"),
                "txtShareholdingDate": date_20d_str,
            }
            if val:
                payload["__EVENTVALIDATION"] = val["value"]
            r_post = session.post(MUTUAL_URL, data=payload, headers=headers, timeout=20)
            r_post.encoding = "utf-8"
            prev20_map = parse_mutual_table(r_post.text)
        except Exception:
            pass

    return latest_map, prev20_map


# ==========================================
# 4. 批量下載 1 年日線並計算全市場 RS Rating
# ==========================================
def batch_scan_technicals(codes):
    stats = {}
    code_list = list(codes)
    chunk_size = 100

    for i in range(0, len(code_list), chunk_size):
        chunk = code_list[i:i + chunk_size]
        yf_map = {code_to_yf(c): c for c in chunk}
        tickers = list(yf_map.keys())
        print(f"批量下載技術面 ({i + 1} - {min(i + chunk_size, len(code_list))})...", flush=True)
        try:
            raw = yf.download(tickers, period="1y", group_by="ticker", threads=True, progress=False, auto_adjust=True)
        except Exception:
            continue

        for yf_tk, code in yf_map.items():
            try:
                df = raw[yf_tk] if len(tickers) > 1 else raw
                df = df.dropna(subset=["Close"])
                if len(df) < 60:
                    continue

                close, vol = df["Close"], df["Volume"]
                last_close = float(close.iloc[-1])
                prev_close = float(close.iloc[-2])
                if last_close <= 0:
                    continue

                chg_pct = round((last_close - prev_close) / prev_close * 100, 2)
                turnover_20d_m = round(float((close * vol).tail(20).mean() / 1e6), 1)
                sma50 = float(close.rolling(50).mean().iloc[-1])
                sma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else np.nan
                sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else np.nan

                stage2 = bool(pd.notna(sma150) and (last_close > sma50 > sma150))
                trend_ok = bool(pd.notna(sma200) and (last_close > sma50 > sma150 > sma200))
                dist_52w = round((last_close / float(df["High"].max()) - 1) * 100, 1)

                avg_vol_50 = float(vol.rolling(50).mean().iloc[-1])
                rvol = round(float(vol.iloc[-1] / avg_vol_50), 2) if avg_vol_50 > 0 else 0.0
                t2_vol = int(vol.iloc[-3]) if len(vol) >= 3 and pd.notna(vol.iloc[-3]) else 0

                r3 = close.iloc[-1] / close.iloc[-63] - 1 if len(close) > 63 else 0
                r6 = close.iloc[-1] / close.iloc[-126] - 1 if len(close) > 126 else r3
                r9 = close.iloc[-1] / close.iloc[-189] - 1 if len(close) > 189 else r6
                r12 = close.iloc[-1] / close.iloc[0] - 1
                rs_raw = 0.4 * r3 + 0.2 * r6 + 0.2 * r9 + 0.2 * r12

                stats[code] = {
                    "price": round(last_close, 2),
                    "chg_pct": chg_pct,
                    "turnover_20d_m": turnover_20d_m,
                    "stage2": stage2,
                    "trend_ok": trend_ok,
                    "dist_52w": dist_52w,
                    "rvol": rvol,
                    "t2_vol": t2_vol,
                    "rs_raw": rs_raw,
                    "dates": df.index.strftime("%Y/%m/%d").tolist(),
                }
            except Exception:
                continue
        time.sleep(0.5)

    if stats:
        rs_series = pd.Series({k: v["rs_raw"] for k, v in stats.items()})
        ranks = (rs_series.rank(pct=True) * 99).round(0).astype(int)
        for k, val in ranks.items():
            stats[k]["rs_rating"] = int(val)

    return stats


# ==========================================
# 5. 深度掃描：CCASS 席位 + 基本面 (C / A / I)
# ==========================================
def get_ccass_snapshot(session, stock_code, date_str):
    try:
        r_get = session.get(CCASS_URL, headers=HEADERS, timeout=10)
        soup = BeautifulSoup(r_get.text, "lxml")
        vs = soup.find("input", {"id": "__VIEWSTATE"})
        gen = soup.find("input", {"id": "__VIEWSTATEGENERATOR"})
        val = soup.find("input", {"id": "__EVENTVALIDATION"})
        if not vs or not gen:
            return None

        payload = {
            "__EVENTTARGET": "btnSearch", "__EVENTARGUMENT": "",
            "__VIEWSTATE": vs["value"], "__VIEWSTATEGENERATOR": gen["value"],
            "today": datetime.datetime.now().strftime("%Y%m%d"),
            "sortBy": "shareholding", "sortDirection": "desc",
            "txtShareholdingDate": date_str, "txtStockCode": stock_code.zfill(5),
        }
        if val:
            payload["__EVENTVALIDATION"] = val["value"]

        soup_res = BeautifulSoup(session.post(CCASS_URL, data=payload, headers=HEADERS, timeout=12).text, "lxml")
        rows = soup_res.select("table.table-scroll tbody tr")
        if not rows:
            return None

        records = []
        for row in rows:
            pid = extract_cell(row, "col-participant-id")
            shares = extract_cell(row, "col-shareholding").replace(",", "")
            pct = extract_cell(row, "col-shareholding-percent").replace("%", "")
            if pid and shares.isdigit():
                records.append({"id": pid, "shares": int(shares), "pct": float(pct or 0)})
        if not records:
            return None

        df = pd.DataFrame(records)
        return {
            "df": df.set_index("id"),
            "participants": len(df),
            "top10_pct": round(df.head(10)["pct"].sum(), 2),
            "nb_pct": round(df[df["id"].isin(NORTHBOUND_IDS)]["pct"].sum(), 2),
            "long_pct": round(df[df["id"].isin(LONG_ONLY_IDS)]["pct"].sum(), 2),
            "retail_pct": round(df[df["id"].isin(RETAIL_IDS)]["pct"].sum(), 2),
        }
    except Exception:
        return None


def analyze_deep(item):
    code = item["code_raw"]
    name = item["name"]
    t = item["tech"]
    dates = t["dates"]
    session = requests.Session()

    # A. 抓取基本面 (C / A)
    eps_g, rev_g, roe = None, None, None
    try:
        info = yf.Ticker(code_to_yf(code)).info
        if info.get("earningsGrowth") is not None:
            eps_g = round(info["earningsGrowth"] * 100, 1)
        if info.get("revenueGrowth") is not None:
            rev_g = round(info["revenueGrowth"] * 100, 1)
        if info.get("returnOnEquity") is not None:
            roe = round(info["returnOnEquity"] * 100, 1)
    except Exception:
        pass

    # B. 抓取 CCASS 席位 (I)
    snap_now, now_idx = None, len(dates) - 1
    for offset in [1, 2, 3]:
        if len(dates) >= offset:
            snap_now = get_ccass_snapshot(session, code, dates[-offset])
            if snap_now:
                now_idx = len(dates) - offset
                break

    nb_pct = item["nb_pct_summary"]
    nb_chg_20d = item["nb_chg_summary"]
    long_chg_20d = retail_chg_20d = top10_chg_20d = 0.0
    top10_pct = None
    part_chg_20d = 0
    trap_flag = False
    i_score = 1 if t["stage2"] else 0

    if snap_now:
        snap_prev1 = get_ccass_snapshot(session, code, dates[max(0, now_idx - 1)])
        snap_20d = get_ccass_snapshot(session, code, dates[max(0, now_idx - 20)])

        nb_pct = snap_now["nb_pct"]
        top10_pct = snap_now["top10_pct"]
        if snap_20d:
            nb_chg_20d = round(nb_pct - snap_20d["nb_pct"], 2)
            long_chg_20d = round(snap_now["long_pct"] - snap_20d["long_pct"], 2)
            retail_chg_20d = round(snap_now["retail_pct"] - snap_20d["retail_pct"], 2)
            top10_chg_20d = round(top10_pct - snap_20d["top10_pct"], 2)
            part_chg_20d = snap_now["participants"] - snap_20d["participants"]

        if snap_prev1 and t["t2_vol"] > 0:
            merged = pd.merge(
                snap_now["df"][["shares"]],
                snap_prev1["df"][["shares"]],
                left_index=True,
                right_index=True,
                how="outer",
                suffixes=("_now", "_prev"),
            ).fillna(0)
            if (merged["shares_now"] - merged["shares_prev"]).abs().max() > t["t2_vol"] * 1.05:
                trap_flag = True

        i_score = 0
        if t["stage2"]:
            i_score += 1
        if 5.0 <= nb_pct <= 25.0 and nb_chg_20d > 0.2:
            i_score += 1
        if long_chg_20d > 0.1 or nb_chg_20d > 0.3:
            i_score += 1
        if retail_chg_20d < -0.05:
            i_score += 1
        if top10_chg_20d > 0 and part_chg_20d <= 0:
            i_score += 1

    print(f"完成 {code}.HK ({name}) | RS:{t['rs_rating']} | I:{i_score}/5", flush=True)
    return {
        "code": f"{code}.HK", "name": name,
        "price": t["price"], "chg_pct": t["chg_pct"],
        "rs_rating": t["rs_rating"], "dist_52w": t["dist_52w"],
        "turnover_m": t["turnover_20d_m"], "rvol": t["rvol"],
        "is_stage2": t["stage2"], "trend_ok": t["trend_ok"],
        "eps_g": eps_g, "rev_g": rev_g, "roe": roe,
        "nb_pct": nb_pct, "nb_chg_20d": nb_chg_20d,
        "long_chg_20d": long_chg_20d, "retail_chg_20d": retail_chg_20d,
        "top10_pct": top10_pct, "top10_chg_20d": top10_chg_20d,
        "part_chg_20d": part_chg_20d,
        "trap": "⚠️ 疑似存倉/射倉" if trap_flag else ("正常" if snap_now else "無CCASS"),
        "i_score": i_score,
    }


# ==========================================
# 6. 主執行流程
# ==========================================
if __name__ == "__main__":
    # 1. 更新大市方向 (M)
    market_info = get_hsi_market_status()
    with open("market_status.json", "w", encoding="utf-8") as f:
        json.dump(market_info, f, ensure_ascii=False, indent=2)
    print(f"大市狀態已寫入 market_status.json ({market_info['signal']})", flush=True)

    # 2. 取得全港股通名單及北水比例 (550+ 隻)
    ref_dates = yf.Ticker("0700.HK").history(period="3mo").index.strftime("%Y/%m/%d").tolist()
    date_20d = ref_dates[-21] if len(ref_dates) >= 21 else (ref_dates[0] if ref_dates else None)
    latest_map, prev20_map = get_southbound_universe(ref_dates, date_20d)
    all_codes = sorted(set(latest_map.keys()) | PINNED_CODES)

    # 3. 批量下載日線並計算全市場 RS Rating
    tech_stats = batch_scan_technicals(all_codes)

    # 4. 漏斗篩選前 95 隻進入深度掃描
    candidates = []
    for code in all_codes:
        if code not in tech_stats:
            continue
        t = tech_stats[code]
        info_now = latest_map.get(code, {"name": PINNED_NAMES.get(code, f"{code}.HK"), "nb_pct": 0.0})
        nb_now = info_now["nb_pct"]
        nb_chg = round(nb_now - prev20_map.get(code, {}).get("nb_pct", nb_now), 2)

        is_pinned = code in PINNED_CODES
        is_strong = (t["rs_rating"] >= 75) and (t["turnover_20d_m"] >= 20)
        is_accum = nb_chg >= 0.8

        if is_pinned or is_strong or is_accum:
            priority = (100 if is_pinned else 0) + t["rs_rating"] + (nb_chg * 10)
            candidates.append({
                "code_raw": code, "name": info_now["name"], "tech": t,
                "nb_pct_summary": nb_now, "nb_chg_summary": nb_chg, "priority": priority
            })

    selected = sorted(candidates, key=lambda x: x["priority"], reverse=True)[:MAX_DEEP_SCAN]
    print(f"漏斗篩選出 {len(selected)} 隻標的進入深度掃描...", flush=True)

    # 5. 多線程抓取前 95 隻的基本面 + CCASS
    deep_map = {}
    with ThreadPoolExecutor(max_workers=5) as ex:
        for future in as_completed([ex.submit(analyze_deep, item) for item in selected]):
            res = future.result()
            if res:
                deep_map[res["code"]] = res

    # 6. 合併全量 550+ 隻港股通數據並輸出 CSV
    all_results = []
    for code in all_codes:
        if code not in tech_stats:
            continue
        full_code = f"{code}.HK"
        if full_code in deep_map:
            all_results.append(deep_map[full_code])
        else:
            t = tech_stats[code]
            info_now = latest_map.get(code, {"name": PINNED_NAMES.get(code, full_code), "nb_pct": 0.0})
            nb_now = info_now["nb_pct"]
            nb_chg = round(nb_now - prev20_map.get(code, {}).get("nb_pct", nb_now), 2)
            all_results.append({
                "code": full_code, "name": info_now["name"],
                "price": t["price"], "chg_pct": t["chg_pct"],
                "rs_rating": t["rs_rating"], "dist_52w": t["dist_52w"],
                "turnover_m": t["turnover_20d_m"], "rvol": t["rvol"],
                "is_stage2": t["stage2"], "trend_ok": t["trend_ok"],
                "eps_g": None, "rev_g": None, "roe": None,
                "nb_pct": nb_now, "nb_chg_20d": nb_chg,
                "long_chg_20d": None, "retail_chg_20d": None,
                "top10_pct": None, "top10_chg_20d": None,
                "part_chg_20d": None,
                "trap": "僅技術面",
                "i_score": 0,
            })

    if all_results:
        out_df = pd.DataFrame(all_results).sort_values(by=["i_score", "rs_rating"], ascending=[False, False])
    else:
        out_df = pd.DataFrame(columns=[
            "code", "name", "price", "chg_pct", "rs_rating", "dist_52w",
            "turnover_m", "rvol", "is_stage2", "trend_ok", "eps_g", "rev_g", "roe",
            "nb_pct", "nb_chg_20d", "long_chg_20d", "retail_chg_20d",
            "top10_pct", "top10_chg_20d", "part_chg_20d", "trap", "i_score"
        ])
    out_df.to_csv("canslim_master.csv", index=False, encoding="utf-8-sig")
    print(f"掃描完成！共輸出 {len(out_df)} 隻港股通（含 {len(deep_map)} 隻深度掃描）至 canslim_master.csv。", flush=True)
