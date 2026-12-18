import asyncio
import base64
import datetime
import math
import os
import re
import sys
import time
import httpx
import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from dotenv import load_dotenv
from scipy.stats import norm
from tabulate import tabulate

# -----------------------------------------------------------------------------
# 1. CONFIGURATION & AUTHENTICATION
# -----------------------------------------------------------------------------
ENV_FILE = "config.env" if os.path.exists("config.env") else ".env"
load_dotenv(ENV_FILE)

KEY_ID = os.getenv("KALSHI_KEY_ID") or os.getenv("KALSHI_API_KEY_ID")
KEY_PATH = os.getenv("KALSHI_PRIVATE_KEY_PATH", "kalshi_production.key")
RAW_BASE_URL = os.getenv("KALSHI_API_BASE", "https://external-api.kalshi.com/trade-api/v2")

KALSHI_BASE_URL = RAW_BASE_URL.rstrip("/")
if KALSHI_BASE_URL.endswith("/trade-api/v2"):
    HOST_BASE = KALSHI_BASE_URL[:-13]
    API_ROOT = "/trade-api/v2"
else:
    HOST_BASE = KALSHI_BASE_URL
    API_ROOT = "/trade-api/v2"

# Central Park ASOS Coordinates (CLINYC / KNYC)
STATION_LAT = 40.7829
STATION_LON = -73.9654
SERIES_TICKER = "KXHIGHNY"

# Risk Parameters
MIN_EDGE_HURDLE = 0.06     # 6% net edge threshold
KELLY_FRACTION = 0.125     # 1/8th Kelly
MAX_SUGGESTED_BET = 25.00  # Conservative position ceiling

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12
}

if not KEY_ID:
    print(f"\n[CONFIG ERROR] KALSHI_KEY_ID missing in {ENV_FILE}.")
    sys.exit(1)

if not os.path.exists(KEY_PATH):
    print(f"\n[CONFIG ERROR] Private key not found at: {os.path.abspath(KEY_PATH)}\n")
    sys.exit(1)

with open(KEY_PATH, "rb") as f:
    PRIVATE_KEY = serialization.load_pem_private_key(f.read(), password=None)


def generate_auth_headers(method: str, full_path: str) -> dict:
    """Generates official Kalshi v2 RSA-PSS SHA-256 header."""
    timestamp_ms = str(int(time.time() * 1000))
    path_clean = full_path.split("?")[0]
    message = f"{timestamp_ms}{method.upper()}{path_clean}".encode("utf-8")
    
    signature = PRIVATE_KEY.sign(
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH
        ),
        hashes.SHA256()
    )
    sig_b64 = base64.b64encode(signature).decode("utf-8")
    
    return {
        "KALSHI-ACCESS-KEY": KEY_ID,
        "KALSHI-ACCESS-SIGNATURE": sig_b64,
        "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
        "Content-Type": "application/json"
    }


# -----------------------------------------------------------------------------
# 2. DYNAMIC TICKER & BRACKET PARSER
# -----------------------------------------------------------------------------
def extract_target_date_from_ticker(ticker: str) -> str | None:
    match = re.search(r"-(\d{2})([A-Z]{3})(\d{2})-", ticker)
    if not match:
        return None

    yy_str, mon_str, dd_str = match.groups()
    month = MONTH_MAP.get(mon_str.upper())
    if not month:
        return None

    return datetime.date(2000 + int(yy_str), month, int(dd_str)).isoformat()


def parse_strike_bounds(market: dict):
    floor = market.get("floor_strike")
    cap = market.get("cap_strike")

    if floor is not None or cap is not None:
        low = float(floor) - 0.5 if floor is not None else -math.inf
        high = float(cap) + 0.5 if cap is not None else math.inf
        return low, high

    text = f"{market.get('title', '')} {market.get('subtitle', '')}".lower()
    below = re.search(r"(\d+)\s*(?:°|deg)?\s*or below", text)
    if below:
        return -math.inf, float(below.group(1)) + 0.5

    above = re.search(r"(\d+)\s*(?:°|deg)?\s*or above", text)
    if above:
        return float(above.group(1)) - 0.5, math.inf

    rng = re.search(r"(\d+)\s*(?:°|deg)?\s*to\s*(\d+)", text)
    if rng:
        return float(rng.group(1)) - 0.5, float(rng.group(2)) + 0.5

    return None, None


# -----------------------------------------------------------------------------
# 3. METEOROLOGY & NWS 850 MB SNIPER
# -----------------------------------------------------------------------------
async def fetch_weather_ensembles(client: httpx.AsyncClient, lat: float, lon: float):
    url = "https://ensemble-api.open-meteo.com/v1/ensemble"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max",
        "temperature_unit": "fahrenheit",
        "timezone": "America/New_York",
        "models": ["gfs_seamless", "ecmwf_ifs025"]
    }
    resp = await client.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()["daily"]
    dates = data["time"]

    date_to_stats = {}
    for idx, d_str in enumerate(dates):
        gfs, ecmwf = [], []
        for k, v in data.items():
            if v[idx] is None:
                continue
            if "gfs" in k and k.startswith("temperature_2m_max"):
                gfs.append(v[idx])
            elif "ecmwf" in k and k.startswith("temperature_2m_max"):
                ecmwf.append(v[idx])

        all_members = gfs + ecmwf
        if all_members:
            mu = float(np.mean(all_members))
            sigma = max(float(np.std(all_members, ddof=1)), 1.3)
            gfs_m = float(np.mean(gfs)) if gfs else mu
            ecm_m = float(np.mean(ecmwf)) if ecmwf else mu
            date_to_stats[d_str] = {
                "mu": mu,
                "sigma": sigma,
                "p10": float(np.percentile(all_members, 10)),
                "p50": float(np.median(all_members)),
                "p90": float(np.percentile(all_members, 90)),
                "gfs_mean": gfs_m,
                "ecmwf_mean": ecm_m,
                "delta": abs(gfs_m - ecm_m),
                "total_members": len(all_members)
            }
    return date_to_stats


async def fetch_nws_850mb_discussion(client: httpx.AsyncClient) -> str:
    """Pulls latest NWS NYC (OKX) forecast discussion and extracts 850mb clues."""
    url = "https://api.weather.gov/products/types/AFD/locations/OKX"
    headers = {"User-Agent": "KalshiNYCQuantResearch/1.0 (academic research)"}
    try:
        r = await client.get(url, headers=headers, timeout=8.0)
        if r.status_code == 200:
            products = r.json().get("@graph", [])
            if products:
                latest_url = products[0]["@id"]
                prod_resp = await client.get(latest_url, headers=headers, timeout=8.0)
                text = prod_resp.json().get("productText", "")
                
                # Scan for 850 mb / 850 hPa references
                lines = text.split("\n")
                findings = []
                for line in lines:
                    if re.search(r"850\s*(?:mb|hpa|temp)", line, re.IGNORECASE):
                        clean_line = line.strip()
                        if clean_line and len(clean_line) > 15:
                            findings.append(clean_line)
                if findings:
                    return " ".join(findings[:2])
    except Exception:
        pass
    return "No direct 850mb note in current AFD cycle. (Check https://weather.gov/okx manually)"


def integrate_bucket_prob(mu: float, sigma: float, lower: float, upper: float) -> float:
    p_up = 1.0 if upper == math.inf else norm.cdf(upper, loc=mu, scale=sigma)
    p_lo = 0.0 if lower == -math.inf else norm.cdf(lower, loc=mu, scale=sigma)
    return max(0.0, min(1.0, float(p_up - p_lo)))


# -----------------------------------------------------------------------------
# 4. KALSHI PRODUCTION INGESTION & FRICTION PRICING
# -----------------------------------------------------------------------------
async def get_production_balance(client: httpx.AsyncClient) -> float:
    path = f"{API_ROOT}/portfolio/balance"
    headers = generate_auth_headers("GET", path)
    resp = await client.get(f"{HOST_BASE}{path}", headers=headers)
    resp.raise_for_status()
    data = resp.json()
    if "balance" in data:
        return data["balance"] / 100.0
    return float(data.get("balance_dollars", 0.0))


async def fetch_production_markets(client: httpx.AsyncClient):
    path = f"{API_ROOT}/markets"
    headers = generate_auth_headers("GET", path)
    params = {"series_ticker": SERIES_TICKER, "status": "open", "limit": 100}
    resp = await client.get(f"{HOST_BASE}{path}", headers=headers, params=params)
    resp.raise_for_status()
    return resp.json().get("markets", [])


async def fetch_orderbook(client: httpx.AsyncClient, ticker: str) -> tuple[int, int]:
    path = f"{API_ROOT}/markets/{ticker}/orderbook"
    headers = generate_auth_headers("GET", path)
    try:
        resp = await client.get(f"{HOST_BASE}{path}", headers=headers)
        if resp.status_code == 200:
            ob = resp.json().get("orderbook_fp", {})
            yes_bids = ob.get("yes_dollars", [])
            no_bids = ob.get("no_dollars", [])
            
            best_yes_bid = 0
            best_yes_ask = 0
            
            if yes_bids:
                max_yes_bid = max(float(x[0]) for x in yes_bids)
                best_yes_bid = int(round(max_yes_bid * 100))
                
            if no_bids:
                max_no_bid = max(float(x[0]) for x in no_bids)
                best_yes_ask = int(round((1.0 - max_no_bid) * 100))
                
            return best_yes_bid, best_yes_ask
    except Exception:
        pass
    return 0, 0


def calculate_taker_fee(cents: int) -> float:
    p = cents / 100.0
    return math.ceil(7.0 * p * (1.0 - p))


def calculate_analytical_allocation(bankroll: float, ask_cents: int, bid_cents: int, model_p: float):
    # Maker Edge (bidding 1 cent above bid or at the bid, 0 fee)
    maker_price = bid_cents if bid_cents > 0 else max(1, ask_cents - 1)
    maker_edge = model_p - (maker_price / 100.0)

    # Taker Edge (crossing the ask and paying quadratic fee)
    taker_edge = 0.0
    contracts = 0
    actual_stake = 0.0
    fee = 0

    if 0 < ask_cents < 100:
        fee = calculate_taker_fee(ask_cents)
        total_cost = ask_cents + fee
        taker_edge = model_p - (total_cost / 100.0)

        if taker_edge >= MIN_EDGE_HURDLE:
            b = (100.0 - total_cost) / total_cost
            q = 1.0 - model_p
            f_star = (b * model_p - q) / b
            if f_star > 0:
                raw_alloc = bankroll * (f_star * KELLY_FRACTION)
                capped_alloc = min(raw_alloc, MAX_SUGGESTED_BET)
                contracts = int(capped_alloc // (ask_cents / 100.0))
                actual_stake = contracts * (ask_cents / 100.0)

    return contracts, taker_edge, maker_edge, actual_stake, fee


# -----------------------------------------------------------------------------
# 5. MAIN EXECUTION PIPELINE
# -----------------------------------------------------------------------------
async def main():
    print("\n" + "=" * 80)
    print(" KALSHI NYC HIGH TEMP QUANT SCANNER (Central Park / KNYC)")
    print(" Environment: LIVE PRODUCTION (Authenticated Session)")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            live_balance = await get_production_balance(client)
            print(f"[AUTH SUCCESS] Connected to Kalshi Production.")
            print(f"               Live Account Balance: ${live_balance:,.2f}")
        except Exception as e:
            print(f"[AUTH ERROR] Authentication failed: {e}")
            return

        try:
            weather = await fetch_weather_ensembles(client, STATION_LAT, STATION_LON)
            markets = await fetch_production_markets(client)
            nws_850_clue = await fetch_nws_850mb_discussion(client)
            print(f"[DATA SUCCESS] Ingested weather models, NWS AFD & {len(markets)} active contracts.")
        except Exception as e:
            print(f"[DATA ERROR] Data ingestion failed: {e}")
            return

        by_date = {}
        for m in markets:
            ticker = m.get("ticker", "")
            d = extract_target_date_from_ticker(ticker)
            if d:
                by_date.setdefault(d, []).append(m)

        dossiers = []

        for target_date, date_markets in sorted(by_date.items()):
            if target_date not in weather:
                continue

            w = weather[target_date]
            mu, sigma = w["mu"], w["sigma"]
            delta = w["delta"]

            print(f"\nTarget Date: {target_date} (Central Park / KNYC)")
            print(f"  Ensemble Consensus: μ = {mu:.1f}°F | σ = {sigma:.1f}°F | 80% CI: {w['p10']:.1f}°F - {w['p90']:.1f}°F")
            print(f"  Model Delta: |GFS - ECMWF| = {delta:.1f}°F (GFS: {w['gfs_mean']:.1f}°F, ECMWF: {w['ecmwf_mean']:.1f}°F)")

            table_rows = []
            for m in date_markets:
                ticker = m.get("ticker")
                low, up = parse_strike_bounds(m)
                if low is None:
                    continue

                model_p = integrate_bucket_prob(mu, sigma, low, up)

                # Calculate Z-score to nearest boundary
                if low == -math.inf:
                    z_dist = abs(up - mu) / sigma
                elif up == math.inf:
                    z_dist = abs(low - mu) / sigma
                else:
                    mid = (low + up) / 2.0
                    z_dist = abs(mid - mu) / sigma

                # Read pricing
                yes_bid = 0
                yes_ask = 0
                if m.get("yes_bid_dollars"):
                    yes_bid = int(round(float(m["yes_bid_dollars"]) * 100))
                if m.get("yes_ask_dollars"):
                    yes_ask = int(round(float(m["yes_ask_dollars"]) * 100))

                # Fallback to orderbook_fp
                if yes_bid == 0 and yes_ask == 0:
                    yes_bid, yes_ask = await fetch_orderbook(client, ticker)

                contracts, taker_edge, maker_edge, stake, fee = calculate_analytical_allocation(
                    live_balance, yes_ask, yes_bid, model_p
                )

                bracket_txt = f"[{'<' if low == -math.inf else int(round(low + 0.5))}, {'>' if up == math.inf else int(round(up - 0.5))}]"
                pricing_txt = f"{yes_bid}¢ / {yes_ask}¢" if (yes_bid or yes_ask) else "Unquoted"

                table_rows.append([
                    ticker,
                    bracket_txt,
                    f"{z_dist:.2f}σ",
                    pricing_txt,
                    f"{model_p * 100:5.1f}%",
                    f"{taker_edge * 100:+5.1f}%" if taker_edge > 0 else "-",
                    f"{maker_edge * 100:+5.1f}%" if (maker_edge > 0 and yes_bid > 0) else "-",
                    f"{contracts} (${stake:.2f})" if contracts > 0 else "-"
                ])

                # Flag any high-signal mispricing
                if (taker_edge >= MIN_EDGE_HURDLE or (maker_edge >= 0.08 and z_dist <= 1.5)) and (yes_ask > 0 or yes_bid > 0):
                    dossiers.append({
                        "ticker": ticker,
                        "title": m.get("title"),
                        "date": target_date,
                        "bracket": bracket_txt,
                        "z_dist": z_dist,
                        "bid": yes_bid,
                        "ask": yes_ask,
                        "fee": fee,
                        "model_p": model_p,
                        "taker_edge": taker_edge,
                        "maker_edge": maker_edge,
                        "contracts": contracts,
                        "stake": stake,
                        "mu": mu,
                        "sigma": sigma,
                        "delta": delta,
                        "range": f"{w['p10']:.1f}°F - {w['p90']:.1f}°F"
                    })

            headers = ["Ticker", "Bracket", "Z-Dist", "Bid / Ask", "Model P", "Taker Edge", "Maker Edge", "1/8 Kelly"]
            print(tabulate(table_rows, headers=headers, tablefmt="simple_outline"))

    if dossiers:
        print("\n" + "#" * 80)
        print(" HIGH-CONVICTION TRIPLE-VERIFICATION DOSSIERS")
        print("#" * 80)
        for d in dossiers:
            print(f"""
[OPPORTUNITY] {d['ticker']} - {d['title']}
--------------------------------------------------------------------------------
1. STATISTICAL DISTANCE (Z-Score):
   * Strike: {d['bracket']} sits {d['z_dist']:.2f}σ from the ensemble mean (μ = {d['mu']:.1f}°F, σ = {d['sigma']:.1f}°F).
   * Model Probability: {d['model_p']*100:.1f}% | 80% CI: {d['range']}

2. MULTI-MODEL SYNOPTIC CONSENSUS:
   * |GFS - ECMWF| Spread: {d['delta']:.1f}°F  --> {'LOCKED CONSENSUS (High Confidence)' if d['delta'] <= 1.0 else 'DIVERGENCE (Caution)'}

3. ATMOSPHERIC CEILING (NWS AFD 850 hPa SNIPPET):
   * "{nws_850_clue}"

4. EXECUTION PRICING:
   * Market Spread: {d['bid']}¢ Bid / {d['ask']}¢ Ask
   * Taker Route: Buy at {d['ask']}¢ (+ {d['fee']}¢ fee) -> Net Edge: {d['taker_edge']*100:+.1f}% | 1/8 Kelly: {d['contracts']} contracts (${d['stake']:.2f})
   * Maker Route: Post Bid at {d['bid']}¢ (0¢ fee)       -> Net Edge: {d['maker_edge']*100:+.1f}% (Captures full spread)
--------------------------------------------------------------------------------""")
    else:
        print("\nNo contracts currently clear your statistical hurdle thresholds.")


if __name__ == "__main__":
    asyncio.run(main())