"""
Kalshi multi-city weather quant scanner & paper-trading vault.

CHANGELOG:
  1. Orderbook fetch failures / "no bid" are no longer silently treated as a
     real price of 0. A failed API call is tagged 'error'. Genuinely empty
     books mark against the last real bid seen.
  2. Position sizing tracks running "committed this cycle" bankroll.
  3. Hard per-trade cap (MAX_SINGLE_TRADE_FRACTION) and drawdown kill-switch.
  4. Vault and telemetry files written atomically (temp file + rename).
  5. Ensembles with < 5 members get sigma inflated.
  6. Thesis deterioration flagged dynamically on dashboard.
  7. Empirical CDF calculated directly from raw member arrays and logged
     alongside the Gaussian CDF for skew/tail analysis.
  8. Post-fill price drift tracked at +15m and +60m to evaluate adverse
     selection and toxic flow.
  9. FIXED: Weather fetch throttled to 15m via cross-cycle TTL cache (_WEATHER_CACHE).
 10. FIXED: Empty/failed orderbook fetch reports edge=None instead of -999 sentinel.
 11. NEW: Imperfect fill simulation (partial fills and slippage) via simulate_fill().
 12. ROOT CAUSE FIX: fetch_orderbook reads "yes_dollars"/"no_dollars" instead of
     "yes_bids"/"no_bids", with floating-string quantity parsing.
 13. TARGET DATE FIX: Target date parsed strictly from ticker (%y%b%d) with station-local
     solar heating cutoffs.
 14. CONSERVATIVE PROBABILITY CONSENSUS: Trading edge, Kelly fraction, and take-profit
     targets now evaluate min(p_gaussian, p_empirical).
 15. NEW: fetch_orderbook sums full notional depth across every price level
     (yes_depth_usd / no_depth_usd).
 16. NEW: Two-cycle confirmation window (_PENDING_CONFIRMATION).
 17. FIXED: RISK_FLAG_RAISED logs bid/ask and full depth at trigger time.
 18. FIXED: numpy.bool_ serialization handled via _json_default.
 19. NEW: Passive GFS vs. ECMWF separation tracked in telemetry and logs.
 20. NEW: Passive Shadow HRRR (3km) pipeline fetched alongside ensembles.
 21. REPLACED: HRRR Veto Filter converted to size dampener + hard veto with deep liquidity.
 22. NEW: Ground-Truth Verification records actual station highs for MAE/bias calibration.
 23. NEW: Stop-loss and early thesis-break exit.
 24. NEW: Cheap-entry size dampener.
 25. NEW: Per-city model reliability (compute_model_reliability).
 26. UPDATE (v5.1-v5.4): Price fences, MAE sigma inflation upstream, CLOSED_STOP_LOSS guards,
     MAX_SINGLE_TRADE_FRACTION reduced to 0.10.
 27. UPDATE (v5.5): +/- 0.5F continuity correction, SIGMA_FLOOR = 2.0, signed bias correction
     (gfs_bias/ecmwf_bias), HRRR dampener & combined HRRR+depth veto, proactive thesis exit.
 28. UPDATE (v5.6): Scaled take-profit (compute_tp_target) and One-and-Done city-date lock.
 29. UPDATE (v5.7): D+0 horizon gate (MAX_ENTRY_LEAD_DAYS = 0), mandatory live HRRR on D+0,
     station-local solar stop-loss, universal ground-truth verification & 14-day rolling bias.
 30. UPDATE (v5.8 - Payoff & Exit Calibration from 55-Trade v5.7 Audit):
     - Capped MAX_ENTRY_PRICE_CENTS from 45c down to 25c (15c-25c clean pre-noon entries went
       16W-7L / 69.6% WR while 26c-45c entries went 10W-8L / -661c).
     - Upgraded implausible_edge_vs_liquidity (>=20% edge vs >=$500 opposing NO depth) from a
       0.25x dampener to a HARD VETO (5W-8L / 38.5% WR / -342c in v5.7).
     - Cut off new entries at noon station-local (MAX_LOCAL_ENTRY_HOUR = 12, down from 16) to
       stop buying stale brackets against live afternoon ASOS observations while preserving the
       high-performing 00:00-11:59 local window (75% WR overnight once implausible/>25c pruned).
     - Fixed _check_thesis() blind spot on interior [X, X+1] brackets by adding a 25% RELATIVE
       probability drop trigger (THESIS_DETERIORATION_REL_DROP = 0.25) alongside the 15-pt drop.
     - Added Market Drawdown Stop-Loss (MARKET_STOP_LOSS_DRAWDOWN_FRACTION = 0.50 after 30 min
       open, cur_bid >= 4c) and moved LOCAL_SOLAR_STOP_LOSS_HOUR earlier from 15:00 to 13:00
       (1:00 PM local) so failing positions salvage ~50% instead of riding to 0c settlement.
     - Fixed telemetry status bug where past closed trades triggered POSITION_ALREADY_ACTIVE on
       subsequent days.
"""

import os
import sys
import json
import math
import random
import asyncio
import tempfile
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import httpx
import numpy as np
from scipy.stats import norm
from tabulate import tabulate

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

KALSHI_API_KEY = os.environ.get("KALSHI_API_KEY", "")
KALSHI_PRIVATE_KEY_PATH = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

VAULT_FILE = "paper_vault.json"
TELEMETRY_FILE = "scanner_telemetry.json"
DECISION_LOG_FILE = "decision_log.jsonl"
DRIFT_LOG_FILE = "drift_log.jsonl"
VERIFICATION_LOG_FILE = "ground_truth_verification.jsonl"

STARTING_PAPER_BANKROLL = 10000        # cents ($100.00)
KELLY_FRACTION = 0.125                 # 1/8th Kelly
TAKER_EDGE_HURDLE = 0.06               # min (p_effective - ask - fees) required to enter
MAX_SINGLE_TRADE_FRACTION = 0.10       # capped at 10% to protect payoff ratio

# --- Entry Price Fences & Horizon / Time Gates (v5.8) -----------------------
MIN_ENTRY_PRICE_CENTS = 15             # 15c floor avoids deep OTM lottery tickets
MAX_ENTRY_PRICE_CENTS = 25             # v5.8: capped at 25c (prunes 26c-45c -661c drag)
MAX_ENTRY_LEAD_DAYS = 0                # D+0 only (prevents D+1 from locking out D+0 winners)
MAX_LOCAL_ENTRY_HOUR = 12              # v5.8: block new entries at/after 12:00 PM local (afternoon ASOS trap)
D1_SIGMA_FLOOR = 3.2                   # fallback sigma floor if MAX_ENTRY_LEAD_DAYS is ever raised > 0
REQUIRE_HRRR_ON_D0 = True              # require valid 3km HRRR read before entering D+0
TAIL_EXTRA_EDGE_HURDLE = 0.04          # require +4% extra edge on tail [<, X] / [>, X] contracts

# --- Adverse Selection Vetoes & HRRR Disagreement (v5.8) --------------------
DEEP_LIQUIDITY_FLOOR_USD = 500.0       # opposing-side notional depth considered genuinely deep
IMPLAUSIBLE_EDGE_THRESHOLD_PTS = 20.0  # v5.8: >=20% edge vs >=$500 opposing depth is now a HARD VETO
VETO_IMPLAUSIBLE_EDGE_VS_DEPTH = True  # v5.8: hard-block adverse selection against deep NO books
IMPLAUSIBLE_EDGE_SIZE_DAMPENER = 0.25  # fallback dampener only if hard veto is toggled False
HRRR_VETO_SIZE_DAMPENER = 0.50         # cuts size by 50% on HRRR disagreement (shallow books)

ENTRY_CONFIRMATION_WINDOW_SECONDS = 600
_PENDING_CONFIRMATION: dict = {}
MAX_DRAWDOWN_HALT_FRACTION = 0.50      
THESIS_DETERIORATION_DROP_PTS = 15.0   # absolute percentage-point drop trigger (catches tails)
THESIS_DETERIORATION_REL_DROP = 0.25   # v5.8: 25% relative drop trigger (catches interior brackets)
MIN_ENSEMBLE_MEMBERS_FULL_CONF = 5     
SMALL_SAMPLE_SIGMA_INFLATION = 1.25
SIGMA_FLOOR = 2.0                      # realistic D+0 station uncertainty floor
WEATHER_CACHE_TTL_SECONDS = 900        

# --- Stop-Loss & Proactive Thesis Exit (v5.8 Multi-Layer Protection) --------
LOCAL_SOLAR_STOP_LOSS_HOUR = 13        # v5.8: 1:00 PM station-local cutoff (down from 15:00)
STOP_LOSS_FALLBACK_HOURS = 36.0        # safety fallback if timezone resolution ever fails
STOP_LOSS_MIN_SALVAGE_BID_CENTS = 4    # never dump into 1c-3c market-maker penny bids
THESIS_EXIT_MIN_BID_CENTS = 6          # exit early on thesis deterioration while bid is still >= 6c
MARKET_STOP_LOSS_DRAWDOWN_FRACTION = 0.50  # v5.8: hard exit if live bid drops to <= 50% of entry price
MARKET_STOP_LOSS_MIN_OPEN_MINUTES = 30.0   # v5.8: 30-min grace window to ignore post-fill spread noise

# --- Take-Profit Scaling (Partial Edge Convergence) -------------------------
TP_EDGE_CAPTURE_FRACTION = 0.50        # capture 50% of model-to-ask spread for high hit rate
TP_MIN_GAIN_CENTS = 6                  # minimum profit target (+6c) to clear fees & risk
TP_MAX_GAIN_CHEAP_CENTS = 9            # cap required gain at +9c for 15c-19c entries
TP_MAX_GAIN_STANDARD_CENTS = 12        # cap required gain at +12c for 20c-25c entries

# --- Cheap-entry dampener ---------------------------------------------------
CHEAP_ENTRY_PRICE_THRESHOLD_CENTS = 18.0
CHEAP_ENTRY_SIZE_DAMPENER = 0.65

# --- Per-city model reliability & rolling bias correction -------------------
MODEL_RELIABILITY_MIN_SAMPLES = 5      # minimum settled samples before applying station MAE/bias
MODEL_RELIABILITY_ROLLING_WINDOW = 14  # use most recent 14 observations per city to track seasonal fronts
MAX_BIAS_CORRECTION_F = 4.0            # cap signed bias adjustment to +/- 4.0F for safety

# --- Simulated fill imperfection --------------------------------------------
SIMULATE_IMPERFECT_FILLS = True
PARTIAL_FILL_PROBABILITY = 0.12        
PARTIAL_FILL_MIN_FRACTION = 0.70
PARTIAL_FILL_MAX_FRACTION = 0.95
SLIPPAGE_PROBABILITY = 0.08            
SLIPPAGE_CENTS = 1
# ---------------------------------------------------------------------------

_WEATHER_CACHE: dict = {}
_RECORDED_OBSERVATIONS = set()

BLACKLISTED_CITIES: set = set()

CITIES = {
    "NYC": {"name": "New York (Central Park)", "ticker_prefix": "KXHIGHNY",
             "lat": 40.7829, "lon": -73.9654, "tz": "America/New_York"},
    "CHI": {"name": "Chicago (Midway)", "ticker_prefix": "KXHIGHCHI",
             "lat": 41.7868, "lon": -87.7522, "tz": "America/Chicago"},
    "MIA": {"name": "Miami (Int'l Airport)", "ticker_prefix": "KXHIGHMIA",
             "lat": 25.7959, "lon": -80.2870, "tz": "America/New_York"},
    "AUS": {"name": "Austin (Bergstrom)", "ticker_prefix": "KXHIGHAUS",
             "lat": 30.1945, "lon": -97.6699, "tz": "America/Chicago"},
    "DEN": {"name": "Denver (Int'l Airport)", "ticker_prefix": "KXHIGHDEN",
             "lat": 39.8561, "lon": -104.6737, "tz": "America/Denver"},
    "PHX": {"name": "Phoenix (Sky Harbor)", "ticker_prefix": "KXHIGHTPHX",
             "lat": 33.4373, "lon": -112.0078, "tz": "America/Phoenix"},
    "LAX": {"name": "Los Angeles (Int'l Airport)", "ticker_prefix": "KXHIGHLAX",
             "lat": 33.9425, "lon": -118.4081, "tz": "America/Los_Angeles"},
}

# ---------------------------------------------------------------------------
# Persistence & Logging
# ---------------------------------------------------------------------------

def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def _atomic_write_json(path, data):
    dir_ = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=dir_, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, default=_json_default)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise

def load_vault():
    if not os.path.exists(VAULT_FILE):
        return []
    try:
        with open(VAULT_FILE, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] Could not read vault file, starting empty: {e}")
        return []

def save_vault(data):
    _atomic_write_json(VAULT_FILE, data)

def save_telemetry(data):
    _atomic_write_json(TELEMETRY_FILE, data)

def append_decision_log(entry: dict):
    try:
        with open(DECISION_LOG_FILE, "a") as f:
            f.write(json.dumps(entry, default=_json_default) + "\n")
    except Exception as e:
        print(f"[WARN] Could not write decision log: {e}")

def append_drift_log(entry: dict):
    try:
        with open(DRIFT_LOG_FILE, "a") as f:
            f.write(json.dumps(entry, default=_json_default) + "\n")
    except Exception as e:
        print(f"[WARN] Could not write drift log: {e}")

def append_verification_log(entry: dict):
    try:
        with open(VERIFICATION_LOG_FILE, "a") as f:
            f.write(json.dumps(entry, default=_json_default) + "\n")
    except Exception as e:
        print(f"[WARN] Could not write verification log: {e}")

def _init_recorded_observations():
    """Seeds _RECORDED_OBSERVATIONS from existing verification log on startup
    so we never duplicate ground-truth fetches across restarts."""
    if not os.path.exists(VERIFICATION_LOG_FILE):
        return
    try:
        with open(VERIFICATION_LOG_FILE, "r") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    c = rec.get("city")
                    td = rec.get("target_date")
                    if c and td:
                        _RECORDED_OBSERVATIONS.add(f"{c}_{td}")
                except json.JSONDecodeError:
                    continue
    except Exception:
        pass

_init_recorded_observations()

# ---------------------------------------------------------------------------
# Core Utilities
# ---------------------------------------------------------------------------

def simulate_fill(requested_contracts: int, requested_price: int):
    filled_contracts = requested_contracts
    fill_price = requested_price
    notes = []

    if SIMULATE_IMPERFECT_FILLS:
        if random.random() < PARTIAL_FILL_PROBABILITY:
            frac = random.uniform(PARTIAL_FILL_MIN_FRACTION, PARTIAL_FILL_MAX_FRACTION)
            reduced = max(1, int(round(requested_contracts * frac)))
            if reduced < filled_contracts:
                filled_contracts = reduced
                notes.append(f"partial fill ({filled_contracts}/{requested_contracts} contracts)")

        if random.random() < SLIPPAGE_PROBABILITY:
            fill_price = min(99, requested_price + SLIPPAGE_CENTS)
            notes.append(f"slippage (+{SLIPPAGE_CENTS}¢ vs. displayed ask)")

    return filled_contracts, fill_price, ("; ".join(notes) if notes else None)

def calculate_paper_bankroll(vault):
    closed_pnl = sum(
        float(d.get("realized_pnl_cents", 0) or 0)
        for d in vault
        if d.get("status") in ("CLOSED_TAKE_PROFIT", "CLOSED_STOP_LOSS", "SETTLED")
    )
    open_margin = sum(
        float(d.get("entry_price", 0) or 0) * int(d.get("contracts", 0) or 0)
        for d in vault
        if d.get("status") == "OPEN"
    )
    return max(STARTING_PAPER_BANKROLL + closed_pnl - open_margin, 1000)

async def fetch_observed_actual_high(client: httpx.AsyncClient, lat: float, lon: float, tz: str, date_str: str):
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={date_str}&end_date={date_str}&"
        f"daily=temperature_2m_max&temperature_unit=fahrenheit&timezone={tz}"
    )
    try:
        resp = await client.get(url, timeout=10.0)
        if resp.status_code == 200:
            daily = resp.json().get("daily", {})
            vals = daily.get("temperature_2m_max", [])
            if vals and vals[0] is not None:
                return float(vals[0])
    except Exception as e:
        print(f"   [GROUND TRUTH FETCH ERROR] {lat},{lon} on {date_str}: {e}")
    return None

async def _maybe_record_ground_truth(client: httpx.AsyncClient, item: dict):
    """Records ground-truth verification for ANY trade (including early
    CLOSED_TAKE_PROFIT and CLOSED_STOP_LOSS) once target_date has passed in local time.
    Ensures compute_model_reliability() continuously adapts to new fronts."""
    city = item.get("city")
    target_date = item.get("target_date")
    if not city or not target_date:
        return
    cache_key = f"{city}_{target_date}"
    if cache_key in _RECORDED_OBSERVATIONS:
        return
    info = CITIES.get(city)
    if not info:
        return
    try:
        now_local = datetime.now(ZoneInfo(info["tz"]))
        if target_date >= now_local.strftime("%Y-%m-%d"):
            return
    except Exception:
        return

    t_obs = await fetch_observed_actual_high(client, info["lat"], info["lon"], info["tz"], target_date)
    if t_obs is not None:
        g_mu = item.get("gfs_mu")
        e_mu = item.get("ecmwf_mu")
        h_max = item.get("hrrr_max")
        append_verification_log({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "city": city,
            "target_date": target_date,
            "observed_high": t_obs,
            "gfs_mu": g_mu,
            "ecmwf_mu": e_mu,
            "hrrr_max": h_max,
            "gfs_error": round(g_mu - t_obs, 2) if g_mu is not None else None,
            "ecmwf_error": round(e_mu - t_obs, 2) if e_mu is not None else None,
            "hrrr_error": round(h_max - t_obs, 2) if h_max is not None else None,
        })
        _RECORDED_OBSERVATIONS.add(cache_key)

# ---------------------------------------------------------------------------
# Market Data
# ---------------------------------------------------------------------------

async def fetch_weather_for_city(client: httpx.AsyncClient, lat: float, lon: float, tz: str):
    ens_url = (
        f"https://ensemble-api.open-meteo.com/v1/ensemble?"
        f"latitude={lat}&longitude={lon}&daily=temperature_2m_max&"
        f"temperature_unit=fahrenheit&timezone={tz}&models=gfs025,ecmwf_ifs025"
    )
    hrrr_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&hourly=temperature_2m&"
        f"temperature_unit=fahrenheit&timezone={tz}&models=ncep_hrrr_conus"
    )

    ens_resp, hrrr_resp = await asyncio.gather(
        client.get(ens_url, timeout=15.0),
        client.get(hrrr_url, timeout=15.0),
        return_exceptions=True
    )

    if isinstance(ens_resp, Exception) or ens_resp.status_code != 200:
        err = ens_resp if isinstance(ens_resp, Exception) else ens_resp.status_code
        print(f"   [WEATHER ERROR] Ensemble {lat},{lon}: {err}")
        return {}

    daily = ens_resp.json().get("daily", {})
    dates = daily.get("time", [])

    hrrr_daily_max = {}
    if isinstance(hrrr_resp, Exception):
        print(f"   [HRRR ERROR] {lat},{lon}: request failed -- {hrrr_resp}")
    elif hrrr_resp.status_code != 200:
        print(f"   [HRRR ERROR] {lat},{lon}: HTTP {hrrr_resp.status_code} -- {hrrr_resp.text[:200]}")
    else:
        h_data = hrrr_resp.json().get("hourly", {})
        h_times = h_data.get("time", [])
        h_temps = h_data.get("temperature_2m", [])
        for t, temp in zip(h_times, h_temps):
            if temp is not None:
                d_str = t.split("T")[0]
                hrrr_daily_max[d_str] = max(hrrr_daily_max.get(d_str, -999.0), float(temp))

    results = {}
    for idx, date_str in enumerate(dates):
        vals = []
        gfs_vals = []
        ecmwf_vals = []
        
        for k, v in daily.items():
            if "temperature_2m_max" in k and isinstance(v, list) and idx < len(v):
                val = v[idx]
                if val is not None:
                    f_val = float(val)
                    vals.append(f_val)
                    k_lower = k.lower()
                    if "ecmwf" in k_lower:
                        ecmwf_vals.append(f_val)
                    elif "gfs" in k_lower or "member" in k_lower:
                        gfs_vals.append(f_val)
                        
        if not vals:
            continue
            
        mean = float(np.mean(vals))
        n = len(vals)
        sigma = max(float(np.std(vals, ddof=1)), SIGMA_FLOOR) if n > 1 else SIGMA_FLOOR
        if n < MIN_ENSEMBLE_MEMBERS_FULL_CONF:
            sigma *= SMALL_SAMPLE_SIGMA_INFLATION
            
        gfs_mean, gfs_sigma = None, None
        gfs_n = len(gfs_vals)
        if gfs_n > 0:
            gfs_mean = round(float(np.mean(gfs_vals)), 2)
            gfs_sigma = max(float(np.std(gfs_vals, ddof=1)), SIGMA_FLOOR) if gfs_n > 1 else SIGMA_FLOOR
            if gfs_n < MIN_ENSEMBLE_MEMBERS_FULL_CONF:
                gfs_sigma *= SMALL_SAMPLE_SIGMA_INFLATION
            gfs_sigma = round(gfs_sigma, 2)

        ecmwf_mean, ecmwf_sigma = None, None
        ecmwf_n = len(ecmwf_vals)
        if ecmwf_n > 0:
            ecmwf_mean = round(float(np.mean(ecmwf_vals)), 2)
            ecmwf_sigma = max(float(np.std(ecmwf_vals, ddof=1)), SIGMA_FLOOR) if ecmwf_n > 1 else SIGMA_FLOOR
            if ecmwf_n < MIN_ENSEMBLE_MEMBERS_FULL_CONF:
                ecmwf_sigma *= SMALL_SAMPLE_SIGMA_INFLATION
            ecmwf_sigma = round(ecmwf_sigma, 2)
            
        hrrr_val = round(hrrr_daily_max.get(date_str), 2) if date_str in hrrr_daily_max else None

        model_breakdown = {
            "gfs": {"mean": gfs_mean, "sigma": gfs_sigma, "members": gfs_n},
            "ecmwf": {"mean": ecmwf_mean, "sigma": ecmwf_sigma, "members": ecmwf_n},
            "hrrr": {"max": hrrr_val}
        }
        results[date_str] = (mean, sigma, n, vals, model_breakdown)
    return results

async def get_cached_weather(client: httpx.AsyncClient, city_code: str, info: dict):
    now = datetime.now(timezone.utc)
    entry = _WEATHER_CACHE.get(city_code)
    if entry and (now - entry["fetched_at"]).total_seconds() < WEATHER_CACHE_TTL_SECONDS:
        return entry["data"]

    data = await fetch_weather_for_city(client, info["lat"], info["lon"], info["tz"])
    if data:
        _WEATHER_CACHE[city_code] = {"data": data, "fetched_at": now}
        return data

    if entry:
        print(f"   [WEATHER] Fetch failed for {city_code}, serving cache from {entry['fetched_at'].isoformat()}")
        return entry["data"]
    return {}

async def fetch_orderbook(client: httpx.AsyncClient, ticker: str):
    try:
        resp = await client.get(f"{BASE_URL}/markets/{ticker}/orderbook", timeout=10.0)
    except httpx.HTTPError:
        return {"bid": 0, "bid_qty": 0, "ask": 0, "ask_qty": 0, "status": "error", "yes_depth_usd": 0.0, "no_depth_usd": 0.0}

    if resp.status_code != 200:
        return {"bid": 0, "bid_qty": 0, "ask": 0, "ask_qty": 0, "status": "error", "yes_depth_usd": 0.0, "no_depth_usd": 0.0}

    try:
        ob = resp.json().get("orderbook_fp", {})
    except ValueError:
        return {"bid": 0, "bid_qty": 0, "ask": 0, "ask_qty": 0, "status": "error", "yes_depth_usd": 0.0, "no_depth_usd": 0.0}

    yes_bids = ob.get("yes_dollars", []) or []
    no_bids = ob.get("no_dollars", []) or []

    best_bid, bid_qty = 0, 0
    if yes_bids:
        lvl = max(yes_bids, key=lambda x: float(x[0]))
        best_bid = int(round(float(lvl[0]) * 100))
        bid_qty = int(round(float(lvl[1])))

    best_ask, ask_qty = 0, 0
    if no_bids:
        lvl = max(no_bids, key=lambda x: float(x[0]))
        best_ask = int(round((1.0 - float(lvl[0])) * 100))
        ask_qty = int(round(float(lvl[1])))

    def _notional(levels):
        total = 0.0
        for lvl in levels:
            try:
                total += float(lvl[0]) * float(lvl[1])
            except (ValueError, IndexError):
                continue
        return total

    yes_depth_usd = round(_notional(yes_bids), 2)
    no_depth_usd = round(_notional(no_bids), 2)

    status = "ok" if (yes_bids or no_bids) else "no_liquidity"
    return {"bid": best_bid, "bid_qty": bid_qty, "ask": best_ask, "ask_qty": ask_qty, "status": status,
            "yes_depth_usd": yes_depth_usd, "no_depth_usd": no_depth_usd}

async def fetch_market(client: httpx.AsyncClient, ticker: str):
    try:
        resp = await client.get(f"{BASE_URL}/markets/{ticker}", timeout=10.0)
        if resp.status_code != 200:
            return None
        return resp.json().get("market", {})
    except (httpx.HTTPError, ValueError):
        return None

def apply_station_calibration(mu, sigma, vals, model_breakdown, rel):
    """Applies inverse-MAE model weighting, signed station bias correction,
    and historical MAE sigma floor consistently across scan and audit."""
    if not rel or rel.get("n", 0) < MODEL_RELIABILITY_MIN_SAMPLES:
        return mu, sigma, vals, None, None

    gfs_mu_r = model_breakdown.get("gfs", {}).get("mean")
    ecmwf_mu_r = model_breakdown.get("ecmwf", {}).get("mean")
    gfs_mae = rel.get("gfs_mae")
    ecmwf_mae = rel.get("ecmwf_mae")
    gfs_bias = max(-MAX_BIAS_CORRECTION_F, min(MAX_BIAS_CORRECTION_F, float(rel.get("gfs_bias") or 0.0)))
    ecmwf_bias = max(-MAX_BIAS_CORRECTION_F, min(MAX_BIAS_CORRECTION_F, float(rel.get("ecmwf_bias") or 0.0)))

    valid_maes = [x for x in (gfs_mae, ecmwf_mae) if x is not None]
    if valid_maes:
        sigma = max(sigma, min(valid_maes))

    reliability_weighted_mu = None
    if gfs_mu_r is not None and ecmwf_mu_r is not None and gfs_mae is not None and ecmwf_mae is not None:
        gfs_corr = gfs_mu_r - gfs_bias
        ecmwf_corr = ecmwf_mu_r - ecmwf_bias
        w_gfs = 1.0 / max(gfs_mae, 0.5)
        w_ecmwf = 1.0 / max(ecmwf_mae, 0.5)
        reliability_weighted_mu = round((gfs_corr * w_gfs + ecmwf_corr * w_ecmwf) / (w_gfs + w_ecmwf), 2)
        shift = reliability_weighted_mu - mu
        mu = reliability_weighted_mu
        if vals:
            vals = [v + shift for v in vals]

    return mu, sigma, vals, reliability_weighted_mu, rel.get("best_model")

def compute_tp_target(cur_ask: int, p_effective: float) -> int:
    """Scales take-profit using partial edge convergence (50% of raw edge)
    capped at +9c for 15c-19c entries and +12c for 20c-25c entries."""
    fair_cents = p_effective * 100.0
    raw_edge_cents = max(0.0, fair_cents - cur_ask)
    max_gain = TP_MAX_GAIN_CHEAP_CENTS if cur_ask < 20 else TP_MAX_GAIN_STANDARD_CENTS
    target_gain = max(TP_MIN_GAIN_CENTS, min(max_gain, int(round(raw_edge_cents * TP_EDGE_CAPTURE_FRACTION))))
    unbounded_tp = int(round(fair_cents * 0.90))
    return min(99, max(cur_ask + TP_MIN_GAIN_CENTS, min(cur_ask + target_gain, unbounded_tp)))

def model_prob_for_bracket(mu, sigma, floor, cap, vals):
    """Integrates with +/- 0.5F continuity correction to account for
    integer-degree NWS daily climate report rounding."""
    p_gaussian = None
    p_empirical = None
    bracket_str = None
    
    if floor is not None and cap is not None:
        low_b, high_b = float(floor) - 0.5, float(cap) + 0.5
        p_gaussian = norm.cdf(high_b, mu, sigma) - norm.cdf(low_b, mu, sigma)
        bracket_str = f"[{floor}, {cap}]"
        if vals:
            p_empirical = sum(1 for v in vals if low_b <= v <= high_b) / len(vals)
    elif floor is not None:
        low_b = float(floor) - 0.5
        p_gaussian = 1.0 - norm.cdf(low_b, mu, sigma)
        bracket_str = f"[>, {floor}]"
        if vals:
            p_empirical = sum(1 for v in vals if v >= low_b) / len(vals)
    elif cap is not None:
        high_b = float(cap) + 0.5
        p_gaussian = norm.cdf(high_b, mu, sigma)
        bracket_str = f"[<, {cap}]"
        if vals:
            p_empirical = sum(1 for v in vals if v <= high_b) / len(vals)
            
    return p_gaussian, p_empirical, bracket_str

# ---------------------------------------------------------------------------
# Audit existing paper positions
# ---------------------------------------------------------------------------

async def audit_vault(client: httpx.AsyncClient, vault: list, weather_cache: dict, reliability: dict = None):
    audit_rows = []
    vault_updated = False

    for item in vault:
        try:
            changed = await _audit_one(client, item, audit_rows, weather_cache, reliability)
            vault_updated = vault_updated or changed
        except Exception as e:
            print(f"[AUDIT ERROR] {item.get('ticker', '?')}: {e}")
            audit_rows.append([item.get("city", "?"), item.get("ticker", "?"), item.get("bracket", ""),
                                "-", "-", "-", f"AUDIT_ERROR: {e}"])

    if vault_updated:
        save_vault(vault)

    headers = ["City", "Ticker", "Bracket", "Entry Basis", "Current Market", "Paper P&L", "Status / Plan Check"]
    print(tabulate(audit_rows, headers=headers, tablefmt="outline"))

    city_stats = {}
    for d in vault:
        c = d.get("city", "UNK")
        if c not in city_stats:
            city_stats[c] = {"realized": 0.0, "unrealized": 0.0, "closed": 0, "open": 0}
        if d.get("status") in ("CLOSED_TAKE_PROFIT", "CLOSED_STOP_LOSS", "SETTLED"):
            city_stats[c]["realized"] += float(d.get("realized_pnl_cents") or 0)
            city_stats[c]["closed"] += 1
        elif d.get("status") == "OPEN":
            city_stats[c]["unrealized"] += float(d.get("unrealized_pnl_cents") or 0)
            city_stats[c]["open"] += 1

    if city_stats:
        scorecard = []
        for c, s in sorted(city_stats.items(), key=lambda x: x[1]["realized"], reverse=True):
            tot = s["realized"] + s["unrealized"]
            scorecard.append([
                c,
                f"{s['realized']/100:+.2f} USD ({s['realized']:+.0f}¢)",
                f"{s['unrealized']/100:+.2f} USD",
                f"{tot/100:+.2f} USD",
                f"{s['closed']} settled | {s['open']} open"
            ])
        print("\n" + tabulate(scorecard, headers=["City", "Realized P&L", "Unrealized P&L", "Net P&L", "Status"], tablefmt="simple") + "\n")

async def _audit_one(client, item, audit_rows, weather_cache, reliability=None):
    city = item.get("city", "N/A")
    ticker = item.get("ticker", "N/A")
    status = item.get("status", "OPEN")
    entry_price = float(item.get("entry_price", 0))
    contracts = int(item.get("contracts", 0))
    tp_target = float(item.get("take_profit_cents", 999))

    if status in ("CLOSED_TAKE_PROFIT", "CLOSED_STOP_LOSS", "SETTLED"):
        await _maybe_record_ground_truth(client, item)
        realized = item.get("realized_pnl_cents", 0) or 0
        if status == "SETTLED":
            exit_str = "Settled"
        else:
            exit_str = f"Exit: {int(round(item.get('exit_price', 0)))}¢"
        audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                            exit_str, f"{int(round(realized)):+d}¢", f"CLOSED ({status})"])
        return False

    m_data = await fetch_market(client, ticker)
    if m_data is None:
        audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                            "API_ERROR", "-", "HOLD (market lookup failed this cycle, no changes made)"])
        return False

    m_status = m_data.get("status", "")
    result_str = m_data.get("result", "")

    if m_status == "finalized" or result_str in ("yes", "no"):
        payout = 100 if result_str == "yes" else 0
        realized_pnl = (payout - entry_price) * contracts
        item["status"] = "SETTLED"
        item["realized_pnl_cents"] = realized_pnl
        item["settlement_result"] = result_str
        
        settled_val = m_data.get("settlement_value") or m_data.get("expiration_value")
        item["settled_temp"] = settled_val

        append_decision_log({
            "timestamp": datetime.now(timezone.utc).isoformat(), "event": "TRADE_SETTLED",
            "city": city, "ticker": ticker, "bracket": item.get("bracket"),
            "entry_price": entry_price, "contracts": contracts,
            "result": result_str, "realized_pnl_cents": realized_pnl,
            "forecast_mu": item.get("forecast_mu"),
            "settled_temp": settled_val
        })
        
        await _maybe_record_ground_truth(client, item)
                    
        audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                            f"Result: {result_str.upper()}", f"{int(round(realized_pnl)):+d}¢",
                            f"SETTLED {result_str.upper()}"])
        return True

    ob = await fetch_orderbook(client, ticker)

    if ob["status"] == "error":
        last_bid = item.get("current_bid", 0)
        last_ask = item.get("current_ask", 0)
        unrealized = item.get("unrealized_pnl_cents", 0)
        audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                            f"{int(round(last_bid))}¢ / {int(round(last_ask))}¢ (STALE)",
                            f"{int(round(unrealized)):+d}¢ MTM*",
                            "HOLD (orderbook fetch failed, showing last known quote)"])
        return False

    cur_bid, cur_ask = ob["bid"], ob["ask"]
    changed = False

    if cur_bid > 0:
        item["last_valid_bid"] = cur_bid
        mark_bid = cur_bid
        quote_note = ""
    else:
        mark_bid = item.get("last_valid_bid", entry_price)
        quote_note = " (no live bid -- marked at last seen price)"

    unrealized_pnl = (mark_bid - entry_price) * contracts

    if (item.get("current_bid") != cur_bid) or (item.get("current_ask") != cur_ask) or \
       (item.get("unrealized_pnl_cents") != unrealized_pnl):
        item["current_bid"] = cur_bid
        item["current_ask"] = cur_ask
        item["unrealized_pnl_cents"] = unrealized_pnl
        changed = True

    created_at_str = item.get("created_at")
    elapsed_mins = 0.0
    drift_checks = item.setdefault("drift_checks", {"15m": False, "60m": False})
    
    if created_at_str and status == "OPEN":
        try:
            created_dt = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
            elapsed_mins = (datetime.now(timezone.utc) - created_dt).total_seconds() / 60.0
            
            if elapsed_mins >= 15 and not drift_checks.get("15m"):
                append_drift_log({
                    "timestamp": datetime.now(timezone.utc).isoformat(), "event": "DRIFT_15M",
                    "city": city, "ticker": ticker, "entry_price": entry_price, 
                    "cur_bid": cur_bid, "cur_ask": cur_ask
                })
                drift_checks["15m"] = True
                changed = True
                
            if elapsed_mins >= 60 and not drift_checks.get("60m"):
                append_drift_log({
                    "timestamp": datetime.now(timezone.utc).isoformat(), "event": "DRIFT_60M",
                    "city": city, "ticker": ticker, "entry_price": entry_price, 
                    "cur_bid": cur_bid, "cur_ask": cur_ask
                })
                drift_checks["60m"] = True
                changed = True
        except ValueError:
            pass

    city_code = item.get("city")
    if city_code in CITIES and city_code not in weather_cache:
        info = CITIES[city_code]
        weather_cache[city_code] = await get_cached_weather(client, city_code, info)

    risk_note = _check_thesis(item, m_data, weather_cache, reliability)
    if risk_note != item.get("risk_flag"):
        item["risk_flag"] = risk_note
        changed = True
        if risk_note:
            append_decision_log({
                "timestamp": datetime.now(timezone.utc).isoformat(), "event": "RISK_FLAG_RAISED",
                "city": city, "ticker": ticker, "note": risk_note,
                "cur_bid": cur_bid, "cur_ask": cur_ask,
                "yes_depth_usd": ob.get("yes_depth_usd", 0.0), "no_depth_usd": ob.get("no_depth_usd", 0.0),
            })

    # 1. Take-Profit Exit
    if cur_bid >= tp_target and cur_bid > 0:
        realized_pnl = (cur_bid - entry_price) * contracts
        item["status"] = "CLOSED_TAKE_PROFIT"
        item["exit_price"] = cur_bid
        item["realized_pnl_cents"] = realized_pnl
        append_decision_log({
            "timestamp": datetime.now(timezone.utc).isoformat(), "event": "TAKE_PROFIT_TRIGGERED",
            "city": city, "ticker": ticker, "bracket": item.get("bracket"),
            "entry_price": entry_price, "exit_price": cur_bid, "contracts": contracts,
            "realized_pnl_cents": realized_pnl,
        })
        audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                            f"Sold @ {int(round(cur_bid))}¢", f"{int(round(realized_pnl)):+d}¢",
                            f"CLOSED_TAKE_PROFIT (Hit: {int(round(cur_bid))}¢ >= {int(round(tp_target))}¢)"])
        return True

    # 2. Proactive Thesis-Deterioration Stop-Loss (v5.8: absolute OR 25% relative drop)
    if risk_note and cur_bid >= THESIS_EXIT_MIN_BID_CENTS:
        realized_pnl = (cur_bid - entry_price) * contracts
        item["status"] = "CLOSED_STOP_LOSS"
        item["exit_price"] = cur_bid
        item["realized_pnl_cents"] = realized_pnl
        append_decision_log({
            "timestamp": datetime.now(timezone.utc).isoformat(), "event": "THESIS_STOP_LOSS_TRIGGERED",
            "city": city, "ticker": ticker, "bracket": item.get("bracket"),
            "entry_price": entry_price, "exit_price": cur_bid, "contracts": contracts,
            "note": risk_note, "realized_pnl_cents": realized_pnl,
        })
        audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                            f"Sold @ {int(round(cur_bid))}¢", f"{int(round(realized_pnl)):+d}¢",
                            f"CLOSED_STOP_LOSS (Thesis broke, salvaged @ {int(round(cur_bid))}¢)"])
        return True

    # 3. v5.8 Hard Market Drawdown Stop-Loss (caps -100% settlement wipeouts at ~-50%)
    # Triggers when live bid drops to <= 50% of entry price (and >= 4c) after 30-min grace window.
    drawdown_stop_bid = int(round(entry_price * (1.0 - MARKET_STOP_LOSS_DRAWDOWN_FRACTION)))
    if (elapsed_mins >= MARKET_STOP_LOSS_MIN_OPEN_MINUTES and
            cur_bid >= STOP_LOSS_MIN_SALVAGE_BID_CENTS and
            cur_bid <= drawdown_stop_bid and cur_bid < entry_price):
        realized_pnl = (cur_bid - entry_price) * contracts
        item["status"] = "CLOSED_STOP_LOSS"
        item["exit_price"] = cur_bid
        item["realized_pnl_cents"] = realized_pnl
        append_decision_log({
            "timestamp": datetime.now(timezone.utc).isoformat(), "event": "DRAWDOWN_STOP_LOSS_TRIGGERED",
            "city": city, "ticker": ticker, "bracket": item.get("bracket"),
            "entry_price": entry_price, "exit_price": cur_bid, "contracts": contracts,
            "drawdown_stop_bid": drawdown_stop_bid, "elapsed_mins": round(elapsed_mins, 1),
            "realized_pnl_cents": realized_pnl,
        })
        audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                            f"Sold @ {int(round(cur_bid))}¢", f"{int(round(realized_pnl)):+d}¢",
                            f"CLOSED_STOP_LOSS (50% drawdown stop: {int(round(cur_bid))}¢ <= {drawdown_stop_bid}¢)"])
        return True

    # 4. v5.8 Station-Local Solar Peak Stop-Loss (1:00 PM station-local cutoff)
    if cur_bid >= STOP_LOSS_MIN_SALVAGE_BID_CENTS and cur_bid < entry_price:
        target_date_str = item.get("target_date")
        tz_name = CITIES.get(city, {}).get("tz", "UTC")
        should_solar_stop = False
        stop_reason_str = ""

        try:
            now_local = datetime.now(ZoneInfo(tz_name))
            today_local_str = now_local.strftime("%Y-%m-%d")
            if target_date_str and (
                today_local_str > target_date_str or
                (today_local_str == target_date_str and now_local.hour >= LOCAL_SOLAR_STOP_LOSS_HOUR)
            ):
                should_solar_stop = True
                stop_reason_str = f"local solar cutoff {now_local.strftime('%H:%M')} >= {LOCAL_SOLAR_STOP_LOSS_HOUR}:00"
        except Exception:
            if created_at_str:
                try:
                    created_at = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
                    hours_open = (datetime.now(timezone.utc) - created_at).total_seconds() / 3600.0
                    if hours_open >= STOP_LOSS_FALLBACK_HOURS:
                        should_solar_stop = True
                        stop_reason_str = f"{hours_open:.1f}h fallback"
                except ValueError:
                    pass

        if should_solar_stop:
            realized_pnl = (cur_bid - entry_price) * contracts
            item["status"] = "CLOSED_STOP_LOSS"
            item["exit_price"] = cur_bid
            item["realized_pnl_cents"] = realized_pnl
            append_decision_log({
                "timestamp": datetime.now(timezone.utc).isoformat(), "event": "STOP_LOSS_TRIGGERED",
                "city": city, "ticker": ticker, "bracket": item.get("bracket"),
                "entry_price": entry_price, "exit_price": cur_bid, "contracts": contracts,
                "reason": stop_reason_str, "realized_pnl_cents": realized_pnl,
            })
            audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                                f"Sold @ {int(round(cur_bid))}¢", f"{int(round(realized_pnl)):+d}¢",
                                f"CLOSED_STOP_LOSS ({stop_reason_str}, cut into {int(round(cur_bid))}¢ bid)"])
            return True

    plan_status = f"HOLD (TP: {int(round(tp_target))}¢ | Stop: {drawdown_stop_bid}¢ | Now: {int(round(cur_bid))}¢){quote_note}"
    if item.get("risk_flag"):
        plan_status += f" [{item['risk_flag']}]"

    audit_rows.append([city, ticker, item.get("bracket", ""), f"Bought @ {int(round(entry_price))}¢",
                        f"{int(round(cur_bid))}¢ / {int(round(cur_ask))}¢",
                        f"{int(round(unrealized_pnl)):+d}¢ MTM", plan_status])
    return changed

def _check_thesis(item, m_data, weather_cache, reliability=None):
    """v5.8: Triggers thesis deterioration on EITHER an absolute >=15 pt drop OR
    a >=25% relative drop from entry_p_model (fixes blind spot on interior [X, X+1] brackets)."""
    entry_p_model = item.get("entry_p_model")
    if entry_p_model is None or entry_p_model <= 0:
        return None

    city_code = item.get("city")
    target_date = item.get("target_date")
    weather = weather_cache.get(city_code)
    if not weather or target_date not in weather:
        return None

    mu, sigma, _, vals, model_breakdown = weather[target_date]
    rel = (reliability or {}).get(city_code)
    mu, sigma, vals, _, _ = apply_station_calibration(mu, sigma, vals, model_breakdown, rel)

    floor = m_data.get("floor_strike")
    cap = m_data.get("cap_strike")
    p_gaussian, p_empirical, _ = model_prob_for_bracket(mu, sigma, floor, cap, vals)
    if p_gaussian is None:
        return None

    p_effective_pct = (min(p_gaussian, p_empirical) if p_empirical is not None else p_gaussian) * 100.0
    drop_pts = entry_p_model - p_effective_pct
    rel_drop = drop_pts / entry_p_model
    if drop_pts >= THESIS_DETERIORATION_DROP_PTS or rel_drop >= THESIS_DETERIORATION_REL_DROP:
        return (f"THESIS_DETERIORATING (entry {entry_p_model:.1f}% -> now {p_effective_pct:.1f}%, "
                f"-{rel_drop * 100:.0f}% rel)")
    return None

# ---------------------------------------------------------------------------
# Scan markets and enter new paper positions
# ---------------------------------------------------------------------------

def compute_model_reliability():
    """Aggregates ground_truth_verification.jsonl into per-city model MAE and signed bias.
    Uses a rolling window (MODEL_RELIABILITY_ROLLING_WINDOW = 14 most recent records
    per city) so signed bias adapts rapidly to seasonal regime shifts."""
    if not os.path.exists(VERIFICATION_LOG_FILE):
        return {}
    try:
        with open(VERIFICATION_LOG_FILE, "r") as f:
            lines = f.readlines()
    except Exception:
        return {}

    by_city_recs = {}
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        city = rec.get("city")
        if not city:
            continue
        by_city_recs.setdefault(city, []).append(rec)

    reliability = {}
    for city, recs in by_city_recs.items():
        recent_recs = recs[-MODEL_RELIABILITY_ROLLING_WINDOW:]
        errs = {"gfs": [], "ecmwf": [], "hrrr": [], "gfs_signed": [], "ecmwf_signed": [], "hrrr_signed": []}
        for rec in recent_recs:
            if rec.get("gfs_error") is not None:
                err = float(rec["gfs_error"])
                errs["gfs"].append(abs(err))
                errs["gfs_signed"].append(err)
            if rec.get("ecmwf_error") is not None:
                err = float(rec["ecmwf_error"])
                errs["ecmwf"].append(abs(err))
                errs["ecmwf_signed"].append(err)
            if rec.get("hrrr_error") is not None:
                err = float(rec["hrrr_error"])
                errs["hrrr"].append(abs(err))
                errs["hrrr_signed"].append(err)

        n = len(errs["gfs"])
        if n < MODEL_RELIABILITY_MIN_SAMPLES:
            continue
        maes = {
            "gfs": (sum(errs["gfs"]) / len(errs["gfs"])) if errs["gfs"] else None,
            "ecmwf": (sum(errs["ecmwf"]) / len(errs["ecmwf"])) if errs["ecmwf"] else None,
            "hrrr": (sum(errs["hrrr"]) / len(errs["hrrr"])) if errs["hrrr"] else None,
        }
        biases = {
            "gfs": (sum(errs["gfs_signed"]) / len(errs["gfs_signed"])) if errs["gfs_signed"] else 0.0,
            "ecmwf": (sum(errs["ecmwf_signed"]) / len(errs["ecmwf_signed"])) if errs["ecmwf_signed"] else 0.0,
            "hrrr": (sum(errs["hrrr_signed"]) / len(errs["hrrr_signed"])) if errs["hrrr_signed"] else 0.0,
        }
        valid = {k: v for k, v in maes.items() if v is not None}
        best = min(valid, key=valid.get) if valid else None
        reliability[city] = {
            "n": n,
            "gfs_mae": maes["gfs"], "ecmwf_mae": maes["ecmwf"], "hrrr_mae": maes["hrrr"],
            "gfs_bias": biases["gfs"], "ecmwf_bias": biases["ecmwf"], "hrrr_bias": biases["hrrr"],
            "best_model": best
        }
    return reliability


async def _evaluate_market(client, city_code, m, weather, open_dates, running_bankroll, reliability=None):
    ticker = m.get("ticker", "")
    if not ticker:
        return None

    target_date = None
    parts = ticker.split("-")
    if len(parts) >= 2:
        try:
            target_dt = datetime.strptime(parts[1].upper(), "%y%b%d")
            target_date = target_dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    if not target_date or target_date not in weather:
        return None

    lead_days = 0
    try:
        tz_name = CITIES.get(city_code, {}).get("tz", "UTC")
        now_local = datetime.now(ZoneInfo(tz_name))
        today_local = now_local.strftime("%Y-%m-%d")
        if target_date < today_local:
            return None
        # v5.8: Cutoff new same-day entries at noon station-local (12:00 PM)
        if target_date == today_local and now_local.hour >= MAX_LOCAL_ENTRY_HOUR:
            return None
        lead_days = (datetime.strptime(target_date, "%Y-%m-%d").date() - now_local.date()).days
    except Exception:
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if target_date < today_utc:
            return None

    if lead_days > MAX_ENTRY_LEAD_DAYS:
        return None

    floor = m.get("floor_strike")
    cap = m.get("cap_strike")
    mu, sigma, _, vals, model_breakdown = weather[target_date]

    if lead_days > 0:
        sigma = max(sigma, D1_SIGMA_FLOOR)

    rel = (reliability or {}).get(city_code)
    mu, sigma, vals, reliability_weighted_mu, reliability_best_model = apply_station_calibration(
        mu, sigma, vals, model_breakdown, rel
    )

    p_gaussian, p_empirical, bracket_str = model_prob_for_bracket(mu, sigma, floor, cap, vals)
    if p_gaussian is None:
        return None

    p_effective = min(p_gaussian, p_empirical) if p_empirical is not None else p_gaussian
    is_open = f"{city_code}_{target_date}" in open_dates
    ob = await fetch_orderbook(client, ticker)

    if ob["status"] != "ok":
        return {"city": city_code, "ticker": ticker, "bracket": bracket_str, "target_date": target_date,
                "lead_days": lead_days,
                "forecast_mu": round(mu, 2), "forecast_sigma": round(sigma, 2), 
                "p_model": round(p_gaussian * 100, 1), "p_empirical": round(p_empirical * 100, 1) if p_empirical is not None else None,
                "p_effective": round(p_effective * 100, 1),
                "bid": 0, "ask": 0, "ask_qty": 0, "edge": None, "is_open": is_open, "qualified": False}

    cur_bid, cur_ask, ask_qty = ob["bid"], ob["ask"], ob["ask_qty"]
    ask_prob = (cur_ask / 100.0) if cur_ask > 0 else 1.0
    fee_buffer = math.ceil(7.0 * ask_prob * (1.0 - ask_prob)) / 100.0
    
    taker_edge = p_effective - ask_prob - fee_buffer
    opposing_depth = ob.get("no_depth_usd", 0.0)
    implausible = bool((taker_edge * 100.0 >= IMPLAUSIBLE_EDGE_THRESHOLD_PTS) and (opposing_depth >= DEEP_LIQUIDITY_FLOOR_USD))

    candidate = {"city": city_code, "ticker": ticker, "bracket": bracket_str, "target_date": target_date,
                 "lead_days": lead_days,
                 "forecast_mu": round(mu, 2), "forecast_sigma": round(sigma, 2), 
                 "p_model": round(p_gaussian * 100, 1), "p_empirical": round(p_empirical * 100, 1) if p_empirical is not None else None,
                 "p_effective": round(p_effective * 100, 1),
                 "bid": cur_bid, "ask": cur_ask, "ask_qty": ask_qty, "edge": round(taker_edge * 100, 1),
                 "yes_depth_usd": ob.get("yes_depth_usd", 0.0), "no_depth_usd": opposing_depth,
                 "implausible_edge_vs_liquidity": implausible,
                 "is_open": is_open, "qualified": False,
                 "gfs_mu": model_breakdown["gfs"]["mean"], "gfs_sigma": model_breakdown["gfs"]["sigma"],
                 "ecmwf_mu": model_breakdown["ecmwf"]["mean"], "ecmwf_sigma": model_breakdown["ecmwf"]["sigma"],
                 "hrrr_max": model_breakdown.get("hrrr", {}).get("max"),
                 "reliability_weighted_mu": reliability_weighted_mu,
                 "reliability_best_model": reliability_best_model,
                 "reliability_sample_n": rel.get("n") if rel else 0}

    # --- HRRR Physical Veto Check & D+0 Requirement ---
    hrrr_max = model_breakdown.get("hrrr", {}).get("max")
    if lead_days == 0 and REQUIRE_HRRR_ON_D0 and hrrr_max is None:
        candidate["missing_hrrr_on_d0"] = True
        return candidate

    hrrr_veto = False
    hrrr_veto_reason = None

    if hrrr_max is not None:
        if bracket_str and bracket_str.startswith("[>, "):
            strike_val = float(floor) - 0.5
            if hrrr_max < strike_val:
                hrrr_veto = True
                hrrr_veto_reason = f"HRRR {hrrr_max}°F < Strike {strike_val}°F"
        elif bracket_str and bracket_str.startswith("[<, "):
            strike_val = float(cap) + 0.5
            if hrrr_max > strike_val:
                hrrr_veto = True
                hrrr_veto_reason = f"HRRR {hrrr_max}°F > Strike {strike_val}°F"
        elif floor is not None and cap is not None:
            if not ((float(floor) - 1.0) <= hrrr_max <= (float(cap) + 1.0)):
                hrrr_veto = True
                hrrr_veto_reason = f"HRRR {hrrr_max}°F outside [{float(floor)-1.0}, {float(cap)+1.0}]"

    candidate["hrrr_veto"] = hrrr_veto
    candidate["hrrr_veto_reason"] = hrrr_veto_reason

    # Hard veto if BOTH HRRR and deep opposing liquidity ($500+) disagree with global models
    if hrrr_veto and opposing_depth >= DEEP_LIQUIDITY_FLOOR_USD:
        candidate["vetoed_by_hrrr_and_depth"] = True
        return candidate

    # v5.8: Hard veto implausible >=20% edge against >=$500 opposing NO depth (38.5% WR in v5.7)
    if VETO_IMPLAUSIBLE_EDGE_VS_DEPTH and implausible:
        candidate["vetoed_by_implausible_edge"] = True
        return candidate

    # Require higher edge hurdle on tail contracts ([<, X] or [>, X]) vs interior brackets
    is_tail = bool(bracket_str and (bracket_str.startswith("[<, ") or bracket_str.startswith("[>, ")))
    required_hurdle = TAKER_EDGE_HURDLE + (TAIL_EXTRA_EDGE_HURDLE if is_tail else 0.0)

    if (city_code not in BLACKLISTED_CITIES and
            MIN_ENTRY_PRICE_CENTS <= cur_ask <= MAX_ENTRY_PRICE_CENTS and
            ask_qty > 0 and not is_open and taker_edge >= required_hurdle):
        kelly_f = max(0.0, (p_effective - ask_prob) / (1.0 - ask_prob)) * KELLY_FRACTION
        desired_cost = running_bankroll * kelly_f
        desired_cost = min(desired_cost, running_bankroll * MAX_SINGLE_TRADE_FRACTION)

        if implausible:
            desired_cost *= IMPLAUSIBLE_EDGE_SIZE_DAMPENER

        if hrrr_veto:
            desired_cost *= HRRR_VETO_SIZE_DAMPENER

        cheap_entry = cur_ask < CHEAP_ENTRY_PRICE_THRESHOLD_CENTS
        if cheap_entry:
            desired_cost *= CHEAP_ENTRY_SIZE_DAMPENER

        desired_contracts = max(1, int(desired_cost / cur_ask))
        actual_contracts = min(desired_contracts, ask_qty)
        candidate["contracts"] = actual_contracts
        candidate["tp_target"] = compute_tp_target(cur_ask, p_effective)
        candidate["qualified"] = True
        candidate["hrrr_dampened"] = hrrr_veto
        candidate["cheap_entry_dampened"] = cheap_entry

    return candidate

async def scan_and_enter(client: httpx.AsyncClient, vault: list, weather_cache: dict, reliability: dict = None):
    current_bankroll = calculate_paper_bankroll(vault)
    running_bankroll = current_bankroll  
    # One-and-Done Guard: block re-entry on any city+target_date already traded
    open_dates = {
        f"{d['city']}_{d['target_date']}"
        for d in vault
        if d.get("status") in ("OPEN", "CLOSED_TAKE_PROFIT", "CLOSED_STOP_LOSS", "SETTLED")
    }
    active_open_cities = {d["city"] for d in vault if d.get("status") == "OPEN"}
    open_tickers = {d["ticker"] for d in vault if d.get("ticker")}
    vault_updated = False
    if reliability is None:
        reliability = compute_model_reliability()

    _now = datetime.now(timezone.utc)
    stale_keys = [k for k, v in _PENDING_CONFIRMATION.items()
                  if (_now - v["first_seen"]).total_seconds() > ENTRY_CONFIRMATION_WINDOW_SECONDS * 2]
    for k in stale_keys:
        _PENDING_CONFIRMATION.pop(k, None)

    halted = current_bankroll <= STARTING_PAPER_BANKROLL * (1 - MAX_DRAWDOWN_HALT_FRACTION)
    if halted:
        print(f"[RISK HALT] Bankroll ({current_bankroll}¢) has breached the drawdown limit.")

    telemetry_summary = {"timestamp": datetime.now(timezone.utc).isoformat(), "halted": halted, "cities": []}

    for city_code, info in CITIES.items():
        print(f">> Scanning {info['name']} ({info['ticker_prefix']})...")
        city_telemetry = {"city": city_code, "name": info["name"], "status": "NO_QUALIFYING_OPPORTUNITY",
                           "forecast": {}, "top_candidate": None}

        try:
            today_local = datetime.now(ZoneInfo(info["tz"])).strftime("%Y-%m-%d")
        except Exception:
            today_local = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        try:
            if city_code not in weather_cache:
                weather_cache[city_code] = await get_cached_weather(client, city_code, info)
            weather = weather_cache[city_code]

            if not weather:
                city_telemetry["status"] = "WEATHER_UNAVAILABLE"
                telemetry_summary["cities"].append(city_telemetry)
                continue

            for d_str, (mu, sigma, n, vals, m_breakdown) in weather.items():
                city_telemetry["forecast"][d_str] = {
                    "mean": round(mu, 1), "sigma": round(sigma, 2), "members": n,
                    "gfs": m_breakdown["gfs"], "ecmwf": m_breakdown["ecmwf"],
                    "hrrr": m_breakdown.get("hrrr", {})
                }

            m_resp = await client.get(f"{BASE_URL}/markets?series_ticker={info['ticker_prefix']}&status=open",
                                       timeout=10.0)
            if m_resp.status_code != 200:
                city_telemetry["status"] = "API_ERROR"
                telemetry_summary["cities"].append(city_telemetry)
                continue
            markets = m_resp.json().get("markets", [])
        except Exception as e:
            print(f"   [SCAN ERROR] {city_code}: {e}")
            city_telemetry["status"] = f"SCAN_ERROR: {e}"
            telemetry_summary["cities"].append(city_telemetry)
            continue

        candidates = []
        for m in markets:
            if m.get("ticker") in open_tickers:
                continue
                
            try:
                candidate = await _evaluate_market(client, city_code, m, weather, open_dates, running_bankroll, reliability)
            except Exception as e:
                print(f"   [MARKET EVAL ERROR] {m.get('ticker', '?')}: {e}")
                continue
            if candidate is None:
                continue
            if candidate.get("qualified"):
                candidates.append(candidate)
            candidate_edge = candidate["edge"] if candidate["edge"] is not None else -999.0
            top_edge = (city_telemetry["top_candidate"]["edge"]
                        if city_telemetry["top_candidate"] and city_telemetry["top_candidate"]["edge"] is not None
                        else -999.0)
            if (city_telemetry["top_candidate"] is None) or (candidate_edge > top_edge):
                city_telemetry["top_candidate"] = candidate

        if city_code in BLACKLISTED_CITIES:
            city_telemetry["status"] = "STATION_BLACKLISTED_SEASONAL_DRAG"
        elif halted:
            city_telemetry["status"] = "RISK_HALT_NO_NEW_ENTRIES"
        elif candidates:
            best = max(candidates, key=lambda x: x["edge"])

            now = datetime.now(timezone.utc)
            pending = _PENDING_CONFIRMATION.get(best["ticker"])
            confirmed = (pending is not None and
                         (now - pending["first_seen"]).total_seconds() <= ENTRY_CONFIRMATION_WINDOW_SECONDS)

            if not confirmed:
                _PENDING_CONFIRMATION[best["ticker"]] = {"first_seen": now, "edge": best["edge"]}
                city_telemetry["status"] = (f"HELD_FOR_CONFIRMATION ({best['ticker']} edge {best['edge']}% -- "
                                             f"awaiting a second confirming cycle before entering)")
                print(f"   [HELD] {best['ticker']} qualifies (edge {best['edge']}%) but awaiting a second "
                      f"confirming cycle before entering.")
            else:
                _PENDING_CONFIRMATION.pop(best["ticker"], None)
                filled_contracts, fill_price, fill_note = simulate_fill(best["contracts"], best["ask"])
                cost = fill_price * filled_contracts
                
                vault.append({
                    "city": best["city"], "target_date": best["target_date"], "ticker": best["ticker"],
                    "bracket": best["bracket"], "entry_price": fill_price, "contracts": filled_contracts,
                    "take_profit_cents": best["tp_target"], "current_bid": fill_price, "current_ask": fill_price,
                    "last_valid_bid": fill_price, "unrealized_pnl_cents": 0, "status": "OPEN",
                    "realized_pnl_cents": None, 
                    "entry_p_model": best["p_effective"], 
                    "entry_p_gaussian": best["p_model"],
                    "entry_p_empirical": best["p_empirical"],
                    "entry_opposing_depth_usd": best.get("no_depth_usd", 0.0),
                    "implausible_edge_vs_liquidity": best.get("implausible_edge_vs_liquidity", False),
                    "risk_flag": None, "drift_checks": {"15m": False, "60m": False},
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "requested_contracts": best["contracts"], "requested_price": best["ask"],
                    "gfs_mu": best.get("gfs_mu"), "gfs_sigma": best.get("gfs_sigma"),
                    "ecmwf_mu": best.get("ecmwf_mu"), "ecmwf_sigma": best.get("ecmwf_sigma"),
                    "hrrr_max": best.get("hrrr_max"),
                    "hrrr_dampened": best.get("hrrr_dampened", False),
                    "cheap_entry_dampened": best.get("cheap_entry_dampened", False),
                    "reliability_weighted_mu": best.get("reliability_weighted_mu"),
                    "reliability_best_model": best.get("reliability_best_model"),
                })
                open_dates.add(f"{best['city']}_{best['target_date']}")
                active_open_cities.add(best["city"])
                open_tickers.add(best["ticker"])
                running_bankroll -= cost
                vault_updated = True
                save_vault(vault)
                
                fill_suffix = f" [SIMULATED FILL ISSUE: {fill_note}]" if fill_note else ""
                dampener_bits = []
                if best.get("implausible_edge_vs_liquidity"):
                    dampener_bits.append("implausible edge vs. deep liquidity")
                if best.get("hrrr_dampened"):
                    dampener_bits.append("HRRR disagreement")
                if best.get("cheap_entry_dampened"):
                    dampener_bits.append("cheap entry")
                dampener_suffix = f" [SIZE DAMPENED: {', '.join(dampener_bits)}]" if dampener_bits else ""
                city_telemetry["status"] = f"ENTERED: {best['ticker']} @ {fill_price}¢ x {filled_contracts}{fill_suffix}{dampener_suffix}"
                print(f"   [ENTERED] {best['ticker']} ({best['bracket']}) @ {fill_price}¢ x {filled_contracts} "
                      f"contracts (Edge: {best['edge']}%, bankroll left this cycle: {running_bankroll:.0f}¢)"
                      f"{fill_suffix}{dampener_suffix}")

                append_decision_log({
                    "timestamp": datetime.now(timezone.utc).isoformat(), "event": "ORDER_ENTERED",
                    "city": best["city"], "ticker": best["ticker"], "bracket": best["bracket"],
                    "target_date": best["target_date"], "lead_days": best.get("lead_days", 0),
                    "forecast_mu": best["forecast_mu"],
                    "forecast_sigma": best["forecast_sigma"], 
                    "opposing_depth_usd": best.get("no_depth_usd", 0.0),
                    "implausible_edge_vs_liquidity": best.get("implausible_edge_vs_liquidity", False),
                    "p_effective": best["p_effective"],
                    "p_model": best["p_model"], 
                    "p_empirical": best["p_empirical"],
                    "requested_ask": best["ask"], "requested_contracts": best["contracts"], "ask_qty": best["ask_qty"],
                    "fill_price": fill_price, "filled_contracts": filled_contracts, "fill_note": fill_note,
                    "edge": best["edge"], "tp_target": best["tp_target"],
                    "gfs_mu": best.get("gfs_mu"), "gfs_sigma": best.get("gfs_sigma"),
                    "ecmwf_mu": best.get("ecmwf_mu"), "ecmwf_sigma": best.get("ecmwf_sigma"),
                    "hrrr_max": best.get("hrrr_max"),
                    "hrrr_dampened": best.get("hrrr_dampened", False),
                    "cheap_entry_dampened": best.get("cheap_entry_dampened", False),
                    "reliability_weighted_mu": best.get("reliability_weighted_mu"),
                    "reliability_best_model": best.get("reliability_best_model"),
                })
        elif (city_code in active_open_cities) or (f"{city_code}_{today_local}" in open_dates):
            city_telemetry["status"] = "POSITION_ALREADY_ACTIVE_OR_TRADED_TODAY"
            top = city_telemetry.get("top_candidate")
            if top and top.get("gfs_mu") is not None and top.get("ecmwf_mu") is not None:
                append_decision_log({
                    "timestamp": datetime.now(timezone.utc).isoformat(), "event": "EVALUATED_ALREADY_OPEN",
                    "city": city_code, "ticker": top.get("ticker"), "bracket": top.get("bracket"),
                    "target_date": top.get("target_date"),
                    "gfs_mu": top.get("gfs_mu"), "gfs_sigma": top.get("gfs_sigma"),
                    "ecmwf_mu": top.get("ecmwf_mu"), "ecmwf_sigma": top.get("ecmwf_sigma"),
                    "hrrr_max": top.get("hrrr_max"),
                })
        elif city_telemetry["top_candidate"]:
            top = city_telemetry["top_candidate"]
            if top["ask"] <= 0:
                city_telemetry["status"] = f"NO_LIQUIDITY (Best: {top['bracket']} Fair: {top['p_effective']}¢ No Ask)"
            elif top.get("missing_hrrr_on_d0"):
                city_telemetry["status"] = f"AWAITING_HRRR_DATA (Best: {top['bracket']} HRRR null on D+0)"
            elif top.get("vetoed_by_hrrr_and_depth"):
                city_telemetry["status"] = (f"VETOED_HRRR_AND_DEPTH (Best: {top['bracket']} "
                                             f"{top.get('hrrr_veto_reason')} vs ${top.get('no_depth_usd', 0):.0f} NO depth)")
            elif top.get("vetoed_by_implausible_edge"):
                city_telemetry["status"] = (f"VETOED_IMPLAUSIBLE_EDGE (Best: {top['bracket']} "
                                             f"Edge: {top['edge']}% vs ${top.get('no_depth_usd', 0):.0f} NO depth)")
            elif not (MIN_ENTRY_PRICE_CENTS <= top["ask"] <= MAX_ENTRY_PRICE_CENTS) and top["edge"] is not None and top["edge"] >= TAKER_EDGE_HURDLE * 100:
                city_telemetry["status"] = (f"OUTSIDE_PRICE_FENCE (Best: {top['bracket']} "
                                             f"Ask: {top['ask']}¢ outside {MIN_ENTRY_PRICE_CENTS}¢-{MAX_ENTRY_PRICE_CENTS}¢)")
            else:
                city_telemetry["status"] = (f"EDGE_BELOW_HURDLE (Best: {top['bracket']} "
                                             f"Edge: {top['edge']}% vs {TAKER_EDGE_HURDLE*100:.1f}%)")
                append_decision_log({
                    "timestamp": datetime.now(timezone.utc).isoformat(), "event": "REJECTED_LOW_EDGE",
                    "city": city_code, "ticker": top["ticker"], "bracket": top["bracket"],
                    "target_date": top["target_date"], "forecast_mu": top["forecast_mu"],
                    "forecast_sigma": top["forecast_sigma"], 
                    "p_effective": top["p_effective"],
                    "p_model": top["p_model"], 
                    "p_empirical": top["p_empirical"],
                    "bid": top["bid"], "ask": top["ask"], "edge": top["edge"],
                    "gfs_mu": top.get("gfs_mu"), "gfs_sigma": top.get("gfs_sigma"),
                    "ecmwf_mu": top.get("ecmwf_mu"), "ecmwf_sigma": top.get("ecmwf_sigma"),
                    "hrrr_max": top.get("hrrr_max")
                })

        telemetry_summary["cities"].append(city_telemetry)

    save_telemetry(telemetry_summary)
    if not vault_updated:
        print("[VAULT UP TO DATE] No new dates to enter or criteria unmet.")

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

async def run_cycle():
    active_names = [c["name"] for code, c in CITIES.items() if code not in BLACKLISTED_CITIES]
    print("=" * 80)
    print(f" KALSHI MULTI-CITY QUANT SCANNER & VAULT (v5.8) | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f" Active Entry Scope: {', '.join(active_names)} | D+{MAX_ENTRY_LEAD_DAYS} | Local Cutoff < {MAX_LOCAL_ENTRY_HOUR}:00 | Band {MIN_ENTRY_PRICE_CENTS}¢-{MAX_ENTRY_PRICE_CENTS}¢")
    if BLACKLISTED_CITIES:
        print(f" Blacklisted (Shadow Only): {', '.join(sorted(BLACKLISTED_CITIES))}")
    print("-" * 80)
    print(" AUDITING STORED PAPER TRADES (TRACKING TRAJECTORY & RESOLUTION)")
    print("-" * 80)

    vault = load_vault()
    weather_cache = {}
    reliability = compute_model_reliability()
    limits = httpx.Limits(max_keepalive_connections=10, max_connections=20)
    
    async with httpx.AsyncClient(limits=limits) as client:
        await audit_vault(client, vault, weather_cache, reliability)
        print("-" * 80)
        await scan_and_enter(client, vault, weather_cache, reliability)
    print("=" * 80 + "\n")

async def main():
    if "--loop" in sys.argv:
        while True:
            try:
                await run_cycle()
            except Exception as e:
                print(f"[DAEMON CYCLE ERROR] {datetime.now(timezone.utc)}: {e}")
            await asyncio.sleep(60)
    else:
        await run_cycle()

if __name__ == "__main__":
    asyncio.run(main())