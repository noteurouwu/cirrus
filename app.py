import streamlit as st
import json
import os
import pandas as pd
import plotly.express as px
from datetime import datetime, timezone

st.set_page_config(
    page_title="Terminal",
    page_icon="🤬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Dark Theme styling
st.markdown("""
<style>
    .reportview-container, .main, .block-container {
        background-color: #0b0e14;
        color: #e6edf3;
    }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .metric-val {
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
    }
    .metric-sub-green {
        font-size: 14px;
        font-weight: 600;
        color: #3fb950;
    }
    .metric-sub-red {
        font-size: 14px;
        font-weight: 600;
        color: #f85149;
    }
</style>
""", unsafe_allow_html=True)

VAULT_FILE = "paper_vault.json"
TELEMETRY_FILE = "scanner_telemetry.json"
VERIF_FILE = "ground_truth_verification.jsonl"
DECISION_LOG_FILE = "decision_log.jsonl"
DRIFT_LOG_FILE = "drift_log.jsonl"
STARTING_BANKROLL = 100.0

def load_data():
    vault = []
    if os.path.exists(VAULT_FILE):
        try:
            with open(VAULT_FILE, "r") as f:
                vault = json.load(f)
        except Exception:
            vault = []
            
    telemetry = {}
    if os.path.exists(TELEMETRY_FILE):
        try:
            with open(TELEMETRY_FILE, "r") as f:
                telemetry = json.load(f)
        except Exception:
            telemetry = {}
            
    return vault, telemetry

vault, telemetry = load_data()

st.title("Terminal")
col_l, col_m, col_r = st.columns([6, 2, 2])

with col_l:
    st.caption(f"Last Refreshed: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")

with col_m:
    # Export Vault JSON directly to browser
    vault_raw = json.dumps(vault, indent=2) if vault else "[]"
    st.download_button(
        label="📥 Export Vault JSON",
        data=vault_raw,
        file_name=f"paper_vault_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        use_container_width=True
    )

with col_r:
    if st.button("🔄 Refresh", use_container_width=True):
        st.rerun()

# --- TOP METRICS ---
closed_trades = [d for d in vault if d.get("status") in ["CLOSED_TAKE_PROFIT", "SETTLED", "CLOSED_STOP_LOSS"]]
open_trades = [d for d in vault if d.get("status") == "OPEN"]

realized_pnl = sum(float(d.get("realized_pnl_cents", 0) or 0) for d in closed_trades)
unrealized_pnl = sum(float(d.get("unrealized_pnl_cents", 0) or 0) for d in open_trades)
simulated_equity = STARTING_BANKROLL + ((realized_pnl + unrealized_pnl) / 100.0)

won_trades = sum(1 for d in closed_trades if float(d.get("realized_pnl_cents", 0) or 0) > 0)
win_rate = (won_trades / len(closed_trades) * 100.0) if closed_trades else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="metric-card">
        <div style="color: #8b949e; font-size: 13px;">Simulated Equity (MTM)</div>
        <div class="metric-val">${simulated_equity:,.2f}</div>
        <div class="{'metric-sub-green' if (realized_pnl + unrealized_pnl) >= 0 else 'metric-sub-red'}">
            {'+' if (realized_pnl + unrealized_pnl) >= 0 else ''}{(realized_pnl + unrealized_pnl)/100.0:.2f} USD
        </div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="metric-card">
        <div style="color: #8b949e; font-size: 13px;">Total Realized P&L</div>
        <div class="metric-val">{int(round(realized_pnl)):+d}¢</div>
        <div class="{'metric-sub-green' if realized_pnl >= 0 else 'metric-sub-red'}">
            {'+' if realized_pnl >= 0 else ''}{(realized_pnl/100.0)/STARTING_BANKROLL*100.0:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="metric-card">
        <div style="color: #8b949e; font-size: 13px;">Unrealized MTM P&L</div>
        <div class="metric-val">{int(round(unrealized_pnl)):+d}¢</div>
        <div class="{'metric-sub-green' if unrealized_pnl >= 0 else 'metric-sub-red'}">
            {'+' if unrealized_pnl >= 0 else ''}{unrealized_pnl/100.0:.2f} USD
        </div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="metric-card">
        <div style="color: #8b949e; font-size: 13px;">Active Positions</div>
        <div class="metric-val">{len(open_trades)}</div>
        <div style="color: #8b949e; font-size: 13px;">{len(closed_trades)} Closed ({win_rate:.1f}% Win)</div>
    </div>
    """, unsafe_allow_html=True)

# --- 🧠 THOUGHT FEED / TELEMETRY MATRIX ---
st.subheader("🧠 Engine Thought Feed & Opportunity Matrix")

if telemetry and "cities" in telemetry:
    t_stamp = telemetry.get("timestamp", "N/A")
    st.caption(f"Engine Cycle Timestamp: {t_stamp}")

    if telemetry.get("halted"):
        st.error("🛑 RISK HALT ACTIVE — bankroll has breached the drawdown limit. "
                 "No new entries this cycle; existing positions are still being audited/settled.")

    matrix_rows = []
    for c in telemetry.get("cities", []):
        city = c.get("city", "N/A")
        name = c.get("name", "N/A")
        status = c.get("status", "N/A")
        top = c.get("top_candidate") or {}
        
        fc_str = "N/A"
        gfs_str = "—"
        ecm_str = "—"
        hrrr_str = "—"
        
        if c.get("forecast"):
            first_date = list(c["forecast"].keys())[0]
            f_data = c["forecast"][first_date]
            mu = f_data.get("mean", 0)
            sig = f_data.get("sigma", 0)
            fc_str = f"{mu}°F (±{sig}°)"
            
            # Model Breakdown extraction
            if "gfs" in f_data and f_data["gfs"].get("mean") is not None:
                gfs_str = f"{f_data['gfs']['mean']}°F (±{f_data['gfs']['sigma']}°)"
            if "ecmwf" in f_data and f_data["ecmwf"].get("mean") is not None:
                ecm_str = f"{f_data['ecmwf']['mean']}°F (±{f_data['ecmwf']['sigma']}°)"
            if "hrrr" in f_data and f_data["hrrr"].get("max") is not None:
                hrrr_str = f"{f_data['hrrr']['max']}°F"

        bracket = top.get("bracket", "—")
        p_model = top.get('p_model')
        p_empirical = top.get('p_empirical')
        if top and p_model is not None:
            fair_val = f"{p_model}¢"
            if p_empirical is not None:
                fair_val += f" / {p_empirical}¢ emp."
        else:
            fair_val = "—"
        ask_val = f"{top.get('ask', 0)}¢" if top and top.get('ask', 0) > 0 else "None"
        edge_raw = top.get('edge')
        edge_val = f"{edge_raw:+.1f}%" if (top and edge_raw is not None) else "—"

        matrix_rows.append({
            "City": city,
            "Station": name,
            "Baseline (μ ± σ)": fc_str,
            "GFS ENS": gfs_str,
            "ECMWF ENS": ecm_str,
            "Shadow HRRR": hrrr_str,
            "|GFS-ECMWF| Δ": (f"{abs(f_data['gfs']['mean'] - f_data['ecmwf']['mean']):.1f}°F"
                               if c.get("forecast") and f_data.get("gfs", {}).get("mean") is not None
                               and f_data.get("ecmwf", {}).get("mean") is not None else "—"),
            "|HRRR-Ens| Δ": (f"{abs(f_data['hrrr']['max'] - mu):.1f}°F"
                              if c.get("forecast") and f_data.get("hrrr", {}).get("max") is not None else "—"),
            "Top Bracket": bracket,
            "Model Fair Val": fair_val,
            "Best Ask": ask_val,
            "Edge": edge_val,
            "Decision Status": status
        })

    tdf = pd.DataFrame(matrix_rows)
    st.dataframe(tdf, use_container_width=True, hide_index=True)
else:
    st.info("Scanner telemetry file initializing... will populate on next test.py sweep.")

# --- 📌 OPEN POSITIONS (WITH LIVE BID/ASK & MTM) ---
st.subheader("📌 Open Positions")
if open_trades:
    rows = []
    for t in open_trades:
        entry = t.get("entry_price", 0)
        bid = t.get("current_bid", 0)
        ask = t.get("current_ask", 0)
        last_valid = t.get("last_valid_bid", entry)
        risk_flag = t.get("risk_flag")
        
        if bid > 0 and ask > 0:
            market_str = f"{bid}¢ / {ask}¢"
        elif bid > 0 and ask == 0:
            market_str = f"{bid}¢ / —"
        elif bid == 0 and ask > 0:
            market_str = f"— / {ask}¢ (Mark: {last_valid}¢)"
        else:
            market_str = f"No Live Book (Mark: {last_valid}¢)"
        
        mtm = t.get("unrealized_pnl_cents", None)
        mtm_str = f"{int(round(mtm)):+d}¢" if mtm is not None else "—"
        
        tp = t.get("take_profit_cents", None)
        tp_str = f"{int(round(tp))}¢" if tp is not None else "—"

        status_col = f"HOLD (TP: {tp_str})"
        if risk_flag:
            status_col += f" ⚠️ {risk_flag}"

        req_contracts = t.get("requested_contracts", t.get("contracts", 0))
        req_price = t.get("requested_price", entry)
        fill_notes = []
        if t.get("contracts", 0) < req_contracts:
            fill_notes.append(f"Partial {t.get('contracts', 0)}/{req_contracts}")
        if entry > req_price:
            fill_notes.append(f"Slip +{int(round(entry - req_price))}¢")
        fill_quality = " · ".join(fill_notes) if fill_notes else "Full @ ask"

        damp_notes = []
        if t.get("cheap_entry_dampened"):
            damp_notes.append("Cheap entry (0.5×)")
        if t.get("implausible_edge_vs_liquidity"):
            damp_notes.append("Implausible edge (0.25×)")
        dampened = " · ".join(damp_notes) if damp_notes else "—"

        rows.append({
            "City": t.get("city", "—"),
            "Target Date": t.get("target_date", "—"),
            "Ticker": t.get("ticker", "—"),
            "Bracket": t.get("bracket", "—"),
            "Entry Basis": f"{int(round(entry))}¢",
            "Contracts": t.get("contracts", 0),
            "Fill Quality": fill_quality,
            "Sized Down By": dampened,
            "Current Market": market_str,
            "Unrealized P&L": mtm_str,
            "Plan": status_col
        })
    df_open = pd.DataFrame(rows)
    st.dataframe(df_open, use_container_width=True, hide_index=True)
    st.download_button(
        label="📥 Export Open Positions CSV",
        data=df_open.to_csv(index=False),
        file_name=f"open_positions_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
else:
    st.caption("No open positions.")

# --- 📜 CLOSED TRADES ---
st.subheader("📜 Closed Trades History")
if closed_trades:
    c_rows = []
    for t in closed_trades:
        entry = t.get("entry_price", 0)
        exit_p = t.get("exit_price", None)
        exit_str = f"{int(round(exit_p))}¢" if exit_p is not None else "Settled"
        realized = t.get("realized_pnl_cents", 0) or 0

        req_contracts = t.get("requested_contracts", t.get("contracts", 0))
        req_price = t.get("requested_price", entry)
        fill_notes = []
        if t.get("contracts", 0) < req_contracts:
            fill_notes.append(f"Partial {t.get('contracts', 0)}/{req_contracts}")
        if entry > req_price:
            fill_notes.append(f"Slip +{int(round(entry - req_price))}¢")
        fill_quality = " · ".join(fill_notes) if fill_notes else "Full @ ask"

        damp_notes = []
        if t.get("cheap_entry_dampened"):
            damp_notes.append("Cheap entry (0.5×)")
        if t.get("implausible_edge_vs_liquidity"):
            damp_notes.append("Implausible edge (0.25×)")
        dampened = " · ".join(damp_notes) if damp_notes else "—"

        c_rows.append({
            "City": t.get("city", "—"),
            "Target Date": t.get("target_date", "—"),
            "Ticker": t.get("ticker", "—"),
            "Bracket": t.get("bracket", "—"),
            "Entry Basis": f"{int(round(entry))}¢",
            "Contracts": t.get("contracts", 0),
            "Fill Quality": fill_quality,
            "Sized Down By": dampened,
            "Exit Price": exit_str,
            "Realized P&L": f"{int(round(realized)):+d}¢",
            "Status": t.get("status", "—")
        })
    df_closed = pd.DataFrame(c_rows)
    st.dataframe(df_closed, use_container_width=True, hide_index=True)
    st.download_button(
        label="📥 Export Closed Trades CSV",
        data=df_closed.to_csv(index=False),
        file_name=f"closed_trades_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
else:
    st.caption("Awaiting first closed trade.")

# --- ACCOUNT EQUITY CURVE ---
st.subheader("📈 Account Equity Curve ($USD)")
if closed_trades:
    running = STARTING_BANKROLL
    curve_data = [{"Trade #": 0, "Equity ($USD)": running}]
    for idx, t in enumerate(closed_trades, 1):
        running += float(t.get("realized_pnl_cents", 0) or 0) / 100.0
        curve_data.append({"Trade #": idx, "Equity ($USD)": round(running, 2)})
    df_curve = pd.DataFrame(curve_data)
    fig = px.line(df_curve, x="Trade #", y="Equity ($USD)", markers=True)
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0b0e14",
        paper_bgcolor="#0b0e14",
        margin=dict(l=20, r=20, t=20, b=20),
        height=320
    )
    fig.update_traces(line_color="#58a6ff", line_width=2.5)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.caption("Awaiting settled or closed trades to plot the equity curve.")

# --- 🎯 GROUND TRUTH MODEL SCORECARD ---
st.subheader("🎯 Ground Truth Model Scorecard (MAE & Bias vs. Actual Observed)")
st.caption("Measures actual forecast skill against historical station observations from ground_truth_verification.jsonl. "
           "This feeds the inverse-MAE reliability weighting.")

if os.path.exists(VERIF_FILE):
    try:
        with open(VERIF_FILE, "r") as f:
            v_lines = [json.loads(line) for line in f if line.strip()]
        if v_lines:
            df_v = pd.DataFrame(v_lines)
            rows = []
            for city_code, grp in df_v.groupby("city"):
                g_mae = grp["gfs_error"].abs().mean()
                e_mae = grp["ecmwf_error"].abs().mean()
                h_mae = grp["hrrr_error"].abs().mean()
                
                best_model = "GFS"
                min_mae = g_mae
                if pd.notnull(e_mae) and e_mae < min_mae:
                    best_model = "ECMWF"
                    min_mae = e_mae
                if pd.notnull(h_mae) and h_mae < min_mae:
                    best_model = "Shadow HRRR"

                rows.append({
                    "Station": city_code,
                    "Ground Truth Settlements": len(grp),
                    "GFS MAE": f"{g_mae:.2f}°F" if pd.notnull(g_mae) else "—",
                    "ECMWF MAE": f"{e_mae:.2f}°F" if pd.notnull(e_mae) else "—",
                    "Shadow HRRR MAE": f"{h_mae:.2f}°F" if pd.notnull(h_mae) else "—",
                    "Best Performing Model": best_model
                })
            df_gt = pd.DataFrame(rows)
            st.dataframe(df_gt, use_container_width=True, hide_index=True)
            st.download_button(
                label="Export Ground Truth Verification CSV",
                data=df_gt.to_csv(index=False),
                file_name=f"ground_truth_scorecard_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.caption("Awaiting first settled trades with ground truth observations.")
    except Exception as e:
        st.warning(f"Error compiling verification scorecard: {e}")
else:
    st.caption("No verification file detected yet.")

# --- 📊 HISTORICAL MODEL DIVERGENCE BY STATION ---
st.subheader("Historical Model Divergence by Station")
st.caption("Aggregated across every logged evaluation in decision_log.jsonl. This measures how much "
           "GFS and ECMWF disagree with each other across cycles.")
if os.path.exists(DECISION_LOG_FILE):
    try:
        with open(DECISION_LOG_FILE, "r") as f:
            div_lines = f.readlines()
        by_city = {}
        for line in div_lines:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            gfs_mu = rec.get("gfs_mu")
            ecmwf_mu = rec.get("ecmwf_mu")
            if gfs_mu is None or ecmwf_mu is None:
                continue
            city = rec.get("city", "—")
            by_city.setdefault(city, []).append(float(gfs_mu) - float(ecmwf_mu))

        if by_city:
            div_rows = []
            for city, diffs in sorted(by_city.items()):
                abs_diffs = [abs(d) for d in diffs]
                net_bias = sum(diffs) / len(diffs)
                bias_label = "GFS warmer" if net_bias > 0 else ("ECMWF warmer" if net_bias < 0 else "even")
                div_rows.append({
                    "City": city,
                    "Samples": len(diffs),
                    "Mean |GFS-ECMWF|": f"{sum(abs_diffs)/len(abs_diffs):.2f}°F",
                    "Max |GFS-ECMWF|": f"{max(abs_diffs):.2f}°F",
                    "Net Bias": f"{net_bias:+.2f}°F ({bias_label})",
                })
            df_div = pd.DataFrame(div_rows)
            st.dataframe(df_div, use_container_width=True, hide_index=True)
            st.download_button(
                label="Export Divergence CSV",
                data=df_div.to_csv(index=False),
                file_name=f"model_divergence_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.caption("No logged evaluations with both gfs_mu and ecmwf_mu yet.")
    except Exception as e:
        st.warning(f"Error computing model divergence: {e}")
else:
    st.caption("No `decision_log.jsonl` file detected yet.")

# --- 🏙️ REAL-TIME CITY PERFORMANCE SCORECARD ---
st.subheader("City Performance Scorecard")
city_stats = {}
for d in vault:
    c = d.get("city", "UNK")
    if c not in city_stats:
        city_stats[c] = {"realized": 0.0, "unrealized": 0.0, "closed": 0, "open": 0}
    if d.get("status") in ("CLOSED_TAKE_PROFIT", "SETTLED", "CLOSED_STOP_LOSS"):
        city_stats[c]["realized"] += float(d.get("realized_pnl_cents", 0) or 0)
        city_stats[c]["closed"] += 1
    elif d.get("status") == "OPEN":
        city_stats[c]["unrealized"] += float(d.get("unrealized_pnl_cents", 0) or 0)
        city_stats[c]["open"] += 1

if city_stats:
    scorecard_data = []
    for c, s in sorted(city_stats.items(), key=lambda x: x[1]["realized"], reverse=True):
        tot_pnl = s["realized"] + s["unrealized"]
        scorecard_data.append({
            "City": c,
            "Realized P&L": f"{s['realized']/100.0:+.2f} USD ({int(round(s['realized'])):+d}¢)",
            "Unrealized MTM": f"{s['unrealized']/100.0:+.2f} USD ({int(round(s['unrealized'])):+d}¢)",
            "Net P&L": f"{tot_pnl/100.0:+.2f} USD",
            "Trade Distribution": f"{s['closed']} settled | {s['open']} open"
        })
    st.dataframe(pd.DataFrame(scorecard_data), use_container_width=True, hide_index=True)
else:
    st.caption("No trade history available yet to calculate city performance.")

# --- 🎯 PRICE DRIFT / ADVERSE SELECTION ---
st.subheader("Post-Fill Price Drift")
st.caption("Compares entry price to the market's bid/ask 15 and 60 minutes after each fill from drift_log.jsonl.")

if os.path.exists(DRIFT_LOG_FILE):
    try:
        with open(DRIFT_LOG_FILE, "r") as f:
            drift_lines = f.readlines()
        drift_records = [json.loads(line) for line in reversed(drift_lines[-100:])]

        if drift_records:
            d_rows = []
            for r in drift_records:
                entry = r.get("entry_price", 0)
                cur_bid = r.get("cur_bid", 0)
                drift_cents = cur_bid - entry
                d_rows.append({
                    "Timestamp": r.get("timestamp", "—"),
                    "Checkpoint": r.get("event", "—").replace("DRIFT_", "+"),
                    "City": r.get("city", "—"),
                    "Ticker": r.get("ticker", "—"),
                    "Entry": f"{int(round(entry))}¢",
                    "Bid/Ask Then": f"{r.get('cur_bid', 0)}¢ / {r.get('cur_ask', 0)}¢",
                    "Drift vs. Entry": f"{int(round(drift_cents)):+d}¢",
                })
            df_drift = pd.DataFrame(d_rows)
            st.dataframe(df_drift, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 Export Drift Log CSV",
                data=df_drift.to_csv(index=False),
                file_name=f"drift_log_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

            valid_drifts = [
                float(r.get("cur_bid", 0)) - float(r.get("entry_price", 0))
                for r in drift_records
                if r.get("cur_bid") is not None and r.get("entry_price") is not None
            ]
            
            if valid_drifts:
                avg_drift = sum(valid_drifts) / len(valid_drifts)
                if avg_drift < 0:
                    st.warning(f"Average post-fill drift is {avg_drift:+.1f}¢ — price tends to soften right after taker fill.")
                else:
                    st.success(f"Average post-fill drift is {avg_drift:+.1f}¢ — resting marks holding steady or gaining.")
        else:
            st.caption("Drift log is empty. Waiting for positions to reach the 15/60-minute checkpoints.")
    except Exception as e:
        st.warning(f"Error reading drift log: {e}")
else:
    st.caption("No `drift_log.jsonl` file detected yet.")

# --- 📜 DECISION & AUDIT TRAIL LOG ---
st.subheader("Real-Time Decision Trail (`decision_log.jsonl`)")

if os.path.exists(DECISION_LOG_FILE):
    try:
        with open(DECISION_LOG_FILE, "r") as f:
            lines = f.readlines()
        log_records = [json.loads(line) for line in reversed(lines[-100:])]
        
        if log_records:
            df_log = pd.DataFrame(log_records)
            st.dataframe(df_log, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 Export Recent Decision Log CSV",
                data=df_log.to_csv(index=False),
                file_name=f"decision_log_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.caption("Decision log is empty.")
    except Exception as e:
        st.warning(f"Error reading decision log: {e}")
else:
    st.caption("No `decision_log.jsonl` file detected yet.")