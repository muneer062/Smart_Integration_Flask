# =============================================================================
# SMART IRRIGATION — Streamlit Hackathon Prototype (app.py)
# AI-Powered Smart Automated Irrigation Management System
# Software-only MVP: all sensor readings and pump actions are SIMULATED
# =============================================================================

# --- Standard library ---
import os                          # Read environment variables (optional Groq key)
import json                        # Parse Groq JSON-style replies safely
import time                        # Small delays for a smoother demo feel
import random                      # Generate realistic-looking demo sensor noise
from datetime import datetime, timedelta  # Timestamps for history and charts

# --- Third-party ---
import numpy as np                 # Numeric helpers for demo series
import pandas as pd                # Tables and chart data
import plotly.express as px        # Clean, interactive charts
import plotly.graph_objects as go  # Gauge / indicator charts
import streamlit as st             # Web UI framework

# Groq is optional: the app still runs with rule-based logic if Groq is missing
try:
    from groq import Groq          # Official Groq Python SDK
    GROQ_SDK_AVAILABLE = True
except ImportError:
    GROQ_SDK_AVAILABLE = False


# =============================================================================
# PAGE CONFIG — must be the first Streamlit command
# =============================================================================
st.set_page_config(
    page_title="Smart Irrigation | Dashboard",
    page_icon="🌿",
    layout="wide",                 # Use the full width of the browser
    initial_sidebar_state="expanded",
)


# =============================================================================
# CUSTOM CSS — professional agri / green theme
# =============================================================================
st.markdown(
    """
    <style>
    /* Import a clean UI font */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:wght@600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'DM Sans', sans-serif;
    }

    /* Hide Streamlit chrome we don't need */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background: linear-gradient(180deg, #f4f7f2 0%, #e8efe4 40%, #f7f4ea 100%);
    }

    /* Hero / title */
    .hero-wrap {
        background: linear-gradient(135deg, #143d2b 0%, #1b5e20 55%, #2e7d32 100%);
        border-radius: 22px;
        padding: 28px 32px 24px 32px;
        color: #fff;
        box-shadow: 0 18px 40px rgba(20, 61, 43, 0.25);
        margin-bottom: 18px;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero-kicker {
        letter-spacing: 0.18em;
        font-size: 12px;
        opacity: 0.78;
        font-weight: 600;
        text-transform: uppercase;
    }
    .hero-title {
        font-family: 'Fraunces', serif;
        font-size: 34px;
        margin: 6px 0 4px 0;
        line-height: 1.15;
    }
    .hero-sub { opacity: 0.88; font-size: 15px; }

    /* Simulated banner */
    .sim-banner {
        background: #fff8e1;
        border: 1px solid #ffe082;
        color: #6d4c00;
        border-radius: 12px;
        padding: 10px 14px;
        font-size: 13.5px;
        margin: 8px 0 16px 0;
        font-weight: 500;
    }

    /* Metric cards */
    .kpi-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 16px 18px 14px 18px;
        border: 1px solid #e4ece0;
        box-shadow: 0 8px 22px rgba(27, 94, 32, 0.06);
        height: 100%;
    }
    .kpi-label {
        font-size: 12px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #607060;
        font-weight: 600;
    }
    .kpi-value {
        font-family: 'Fraunces', serif;
        font-size: 30px;
        color: #143d2b;
        margin: 4px 0 2px 0;
        line-height: 1.1;
    }
    .kpi-hint { font-size: 12.5px; color: #6b7a6b; }

    /* Status chips */
    .chip {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .chip-ok { background: #e8f5e9; color: #1b5e20; }
    .chip-warn { background: #fff3e0; color: #e65100; }
    .chip-off { background: #eceff1; color: #455a64; }
    .chip-on { background: #e3f2fd; color: #0d47a1; }
    .chip-sim { background: #fff8e1; color: #f57f17; }

    /* Recommendation box */
    .rec-box {
        background: #ffffff;
        border-radius: 18px;
        padding: 20px 22px;
        border-left: 6px solid #2e7d32;
        box-shadow: 0 10px 28px rgba(27, 94, 32, 0.08);
    }
    .rec-box.warn { border-left-color: #ef6c00; }
    .rec-box.info { border-left-color: #1565c0; }

    /* Pump visual */
    .pump-card {
        background: #0f241c;
        color: #e8f5e9;
        border-radius: 18px;
        padding: 18px 20px;
        min-height: 170px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: #10251c;
    }
    section[data-testid="stSidebar"] * {
        color: #e8f0e8 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stTextInput label,
    section[data-testid="stSidebar"] .stSlider label {
        color: #cfe3cf !important;
    }

    /* Tighten default widget spacing a little */
    .block-container { padding-top: 1.2rem; padding-bottom: 2.4rem; }

    /* Disclaimer footer */
    .disc {
        margin-top: 28px;
        font-size: 12.5px;
        color: #5d6b5d;
        background: #ffffffaa;
        border-radius: 12px;
        padding: 12px 14px;
        border: 1px solid #dce6d8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# DOMAIN DATA — demo fields + crop thresholds (illustrative only, not agronomic advice)
# Inspired by typical IoT agriculture / soil-moisture datasets (e.g. Kaggle-style
# crop + environment tables). Values are DEMO assumptions, not validated science.
# =============================================================================
CROP_PROFILES = {
    # moisture_low = below this → irrigation may be needed (demo %)
    "Wheat":     {"moisture_low": 35, "moisture_ok": 55, "temp_opt": (12, 25), "water_lph": 420},
    "Rice":      {"moisture_low": 65, "moisture_ok": 80, "temp_opt": (20, 35), "water_lph": 780},
    "Maize":     {"moisture_low": 40, "moisture_ok": 60, "temp_opt": (18, 32), "water_lph": 510},
    "Cotton":    {"moisture_low": 38, "moisture_ok": 58, "temp_opt": (21, 34), "water_lph": 490},
    "Tomato":    {"moisture_low": 50, "moisture_ok": 70, "temp_opt": (18, 30), "water_lph": 360},
    "Sugarcane": {"moisture_low": 55, "moisture_ok": 75, "temp_opt": (20, 35), "water_lph": 820},
}

DEMO_FIELDS = {
    "North Plot A — Canal Belt": {
        "area_ha": 2.4,
        "soil": "Loam",
        "default_crop": "Wheat",
        "latlon": "31.52 N, 74.35 E",
    },
    "East Plot B — Drip Block": {
        "area_ha": 1.1,
        "soil": "Sandy loam",
        "default_crop": "Tomato",
        "latlon": "31.48 N, 74.41 E",
    },
    "South Plot C — Basin": {
        "area_ha": 3.6,
        "soil": "Clay loam",
        "default_crop": "Rice",
        "latlon": "31.45 N, 74.28 E",
    },
}

# Groq models that are commonly available and work with the official SDK
GROQ_MODELS = [
    "llama-3.3-70b-versatile",   # stronger reasoning (preferred)
    "llama-3.1-8b-instant",      # fast fallback
]


# =============================================================================
# SESSION STATE — keep simulation alive across reruns
# =============================================================================
def init_state():
    """Create default session keys once so widgets don't reset every click."""
    defaults = {
        "pump_on": False,                 # Simulated pump status
        "mode": "Manual",                 # Manual or Auto demo
        "history": [],                    # Irrigation activity log
        "water_series": [],               # Daily water-use samples (litres)
        "last_rec": None,                 # Last recommendation dict
        "sensor_seed": 7,                 # Makes demo readings stable-ish
        "auto_ran": False,                # Prevent Auto from looping forever
        "event_counter": 1,               # Simple ID for history rows
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Build 7 days of sample water-use if empty (demo analytics)
    if not st.session_state.water_series:
        days = [(datetime.now() - timedelta(days=i)).strftime("%a %d") for i in range(6, -1, -1)]
        # Realistic-looking litres for a small demo field
        vals = [round(random.uniform(180, 920), 0) for _ in days]
        st.session_state.water_series = [{"day": d, "litres": v} for d, v in zip(days, vals)]


init_state()


# =============================================================================
# HELPERS — simulated sensors, rule engine, Groq, logging
# =============================================================================
def simulate_readings(crop: str, field_name: str) -> dict:
    """
    Return labelled DEMO sensor readings.
    Not live IoT. Slight variation so the dashboard feels alive.
    """
    profile = CROP_PROFILES[crop]
    field = DEMO_FIELDS[field_name]
    rng = random.Random(st.session_state.sensor_seed + hash(field_name) % 100)

    # Centre moisture near the crop's "ok" band, then add noise
    moisture = rng.uniform(profile["moisture_low"] - 12, profile["moisture_ok"] + 10)
    moisture = max(8.0, min(95.0, moisture))
    temp = rng.uniform(16, 38)
    humidity = rng.uniform(28, 88)
    rain_mm = rng.choice([0, 0, 0, 0, 1.2, 4.5, 12.0])  # mostly dry, sometimes rain
    rain_forecast = "Likely rain" if rain_mm >= 4 else ("Light chance" if rain_mm > 0 else "No rain expected")

    return {
        "field": field_name,
        "crop": crop,
        "soil": field["soil"],
        "area_ha": field["area_ha"],
        "latlon": field["latlon"],
        "moisture": round(moisture, 1),
        "temperature": round(temp, 1),
        "humidity": round(humidity, 1),
        "rain_mm": rain_mm,
        "rain_forecast": rain_forecast,
        "simulated": True,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def rule_based_recommendation(readings: dict) -> dict:
    """
    Transparent MVP engine (PRD §6).
    Never guesses if inputs are missing. Never claims guaranteed agronomy.
    """
    crop = readings.get("crop")
    moisture = readings.get("moisture")
    temp = readings.get("temperature")
    humidity = readings.get("humidity")
    rain_mm = readings.get("rain_mm", 0)

    # Missing required inputs → do not invent advice
    if crop is None or moisture is None or temp is None:
        return {
            "status": "Insufficient data",
            "action": "No recommendation",
            "severity": "info",
            "reason": "Required inputs are missing. Provide crop type and moisture before generating guidance.",
            "engine": "Rule-based (fallback)",
            "factors": [],
        }

    profile = CROP_PROFILES.get(crop)
    if profile is None:
        return {
            "status": "Insufficient data",
            "action": "No recommendation",
            "severity": "info",
            "reason": "Unknown crop profile. Select a supported demo crop.",
            "engine": "Rule-based (fallback)",
            "factors": [],
        }

    low = profile["moisture_low"]
    ok = profile["moisture_ok"]
    factors = [
        f"Soil moisture {moisture}% (demo threshold low={low}%, ok={ok}%)",
        f"Air temperature {temp}°C",
        f"Humidity {humidity}%",
        f"Rain sample {rain_mm} mm — {readings.get('rain_forecast')}",
    ]

    # Simple, documented demo rules (illustrative only)
    if rain_mm >= 8:
        status, action, severity = "Moisture appears sufficient", "Skip irrigation (rain)", "ok"
        reason = "Recent / forecast rain is high in this demo sample, so extra watering is probably unnecessary."
    elif moisture < low:
        status, action, severity = "Irrigation may be needed", "Consider irrigating", "warn"
        reason = f"Moisture is below the configured demo threshold for {crop} ({low}%). Review the field before watering."
    elif moisture < ok and humidity < 40 and temp > 32:
        status, action, severity = "Irrigation may be needed", "Short irrigation pulse", "warn"
        reason = "Moisture is in the mid band, but the demo climate looks hot and dry. A short simulated irrigation may help."
    else:
        status, action, severity = "Moisture appears sufficient", "Hold / monitor", "ok"
        reason = f"Moisture is at or above the demo 'ok' band for {crop}. No irrigation is suggested right now."

    return {
        "status": status,
        "action": action,
        "severity": severity,
        "reason": reason,
        "engine": "Rule-based (transparent)",
        "factors": factors,
    }


def groq_recommendation(api_key: str, model: str, readings: dict) -> dict:
    """
    Ask Groq to explain a recommendation in plain language.
    We still pass the rule result so the model cannot invent fake sensor values.
    """
    if not GROQ_SDK_AVAILABLE:
        raise RuntimeError("groq package is not installed")
    if not api_key:
        raise RuntimeError("No Groq API key")

    rule = rule_based_recommendation(readings)
    client = Groq(api_key=api_key)

    system = (
        "You are an assistant inside a HACKATHON SOFTWARE PROTOTYPE for irrigation. "
        "All numbers are SIMULATED. Never claim this is real agronomic advice. "
        "Return STRICT JSON with keys: status, action, reason, factors (list of short strings). "
        "status must be one of: 'Irrigation may be needed', 'Moisture appears sufficient', 'Insufficient data'. "
        "Keep reason to 2 short sentences. Do not prescribe exact water volumes."
    )
    user = (
        "Simulated field snapshot:\n"
        + json.dumps(readings, indent=2)
        + "\n\nTransparent rule-based draft:\n"
        + json.dumps(rule, indent=2)
        + "\nRewrite as farmer-friendly JSON. Stay consistent with the draft unless moisture/rain clearly contradict it."
    )

    completion = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=400,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    text = completion.choices[0].message.content.strip()

    # Models sometimes wrap JSON in markdown fences — strip them
    if "```" in text:
        text = text.replace("```json", "").replace("```", "").strip()

    parsed = json.loads(text)
    return {
        "status": parsed.get("status", rule["status"]),
        "action": parsed.get("action", rule["action"]),
        "severity": "warn" if "needed" in str(parsed.get("status", "")).lower() else "ok",
        "reason": parsed.get("reason", rule["reason"]),
        "engine": f"Groq AI ({model}) + rules",
        "factors": parsed.get("factors", rule["factors"]),
    }


def log_event(kind: str, detail: str, litres: float = 0.0):
    """Append a simulated irrigation / system event to history."""
    st.session_state.history.insert(
        0,
        {
            "id": f"EVT-{st.session_state.event_counter:03d}",
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "kind": kind,
            "detail": detail,
            "litres": litres,
            "status": "SIMULATED",
        },
    )
    st.session_state.event_counter += 1
    # Keep the log short for a prototype
    st.session_state.history = st.session_state.history[:40]


def apply_auto_mode(readings: dict, rec: dict):
    """
    Auto demo: if the engine says irrigation may be needed, flip the simulated pump.
    This NEVER controls hardware (PRD out of scope).
    """
    needed = "needed" in rec["status"].lower()
    if needed and not st.session_state.pump_on:
        st.session_state.pump_on = True
        litres = round(CROP_PROFILES[readings["crop"]]["water_lph"] * 0.35, 0)
        log_event("AUTO ON", f"Auto mode started a simulated irrigation on {readings['field']}", litres)
        # Add today's litres into the last water-series point
        st.session_state.water_series[-1]["litres"] += litres
    elif (not needed) and st.session_state.pump_on:
        st.session_state.pump_on = False
        log_event("AUTO OFF", "Auto mode stopped the simulated pump (moisture appears sufficient)", 0)


def moisture_gauge(value: float, low: float, ok: float) -> go.Figure:
    """Plotly gauge for soil moisture with demo thresholds."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "font": {"size": 28, "color": "#143d2b"}},
            title={"text": "Soil moisture (simulated)", "font": {"size": 14, "color": "#4a5c4a"}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2e7d32"},
                "steps": [
                    {"range": [0, low], "color": "#ffe0b2"},
                    {"range": [low, ok], "color": "#fff9c4"},
                    {"range": [ok, 100], "color": "#c8e6c9"},
                ],
                "threshold": {"line": {"color": "#e65100", "width": 3}, "value": low},
            },
        )
    )
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def kpi_html(label: str, value: str, hint: str) -> str:
    """Small HTML card used in metric rows."""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-hint">{hint}</div>
    </div>
    """


# =============================================================================
# SIDEBAR — field, crop, mode, Groq key
# =============================================================================
with st.sidebar:
    st.markdown("### 🌿 Smart Irrigation")
    st.caption("Hackathon software prototype  ·  v1.0")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["Overview", "Dashboard", "Recommendations", "Analytics", "History"],
        index=1,  # land on Dashboard — the core MVP screen
    )

    st.markdown("#### Demo field")
    field_name = st.selectbox("Select field", list(DEMO_FIELDS.keys()))
    crop = st.selectbox(
        "Crop type",
        list(CROP_PROFILES.keys()),
        index=list(CROP_PROFILES.keys()).index(DEMO_FIELDS[field_name]["default_crop"]),
    )

    st.markdown("#### Irrigation mode (simulation only)")
    mode = st.radio("Mode", ["Manual", "Auto"], horizontal=True)
    st.session_state.mode = mode

    # Manual pump buttons — update software state only
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Pump ON", use_container_width=True, disabled=(mode != "Manual")):
            st.session_state.pump_on = True
            litres = round(CROP_PROFILES[crop]["water_lph"] * 0.25, 0)
            log_event("MANUAL ON", f"User started simulated pump on {field_name}", litres)
            st.session_state.water_series[-1]["litres"] += litres
    with c2:
        if st.button("Pump OFF", use_container_width=True, disabled=(mode != "Manual")):
            st.session_state.pump_on = False
            log_event("MANUAL OFF", "User stopped simulated pump", 0)

    st.markdown("#### Refresh demo sensors")
    if st.button("Resample readings", use_container_width=True):
        st.session_state.sensor_seed = random.randint(1, 10_000)
        st.session_state.auto_ran = False
        st.rerun()

    st.markdown("---")
    st.markdown("#### Groq (optional AI)")
    st.caption("Leave empty to use transparent rule-based logic only.")
    groq_key = st.text_input(
        "GROQ_API_KEY",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Create a free key at console.groq.com. Stored only in this session.",
    )
    groq_model = st.selectbox("Model", GROQ_MODELS)
    use_groq = st.toggle("Use Groq for explanation", value=bool(groq_key))

    st.markdown("---")
    st.caption("All readings and pump actions are **simulated**. No hardware is connected.")


# Live demo snapshot (recomputed each rerun from the current seed)
readings = simulate_readings(crop, field_name)
profile = CROP_PROFILES[crop]


# =============================================================================
# HERO + SIMULATED BANNER (every page)
# =============================================================================
st.markdown(
    f"""
    <div class="hero-wrap">
        <div class="hero-kicker">Smart Irrigation  ·  Product prototype</div>
        <div class="hero-title">AI-powered irrigation planning — software only</div>
        <div class="hero-sub">Field conditions, crop context and water-use summaries in one dashboard.
        Recommendations are informational. Verify the field before any real irrigation.</div>
    </div>
    <div class="sim-banner">
        ⚠️ Prototype guidance only — every sensor value, weather figure, water total and pump action on this page is <b>SIMULATED</b>
        unless you later connect a verified data source. This app does not operate a real pump.
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# PAGE: OVERVIEW
# =============================================================================
if page == "Overview":
    st.subheader("Product overview")
    st.write(
        "Smart Irrigation is a web-based agriculture management prototype designed to help farmers "
        "make more informed irrigation decisions. It presents field conditions, crop information, "
        "water-use summaries and irrigation recommendations through a simple dashboard."
    )

    a, b, c = st.columns(3)
    a.markdown(kpi_html("Vision", "Clear advice", "Turn field + weather info into understandable recommendations."), unsafe_allow_html=True)
    b.markdown(kpi_html("MVP", "Software-only", "Demo sensors, simulated pump, rule or AI explanation."), unsafe_allow_html=True)
    c.markdown(kpi_html("Users", "Farmers & students", "Plus hackathon judges reviewing a working prototype."), unsafe_allow_html=True)

    st.markdown("#### In scope (hackathon MVP)")
    st.markdown(
        """
        - Responsive home + farmer dashboard  
        - Demo field profile with crop type and sample readings  
        - Soil moisture, temperature and humidity display  
        - Irrigation recommendation with a short reason  
        - Manual ON/OFF simulation and Auto mode demonstration  
        - Water-use summary, basic charts, and activity history  
        - Clear labelling whenever data is simulated  
        """
    )
    st.markdown("#### Out of scope")
    st.markdown(
        """
        Physical sensors, pumps, valves, live weather unless separately verified, real remote pump control,
        payments, or production-grade farm management. No guaranteed agronomic prescriptions.
        """
    )

    st.markdown("#### User journey")
    st.markdown(
        """
        1. Open the site and read the project overview.  
        2. Open the dashboard and select a demo field.  
        3. Review simulated soil and weather indicators.  
        4. Open recommendations and read the suggested action + reason.  
        5. Switch Manual / Auto or simulate an irrigation event.  
        6. Watch status, water-use chart and activity history update.  
        """
    )


# =============================================================================
# PAGE: DASHBOARD
# =============================================================================
elif page == "Dashboard":
    top_l, top_r = st.columns([2.2, 1])
    with top_l:
        st.subheader(f"{field_name}")
        st.caption(
            f"{readings['soil']}  ·  {readings['area_ha']} ha  ·  {readings['latlon']}  ·  "
            f"Updated {readings['updated_at']}  ·  "
        )
        st.markdown('<span class="chip chip-sim">SIMULATED READINGS</span>', unsafe_allow_html=True)

    with top_r:
        pump_label = "ON" if st.session_state.pump_on else "OFF"
        pump_chip = "chip-on" if st.session_state.pump_on else "chip-off"
        st.markdown(
            f"""
            <div class="pump-card">
                <div class="kpi-label" style="color:#a5d6a7;">Simulated pump</div>
                <div style="font-size:32px;font-family:Fraunces,serif;margin:6px 0;">
                    {pump_label}
                </div>
                <div>Mode: <b>{st.session_state.mode}</b></div>
                <div style="margin-top:8px;">
                    <span class="chip {pump_chip}">{'WATERING (demo)' if st.session_state.pump_on else 'IDLE (demo)'}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_html("Soil moisture", f"{readings['moisture']}%", f"Demo low {profile['moisture_low']}% · ok {profile['moisture_ok']}%"), unsafe_allow_html=True)
    k2.markdown(kpi_html("Temperature", f"{readings['temperature']}°C", "Air temperature (simulated)"), unsafe_allow_html=True)
    k3.markdown(kpi_html("Humidity", f"{readings['humidity']}%", "Relative humidity (simulated)"), unsafe_allow_html=True)
    k4.markdown(kpi_html("Rain sample", f"{readings['rain_mm']} mm", readings["rain_forecast"]), unsafe_allow_html=True)

    g1, g2 = st.columns([1.1, 1.4])
    with g1:
        st.plotly_chart(
            moisture_gauge(readings["moisture"], profile["moisture_low"], profile["moisture_ok"]),
            use_container_width=True,
        )
    with g2:
        st.markdown("#### Crop & field profile")
        meta = pd.DataFrame(
            [
                ["Crop", crop],
                ["Soil texture", readings["soil"]],
                ["Area", f"{readings['area_ha']} ha"],
                ["Demo water rate", f"{profile['water_lph']} L / hour (illustrative)"],
                ["Optimum temp band", f"{profile['temp_opt'][0]}–{profile['temp_opt'][1]} °C (illustrative)"],
                ["Data source", "On-device simulated demo dataset (Kaggle-style IoT agriculture pattern)"],
            ],
            columns=["Attribute", "Value"],
        )
        st.dataframe(meta, hide_index=True, use_container_width=True)
        st.caption("Thresholds are project assumptions for the prototype — not validated crop science.")


# =============================================================================
# PAGE: RECOMMENDATIONS
# =============================================================================
elif page == "Recommendations":
    st.subheader("Irrigation recommendation")
    st.caption("The engine shows the factors it used. This is not a guaranteed instruction (PRD §6).")

    rec = None
    error_note = None

    # Prefer Groq when the user opted in AND provided a key; otherwise rules
    if use_groq and groq_key:
        try:
            rec = groq_recommendation(groq_key, groq_model, readings)
        except Exception as exc:
            error_note = f"Groq unavailable ({exc}). Showing deterministic rule-based fallback."
            rec = rule_based_recommendation(readings)
            rec["engine"] = "Rule-based (fallback after Groq error)"
    else:
        rec = rule_based_recommendation(readings)
        if use_groq and not groq_key:
            error_note = "Groq toggle is on but no API key was provided — using rule-based logic."

    st.session_state.last_rec = rec

    # Auto mode applies the recommendation to the simulated pump once per resample
    if st.session_state.mode == "Auto" and not st.session_state.auto_ran:
        apply_auto_mode(readings, rec)
        st.session_state.auto_ran = True

    box_class = "warn" if rec["severity"] == "warn" else ("info" if rec["severity"] == "info" else "")
    st.markdown(
        f"""
        <div class="rec-box {box_class}">
            <div class="kpi-label">Recommendation status</div>
            <div class="kpi-value" style="font-size:26px;">{rec['status']}</div>
            <p style="margin:8px 0 4px 0;"><b>Suggested action:</b> {rec['action']}</p>
            <p style="margin:0 0 8px 0;">{rec['reason']}</p>
            <span class="chip chip-sim">{rec['engine']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if error_note:
        st.info(error_note)

    st.write("")
    st.markdown("#### Factors used")
    for f in rec.get("factors", []):
        st.markdown(f"- {f}")

    st.markdown(
        """
        <div class="sim-banner">
            Prototype guidance only — verify field conditions before irrigation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Let the user override / simulate from this page too
    st.markdown("#### Simulate an irrigation event")
    b1, b2, b3 = st.columns(3)
    with b1:
        minutes = st.slider("Demo duration (minutes)", 10, 90, 30, 10)
    with b2:
        if st.button("Log simulated irrigation", use_container_width=True):
            litres = round(profile["water_lph"] * (minutes / 60), 0)
            log_event("IRRIGATION", f"Simulated {minutes} min watering on {field_name} ({crop})", litres)
            st.session_state.water_series[-1]["litres"] += litres
            st.success(f"Logged {litres:.0f} L (simulated).")
    with b3:
        st.metric("Est. litres (demo)", f"{round(profile['water_lph'] * (minutes / 60), 0):.0f} L")


# =============================================================================
# PAGE: ANALYTICS
# =============================================================================
elif page == "Analytics":
    st.subheader("Water-use summary")
    st.caption("Sample totals for the last 7 days — generated locally for the prototype.")

    df = pd.DataFrame(st.session_state.water_series)
    total = df["litres"].sum()
    avg = df["litres"].mean()

    m1, m2, m3 = st.columns(3)
    m1.markdown(kpi_html("7-day total", f"{total:,.0f} L", "Simulated water use"), unsafe_allow_html=True)
    m2.markdown(kpi_html("Daily average", f"{avg:,.0f} L", "Across demo week"), unsafe_allow_html=True)
    m3.markdown(kpi_html("Today (running)", f"{df.iloc[-1]['litres']:,.0f} L", "Includes simulated events"), unsafe_allow_html=True)

    fig = px.bar(
        df,
        x="day",
        y="litres",
        title="Simulated daily water use (litres)",
        labels={"day": "Day", "litres": "Litres"},
    )
    fig.update_traces(marker_color="#2e7d32", marker_line_width=0)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#143d2b",
        height=360,
        margin=dict(t=50, b=20, l=10, r=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Tiny climate snapshot chart from current + synthetic hours
    hours = [f"{h:02d}:00" for h in range(6, 19)]
    base_m = readings["moisture"]
    moist_line = [max(10, min(95, base_m + np.sin(i / 2) * 3 + random.uniform(-1, 1))) for i in range(len(hours))]
    line_df = pd.DataFrame({"hour": hours, "moisture": moist_line})
    fig2 = px.line(line_df, x="hour", y="moisture", title="Today’s moisture trend (simulated)", markers=True)
    fig2.update_traces(line_color="#1565c0")
    fig2.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=300,
        yaxis_title="Moisture %",
        xaxis_title="Hour",
    )
    st.plotly_chart(fig2, use_container_width=True)


# =============================================================================
# PAGE: HISTORY
# =============================================================================
elif page == "History":
    st.subheader("Irrigation activity history")
    st.caption("Every row is a software simulation — no physical valve or pump was actuated.")

    if not st.session_state.history:
        st.info("No events yet. Use Manual ON/OFF, Auto mode, or log a simulated irrigation from Recommendations.")
    else:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, hide_index=True, use_container_width=True)
        csv = hist.to_csv(index=False).encode("utf-8")
        st.download_button("Download history CSV", csv, "irrigation_history_simulated.csv", "text/csv")

    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()


# =============================================================================
# FOOTER / DISCLAIMER (PRD §14)
# =============================================================================
st.markdown(
    """
    <div class="disc">
        <b>Assumptions &amp; disclaimer.</b>
        This app is a hackathon software prototype (Version 1.0).
        Unless the team integrates and verifies external data sources, all sensor readings,
        weather values, water-use figures and irrigation actions are simulated.
        Recommendations are informational and must not replace local agricultural expertise
        or direct field checks. Document owner: Project Team · Status: Draft for hackathon implementation.
    </div>
    """,
    unsafe_allow_html=True,
)