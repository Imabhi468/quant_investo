"""
╔══════════════════════════════════════════════════════════════╗
║              QUANT INVESTO — quant_investo.py               ║
║   Run: streamlit run quant_investo
.py                       ║
║   Deps: pip install streamlit yfinance pandas numpy         ║
║         scikit-learn plotly                                 ║
╚══════════════════════════════════════════════════════════════╝
"""

import warnings
warnings.filterwarnings("ignore")     

import matplotlib
matplotlib.use("Agg")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf
import json
import hashlib
import os
import copy
import pickle
from datetime import date, timedelta, datetime
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Quant Investo",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",  # always show sidebar on load
)

# ══════════════════════════════════════════════════════════════
#  CONSTANTS & REGISTRIES
# ══════════════════════════════════════════════════════════════

USERS_FILE   = "users.json"
SESSION_FILE = "session.json"   # persists login across reruns

STOCKS = {
    "Apple":      "AAPL",
    "Amazon":     "AMZN",
    "Tesla":      "TSLA",
    "Alphabet":   "GOOGL",
    "Meta":       "META",
    "Netflix":    "NFLX",
    "JPMorgan":   "JPM",
    "Berkshire":  "BRK-B",
    "Microsoft":  "MSFT",
    "ExxonMobil": "XOM",
}

PERIODS = {
    "6 Months": "6mo",
    "1 Year":   "1y",
    "2 Years":  "2y",
    "5 Years":  "5y",
}

REGRESSION_MODELS = {
    "Random Forest":     RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    "Linear Regression": LinearRegression(),
    "Decision Tree":     DecisionTreeRegressor(max_depth=8, random_state=42),
}

CLASSIFICATION_MODELS = {
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
}

FEATURE_COLS = [
    "return_1d", "return_5d", "return_10d", "return_20d",
    "ma_ratio_7_21", "ma_ratio_21_50",
    "volatility_10", "volatility_20",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_pct", "vol_ratio", "hl_pct", "dow", "month",
]

# ══════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ══════════════════════════════════════════════════════════════

def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Reset & base ── */
    html, body, [class*="css"], * {
        font-family: 'Inter', sans-serif !important;
        -webkit-font-smoothing: antialiased;
    }

    /* ── App background ── */
    .stApp {
        background-color: #0e1117;
        color: #e2e8f0;
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding: 2rem 2.5rem 3rem 2.5rem !important; max-width: 1400px; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background-color: #0a0c10 !important;
        border-right: 1px solid #1e2535;
    }
    section[data-testid="stSidebar"] > div { padding-top: 1.5rem; }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #94a3b8 !important;
        font-size: 0.8rem !important;
    }
    section[data-testid="stSidebar"] .stSelectbox > div > div,
    section[data-testid="stSidebar"] .stRadio > div {
        background: #111520 !important;
        border-color: #1e2535 !important;
    }

    /* ── Top nav bar ── */
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 0 1.5rem 0;
        border-bottom: 1px solid #1e2535;
        margin-bottom: 1.8rem;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-name {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: -0.02em;
    }
    .brand-name span { color: #3b82f6; }
    .topbar-right {
        font-size: 0.75rem;
        color: #475569;
        font-family: 'JetBrains Mono', monospace !important;
    }
    .live-dot {
        display: inline-block;
        width: 7px; height: 7px;
        background: #22c55e;
        border-radius: 50%;
        margin-right: 5px;
        vertical-align: middle;
        animation: blink 1.8s ease-in-out infinite;
    }
    @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }

    /* ── Section labels ── */
    .section-label {
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #475569;
        padding-bottom: 8px;
        border-bottom: 1px solid #1e2535;
        margin: 1.8rem 0 1rem 0;
    }

    /* ── Stat cards ── */
    .metric-row { display: flex; gap: 1rem; margin-bottom: 1rem; }
    .metric-card {
        flex: 1;
        background: #131720;
        border: 1px solid #1e2535;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
    }
    .metric-card-label {
        font-size: 0.65rem;
        font-weight: 500;
        color: #475569;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .metric-card-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f1f5f9;
        font-family: 'JetBrains Mono', monospace !important;
        line-height: 1;
    }
    .metric-card-value.up   { color: #22c55e; }
    .metric-card-value.down { color: #ef4444; }
    .metric-card-value.neutral { color: #60a5fa; }
    .metric-card-sub {
        font-size: 0.7rem;
        color: #475569;
        margin-top: 3px;
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ── Prediction result panel ── */
    .pred-panel {
        background: #131720;
        border: 1px solid #1e2535;
        border-radius: 12px;
        padding: 2rem;
        margin: 0.5rem 0;
    }
    .pred-panel.bullish { border-left: 3px solid #22c55e; }
    .pred-panel.bearish { border-left: 3px solid #ef4444; }
    .pred-panel.neutral { border-left: 3px solid #60a5fa; }

    .pred-label {
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #475569;
        margin-bottom: 0.4rem;
    }
    .pred-value {
        font-size: 2.6rem;
        font-weight: 700;
        line-height: 1;
        font-family: 'JetBrains Mono', monospace !important;
    }
    .pred-value.up   { color: #22c55e; }
    .pred-value.down { color: #ef4444; }
    .pred-value.flat { color: #60a5fa; }
    .pred-meta {
        font-size: 0.72rem;
        color: #475569;
        margin-top: 0.6rem;
        line-height: 1.7;
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ── Stock header bar ── */
    .stock-header {
        background: #131720;
        border: 1px solid #1e2535;
        border-radius: 10px;
        padding: 1.2rem 1.6rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.5rem;
    }
    .stock-ticker {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: -0.01em;
    }
    .stock-fullname {
        font-size: 0.72rem;
        color: #475569;
        margin-top: 2px;
        font-family: 'JetBrains Mono', monospace !important;
    }
    .stock-price { font-size: 1.8rem; font-weight: 700; color: #f1f5f9; text-align: right; font-family: 'JetBrains Mono', monospace !important; }
    .stock-chg-up   { font-size: 0.8rem; color: #22c55e; text-align: right; font-family: 'JetBrains Mono', monospace !important; }
    .stock-chg-down { font-size: 0.8rem; color: #ef4444; text-align: right; font-family: 'JetBrains Mono', monospace !important; }

    /* ── Data table ── */
    .stDataFrame { border: 1px solid #1e2535 !important; border-radius: 8px; }

    /* ── Buttons ── */
    .stButton > button {
        background: #1d4ed8 !important;
        color: #fff !important;
        border: none !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        padding: 0.55rem 1.2rem !important;
        letter-spacing: 0.02em !important;
        transition: background 0.15s !important;
    }
    .stButton > button:hover { background: #2563eb !important; }

    /* ── Download buttons ── */
    .stDownloadButton > button {
        background: #131720 !important;
        color: #94a3b8 !important;
        border: 1px solid #1e2535 !important;
        border-radius: 7px !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
    }
    .stDownloadButton > button:hover {
        background: #1e2535 !important;
        color: #f1f5f9 !important;
    }

    /* ── Inputs ── */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {
        background: #131720 !important;
        border: 1px solid #1e2535 !important;
        color: #e2e8f0 !important;
        border-radius: 7px !important;
        font-size: 0.85rem !important;
    }
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 2px #3b82f620 !important;
    }
    .stSelectbox > div > div,
    .stSlider > div {
        background: #131720 !important;
        border-color: #1e2535 !important;
    }

    /* ── Alerts ── */
    .stSuccess { background: #052e16 !important; border: 1px solid #166534 !important; color: #86efac !important; border-radius: 8px !important; }
    .stError   { background: #450a0a !important; border: 1px solid #7f1d1d !important; color: #fca5a5 !important; border-radius: 8px !important; }
    .stInfo    { background: #0c1a3a !important; border: 1px solid #1e40af !important; color: #93c5fd !important; border-radius: 8px !important; }
    .stWarning { background: #1c0f00 !important; border: 1px solid #92400e !important; color: #fcd34d !important; border-radius: 8px !important; }

    /* ── Auth page ── */
    .auth-wrap {
        max-width: 420px;
        margin: 3rem auto;
        background: #131720;
        border: 1px solid #1e2535;
        border-radius: 16px;
        padding: 2.5rem 2.5rem;
    }
    .auth-logo {
        text-align: center;
        margin-bottom: 2rem;
    }
    .auth-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: -0.02em;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .auth-subtitle {
        font-size: 0.75rem;
        color: #475569;
        text-align: center;
        margin-bottom: 1.6rem;
    }
    .auth-divider {
        border: none;
        border-top: 1px solid #1e2535;
        margin: 1.2rem 0;
    }
    .auth-switch {
        text-align: center;
        font-size: 0.75rem;
        color: #475569;
        margin-top: 1rem;
    }
    .auth-switch a { color: #3b82f6; text-decoration: none; cursor: pointer; }

    /* ── Sidebar: always pinned open, never collapsed ── */
    section[data-testid="stSidebar"] {
        min-width: 280px !important;
        max-width: 300px !important;
        transform: translateX(0px) !important;
        visibility: visible !important;
        display: block !important;
        opacity: 1 !important;
    }
    /* Hide the collapse toggle — sidebar is always pinned */
    [data-testid="collapsedControl"] { display: none !important; }
    /* Sidebar inner scrollable area — ensure visible */
    section[data-testid="stSidebar"] > div:first-child {
        overflow-y: auto !important;
        visibility: visible !important;
    }

    /* ── Sidebar: ALL widget text forced visible ── */
    /* Selectbox container + value text */
    section[data-testid="stSidebar"] [data-baseweb="select"] {
        background: #111520 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    section[data-testid="stSidebar"] [data-baseweb="select"] > div > div {
        background: #111520 !important;
        border: 1px solid #2a3450 !important;
        color: #e2e8f0 !important;
    }
    /* The selected option text inside the dropdown */
    section[data-testid="stSidebar"] [data-baseweb="select"] [class*="ValueContainer"] *,
    section[data-testid="stSidebar"] [data-baseweb="select"] [class*="singleValue"],
    section[data-testid="stSidebar"] [data-baseweb="select"] [class*="placeholder"] {
        color: #e2e8f0 !important;
    }
    /* Dropdown arrow icon */
    section[data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill: #94a3b8 !important;
    }
    /* Radio button labels */
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stRadio label p,
    section[data-testid="stSidebar"] .stRadio label span {
        color: #e2e8f0 !important;
        font-size: 0.85rem !important;
    }
    /* Slider labels + value */
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stSlider p,
    section[data-testid="stSidebar"] .stSlider [data-testid="stTickBarMin"],
    section[data-testid="stSidebar"] .stSlider [data-testid="stTickBarMax"] {
        color: #94a3b8 !important;
    }
    /* Number input */
    section[data-testid="stSidebar"] input[type="number"],
    section[data-testid="stSidebar"] .stNumberInput input {
        color: #e2e8f0 !important;
        background: #111520 !important;
        border: 1px solid #2a3450 !important;
    }
    /* Section title labels */
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p {
        color: #cbd5e1 !important;
    }
    /* Sidebar section title custom divs */
    section[data-testid="stSidebar"] .sidebar-section-title {
        color: #475569 !important;
        font-size: 0.6rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.12em !important;
        text-transform: uppercase !important;
        margin: 1rem 0 0.4rem 0 !important;
    }

    /* ── Sidebar nav ── */
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 9px;
        padding: 0 0 1.2rem 0;
        border-bottom: 1px solid #1e2535;
        margin-bottom: 1.2rem;
    }
    .sidebar-brand-name {
        font-size: 1rem;
        font-weight: 700;
        color: #f1f5f9 !important;
        letter-spacing: -0.01em;
    }
    .sidebar-brand-name span { color: #3b82f6; }
    .sidebar-user {
        background: #0e1117;
        border: 1px solid #1e2535;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 1.2rem;
        font-size: 0.75rem;
    }
    .sidebar-user-name {
        font-weight: 600;
        color: #e2e8f0 !important;
        font-size: 0.8rem !important;
    }
    .sidebar-user-email {
        color: #475569 !important;
        font-size: 0.68rem !important;
        font-family: 'JetBrains Mono', monospace !important;
    }
    .sidebar-section-title {
        font-size: 0.6rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        color: #334155 !important;
        margin: 1rem 0 0.5rem 0 !important;
    }

    /* ── Disclaimer ── */
    .disclaimer {
        font-size: 0.65rem;
        color: #334155;
        border-top: 1px solid #1e2535;
        padding-top: 1rem;
        margin-top: 2.5rem;
        line-height: 1.6;
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ── Plotly chart containers ── */
    .js-plotly-plot { border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  LOGO  — base64-encoded SVG rendered as <img> tags.
#  Inline SVG inside f-string HTML can break Streamlit's markdown
#  renderer; data-URI <img> tags are always safe.
# ══════════════════════════════════════════════════════════════

import base64 as _b64

_SVG_SMALL_RAW = (
    '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<rect width="32" height="32" rx="8" fill="#1d4ed8"/>'
    '<polyline points="4,22 10,15 15,19 21,10 28,13" '
    'stroke="#60a5fa" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    '<circle cx="21" cy="10" r="2.2" fill="#22c55e"/>'
    '<line x1="4" y1="26" x2="28" y2="26" '
    'stroke="#1e3a6e" stroke-width="1.2"/>'
    '</svg>'
)

_SVG_LARGE_RAW = (
    '<svg width="52" height="52" viewBox="0 0 52 52" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<rect width="52" height="52" rx="14" fill="#1d4ed8"/>'
    '<polyline points="6,36 16,24 24,30 34,16 46,21" '
    'stroke="#93c5fd" stroke-width="2.5" '
    'stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    '<circle cx="34" cy="16" r="3.5" fill="#22c55e"/>'
    '<circle cx="46" cy="21" r="2.5" fill="#fbbf24"/>'
    '<line x1="6" y1="42" x2="46" y2="42" '
    'stroke="#1e3a6e" stroke-width="1.5"/>'
    '</svg>'
)

# Encode to data-URI once at import time
_LOGO_SMALL = (
    '<img src="data:image/svg+xml;base64,'
    + _b64.b64encode(_SVG_SMALL_RAW.encode()).decode()
    + '" width="32" height="32" style="vertical-align:middle;">'
)

_LOGO_LARGE = (
    '<img src="data:image/svg+xml;base64,'
    + _b64.b64encode(_SVG_LARGE_RAW.encode()).decode()
    + '" width="52" height="52" style="display:block;margin:0 auto;">'
)


# ══════════════════════════════════════════════════════════════
#  AUTH UTILITIES
# ══════════════════════════════════════════════════════════════

def _hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def load_users() -> dict:
    if not Path(USERS_FILE).exists():
        return {}
    with open(USERS_FILE, "r") as f:
        return json.load(f)


def save_users(users: dict):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


# ── Persistent session helpers ────────────────────────────────
# These write/read a tiny session.json file so that if Streamlit
# reruns and wipes st.session_state, the user stays logged in.

def save_session(email: str):
    """Called on successful login — writes email to disk."""
    with open(SESSION_FILE, "w") as f:
        json.dump({"email": email.strip().lower()}, f)


def load_session() -> str:
    """Returns saved email string, or '' if no session file."""
    if not Path(SESSION_FILE).exists():
        return ""
    try:
        with open(SESSION_FILE, "r") as f:
            return json.load(f).get("email", "")
    except Exception:
        return ""


def clear_session():
    """Called on logout — deletes the session file."""
    if Path(SESSION_FILE).exists():
        os.remove(SESSION_FILE)


def register_user(name: str, email: str, password: str, age: int) -> tuple[bool, str]:
    """Returns (success, message)."""
    if age < 18:
        return False, "You must be at least 18 years old to use this platform."
    email = email.strip().lower()
    if not email or "@" not in email:
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if not name.strip():
        return False, "Please enter your full name."
    users = load_users()
    if email in users:
        return False, "An account with this email already exists."
    users[email] = {
        "name":     name.strip(),
        "email":    email,
        "password": _hash(password),
        "age":      age,
        "joined":   datetime.now().strftime("%Y-%m-%d"),
    }
    save_users(users)
    return True, "Account created successfully."


def login_user(email: str, password: str) -> tuple[bool, str, dict]:
    """Returns (success, message, user_dict)."""
    email = email.strip().lower()
    users = load_users()
    if email not in users:
        return False, "No account found with this email.", {}
    if users[email]["password"] != _hash(password):
        return False, "Incorrect password. Please try again.", {}
    return True, "Login successful.", users[email]


# ══════════════════════════════════════════════════════════════
#  AUTH PAGES
# ══════════════════════════════════════════════════════════════

def page_login():
    _, col, _ = st.columns([1, 1.6, 1])
    with col:
        st.markdown(f"""
        <div class="auth-wrap">
          <div class="auth-logo">{_LOGO_LARGE}</div>
          <div class="auth-title">Quant <span style="color:#3b82f6">Investo</span></div>
          <div class="auth-subtitle">Institutional-grade ML stock analysis</div>
          <hr class="auth-divider">
        </div>
        """, unsafe_allow_html=True)

        # Re-render inside actual Streamlit column for form inputs
        with st.container():
            st.markdown("**Email**")
            email = st.text_input("Email", placeholder="you@example.com",
                                  label_visibility="collapsed", key="login_email")
            st.markdown("**Password**")
            password = st.text_input("Password", placeholder="••••••••",
                                     type="password", label_visibility="collapsed",
                                     key="login_password")

            st.write("")
            login_btn = st.button("Sign In", use_container_width=True, key="login_btn")

            if login_btn:
                if not email or not password:
                    st.error("Please fill in all fields.")
                else:
                    ok, msg, user = login_user(email, password)
                    if ok:
                        st.session_state["logged_in"] = True
                        st.session_state["user"]      = user
                        save_session(user["email"])   # ← persist to disk
                        st.success(f"Welcome back, {user['name']}!")
                        st.rerun()
                    else:
                        st.error(msg)

            st.markdown('<hr class="auth-divider">', unsafe_allow_html=True)
            st.markdown("""
            <div class="auth-switch">
                Don't have an account?
            </div>
            """, unsafe_allow_html=True)
            if st.button("Create Account →", use_container_width=True, key="goto_signup"):
                st.session_state["auth_page"] = "signup"
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)  # close auth-wrap div


def page_signup():
    _, col, _ = st.columns([1, 1.6, 1])
    with col:
        st.markdown(f"""
        <div class="auth-wrap">
          <div class="auth-logo">{_LOGO_LARGE}</div>
          <div class="auth-title">Create Account</div>
          <div class="auth-subtitle">Join Quant <span style="color:#3b82f6">Investo</span> — free to start</div>
          <hr class="auth-divider">
        </div>
        """, unsafe_allow_html=True)

        with st.container():
            st.markdown("**Full Name**")
            name = st.text_input("Name", placeholder="Jane Doe",
                                 label_visibility="collapsed", key="su_name")

            st.markdown("**Email**")
            email = st.text_input("Email", placeholder="you@example.com",
                                  label_visibility="collapsed", key="su_email")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Password**")
                password = st.text_input("Password", placeholder="••••••••",
                                         type="password",
                                         label_visibility="collapsed", key="su_pass")
            with c2:
                st.markdown("**Age**")
                age = st.number_input("Age", min_value=1, max_value=120,
                                      value=18, step=1,
                                      label_visibility="collapsed", key="su_age")

            if age < 18:
                st.warning("⚠️ You must be at least 18 years old to use this platform.")

            st.write("")
            signup_btn = st.button("Create Account", use_container_width=True, key="signup_btn")

            if signup_btn:
                if not all([name, email, password]):
                    st.error("Please fill in all fields.")
                else:
                    ok, msg = register_user(name, email, password, int(age))
                    if ok:
                        st.success(f"✓ {msg}  Please sign in.")
                        st.session_state["auth_page"] = "login"
                        st.rerun()
                    else:
                        st.error(msg)

            st.markdown('<hr class="auth-divider">', unsafe_allow_html=True)
            st.markdown("""
            <div class="auth-switch">Already have an account?</div>
            """, unsafe_allow_html=True)
            if st.button("← Back to Sign In", use_container_width=True, key="goto_login"):
                st.session_state["auth_page"] = "login"
                st.rerun()


# ══════════════════════════════════════════════════════════════
#  ML PIPELINE  
# ══════════════════════════════════════════════════════════════

@st.cache_data(ttl=300)
def fetch_stock_data(ticker: str, period: str) -> pd.DataFrame:
    tk = yf.Ticker(ticker)
    df = tk.history(period=period, interval="1d")
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df.sort_values("date").reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["return_1d"]  = df["close"].pct_change(1)
    df["return_5d"]  = df["close"].pct_change(5)
    df["return_10d"] = df["close"].pct_change(10)
    df["return_20d"] = df["close"].pct_change(20)

    df["ma_7"]  = df["close"].rolling(7).mean()
    df["ma_21"] = df["close"].rolling(21).mean()
    df["ma_50"] = df["close"].rolling(50).mean()
    df["ma_ratio_7_21"]  = df["ma_7"] / df["ma_21"]
    df["ma_ratio_21_50"] = df["ma_21"] / df["ma_50"]

    df["volatility_10"] = df["return_1d"].rolling(10).std()
    df["volatility_20"] = df["return_1d"].rolling(20).std()

    delta = df["close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-10)))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_lower"] = bb_mid - 2 * bb_std
    df["bb_pct"]   = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-10)

    df["vol_ma_10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / (df["vol_ma_10"] + 1e-10)
    df["hl_pct"]    = (df["high"] - df["low"]) / (df["close"] + 1e-10)
    df["dow"]       = df["date"].dt.dayofweek
    df["month"]     = df["date"].dt.month

    return df.dropna().reset_index(drop=True)


def prepare_regression_data(df: pd.DataFrame, horizon: int = 5):
    df = df.copy()
    df["target"] = df["close"].shift(-horizon) / df["close"] - 1
    df = df.dropna()
    return df[FEATURE_COLS].values, df["target"].values, df["date"].values, df


def prepare_classification_data(df: pd.DataFrame, horizon: int = 5, threshold: float = 0.0):
    df = df.copy()
    future_ret = df["close"].shift(-horizon) / df["close"] - 1
    df["target"] = (future_ret > threshold).astype(int)
    df = df.dropna()
    return df[FEATURE_COLS].values, df["target"].values, df["date"].values, df


def train_and_evaluate(X, y, model_name: str, problem_type: str, test_size: float = 0.2):
    split   = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = copy.deepcopy(
        REGRESSION_MODELS[model_name] if problem_type == "Regression"
        else CLASSIFICATION_MODELS[model_name]
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {}
    if problem_type == "Regression":
        metrics["r2"]               = r2_score(y_test, y_pred)
        metrics["mae"]              = mean_absolute_error(y_test, y_pred)
        metrics["rmse"]             = np.sqrt(mean_squared_error(y_test, y_pred))
        metrics["directional_acc"]  = float(np.mean(np.sign(y_pred) == np.sign(y_test)))
    else:
        metrics["accuracy"]  = accuracy_score(y_test, y_pred)
        metrics["precision"] = precision_score(y_test, y_pred, zero_division=0)
        metrics["recall"]    = recall_score(y_test, y_pred, zero_division=0)
        metrics["f1"]        = f1_score(y_test, y_pred, zero_division=0)
        metrics["cm"]        = confusion_matrix(y_test, y_pred)
        metrics["report"]    = classification_report(y_test, y_pred, zero_division=0)

    return model, scaler, metrics, y_test, y_pred


def simulate_return(current_price: float, predicted_return: float,
                    investment: float, horizon_days: int):
    if investment <= 0 or current_price <= 0:
        return None
    predicted_price = current_price * (1 + predicted_return)
    units           = investment / current_price
    final_value     = units * predicted_price
    profit          = final_value - investment
    pct_return      = (profit / investment) * 100
    annualised      = ((1 + predicted_return) ** (252 / max(horizon_days, 1)) - 1) * 100
    return {
        "current_price":   current_price,
        "predicted_price": predicted_price,
        "units":           units,
        "final_value":     final_value,
        "profit":          profit,
        "pct_return":      pct_return,
        "annualised":      annualised,
    }


# ══════════════════════════════════════════════════════════════
#  PLOTLY CHART HELPERS
# ══════════════════════════════════════════════════════════════

# NOTE: xaxis/yaxis are intentionally NOT in _LAYOUT so individual chart
# functions can pass their own yaxis/xaxis without a duplicate-keyword crash.
# Each chart calls fig.update_xaxes() / fig.update_yaxes() separately.
_LAYOUT = dict(
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    font=dict(family="Inter, JetBrains Mono, monospace", color="#94a3b8", size=11),
    title_font=dict(size=12, color="#e2e8f0"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    margin=dict(l=8, r=8, t=36, b=8),
)

# Shared axis style applied via update_xaxes / update_yaxes in each chart
_AXIS = dict(gridcolor="#1e2535", linecolor="#1e2535", zerolinecolor="#1e2535")


def fig_candlestick(df, ticker):
    fig = go.Figure(go.Candlestick(
        x=df["date"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        increasing=dict(line=dict(color="#22c55e"), fillcolor="#22c55e"),
        decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444"),
        name=ticker, showlegend=False,
    ))
    if "ma_50" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["ma_50"], mode="lines", name="MA 50",
            line=dict(color="#60a5fa", width=1.2),
        ))
    if "ma_21" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["ma_21"], mode="lines", name="MA 21",
            line=dict(color="#fbbf24", width=1, dash="dot"),
        ))
    fig.update_layout(title=f"{ticker} — Price Chart",
                      xaxis_rangeslider_visible=False, height=360, **_LAYOUT)
    fig.update_xaxes(**_AXIS)
    fig.update_yaxes(**_AXIS)
    return fig


def fig_rsi(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rsi_14"], mode="lines", name="RSI 14",
        line=dict(color="#a78bfa", width=1.4),
    ))
    fig.add_hrect(y0=70, y1=100, fillcolor="#ef4444", opacity=0.05, line_width=0)
    fig.add_hrect(y0=0,  y1=30,  fillcolor="#22c55e", opacity=0.05, line_width=0)
    fig.add_hline(y=70, line=dict(color="#ef4444", width=0.8, dash="dash"))
    fig.add_hline(y=30, line=dict(color="#22c55e", width=0.8, dash="dash"))
    fig.update_layout(title="RSI (14)", height=200, showlegend=False, **_LAYOUT)
    fig.update_yaxes(range=[0, 100], **_AXIS)
    fig.update_xaxes(**_AXIS)
    return fig


def fig_volume(df):
    colors = ["#22c55e" if r >= 0 else "#ef4444"
              for r in df["return_1d"].fillna(0)]
    fig = go.Figure(go.Bar(x=df["date"], y=df["volume"],
                           marker_color=colors, showlegend=False))
    fig.update_layout(title="Volume", height=200, **_LAYOUT)
    fig.update_xaxes(**_AXIS)
    fig.update_yaxes(**_AXIS)
    return fig


def fig_avp(y_test, y_pred, problem_type):
    if problem_type == "Regression":
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=list(y_test), mode="lines", name="Actual",
                                 line=dict(color="#60a5fa", width=1.5)))
        fig.add_trace(go.Scatter(y=list(y_pred), mode="lines", name="Predicted",
                                 line=dict(color="#22c55e", width=1.5, dash="dot")))
        fig.update_layout(title="Actual vs Predicted Returns",
                          height=300, **_LAYOUT)
        fig.update_xaxes(**_AXIS)
        fig.update_yaxes(**_AXIS)
    else:
        cm = confusion_matrix(y_test, y_pred)
        fig = px.imshow(
            cm, text_auto=True,
            color_continuous_scale=[[0, "#131720"], [1, "#1d4ed8"]],
            labels=dict(x="Predicted", y="Actual"),
            x=["Down/Flat", "Up"], y=["Down/Flat", "Up"],
            title="Confusion Matrix",
        )
        fig.update_layout(height=300, **_LAYOUT)
        fig.update_xaxes(**_AXIS)
        fig.update_yaxes(**_AXIS)
        fig.update_coloraxes(showscale=False)
    return fig


def fig_feature_importance(model, feature_names, model_name):
    if not hasattr(model, "feature_importances_"):
        return None
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:12]
    colors = [f"rgba(59,130,246,{0.4 + 0.6*(imp[i]/max(imp))})" for i in idx]
    fig = go.Figure(go.Bar(
        x=[imp[i] for i in idx],
        y=[feature_names[i] for i in idx],
        orientation="h",
        marker_color=colors,
        showlegend=False,
    ))
    # FIX: yaxis NOT passed to update_layout (conflicts with _LAYOUT if it had it).
    # autorange="reversed" applied separately via update_yaxes — no duplicate key.
    fig.update_layout(title="Feature Importances", height=300, **_LAYOUT)
    fig.update_yaxes(autorange="reversed", **_AXIS)
    fig.update_xaxes(**_AXIS)
    return fig


def fig_macd(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["macd"], mode="lines",
                             name="MACD", line=dict(color="#60a5fa", width=1.3)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["macd_signal"], mode="lines",
                             name="Signal", line=dict(color="#fbbf24", width=1.3, dash="dot")))
    colors_hist = ["#22c55e" if v >= 0 else "#ef4444" for v in df["macd_hist"]]
    fig.add_trace(go.Bar(x=df["date"], y=df["macd_hist"],
                         name="Histogram", marker_color=colors_hist, opacity=0.6))
    fig.update_layout(title="MACD", height=200, **_LAYOUT)
    fig.update_xaxes(**_AXIS)
    fig.update_yaxes(**_AXIS)
    return fig


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════

def render_sidebar(user: dict):
    with st.sidebar:
        st.markdown(f"""
        <div class="sidebar-brand">
          {_LOGO_SMALL}
          <div class="sidebar-brand-name">Quant <span>Investo</span></div>
        </div>
        <div class="sidebar-user">
          <div class="sidebar-user-name">&#128100; {user['name']}</div>
          <div class="sidebar-user-email">{user['email']}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sidebar-section-title">Stock Selection</div>',
                    unsafe_allow_html=True)
        stock_name  = st.selectbox("Stock", list(STOCKS.keys()), label_visibility="collapsed")
        ticker      = STOCKS[stock_name]

        st.markdown('<div class="sidebar-section-title">Analysis Type</div>',
                    unsafe_allow_html=True)
        problem_type = st.radio("Type", ["Regression", "Classification"],
                                label_visibility="collapsed")

        st.markdown('<div class="sidebar-section-title">Model</div>',
                    unsafe_allow_html=True)
        model_opts = (list(REGRESSION_MODELS.keys()) if problem_type == "Regression"
                      else list(CLASSIFICATION_MODELS.keys()))
        model_name = st.selectbox("Model", model_opts, label_visibility="collapsed")

        st.markdown('<div class="sidebar-section-title">Parameters</div>',
                    unsafe_allow_html=True)
        period_lbl = st.selectbox("History", list(PERIODS.keys()),
                                  index=1, label_visibility="collapsed")
        period     = PERIODS[period_lbl]
        horizon    = st.slider("Forecast Horizon (days)", 1, 30, 5)

        if problem_type == "Classification":
            threshold = st.slider("Up-move threshold (%)", 0, 5, 0) / 100.0
        else:
            threshold = 0.0

        st.markdown('<div class="sidebar-section-title">Simulation</div>',
                    unsafe_allow_html=True)
        investment = st.number_input("Investment ($)", min_value=0.0,
                                     value=1000.0, step=100.0,
                                     label_visibility="collapsed")

        st.markdown("---")
        if st.button("⏻  Sign Out", use_container_width=True):
            clear_session()                        # ← delete disk file
            for k in ["logged_in", "user", "result"]:
                st.session_state.pop(k, None)
            st.rerun()

    return ticker, stock_name, problem_type, model_name, period, period_lbl, \
           horizon, threshold, investment


# ══════════════════════════════════════════════════════════════
#  DASHBOARD
# ══════════════════════════════════════════════════════════════

def render_dashboard(user: dict):
    ticker, stock_name, problem_type, model_name, period, period_lbl, \
        horizon, threshold, investment = render_sidebar(user)

    # ── Inline quick-select bar ── always visible on main page ──
    with st.container():
        st.markdown('<div style="background:#111520;border:1px solid #1e2535;border-radius:10px;'
                    'padding:0.7rem 1.1rem 0.5rem 1.1rem;margin-bottom:1rem;">',
                    unsafe_allow_html=True)
        qc1, qc2, qc3, qc4, qc5 = st.columns([2, 1.5, 2, 1.5, 1])
        with qc1:
            _qs = st.selectbox("📈 Stock", list(STOCKS.keys()),
                                index=list(STOCKS.keys()).index(stock_name),
                                key="qs_stock")
            if _qs != stock_name:
                stock_name, ticker = _qs, STOCKS[_qs]
        with qc2:
            _qt = st.selectbox("Type", ["Regression", "Classification"],
                                index=["Regression","Classification"].index(problem_type),
                                key="qs_type")
            if _qt != problem_type:
                problem_type = _qt
        with qc3:
            _mo2 = list(REGRESSION_MODELS.keys()) if problem_type == "Regression" else list(CLASSIFICATION_MODELS.keys())
            _mi  = _mo2.index(model_name) if model_name in _mo2 else 0
            _qm  = st.selectbox("🤖 Model", _mo2, index=_mi, key="qs_model")
            if _qm != model_name:
                model_name = _qm
        with qc4:
            _qp = st.selectbox("📅 Period", list(PERIODS.keys()),
                                index=list(PERIODS.keys()).index(period_lbl),
                                key="qs_period")
            if _qp != period_lbl:
                period_lbl, period = _qp, PERIODS[_qp]
        with qc5:
            st.markdown('<div style="margin-top:1.55rem"></div>', unsafe_allow_html=True)
            _run2 = st.button("▶ Run", use_container_width=True, key="run_inline")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Top bar ──
    now_str = datetime.now().strftime("%d %b %Y  %H:%M")
    st.markdown(f"""
    <div class="topbar">
      <div class="brand">
        {_LOGO_SMALL}
        <div class="brand-name">Quant <span>Investo</span></div>
      </div>
      <div class="topbar-right">
        <span class="live-dot"></span>LIVE &nbsp;&middot;&nbsp; Yahoo Finance &nbsp;|&nbsp; {now_str}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Run button ──
    run = st.button("▶  Run Analysis", use_container_width=False)
    # Also trigger from the inline quick-control bar button
    if st.session_state.get("run_inline"):
        run = True

    if not run and "result" not in st.session_state:
        st.markdown("""
        <div style="text-align:center; padding: 5rem 0;">
          <div style="font-size:3.5rem; font-weight:800; letter-spacing:-0.02em;
                      color:#1e2d4a; user-select:none; line-height:1.1;">
            SELECT A STOCK AND RUN
          </div>
          <div style="color:#334155; font-size:0.85rem; margin-top:1rem;">
            Choose a stock from the sidebar, configure your model, and click Run Analysis.
          </div>
          <div style="margin-top:2.5rem; display:flex; justify-content:center; gap:2rem; flex-wrap:wrap;">
            <div style="background:#131720; border:1px solid #1e2535; border-radius:10px; padding:1.2rem 2rem; min-width:140px;">
              <div style="font-size:0.6rem; font-weight:600; letter-spacing:0.1em; text-transform:uppercase; color:#475569; margin-bottom:0.4rem;">Step 1</div>
              <div style="color:#60a5fa; font-size:0.9rem; font-weight:600;">Select Stock</div>
              <div style="color:#334155; font-size:0.72rem; margin-top:0.3rem;">Pick from the sidebar</div>
            </div>
            <div style="background:#131720; border:1px solid #1e2535; border-radius:10px; padding:1.2rem 2rem; min-width:140px;">
              <div style="font-size:0.6rem; font-weight:600; letter-spacing:0.1em; text-transform:uppercase; color:#475569; margin-bottom:0.4rem;">Step 2</div>
              <div style="color:#60a5fa; font-size:0.9rem; font-weight:600;">Configure Model</div>
              <div style="color:#334155; font-size:0.72rem; margin-top:0.3rem;">Set type &amp; parameters</div>
            </div>
            <div style="background:#131720; border:1px solid #1e2535; border-radius:10px; padding:1.2rem 2rem; min-width:140px;">
              <div style="font-size:0.6rem; font-weight:600; letter-spacing:0.1em; text-transform:uppercase; color:#475569; margin-bottom:0.4rem;">Step 3</div>
              <div style="color:#22c55e; font-size:0.9rem; font-weight:600;">▶ Run Analysis</div>
              <div style="color:#334155; font-size:0.72rem; margin-top:0.3rem;">View ML predictions</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Fetch & train ──
    if run:
        with st.spinner("Fetching live data from Yahoo Finance…"):
            try:
                raw_df  = fetch_stock_data(ticker, period)
                df_feat = engineer_features(raw_df)
            except Exception as e:
                st.error(f"Data fetch failed: {e}")
                return

        with st.spinner("Training model…"):
            try:
                if problem_type == "Regression":
                    X, y, dates, df_full = prepare_regression_data(df_feat, horizon)
                else:
                    X, y, dates, df_full = prepare_classification_data(df_feat, horizon, threshold)

                model, scaler, metrics, y_test, y_pred = \
                    train_and_evaluate(X, y, model_name, problem_type)

                latest_scaled = scaler.transform(df_full[FEATURE_COLS].iloc[-1:].values)
                latest_pred   = model.predict(latest_scaled)[0]
                current_price = float(df_full["close"].iloc[-1])

                st.session_state.update({
                    "result": True,
                    "ticker": ticker, "stock_name": stock_name,
                    "raw_df": raw_df, "df_feat": df_feat, "df_full": df_full,
                    "model": model, "scaler": scaler, "metrics": metrics,
                    "y_test": y_test, "y_pred": y_pred,
                    "latest_pred": latest_pred, "current_price": current_price,
                    "problem_type": problem_type, "model_name": model_name,
                    "horizon": horizon, "investment": investment,
                    "period_lbl": period_lbl,
                })
            except Exception as e:
                st.error(f"Training failed: {e}")
                import traceback; st.code(traceback.format_exc())
                return

    # ── Load session ──
    if "result" not in st.session_state:
        return
    s = st.session_state

    ticker        = s["ticker"]
    stock_name    = s["stock_name"]
    raw_df        = s["raw_df"]
    df_feat       = s["df_feat"]
    df_full       = s["df_full"]
    model         = s["model"]
    metrics       = s["metrics"]
    y_test        = s["y_test"]
    y_pred        = s["y_pred"]
    latest_pred   = s["latest_pred"]
    current_price = s["current_price"]
    prob_type     = s["problem_type"]
    mdl_name      = s["model_name"]
    hzn           = s["horizon"]
    inv           = s["investment"]
    period_lbl    = s["period_lbl"]

    last_close = float(raw_df["close"].iloc[-1])
    prev_close = float(raw_df["close"].iloc[-2]) if len(raw_df) > 1 else last_close
    day_chg    = (last_close - prev_close) / prev_close * 100

    # ── Stock header ──
    chg_cls  = "stock-chg-up" if day_chg >= 0 else "stock-chg-down"
    chg_sign = "▲" if day_chg >= 0 else "▼"
    st.markdown(f"""
    <div class="stock-header">
      <div>
        <div class="stock-ticker">{ticker}</div>
        <div class="stock-fullname">{stock_name} · {period_lbl} · {len(raw_df)} sessions</div>
      </div>
      <div>
        <div class="stock-price">${last_close:,.2f}</div>
        <div class="{chg_cls}">{chg_sign} {abs(day_chg):.2f}% today</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Price chart ──
    st.markdown('<div class="section-label">Price Chart</div>', unsafe_allow_html=True)
    st.plotly_chart(fig_candlestick(df_feat, ticker), use_container_width=True)

    col_rsi, col_macd, col_vol = st.columns([2, 2, 1])
    with col_rsi:
        st.plotly_chart(fig_rsi(df_feat), use_container_width=True)
    with col_macd:
        st.plotly_chart(fig_macd(df_feat), use_container_width=True)
    with col_vol:
        st.plotly_chart(fig_volume(df_feat), use_container_width=True)

    # ── Model performance ──
    st.markdown('<div class="section-label">Model Performance</div>', unsafe_allow_html=True)

    if prob_type == "Regression":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R² Score",        f"{metrics['r2']:.4f}")
        c2.metric("MAE",             f"{metrics['mae']*100:.3f}%")
        c3.metric("RMSE",            f"{metrics['rmse']*100:.3f}%")
        c4.metric("Directional Acc", f"{metrics['directional_acc']*100:.1f}%")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  f"{metrics['accuracy']*100:.1f}%")
        c2.metric("Precision", f"{metrics['precision']*100:.1f}%")
        c3.metric("Recall",    f"{metrics['recall']*100:.1f}%")
        c4.metric("F1-Score",  f"{metrics['f1']:.4f}")

    col_avp, col_fi = st.columns(2)
    with col_avp:
        st.plotly_chart(fig_avp(y_test, y_pred, prob_type), use_container_width=True)
    with col_fi:
        fi = fig_feature_importance(model, FEATURE_COLS, mdl_name)
        if fi:
            st.plotly_chart(fi, use_container_width=True)
        elif prob_type == "Classification":
            st.code(metrics.get("report", ""), language="text")

    # ── Prediction & simulation ──
    st.markdown('<div class="section-label">Prediction & Return Simulation</div>',
                unsafe_allow_html=True)

    if prob_type == "Regression":
        pred_pct  = float(latest_pred) * 100
        is_up     = latest_pred >= 0
        val_cls   = "up" if is_up else "down"
        panel_cls = "bullish" if is_up else "bearish"
        calc      = simulate_return(current_price, float(latest_pred), inv, hzn)

        col_l, col_r = st.columns([1, 2])
        with col_l:
            st.markdown(f"""
            <div class="pred-panel {panel_cls}">
              <div class="pred-label">Predicted {hzn}-Day Return</div>
              <div class="pred-value {val_cls}">{'+' if is_up else ''}{pred_pct:.2f}%</div>
              <div class="pred-meta">
                Direction: {'▲ UP' if is_up else '▼ DOWN'}<br>
                Current price: ${current_price:,.2f}<br>
                Target price:  ${current_price*(1+float(latest_pred)):,.2f}<br>
                Model: {mdl_name}
              </div>
            </div>
            """, unsafe_allow_html=True)

        with col_r:
            if calc:
                p_up  = calc["profit"] >= 0
                p_cls = "up" if p_up else "down"
                sign  = "+" if p_up else ""
                pnl_panel = "bullish" if p_up else "bearish"

                st.markdown(f"""
                <div class="pred-panel {pnl_panel}">
                  <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:1.5rem;">
                    <div>
                      <div class="pred-label">Projected Value</div>
                      <div class="pred-value flat">${calc['final_value']:,.0f}</div>
                      <div class="pred-meta">from ${inv:,.0f}</div>
                    </div>
                    <div>
                      <div class="pred-label">Profit / Loss</div>
                      <div class="pred-value {p_cls}">{sign}${abs(calc['profit']):,.2f}</div>
                    </div>
                    <div>
                      <div class="pred-label">Return</div>
                      <div class="pred-value {p_cls}">{sign}{calc['pct_return']:.2f}%</div>
                    </div>
                  </div>
                  <div class="pred-meta" style="margin-top:1rem; padding-top:0.8rem; border-top:1px solid #1e2535;">
                    {calc['units']:.4f} shares &nbsp;·&nbsp;
                    Annualised: {sign}{calc['annualised']:.1f}% &nbsp;·&nbsp;
                    Horizon: {hzn} trading days
                  </div>
                </div>
                """, unsafe_allow_html=True)

    else:
        is_buy    = float(latest_pred) == 1
        signal    = "BUY  ▲" if is_buy else "HOLD / SELL  ▼"
        sig_cls   = "up" if is_buy else "down"
        panel_cls = "bullish" if is_buy else "bearish"
        conf      = metrics["accuracy"] * 100

        col_l, col_r = st.columns([1, 2])
        with col_l:
            st.markdown(f"""
            <div class="pred-panel {panel_cls}">
              <div class="pred-label">{hzn}-Day Signal</div>
              <div class="pred-value {sig_cls}" style="font-size:2rem;">{signal}</div>
              <div class="pred-meta">
                Model accuracy: {conf:.1f}%<br>
                Current price: ${current_price:,.2f}<br>
                Model: {mdl_name}
              </div>
            </div>
            """, unsafe_allow_html=True)

        with col_r:
            if is_buy and inv > 0:
                dir_acc  = metrics.get("accuracy", 0.5)
                exp_gain = (dir_acc - 0.5) * 2 * 0.05
                calc     = simulate_return(current_price, exp_gain, inv, hzn)
                if calc:
                    p_up  = calc["profit"] >= 0
                    p_cls = "up" if p_up else "down"
                    sign  = "+" if p_up else ""
                    st.markdown(f"""
                    <div class="pred-panel bullish">
                      <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:1.5rem;">
                        <div>
                          <div class="pred-label">Projected Value</div>
                          <div class="pred-value flat">${calc['final_value']:,.0f}</div>
                          <div class="pred-meta">from ${inv:,.0f}</div>
                        </div>
                        <div>
                          <div class="pred-label">Expected P/L</div>
                          <div class="pred-value {p_cls}">{sign}${abs(calc['profit']):,.2f}</div>
                        </div>
                        <div>
                          <div class="pred-label">Return</div>
                          <div class="pred-value {p_cls}">{sign}{calc['pct_return']:.2f}%</div>
                        </div>
                      </div>
                      <div class="pred-meta" style="margin-top:1rem; padding-top:0.8rem; border-top:1px solid #1e2535;">
                        Based on model accuracy edge &nbsp;·&nbsp; Horizon: {hzn} days
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="pred-panel bearish">
                  <div class="pred-label">Guidance</div>
                  <div class="pred-value down" style="font-size:1.4rem;">Avoid Long Entry</div>
                  <div class="pred-meta">
                    Model signals downward or flat movement.<br>
                    Consider waiting for a bullish signal before entering.
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Recent data ──
    st.markdown('<div class="section-label">Recent Market Data</div>', unsafe_allow_html=True)
    display_cols = ["date", "open", "high", "low", "close", "volume", "rsi_14", "macd", "bb_pct"]
    display_cols = [c for c in display_cols if c in df_feat.columns]
    recent = df_feat[display_cols].tail(10).copy()
    recent["date"] = recent["date"].dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close"]:
        if c in recent: recent[c] = recent[c].round(2)
    for c in ["rsi_14", "bb_pct"]:
        if c in recent: recent[c] = recent[c].round(3)
    st.dataframe(recent, use_container_width=True, hide_index=True)

    # ── Export ──
    st.markdown('<div class="section-label">Export</div>', unsafe_allow_html=True)
    preds_df = pd.DataFrame({"actual": list(y_test), "predicted": list(y_pred)})
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            "⬇  Download Predictions (.csv)",
            preds_df.to_csv(index=False).encode(),
            file_name=f"{ticker}_predictions.csv", mime="text/csv",
            use_container_width=True,
        )
    with col_d2:
        st.download_button(
            "⬇  Download Model (.pkl)",
            pickle.dumps(model),
            file_name=f"{ticker}_{mdl_name.replace(' ','_')}.pkl",
            mime="application/octet-stream",
            use_container_width=True,
        )

    # ── Disclaimer ──
    st.markdown("""
    <div class="disclaimer">
    DISCLAIMER — For educational and research purposes only. Predictions are derived from
    historical data and do not constitute financial advice. Past performance does not
    guarantee future results. Consult a qualified financial advisor before making
    investment decisions.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  MAIN ROUTER
# ══════════════════════════════════════════════════════════════

def main():
    inject_css()

    # ── Restore session if Streamlit wiped st.session_state ──────
    # This is the fix for "redirected back on every click".
    # session.json acts as a persistent memory so any rerun
    # (sidebar toggle, slider move, button click) never logs you out.
    if "logged_in" not in st.session_state:
        saved_email = load_session()          # check disk first
        if saved_email:
            users = load_users()
            if saved_email in users:
                # silently restore — user never sees the login page again
                st.session_state["logged_in"] = True
                st.session_state["user"]      = users[saved_email]
            else:
                st.session_state["logged_in"] = False
                clear_session()               # stale file — remove it
        else:
            st.session_state["logged_in"] = False

    if "auth_page" not in st.session_state:
        st.session_state["auth_page"] = "login"

    # ── Route to correct page ─────────────────────────────────────
    if not st.session_state["logged_in"]:
        if st.session_state["auth_page"] == "login":
            page_login()
        else:
            page_signup()
    else:
        render_dashboard(st.session_state["user"])


if __name__ == "__main__":
    main()
