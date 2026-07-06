import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pickle

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "ACL Risk Monitor — 2026 FIFA World Cup",
    page_icon  = "⚽",
    layout     = "wide",
)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/master_scored.csv")
    df["prior_acl_count"]       = df["prior_acl_count"].fillna(0).astype(int)
    df["days_since_last_acl"]   = df["days_since_last_acl"].fillna(0).astype(int)
    df["knee_injuries"]         = df["knee_injuries"].fillna(0).astype(int)
    df["total_days_out"]        = df["total_days_out"].fillna(0).astype(int)
    df["injuries_last_2_years"] = df["injuries_last_2_years"].fillna(0).astype(int)
    df["age"]                   = df["age"].fillna(0).astype(int)
    return df

df = load_data()   # ← this line must exist and come right after

# Sidebar filters
all_teams = sorted(df["team"].unique())

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.title("⚽ Filters")

all_teams = sorted(df["team"].unique())
all_pos   = sorted(df["pos"].unique())
all_tiers = ["🔴 High", "🟡 Medium", "🟢 Low"]

selected_teams = st.sidebar.multiselect(
    "Team", all_teams, default=all_teams
)
selected_pos = st.sidebar.multiselect(
    "Position", all_pos, default=all_pos
)
selected_tiers = st.sidebar.multiselect(
    "Risk Tier", all_tiers, default=all_tiers
)
min_age, max_age = st.sidebar.slider(
    "Age range", int(df["age"].min()), int(df["age"].max()),
    (int(df["age"].min()), int(df["age"].max()))
)

# ── Apply filters ─────────────────────────────────────────────────────────────
filtered = df[
    (df["team"].isin(selected_teams)) &
    (df["pos"].isin(selected_pos)) &
    (df["risk_tier"].isin(selected_tiers)) &
    (df["age"] >= min_age) &
    (df["age"] <= max_age)
].copy()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🦵 ACL Injury Risk Monitor")
st.markdown("### 2026 FIFA World Cup · ML-powered player risk ranking")
st.markdown("---")

# ── KPI tiles ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

high_risk    = df[df["risk_tier"] == "🔴 High"]
retear_risk  = df[(df["risk_tier"] == "🔴 High") & (df["prior_acl_count"] > 0)]
firsttear    = df[(df["risk_tier"] == "🔴 High") & (df["prior_acl_count"] == 0)]
recent_acl   = df[df["days_since_last_acl"].between(1, 365)]

k1.metric("Players Analysed",   f"{len(df):,}")
k2.metric("🔴 High Risk",        f"{len(high_risk)}")
k3.metric("⚠️ Re-tear Risk",     f"{len(retear_risk)}")
k4.metric("🆕 First-tear Risk",  f"{len(firsttear)}")
k5.metric("Recent ACL (<1yr)",   f"{len(recent_acl)}")

st.markdown("---")

# ── Two column layout ─────────────────────────────────────────────────────────
left, right = st.columns([2, 1])

with left:
    st.subheader("📋 Player Risk Leaderboard")

    display_cols = {
        "risk_rank":             "Rank",
        "player":                "Player",
        "team":                  "Team",
        "pos":                   "Pos",
        "age":                   "Age",
        "prior_acl_count":       "Prior ACLs",
        "knee_injuries":         "Knee Inj.",
        "injuries_last_2_years": "Inj. (2yr)",
        "total_days_out":        "Days Out",
        "acl_risk_score":        "Risk Score",
        "risk_tier":             "Tier",
    }

    # Only keep cols that exist
    show_cols = [c for c in display_cols.keys() if c in filtered.columns]

    table = (
        filtered[show_cols]
        .rename(columns=display_cols)
        .sort_values("Rank")
        .reset_index(drop=True)
    )
    table["Risk Score"] = table["Risk Score"].round(3)

    st.dataframe(
        table,
        use_container_width = True,
        height              = 520,
        hide_index          = True,
    )

with right:
    st.subheader("🎯 Risk Tier Breakdown")

    tier_counts = filtered["risk_tier"].value_counts().reset_index()
    tier_counts.columns = ["Tier", "Count"]
    tier_order  = ["🔴 High", "🟡 Medium", "🟢 Low"]
    tier_colors = {"🔴 High": "#ef4444", "🟡 Medium": "#f59e0b", "🟢 Low": "#22c55e"}

    fig_pie = px.pie(
        tier_counts,
        names  = "Tier",
        values = "Count",
        color  = "Tier",
        color_discrete_map = tier_colors,
        hole   = 0.45,
    )
    fig_pie.update_layout(
        margin       = dict(t=20, b=20, l=20, r=20),
        showlegend   = True,
        paper_bgcolor = "rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("📊 Risk by Position")
    pos_risk = (
        filtered.groupby("pos")["acl_risk_score"]
        .mean()
        .reset_index()
        .sort_values("acl_risk_score", ascending=True)
    )
    fig_bar = px.bar(
        pos_risk,
        x     = "acl_risk_score",
        y     = "pos",
        orientation = "h",
        color = "acl_risk_score",
        color_continuous_scale = "Reds",
        labels = {"acl_risk_score": "Avg Risk Score", "pos": "Position"},
    )
    fig_bar.update_layout(
        margin           = dict(t=10, b=10, l=10, r=10),
        coloraxis_showscale = False,
        paper_bgcolor    = "rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ── Re-tear vs First-tear split ───────────────────────────────────────────────
st.subheader("⚡ High Risk: Re-tear vs First-tear")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**⚠️ Re-tear Risk** — prior ACL history")
    retear_df = filtered[
        (filtered["risk_tier"] == "🔴 High") &
        (filtered["prior_acl_count"] > 0)
    ][["player", "team", "pos", "age", "prior_acl_count", "days_since_last_acl", "acl_risk_score"]]\
        .sort_values("acl_risk_score", ascending=False)\
        .reset_index(drop=True)
    
    retear_df.columns = ["Player", "Team", "Pos", "Age", "Prior ACLs", "Days Since ACL", "Risk Score"]
    retear_df["Risk Score"] = retear_df["Risk Score"].round(3)
    st.table(retear_df)

with col2:
    st.markdown("**🆕 First-tear Risk** — high burden, no prior ACL")
    firsttear_df = filtered[
        (filtered["risk_tier"] == "🔴 High") &
        (filtered["prior_acl_count"] == 0)
    ][["player", "team", "pos", "age", "knee_injuries", "total_days_out", "injuries_last_2_years", "acl_risk_score"]]\
        .sort_values("acl_risk_score", ascending=False)\
        .reset_index(drop=True)
    
    firsttear_df.columns = ["Player", "Team", "Pos", "Age", "Knee Inj.", "Days Out", "Inj. (2yr)", "Risk Score"]
    firsttear_df["Risk Score"] = firsttear_df["Risk Score"].round(3)
    st.table(firsttear_df)

# ── Risk score distribution ───────────────────────────────────────────────────
st.subheader("📈 Risk Score Distribution")

fig_hist = px.histogram(
    filtered,
    x        = "acl_risk_score",
    nbins    = 50,
    color    = "risk_tier",
    color_discrete_map = tier_colors,
    labels   = {"acl_risk_score": "ACL Risk Score", "count": "Players"},
    barmode  = "overlay",
    opacity  = 0.75,
)
fig_hist.update_layout(
    margin        = dict(t=20, b=20, l=20, r=20),
    paper_bgcolor = "rgba(0,0,0,0)",
    xaxis_title   = "ACL Risk Score",
    yaxis_title   = "Number of Players",
)
st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")

# ── Player spotlight ──────────────────────────────────────────────────────────
st.subheader("🔍 Player Spotlight")

selected_player = st.selectbox(
    "Select a player to inspect",
    options = filtered.sort_values("acl_risk_score", ascending=False)["player"].tolist()
)

if selected_player:
    p = filtered[filtered["player"] == selected_player].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Risk Score",    f"{p['acl_risk_score']:.3f}")
    c2.metric("Risk Tier",     p["risk_tier"])
    c3.metric("Prior ACLs",    int(p["prior_acl_count"]))
    c4.metric("Knee Injuries", int(p["knee_injuries"]))
    c5.metric("Days Out (career)", int(p["total_days_out"]))

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Position",   p["pos"])
    c7.metric("Age",        int(p["age"]))
    c8.metric("Team",       p["team"])
    c9.metric("Inj. (2yr)", int(p["injuries_last_2_years"]))

    # Risk factor bar
    factors = {
        "Knee Injury History":   min(p["knee_injuries"] / 6, 1.0),
        "Career Days Out":       min(p["total_days_out"] / 1958, 1.0),
        "Recent Injury Burden":  min(p["injuries_last_2_years"] / 14, 1.0),
        "Age Risk":              p["age_risk"],
        "Position Risk":         p["pos_risk"] / 1.2,
        "Workload Risk":         p["workload_risk"],
    }

    factor_df = pd.DataFrame({
        "Factor": list(factors.keys()),
        "Score":  list(factors.values()),
    }).sort_values("Score", ascending=True)

    fig_radar = px.bar(
        factor_df,
        x           = "Score",
        y           = "Factor",
        orientation = "h",
        color       = "Score",
        color_continuous_scale = "Reds",
        range_x     = [0, 1],
    )
    fig_radar.update_layout(
        margin              = dict(t=10, b=10, l=10, r=10),
        coloraxis_showscale = False,
        paper_bgcolor       = "rgba(0,0,0,0)",
        title               = f"Risk factor breakdown — {selected_player}",
    )
    st.plotly_chart(fig_radar, use_container_width=True)

st.markdown("---")
st.caption(
    "Model: XGBoost classifier trained on Transfermarkt injury history + FBref workload stats · "
    "Data sources: Transfermarkt, FBref, Wikipedia · "
    "Built by Aakash Biju · github.com/aakashbiju/acl-predictor"
)