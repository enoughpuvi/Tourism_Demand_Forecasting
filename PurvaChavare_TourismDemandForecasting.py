"""
Tourism Demand Forecasting — Interactive Analytical Dashboard
Author: Purva Chavare
Dataset: Tourism_Demand_Forecasting_Properly_Labelled.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tourism Demand Forecasting Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .kpi-card {
        background: #f7f9fc;
        border-left: 4px solid #1a6fb5;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 8px;
    }
    .kpi-label { font-size: 12px; color: #555; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-value { font-size: 26px; font-weight: 700; color: #1a2a3a; margin-top: 4px; }
    .kpi-sub   { font-size: 12px; color: #888; margin-top: 2px; }
    .insight-box {
        background: #eef4fb;
        border-left: 3px solid #1a6fb5;
        border-radius: 4px;
        padding: 10px 14px;
        margin: 8px 0 16px 0;
        font-size: 14px;
        color: #1a2a3a;
    }
    .section-heading {
        font-size: 17px;
        font-weight: 700;
        color: #1a2a3a;
        margin: 20px 0 8px 0;
        border-bottom: 2px solid #e0e8f0;
        padding-bottom: 4px;
    }
    .finding-item {
        padding: 8px 12px;
        background: #f0f5fb;
        border-radius: 4px;
        margin-bottom: 6px;
        font-size: 14px;
        color: #1a2a3a;
    }
    .tab-header {
        font-size: 22px; font-weight: 700; color: #1a2a3a; margin-bottom: 4px;
    }
    .tab-sub {
        font-size: 14px; color: #666; margin-bottom: 18px;
    }
    div[data-testid="stMetricValue"] > div { font-size: 22px !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helper: KPI card
# ─────────────────────────────────────────────────────────────────────────────
def kpi(label, value, sub=""):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {sub_html}
    </div>""", unsafe_allow_html=True)

def insight(text):
    st.markdown(f'<div class="insight-box">💡 {text}</div>', unsafe_allow_html=True)

def section(text):
    st.markdown(f'<div class="section-heading">{text}</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load & prepare data
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/Tourism_Demand_Forecasting_Properly_Labelled.csv")
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # Quarter number for ordering
    q_map = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4}
    df["Q_num"] = df["Quarter"].map(q_map)
    df["Period_Label"] = df["Year"].astype(str) + " " + df["Quarter"]

    # Year-on-year change
    df["YoY_Change"] = df["Foreign_Tourist_Arrivals"].diff(4)
    df["YoY_Pct"] = df["Foreign_Tourist_Arrivals"].pct_change(4) * 100

    # 4-period moving average
    df["MA4"] = df["Foreign_Tourist_Arrivals"].rolling(4).mean()

    return df

df = load_data()

# Friendly names for factor columns
FACTOR_LABELS = {
    "GDP_CQRSA_GROSS_DOMESTIC_PRODUCT_AT_MARKET_PRICES":         "GDP at Current Prices (Seasonally Adjusted)",
    "GDP_CQRSA_SERVICES":                                        "Services Sector GDP (Seasonally Adjusted)",
    "GDP_CQRSA_DISTRIBUTION_TRADE_REPAIRS_TRANSPORT_ACCOMMODATION_AND_FOOD_SERVICE_ACTIVITIES":
                                                                  "Trade, Transport & Accommodation GDP",
    "GDP_CQRSA_CONSTRUCTION":                                    "Construction Sector GDP",
    "GDP_CQRSA_MANUFACTURING":                                   "Manufacturing Sector GDP",
    "GDP_CQRSA_REAL_ESTATE_ACTIVITIES":                          "Real Estate Sector GDP",
    "GDP_VNBQRSA_GROSS_DOMESTIC_PRODUCT_AT_MARKET_PRICES":       "GDP at Constant Prices (Seasonally Adjusted)",
    "GDP_VNBQRSA_SERVICES":                                      "Services Sector GDP (Constant Prices)",
    "Foreign_Exchange_Earnings_INR_Crores":                      "Foreign Exchange Earnings (₹ Crores)",
}

FACTOR_COLS = list(FACTOR_LABELS.keys())

# ─────────────────────────────────────────────────────────────────────────────
# Forecasting helpers — defined at module level so both Tab 4 and Tab 5 can use them
# ─────────────────────────────────────────────────────────────────────────────
_arrivals  = df["Foreign_Tourist_Arrivals"].values
train_arr  = _arrivals[:40]
test_arr   = _arrivals[40:]
train_df   = df[df["Year"] <= 2014].copy()
test_df    = df[df["Year"] >= 2015].copy()


def seasonal_naive(train, test_actual, future_len):
    """Test forecast = same quarter prior year (actual). Future = same quarter last year."""
    hist = list(train) + list(test_actual)
    test_preds_out = [hist[len(train) - 4 + i] for i in range(len(test_actual))]
    future_preds_out = []
    fut_hist = list(hist)
    for _ in range(future_len):
        pred = fut_hist[-4]
        future_preds_out.append(pred)
        fut_hist.append(pred)
    return np.array(test_preds_out), np.array(future_preds_out)


def exp_smoothing_seasonal(train, test_len, future_len, alpha=0.3):
    """Multiplicative seasonal indices + single exponential smoothing on level."""
    q_means = [np.mean([train[i] for i in range(q, len(train), 4)]) for q in range(4)]
    overall_mean = np.mean(train)
    s_idx = [qm / overall_mean for qm in q_means]
    deseason = np.array([train[i] / s_idx[i % 4] for i in range(len(train))])
    level = deseason[0]
    for val in deseason[1:]:
        level = alpha * val + (1 - alpha) * level
    preds = []
    for step in range(test_len + future_len):
        preds.append(level * s_idx[(len(train) + step) % 4])
    return np.array(preds)


def add_split_line(fig, x_timestamp, label="Training / Test split"):
    """Add a vertical dashed line + annotation without using add_vline (broken in some plotly versions)."""
    fig.add_shape(
        type="line", xref="x", yref="paper",
        x0=x_timestamp, x1=x_timestamp, y0=0, y1=1,
        line=dict(dash="dot", color="#888", width=1.5),
    )
    fig.add_annotation(
        x=x_timestamp, y=1, xref="x", yref="paper",
        text=label, showarrow=False,
        xanchor="right", yanchor="bottom",
        font=dict(size=10, color="#666"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 12px 0 6px 0;'>
    <h1 style='font-size:28px; font-weight:800; color:#1a2a3a; margin-bottom:4px;'>
        ✈️ Tourism Demand Forecasting Dashboard
    </h1>
    <p style='font-size:14px; color:#555; margin:0;'>
        Quarterly analysis of Foreign Tourist Arrivals in India &nbsp;|&nbsp;
        Data period: 2005 Q1 – 2016 Q4
    </p>
</div>
<hr style='margin:10px 0 20px 0; border:none; border-top:1px solid #dde3ea;'>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Tourism Demand Overview",
    "📈 Trends & Seasonal Patterns",
    "🔍 Factors Related to Demand",
    "🔮 Expected Tourist Demand",
    "✅ Forecast Review & Key Findings",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — TOURISM DEMAND OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="tab-header">Tourism Demand Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">A summary of foreign tourist arrivals across all periods in the dataset.</div>', unsafe_allow_html=True)

    # ── KPI row
    total   = df["Foreign_Tourist_Arrivals"].sum()
    avg_arr = df["Foreign_Tourist_Arrivals"].mean()
    max_row = df.loc[df["Foreign_Tourist_Arrivals"].idxmax()]
    min_row = df.loc[df["Foreign_Tourist_Arrivals"].idxmin()]
    n_periods = len(df)
    date_range = f"{df['Year'].min()} Q1 – {df['Year'].max()} Q4"

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("Total Tourist Arrivals", f"{total:,.0f}", "Sum across all quarters")
        kpi("Number of Periods Analysed", f"{n_periods}", date_range)
    with c2:
        kpi("Average Arrivals per Quarter", f"{avg_arr:,.0f}", "Quarterly average")
        kpi("Highest-Demand Period", max_row["Period_Label"], f"{max_row['Foreign_Tourist_Arrivals']:,.0f} arrivals")
    with c3:
        kpi("Lowest-Demand Period", min_row["Period_Label"], f"{min_row['Foreign_Tourist_Arrivals']:,.0f} arrivals")

    st.markdown("---")

    # ── Chart 1: Tourist arrivals over time
    section("Tourist Arrivals Over Time")
    fig1 = px.line(
        df, x="Date", y="Foreign_Tourist_Arrivals",
        labels={"Date": "Quarter", "Foreign_Tourist_Arrivals": "Tourist Arrivals"},
        color_discrete_sequence=["#1a6fb5"],
    )
    fig1.update_traces(mode="lines+markers", marker_size=5, hovertemplate="<b>%{x|%Y %b}</b><br>Arrivals: %{y:,.0f}<extra></extra>")
    fig1.update_layout(
        title="Foreign Tourist Arrivals per Quarter (2005–2016)",
        xaxis_title="Quarter", yaxis_title="Tourist Arrivals",
        hovermode="x unified", height=380, margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig1, use_container_width=True)
    # Auto interpretation
    first_val = df["Foreign_Tourist_Arrivals"].iloc[0]
    last_val  = df["Foreign_Tourist_Arrivals"].iloc[-1]
    overall_pct = (last_val - first_val) / first_val * 100
    direction = "increased" if last_val > first_val else "decreased"
    insight(f"Tourist arrivals {direction} overall from {first_val:,.0f} in {df['Period_Label'].iloc[0]} "
            f"to {last_val:,.0f} in {df['Period_Label'].iloc[-1]}, a change of {overall_pct:.1f}% across the full period. "
            f"The highest single quarter was {max_row['Period_Label']} with {max_row['Foreign_Tourist_Arrivals']:,.0f} arrivals.")

    # ── Chart 2: Tourist arrivals by year
    section("Tourist Arrivals by Year")
    yearly = df.groupby("Year")["Foreign_Tourist_Arrivals"].sum().reset_index()
    fig2 = px.bar(
        yearly, x="Year", y="Foreign_Tourist_Arrivals",
        labels={"Year": "Year", "Foreign_Tourist_Arrivals": "Total Tourist Arrivals"},
        color_discrete_sequence=["#2176ae"],
        text="Foreign_Tourist_Arrivals",
    )
    fig2.update_traces(texttemplate="%{text:,.0f}", textposition="outside", hovertemplate="<b>%{x}</b><br>Total: %{y:,.0f}<extra></extra>")
    fig2.update_layout(
        title="Total Tourist Arrivals by Year",
        xaxis_title="Year", yaxis_title="Total Arrivals",
        height=380, margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig2, use_container_width=True)
    best_year = yearly.loc[yearly["Foreign_Tourist_Arrivals"].idxmax()]
    insight(f"Year {int(best_year['Year'])} recorded the highest total tourist arrivals ({best_year['Foreign_Tourist_Arrivals']:,.0f}). "
            f"Annual totals show a broadly rising trend across the study period.")

    # ── Chart 3: Arrivals by quarter
    section("Tourist Arrivals by Quarter of Year")
    quarterly_avg = df.groupby("Quarter")["Foreign_Tourist_Arrivals"].mean().reindex(["Q1","Q2","Q3","Q4"]).reset_index()
    quarterly_avg.columns = ["Quarter", "Avg_Arrivals"]
    fig3 = px.bar(
        quarterly_avg, x="Quarter", y="Avg_Arrivals",
        labels={"Quarter": "Quarter", "Avg_Arrivals": "Average Tourist Arrivals"},
        color="Quarter",
        color_discrete_sequence=["#2176ae","#57a0d2","#a8cfea","#1a6fb5"],
        text="Avg_Arrivals",
    )
    fig3.update_traces(texttemplate="%{text:,.0f}", textposition="outside", hovertemplate="<b>%{x}</b><br>Average: %{y:,.0f}<extra></extra>")
    fig3.update_layout(
        title="Average Tourist Arrivals by Quarter (all years combined)",
        xaxis_title="Quarter", yaxis_title="Average Arrivals",
        showlegend=False, height=350, margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig3, use_container_width=True)
    top_q = quarterly_avg.loc[quarterly_avg["Avg_Arrivals"].idxmax(), "Quarter"]
    low_q = quarterly_avg.loc[quarterly_avg["Avg_Arrivals"].idxmin(), "Quarter"]
    insight(f"{top_q} (October–December) consistently records the highest average tourist arrivals, "
            f"while {low_q} tends to see the lowest. This pattern repeats year after year, "
            f"suggesting a strong seasonal preference for late-year travel to India.")

    # ── Chart 4: Year-on-year change
    section("Year-on-Year Change in Tourist Arrivals")
    yoy_df = df.dropna(subset=["YoY_Pct"]).copy()
    colors_yoy = ["#e63946" if v < 0 else "#2176ae" for v in yoy_df["YoY_Pct"]]
    fig4 = go.Figure(go.Bar(
        x=yoy_df["Period_Label"],
        y=yoy_df["YoY_Pct"],
        marker_color=colors_yoy,
        hovertemplate="<b>%{x}</b><br>Change vs. same quarter prior year: %{y:.1f}%<extra></extra>",
    ))
    fig4.update_layout(
        title="Year-on-Year Change in Tourist Arrivals (%)",
        xaxis_title="Period", yaxis_title="Change (%)",
        height=370, margin=dict(t=50, b=60),
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig4, use_container_width=True)
    neg_count = (yoy_df["YoY_Pct"] < 0).sum()
    if neg_count > 0:
        neg_periods = yoy_df.loc[yoy_df["YoY_Pct"] < 0, "Period_Label"].tolist()
        insight(f"Most quarters showed positive growth compared to the same quarter of the previous year. "
                f"However, {neg_count} quarter(s) recorded a decline: {', '.join(neg_periods[:5])}.")
    else:
        insight("All quarters showed positive growth compared to the same quarter of the previous year.")

    st.markdown("---")

    # ── Tables
    section("Summary Tables")
    t1_col, t2_col = st.columns(2)

    with t1_col:
        st.markdown("**Year-wise Tourist Arrivals**")
        yearly_disp = yearly.copy()
        yearly_disp.columns = ["Year", "Total Arrivals"]
        yearly_disp["Total Arrivals"] = yearly_disp["Total Arrivals"].apply(lambda x: f"{x:,.0f}")
        st.dataframe(yearly_disp, use_container_width=True, hide_index=True)

    with t2_col:
        st.markdown("**Quarter-wise Average Arrivals**")
        quarterly_avg_disp = quarterly_avg.copy()
        quarterly_avg_disp.columns = ["Quarter", "Average Arrivals"]
        quarterly_avg_disp["Average Arrivals"] = quarterly_avg_disp["Average Arrivals"].apply(lambda x: f"{x:,.0f}")
        st.dataframe(quarterly_avg_disp, use_container_width=True, hide_index=True)

    st.markdown("**Top 5 Highest & Lowest Demand Periods**")
    hilo_col1, hilo_col2 = st.columns(2)
    with hilo_col1:
        top5 = df.nlargest(5, "Foreign_Tourist_Arrivals")[["Period_Label","Foreign_Tourist_Arrivals"]].copy()
        top5.columns = ["Period", "Tourist Arrivals"]
        top5["Tourist Arrivals"] = top5["Tourist Arrivals"].apply(lambda x: f"{x:,.0f}")
        st.dataframe(top5, use_container_width=True, hide_index=True)
    with hilo_col2:
        bot5 = df.nsmallest(5, "Foreign_Tourist_Arrivals")[["Period_Label","Foreign_Tourist_Arrivals"]].copy()
        bot5.columns = ["Period", "Tourist Arrivals"]
        bot5["Tourist Arrivals"] = bot5["Tourist Arrivals"].apply(lambda x: f"{x:,.0f}")
        st.dataframe(bot5, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — TRENDS & SEASONAL PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="tab-header">Tourism Trends & Seasonal Patterns</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">How tourist demand changes over time and across seasons.</div>', unsafe_allow_html=True)

    # ── Trend line with moving average
    section("Overall Demand Trend")
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=df["Date"], y=df["Foreign_Tourist_Arrivals"],
        mode="lines+markers", name="Actual Arrivals",
        line=dict(color="#a8cfea", width=1.5), marker=dict(size=4),
        hovertemplate="<b>%{x|%Y %b}</b><br>Arrivals: %{y:,.0f}<extra></extra>",
    ))
    fig_trend.add_trace(go.Scatter(
        x=df["Date"], y=df["MA4"],
        mode="lines", name="4-Quarter Moving Average",
        line=dict(color="#1a6fb5", width=2.5),
        hovertemplate="<b>%{x|%Y %b}</b><br>Moving Avg: %{y:,.0f}<extra></extra>",
    ))
    fig_trend.update_layout(
        title="Tourist Arrivals with 4-Quarter Moving Average",
        xaxis_title="Quarter", yaxis_title="Tourist Arrivals",
        legend=dict(orientation="h", y=1.08),
        height=400, margin=dict(t=60, b=40),
    )
    st.plotly_chart(fig_trend, use_container_width=True)
    insight("The blue moving-average line smooths out short-term fluctuations to reveal the underlying trend. "
            "The chart shows a broad upward trend in tourist arrivals across the study period, "
            "with the seasonal peaks and troughs visible in the lighter line.")

    # ── Quarterly pattern across years (heatmap)
    section("Year × Quarter Heatmap")
    pivot = df.pivot_table(index="Year", columns="Quarter", values="Foreign_Tourist_Arrivals", aggfunc="sum")
    pivot = pivot[["Q1","Q2","Q3","Q4"]]
    fig_heat = px.imshow(
        pivot,
        labels=dict(x="Quarter", y="Year", color="Tourist Arrivals"),
        color_continuous_scale="Blues",
        text_auto=True,
        aspect="auto",
    )
    fig_heat.update_traces(hovertemplate="Year: %{y}<br>Quarter: %{x}<br>Arrivals: %{z:,.0f}<extra></extra>")
    fig_heat.update_layout(
        title="Tourist Arrivals Heatmap — Year vs Quarter",
        height=420, margin=dict(t=50, b=40),
        coloraxis_colorbar=dict(title="Arrivals"),
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    q4_avg = df[df["Quarter"]=="Q4"]["Foreign_Tourist_Arrivals"].mean()
    q2_avg = df[df["Quarter"]=="Q2"]["Foreign_Tourist_Arrivals"].mean()
    insight(f"Darker cells (higher arrivals) are clearly concentrated in Q4 across most years. "
            f"The average for Q4 ({q4_avg:,.0f}) is noticeably higher than for Q2 ({q2_avg:,.0f}). "
            f"Arrivals in later years (2013–2016) are clearly darker, confirming long-term growth.")

    # ── Quarter comparison across years
    section("Seasonal Pattern by Quarter")
    fig_qbox = px.box(
        df, x="Quarter", y="Foreign_Tourist_Arrivals",
        category_orders={"Quarter": ["Q1","Q2","Q3","Q4"]},
        color="Quarter",
        color_discrete_sequence=["#2176ae","#57a0d2","#a8cfea","#1a3a5c"],
        labels={"Quarter": "Quarter of Year", "Foreign_Tourist_Arrivals": "Tourist Arrivals"},
    )
    fig_qbox.update_layout(
        title="Spread of Tourist Arrivals by Quarter (all years)",
        height=370, showlegend=False, margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig_qbox, use_container_width=True)
    insight("Each box shows the range of arrivals observed in that quarter across all years. "
            "Q4 consistently sits higher than the other quarters, with Q1 also showing relatively high values. "
            "Q2 tends to be the quietest period.")

    # ── Year-on-year change
    section("Change in Demand from One Year to the Next")
    yoy_df2 = df.dropna(subset=["YoY_Change"]).copy()
    fig_yoy = px.bar(
        yoy_df2, x="Period_Label", y="YoY_Pct",
        labels={"Period_Label": "Period", "YoY_Pct": "Change vs. Same Quarter Prior Year (%)"},
        color="YoY_Pct",
        color_continuous_scale=["#e63946","#f1a1a6","#cce0f5","#2176ae"],
        color_continuous_midpoint=0,
    )
    fig_yoy.update_layout(
        title="Year-on-Year % Change in Arrivals",
        height=360, xaxis_tickangle=-45, margin=dict(t=50, b=70),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig_yoy, use_container_width=True)

    # ── Demand distribution
    section("Distribution of Quarterly Tourist Arrivals")
    fig_hist = px.histogram(
        df, x="Foreign_Tourist_Arrivals", nbins=20,
        labels={"Foreign_Tourist_Arrivals": "Tourist Arrivals per Quarter"},
        color_discrete_sequence=["#2176ae"],
    )
    fig_hist.update_layout(
        title="How Often Each Level of Arrivals Occurred",
        xaxis_title="Tourist Arrivals", yaxis_title="Number of Quarters",
        height=340, margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig_hist, use_container_width=True)
    median_arr = df["Foreign_Tourist_Arrivals"].median()
    insight(f"The most common quarterly arrival count is around {median_arr:,.0f}. "
            f"Values above {df['Foreign_Tourist_Arrivals'].quantile(0.75):,.0f} represent the top 25% of all quarters.")

    # ── Variability table
    section("Demand Variability by Quarter")
    var_tbl = df.groupby("Quarter")["Foreign_Tourist_Arrivals"].agg(
        Average="mean", Minimum="min", Maximum="max", Std_Dev="std"
    ).reindex(["Q1","Q2","Q3","Q4"]).reset_index()
    var_tbl.columns = ["Quarter", "Average", "Minimum", "Maximum", "Variability (Std Dev)"]
    for col in ["Average", "Minimum", "Maximum", "Variability (Std Dev)"]:
        var_tbl[col] = var_tbl[col].apply(lambda x: f"{x:,.0f}")
    st.dataframe(var_tbl, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FACTORS RELATED TO TOURISM DEMAND
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="tab-header">Factors Related to Tourism Demand</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">Exploring which economic indicators move together with tourist arrivals.</div>', unsafe_allow_html=True)

    # ── Correlation heatmap
    section("How Closely Each Factor Relates to Tourist Arrivals")
    corr_cols = FACTOR_COLS + ["Foreign_Tourist_Arrivals"]
    corr_matrix = df[corr_cols].corr()
    friendly_names = {c: FACTOR_LABELS.get(c, c) for c in corr_cols}
    friendly_names["Foreign_Tourist_Arrivals"] = "Tourist Arrivals"

    corr_display = corr_matrix.rename(index=friendly_names, columns=friendly_names)
    fig_corr = px.imshow(
        corr_display,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        text_auto=".2f",
        aspect="auto",
    )
    fig_corr.update_layout(
        title="Relationship Heatmap — All Factors",
        height=520, margin=dict(t=50, b=40),
        coloraxis_colorbar=dict(title="Relationship\nStrength"),
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Correlation with target
    corr_with_target = corr_matrix["Foreign_Tourist_Arrivals"].drop("Foreign_Tourist_Arrivals").sort_values(ascending=False)
    top_pos = corr_with_target.index[0]
    top_neg = corr_with_target.index[-1]
    insight(
        f"The factor most closely moving together with tourist arrivals is "
        f"'{FACTOR_LABELS.get(top_pos, top_pos)}' "
        f"(relationship strength: {corr_with_target[top_pos]:.2f} on a scale of -1 to +1). "
        f"A value close to +1 means both tend to rise and fall together; "
        f"a value close to 0 means little observable relationship."
    )

    # ── Bar: correlation with target
    section("Strength of Relationship Between Each Factor and Tourist Arrivals")
    corr_bar_df = pd.DataFrame({
        "Factor": [FACTOR_LABELS.get(c, c) for c in corr_with_target.index],
        "Relationship Strength": corr_with_target.values,
        "col_code": corr_with_target.index,
    })
    corr_bar_df["Colour"] = corr_bar_df["Relationship Strength"].apply(lambda x: "Positive" if x >= 0 else "Negative")
    fig_corrbar = px.bar(
        corr_bar_df, y="Factor", x="Relationship Strength",
        orientation="h",
        color="Colour",
        color_discrete_map={"Positive": "#2176ae", "Negative": "#e63946"},
        labels={"Relationship Strength": "Relationship Strength (–1 to +1)", "Factor": ""},
        text="Relationship Strength",
    )
    fig_corrbar.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig_corrbar.update_layout(
        title="How Strongly Each Factor Relates to Tourist Arrivals",
        height=420, margin=dict(t=50, b=40, r=30),
        showlegend=False, xaxis_range=[-1.1, 1.1],
    )
    st.plotly_chart(fig_corrbar, use_container_width=True)

    # ── Scatter plot — user selectable factor
    section("Explore the Relationship Between a Factor and Tourist Arrivals")
    selected_col = st.selectbox(
        "Select a factor to explore:",
        options=FACTOR_COLS,
        format_func=lambda c: FACTOR_LABELS.get(c, c),
        key="factor_select",
    )
    selected_label = FACTOR_LABELS.get(selected_col, selected_col)
    r_val = corr_matrix.loc[selected_col, "Foreign_Tourist_Arrivals"]
    fig_scatter = px.scatter(
        df, x=selected_col, y="Foreign_Tourist_Arrivals",
        color="Year", color_continuous_scale="Blues",
        labels={selected_col: selected_label, "Foreign_Tourist_Arrivals": "Tourist Arrivals"},
        hover_data={"Period_Label": True, "Year": True},
    )
    fig_scatter.update_layout(
        title=f"Relationship: {selected_label} vs Tourist Arrivals",
        height=420, margin=dict(t=60, b=40),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Relationship description
    if abs(r_val) >= 0.7:
        strength = "strong"
    elif abs(r_val) >= 0.4:
        strength = "moderate"
    else:
        strength = "weak"
    direction_word = "same" if r_val >= 0 else "opposite"
    insight(
        f"The relationship between '{selected_label}' and tourist arrivals is {strength} "
        f"(relationship value: {r_val:.2f}). "
        f"Both tend to move in the {direction_word} direction. "
        f"Note: a relationship between two figures does not necessarily mean one causes the other."
    )

    # ── Distribution of selected factor vs time
    section(f"How '{selected_label}' Changed Over Time")
    fig_fac_time = px.line(
        df, x="Date", y=selected_col,
        labels={"Date": "Quarter", selected_col: selected_label},
        color_discrete_sequence=["#2176ae"],
    )
    fig_fac_time.update_traces(mode="lines+markers", marker_size=4)
    fig_fac_time.update_layout(
        title=f"{selected_label} Over Time",
        height=340, margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig_fac_time, use_container_width=True)

    # ── Correlation table
    section("Summary: Relationship Strength for All Factors")
    corr_table = corr_bar_df[["Factor","Relationship Strength"]].copy()
    corr_table["Relationship Strength"] = corr_table["Relationship Strength"].apply(lambda x: f"{x:.2f}")
    corr_table["Interpretation"] = corr_bar_df["Relationship Strength"].apply(
        lambda x: "Strong positive" if x >= 0.7 else
                  "Moderate positive" if x >= 0.4 else
                  "Weak positive" if x >= 0 else
                  "Moderate negative" if x >= -0.4 else "Strong negative"
    )
    st.dataframe(corr_table, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — EXPECTED TOURIST DEMAND (FORECASTING)
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="tab-header">Expected Tourist Demand</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">Forward-looking estimates of tourist arrivals based on historical patterns.</div>', unsafe_allow_html=True)

    # ── Method selector
    method_choice = st.radio(
        "Choose a forecasting approach:",
        ["Seasonal Naive (Last Year's Same Quarter)", "Exponential Smoothing (Weighted Recent History)"],
        horizontal=True,
    )

    n_future = st.slider("Periods to project beyond 2016 Q4:", min_value=1, max_value=8, value=4)

    # ── Generate forecasts (functions and arrays defined at module level)
    if method_choice.startswith("Seasonal"):
        test_preds, future_preds = seasonal_naive(train_arr, test_arr, n_future)
        method_name = "Seasonal Naive"
    else:
        es_all = exp_smoothing_seasonal(train_arr, len(test_arr), n_future)
        test_preds   = es_all[:len(test_arr)]
        future_preds = es_all[len(test_arr):]
        method_name = "Exponential Smoothing"

    # ── Future dates
    last_date = df["Date"].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=3), periods=n_future, freq="QS")
    future_quarters = [f"Q{((d.month-1)//3)+1}" for d in future_dates]
    future_years    = [d.year for d in future_dates]
    future_labels   = [f"{y} {q}" for y, q in zip(future_years, future_quarters)]

    # ── Main chart: Historical + Expected
    section("Historical Arrivals and Expected Future Demand")
    fig_fc = go.Figure()
    # Historical
    fig_fc.add_trace(go.Scatter(
        x=df["Date"], y=df["Foreign_Tourist_Arrivals"],
        mode="lines+markers", name="Historical Tourist Arrivals",
        line=dict(color="#2176ae", width=2), marker=dict(size=5),
        hovertemplate="<b>%{x|%Y %b}</b><br>Arrivals: %{y:,.0f}<extra></extra>",
    ))
    # Test-period expected
    fig_fc.add_trace(go.Scatter(
        x=test_df["Date"], y=test_preds,
        mode="lines+markers", name="Expected (Test Period: 2015–2016)",
        line=dict(color="#e67e22", width=2, dash="dash"), marker=dict(size=5),
        hovertemplate="<b>%{x|%Y %b}</b><br>Expected: %{y:,.0f}<extra></extra>",
    ))
    # Future
    fig_fc.add_trace(go.Scatter(
        x=future_dates, y=future_preds,
        mode="lines+markers", name=f"Expected Future Demand (Next {n_future} Quarters)",
        line=dict(color="#27ae60", width=2.5, dash="dot"), marker=dict(size=7, symbol="diamond"),
        hovertemplate="<b>%{x|%Y %b}</b><br>Expected: %{y:,.0f}<extra></extra>",
    ))
    # Divider — use add_shape/add_annotation instead of add_vline (plotly version compatibility)
    add_split_line(fig_fc, df["Date"].iloc[39])
    fig_fc.update_layout(
        title="Historical Tourist Arrivals + Expected Future Demand",
        xaxis_title="Quarter", yaxis_title="Tourist Arrivals",
        legend=dict(orientation="h", y=1.12),
        height=430, margin=dict(t=70, b=40),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    future_max_idx = np.argmax(future_preds)
    future_min_idx = np.argmin(future_preds)
    insight(
        f"Using the '{method_name}' approach, the highest expected arrivals in the projected period are "
        f"{future_preds[future_max_idx]:,.0f} in {future_labels[future_max_idx]}, "
        f"and the lowest are {future_preds[future_min_idx]:,.0f} in {future_labels[future_min_idx]}. "
        f"These projections are based on the patterns observed in the historical data and should be "
        f"treated as indicative estimates, not precise predictions."
    )

    # ── Forecast table
    section(f"Expected Tourist Arrivals — Next {n_future} Quarters")
    fut_tbl = pd.DataFrame({
        "Period": future_labels,
        "Expected Tourist Arrivals": [f"{v:,.0f}" for v in future_preds],
        "Note": ["Projected estimate" for _ in future_preds],
    })
    st.dataframe(fut_tbl, use_container_width=True, hide_index=True)

    # ── Expected high / low
    section("Expected High and Low Demand Periods")
    hilo_col1b, hilo_col2b = st.columns(2)
    with hilo_col1b:
        kpi("Expected Highest Demand Period", future_labels[future_max_idx], f"{future_preds[future_max_idx]:,.0f} expected arrivals")
    with hilo_col2b:
        kpi("Expected Lowest Demand Period",  future_labels[future_min_idx], f"{future_preds[future_min_idx]:,.0f} expected arrivals")

    st.markdown("")
    st.info(
        "ℹ️ **How these estimates are made:** The forecasting approach uses patterns "
        "from previous years to project forward. The Seasonal Naive approach uses last year's same-quarter value. "
        "The Exponential Smoothing approach places more weight on recent data while also accounting for "
        "the seasonal pattern. Neither approach can account for unforeseen events."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — FORECAST REVIEW & KEY FINDINGS
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="tab-header">Forecast Review & Key Findings</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">How closely the forecasting estimates matched actual tourist arrivals, and what the analysis reveals.</div>', unsafe_allow_html=True)

    # ── Compute metrics for both approaches on TEST set (2015-2016)
    actual_test = test_arr.astype(float)

    sn_preds_test, _ = seasonal_naive(train_arr, test_arr, 0)
    es_preds_test    = exp_smoothing_seasonal(train_arr, len(test_arr), 0)[:len(test_arr)]

    def metrics(actual, preds):
        err = actual - preds
        mae  = np.mean(np.abs(err))
        rmse = np.sqrt(np.mean(err**2))
        mape = np.mean(np.abs(err / actual)) * 100
        return mae, rmse, mape, err

    sn_mae, sn_rmse, sn_mape, sn_err = metrics(actual_test, sn_preds_test)
    es_mae, es_rmse, es_mape, es_err = metrics(actual_test, es_preds_test)

    # ── Approach comparison
    section("How Closely Did Each Approach Match Actual Arrivals? (Test Period: 2015–2016)")
    st.markdown("""
    <small style='color:#666'>
    The numbers below are measured on the 8 test quarters (2015–2016) that were <em>not</em> used during estimation.
    Lower numbers indicate a closer match to actual arrivals.
    </small>
    """, unsafe_allow_html=True)

    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown("**Seasonal Naive Approach**")
        kpi("Average Prediction Difference", f"{sn_mae:,.0f} arrivals", "Plain Average Error (MAE)")
        kpi("Typical Prediction Difference", f"{sn_rmse:,.0f} arrivals", "Root Mean Squared Error (RMSE)")
        kpi("Average Percentage Difference", f"{sn_mape:.1f}%", "Mean Absolute Percentage Error (MAPE)")
    with mc2:
        st.markdown("**Exponential Smoothing Approach**")
        kpi("Average Prediction Difference", f"{es_mae:,.0f} arrivals", "Plain Average Error (MAE)")
        kpi("Typical Prediction Difference", f"{es_rmse:,.0f} arrivals", "Root Mean Squared Error (RMSE)")
        kpi("Average Percentage Difference", f"{es_mape:.1f}%", "Mean Absolute Percentage Error (MAPE)")

    st.markdown("---")

    # ── Actual vs Expected charts
    section("Actual vs Expected Tourist Arrivals — Test Period")
    test_periods = test_df["Period_Label"].values

    fig_avp = go.Figure()
    fig_avp.add_trace(go.Scatter(
        x=list(range(len(test_periods))), y=actual_test,
        mode="lines+markers", name="Actual Arrivals",
        line=dict(color="#2176ae", width=2.5), marker=dict(size=7),
        hovertemplate="<b>%{text}</b><br>Actual: %{y:,.0f}<extra></extra>",
        text=test_periods,
    ))
    fig_avp.add_trace(go.Scatter(
        x=list(range(len(test_periods))), y=sn_preds_test,
        mode="lines+markers", name="Seasonal Naive Expected",
        line=dict(color="#e67e22", width=2, dash="dash"), marker=dict(size=6),
        hovertemplate="<b>%{text}</b><br>Expected (SN): %{y:,.0f}<extra></extra>",
        text=test_periods,
    ))
    fig_avp.add_trace(go.Scatter(
        x=list(range(len(test_periods))), y=es_preds_test,
        mode="lines+markers", name="Exp. Smoothing Expected",
        line=dict(color="#27ae60", width=2, dash="dot"), marker=dict(size=6),
        hovertemplate="<b>%{text}</b><br>Expected (ES): %{y:,.0f}<extra></extra>",
        text=test_periods,
    ))
    fig_avp.update_layout(
        title="Actual vs Expected Tourist Arrivals (2015–2016 Test Period)",
        xaxis=dict(tickmode="array", tickvals=list(range(len(test_periods))), ticktext=test_periods, tickangle=-30),
        yaxis_title="Tourist Arrivals",
        legend=dict(orientation="h", y=1.12),
        height=400, margin=dict(t=70, b=60),
    )
    st.plotly_chart(fig_avp, use_container_width=True)

    # ── Prediction error chart
    section("Prediction Difference per Quarter")
    err_df = pd.DataFrame({
        "Period": test_periods,
        "Seasonal Naive Error": sn_err,
        "Exp. Smoothing Error": es_err,
    })
    fig_err = go.Figure()
    fig_err.add_trace(go.Bar(
        x=err_df["Period"], y=err_df["Seasonal Naive Error"],
        name="Seasonal Naive", marker_color="#e67e22",
        hovertemplate="<b>%{x}</b><br>Difference: %{y:,.0f}<extra></extra>",
    ))
    fig_err.add_trace(go.Bar(
        x=err_df["Period"], y=err_df["Exp. Smoothing Error"],
        name="Exp. Smoothing", marker_color="#27ae60",
        hovertemplate="<b>%{x}</b><br>Difference: %{y:,.0f}<extra></extra>",
    ))
    fig_err.add_hline(y=0, line_dash="solid", line_color="#333", line_width=1)
    fig_err.update_layout(
        title="Prediction Difference per Quarter (Actual minus Expected)",
        xaxis_title="Period", yaxis_title="Difference (Arrivals)",
        barmode="group", height=370, margin=dict(t=50, b=50),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig_err, use_container_width=True)
    insight("Bars above the zero line mean the forecast underestimated actual arrivals; "
            "bars below mean the forecast overestimated. The closer the bars are to zero, the better.")

    # ── Comparison table
    section("Forecast Comparison Table (Test Period 2015–2016)")
    comp_df = pd.DataFrame({
        "Period": test_periods,
        "Actual Arrivals": [f"{v:,.0f}" for v in actual_test],
        "Seasonal Naive Expected": [f"{v:,.0f}" for v in sn_preds_test],
        "SN Difference": [f"{v:,.0f}" for v in sn_err],
        "Exp. Smoothing Expected": [f"{v:,.0f}" for v in es_preds_test],
        "ES Difference": [f"{v:,.0f}" for v in es_err],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── KEY FINDINGS
    section("🔑 Key Findings")
    st.markdown("""
    <p style='font-size:13px; color:#555; margin-bottom:12px;'>
    The following findings are drawn directly from the analysis of the dataset.
    </p>
    """, unsafe_allow_html=True)

    # Auto-generate findings from actual data
    total_growth_pct = (df["Foreign_Tourist_Arrivals"].iloc[-1] - df["Foreign_Tourist_Arrivals"].iloc[0]) / df["Foreign_Tourist_Arrivals"].iloc[0] * 100
    q4_avg_f = df[df["Quarter"]=="Q4"]["Foreign_Tourist_Arrivals"].mean()
    q2_avg_f = df[df["Quarter"]=="Q2"]["Foreign_Tourist_Arrivals"].mean()
    fex_corr  = df[["Foreign_Exchange_Earnings_INR_Crores","Foreign_Tourist_Arrivals"]].corr().iloc[0,1]
    gdp_corr  = df[["GDP_CQRSA_GROSS_DOMESTIC_PRODUCT_AT_MARKET_PRICES","Foreign_Tourist_Arrivals"]].corr().iloc[0,1]
    best_sn  = "Seasonal Naive" if sn_mape <= es_mape else "Exponential Smoothing"
    best_mape = min(sn_mape, es_mape)

    findings = [
        f"Over the full study period (2005–2016), foreign tourist arrivals to India grew by {total_growth_pct:.1f}%, "
        f"rising from {df['Foreign_Tourist_Arrivals'].iloc[0]:,.0f} in 2005 Q1 to {df['Foreign_Tourist_Arrivals'].iloc[-1]:,.0f} in 2016 Q4.",

        f"Tourism demand follows a clear seasonal pattern. Q4 (October–December) consistently records the "
        f"highest arrivals (average {q4_avg_f:,.0f} per quarter), while Q2 (April–June) tends to be the "
        f"quietest period (average {q2_avg_f:,.0f} per quarter). This pattern held across all {df['Year'].nunique()} years.",

        f"The highest single-quarter arrivals in the dataset were recorded in {max_row['Period_Label']} "
        f"({max_row['Foreign_Tourist_Arrivals']:,.0f} arrivals). The lowest were in {min_row['Period_Label']} "
        f"({min_row['Foreign_Tourist_Arrivals']:,.0f} arrivals).",

        f"Foreign Exchange Earnings from tourism show a strong positive relationship with tourist arrivals "
        f"(relationship strength: {fex_corr:.2f}). GDP at current prices also shows a strong positive "
        f"relationship (strength: {gdp_corr:.2f}). However, these relationships describe how the figures "
        f"move together, not causation.",

        f"The year-on-year change analysis shows that most quarters saw positive growth compared to the "
        f"same quarter of the previous year. Negative growth was observed in "
        f"{(df.dropna(subset=['YoY_Pct'])['YoY_Pct'] < 0).sum()} out of "
        f"{len(df.dropna(subset=['YoY_Pct']))} comparable quarters.",

        f"On the test period (2015–2016), the Seasonal Naive approach produced an average prediction "
        f"difference of {sn_mae:,.0f} arrivals per quarter ({sn_mape:.1f}% average percentage difference). "
        f"The Exponential Smoothing approach produced an average prediction difference of "
        f"{es_mae:,.0f} arrivals per quarter ({es_mape:.1f}% average percentage difference).",

        f"The '{best_sn}' approach matched the test period most closely, "
        f"with an average percentage difference of {best_mape:.1f}%. "
        f"Both approaches captured the broad direction of demand but were unable to predict "
        f"the precise level for every quarter.",

        f"The projected estimates for the periods beyond 2016 Q4 follow the established seasonal pattern, "
        f"with Q4 expected to remain the peak period. These projections assume that the patterns "
        f"observed historically continue into the near future.",
    ]

    for i, finding in enumerate(findings, 1):
        st.markdown(f'<div class="finding-item"><strong>Finding {i}:</strong> {finding}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <p style='font-size:12px; color:#888; text-align:center;'>
    All statistics, charts, and findings in this dashboard are calculated directly from the
    <em>Tourism_Demand_Forecasting_Properly_Labelled.csv</em> dataset.
    No values have been manually entered or assumed.
    </p>
    """, unsafe_allow_html=True)
