
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_style import apply_custom_theme, render_hero, style_plotly

st.set_page_config(
    page_title="Startup Analytics",
    page_icon="📊",
    layout="wide"
)

apply_custom_theme()
render_hero(
    badge="Market Intelligence • Historical Crunchbase (~2015)",
    title="📊 Startup Analytics Dashboard",
    subtitle="Explore historical startup survival, funding distributions, geographic hubs, and top industry verticals.",
)

# ===========================
# Load Data
# ===========================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "big_startup_secsees_dataset.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["funding_total_usd"] = pd.to_numeric(
        df["funding_total_usd"], errors="coerce"
    )

    df["status"] = df["status"].str.strip().str.lower()

    df["country_code"] = (
        df["country_code"].str.strip().str.upper()
    )

    df["founded_at"] = pd.to_datetime(
        df["founded_at"],
        format="mixed",
        errors="coerce"
    )

    df["founded_year"] = df["founded_at"].dt.year

    return df

df = load_data()

# ===========================
# Sidebar Filters
# ===========================

st.sidebar.header("Dashboard Filters")

statuses = st.sidebar.multiselect(
    "Startup Status",
    options=sorted(df["status"].dropna().unique()),
    default=sorted(df["status"].dropna().unique())
)

countries = st.sidebar.multiselect(
    "Country",
    options=sorted(df["country_code"].dropna().unique())
)

year_range = st.sidebar.slider(
    "Founded Year Range",
    min_value=1990,
    max_value=2015,
    value=(1990, 2015)
)
include_missing_year = st.sidebar.checkbox("Include startups with missing founded year", value=True)

filtered_df = df[df["status"].isin(statuses)].copy()

if countries:
    filtered_df = filtered_df[
        filtered_df["country_code"].isin(countries)
    ]

year_mask = filtered_df["founded_year"].between(year_range[0], year_range[1])
if include_missing_year:
    year_mask = year_mask | filtered_df["founded_year"].isna()
filtered_df = filtered_df[year_mask]

if filtered_df.empty:
    st.warning("No startups match the selected filters.")
    st.stop()

# ===========================
# KPI Cards
# ===========================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Startups",
    f"{len(filtered_df):,}"
)

c2.metric(
    "Total Reported Funding",
    f"${filtered_df['funding_total_usd'].sum():,.0f}"
)

c3.metric(
    "Median Funding",
    f"${filtered_df['funding_total_usd'].median():,.0f}"
)

c4.metric(
    "Closed Startups",
    f"{filtered_df['status'].eq('closed').mean():.1%}"
)

st.divider()

# ===========================
# Status Distribution
# ===========================

col1, col2 = st.columns(2)

with col1:
    status_counts = (
        filtered_df["status"]
        .value_counts()
        .reset_index()
    )

    status_counts.columns = ["Status", "Count"]

    fig = px.pie(
        status_counts,
        names="Status",
        values="Count",
        hole=0.45,
        title="Startup Status Distribution",
        color="Status",
        color_discrete_map={
            "operating": "#22C55E",
            "closed": "#EF4444",
            "acquired": "#3B82F6",
            "ipo": "#A855F7"
        }
    )

    style_plotly(fig)
    st.plotly_chart(fig, use_container_width=True)

# ===========================
# Top Countries
# ===========================

with col2:
    country_counts = (
        filtered_df["country_code"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    country_counts.columns = ["Country", "Startups"]

    fig = px.bar(
        country_counts,
        x="Startups",
        y="Country",
        orientation="h",
        title="Top 10 Countries by Startups",
        color="Startups",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    style_plotly(fig)
    st.plotly_chart(fig, use_container_width=True)

# ===========================
# Funding Analysis
# ===========================

col3, col4 = st.columns(2)

with col3:
    funding = filtered_df[
        filtered_df["funding_total_usd"] > 0
    ]

    fig = px.box(
        funding,
        x="status",
        y="funding_total_usd",
        color="status",
        log_y=True,
        title="Funding Distribution by Status"
    )

    style_plotly(fig)
    st.plotly_chart(fig, use_container_width=True)

with col4:
    funding_status = (
        filtered_df.groupby("status")["funding_total_usd"]
        .median()
        .reset_index()
    )

    fig = px.bar(
        funding_status,
        x="status",
        y="funding_total_usd",
        color="status",
        title="Median Funding by Startup Status"
    )

    style_plotly(fig)
    st.plotly_chart(fig, use_container_width=True)

# ===========================
# Founding Year
# ===========================

year_df = filtered_df[
    filtered_df["founded_year"].between(1990, 2015)
]

year_counts = (
    year_df.groupby(["founded_year", "status"])
    .size()
    .reset_index(name="Startups")
)

fig = px.line(
    year_counts,
    x="founded_year",
    y="Startups",
    color="status",
    markers=True,
    title="Startups by Founding Year (1990–2015)"
)

style_plotly(fig)
st.plotly_chart(fig, use_container_width=True)

# ===========================
# Top Categories
# ===========================

categories = (
    filtered_df["category_list"]
    .dropna()
    .str.lower()
    .str.split("|")
    .explode()
    .str.strip()
)

categories = categories[
    ~categories.isin(["", "unknown"])
]

top_categories = (
    categories.value_counts()
    .head(15)
    .reset_index()
)

top_categories.columns = ["Category", "Count"]

fig = px.bar(
    top_categories,
    x="Count",
    y="Category",
    orientation="h",
    title="Top 15 Market Categories",
    color="Count",
    color_continuous_scale="Teal"
)

fig.update_layout(
    yaxis={"categoryorder": "total ascending"}
)

style_plotly(fig)
st.plotly_chart(fig, use_container_width=True)

# ===========================
# Raw Data Preview
# ===========================

with st.expander("View Dataset"):
    st.dataframe(
        filtered_df.head(100),
        use_container_width=True
    )

st.caption(
    "Source: Historical startup dataset, approximately 2015."
)

st.info(
    "**Key Analytical Takeaways:** "
    "Most historical startups in the dataset are labeled `operating` (~79%), creating significant class imbalance. "
    "Acquired and IPO startups consistently show higher median funding and multiple funding rounds compared to closed startups."
)
