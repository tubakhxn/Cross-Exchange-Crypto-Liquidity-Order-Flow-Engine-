import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

# =============================
# CONFIG & THEME
# =============================
st.set_page_config(
    page_title="Cross-Exchange Crypto Liquidity & Order Flow Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    body {background-color: #10151c;}
    .stApp {background-color: #10151c;}
    .block-container {padding-top: 2rem;}
    h1, h2, h3, h4, h5, h6 {color: #00ffe7; text-shadow: 0 0 10px #00ffe7;}
    .metric {color: #00ffe7;}
    .stSidebar {background-color: #181f2a;}
    .st-dx {color: #00ffe7;}
    </style>
    """,
    unsafe_allow_html=True
)

# =============================
# DATA PIPELINE
# =============================
def generate_synthetic_order_book(num_snapshots=50, num_levels=40, price_start=20000, price_step=5):
    """Generate synthetic order book snapshots."""
    times = [datetime.now() + timedelta(seconds=i*10) for i in range(num_snapshots)]
    prices = np.arange(price_start, price_start + num_levels * price_step, price_step)
    data = []
    for t in times:
        bid_depth = np.abs(np.random.normal(loc=100, scale=40, size=num_levels))
        ask_depth = np.abs(np.random.normal(loc=100, scale=40, size=num_levels))
        # Add some structure for liquidity gaps
        gap_idx = np.random.choice(num_levels, size=np.random.randint(1, 4), replace=False)
        ask_depth[gap_idx] *= np.random.uniform(0.1, 0.3, size=gap_idx.shape)
        bid_depth[gap_idx] *= np.random.uniform(0.1, 0.3, size=gap_idx.shape)
        for i, p in enumerate(prices):
            data.append({
                "time": t,
                "price": p,
                "bid_depth": bid_depth[i],
                "ask_depth": ask_depth[i]
            })
    df = pd.DataFrame(data)
    return df

def load_order_book_csv(uploaded_file):
    df = pd.read_csv(uploaded_file, parse_dates=["time"])
    return df

# =============================
# SIDEBAR UI
# =============================
st.sidebar.title("Liquidity Controls")
data_mode = st.sidebar.radio("Data Source", ["Synthetic", "CSV Upload"])
liquidity_type = st.sidebar.selectbox("Liquidity Type", ["Bid", "Ask", "Imbalance"])
price_depth_range = st.sidebar.slider("Price Depth Range", 1, 40, (5, 35))
time_resolution = st.sidebar.selectbox("Time Resolution", ["10s", "30s", "1m", "5m"])

# =============================
# DATA INGESTION
# =============================
if data_mode == "Synthetic":
    df = generate_synthetic_order_book()
else:
    uploaded_file = st.sidebar.file_uploader("Upload Order Book CSV", type=["csv"])
    if uploaded_file:
        df = load_order_book_csv(uploaded_file)
    else:
        st.warning("Please upload a CSV file.")
        st.stop()

# Filter by price depth range
prices = np.sort(df["price"].unique())
price_mask = (prices >= prices[price_depth_range[0]]) & (prices <= prices[price_depth_range[1]])
selected_prices = prices[price_mask]
df = df[df["price"].isin(selected_prices)]

# =============================
# TIME RESOLUTION
# =============================
time_map = {"10s": 10, "30s": 30, "1m": 60, "5m": 300}
df["time_bin"] = (df["time"].astype(np.int64) // (time_map[time_resolution]*1e9)).astype(int)

# =============================
# CORE ANALYSIS
# =============================
def compute_metrics(df):
    # Aggregate bid/ask by price/time
    grouped = df.groupby(["time_bin", "price"]).agg({
        "bid_depth": "sum",
        "ask_depth": "sum"
    }).reset_index()
    # Imbalance
    grouped["imbalance"] = grouped["bid_depth"] - grouped["ask_depth"]
    # Liquidity concentration
    grouped["liquidity_concentration"] = np.abs(grouped["imbalance"]) / (grouped["bid_depth"] + grouped["ask_depth"] + 1e-6)
    return grouped

metrics_df = compute_metrics(df)

# =============================
# METRIC PANELS
# =============================
st.title("Cross-Exchange Crypto Liquidity & Order Flow Engine")
st.markdown("""
#### Market Depth Metrics
""")
col1, col2, col3, col4 = st.columns(4)
latest = metrics_df[metrics_df["time_bin"] == metrics_df["time_bin"].max()]
col1.metric("Total Bid Liquidity", f"{latest['bid_depth'].sum():,.2f}")
col2.metric("Total Ask Liquidity", f"{latest['ask_depth'].sum():,.2f}")
col3.metric("Imbalance", f"{latest['imbalance'].sum():,.2f}")
col4.metric("Liquidity Concentration", f"{latest['liquidity_concentration'].mean():.2%}")

# =============================
# 3D LIQUIDITY DEPTH SURFACE
# =============================
def plot_liquidity_surface(metrics_df, liquidity_type):
    # Map sidebar selection to correct DataFrame column
    col_map = {"Bid": "bid_depth", "Ask": "ask_depth", "Imbalance": "imbalance"}
    col_name = col_map.get(liquidity_type, "bid_depth")
    pivot = metrics_df.pivot(index="price", columns="time_bin", values=col_name)
    X, Y = np.meshgrid(pivot.columns, pivot.index)
    Z = pivot.values
    surface = go.Surface(
        x=X, y=Y, z=Z,
        colorscale=[[0, '#0ff'], [0.5, '#00ffe7'], [1, '#ff00ea']],
        showscale=True,
        opacity=0.95,
        lighting=dict(ambient=0.7, diffuse=0.8, specular=0.5, roughness=0.9, fresnel=0.2),
        contours={"z": {"show": True, "color": "#00ffe7"}},
    )
    layout = go.Layout(
        title=f"3D Liquidity Depth Surface ({liquidity_type})",
        autosize=True,
        width=1200,
        height=700,
        paper_bgcolor="#10151c",
        plot_bgcolor="#10151c",
        font=dict(color="#00ffe7", size=16),
        scene=dict(
            xaxis=dict(title="Time Bin", backgroundcolor="#181f2a", color="#00ffe7"),
            yaxis=dict(title="Price", backgroundcolor="#181f2a", color="#00ffe7"),
            zaxis=dict(title="Liquidity Volume", backgroundcolor="#181f2a", color="#00ffe7"),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
            aspectmode="manual", aspectratio=dict(x=2, y=1, z=0.7)
        ),
    )
    fig = go.Figure(data=[surface], layout=layout)
    fig.update_traces(
        hovertemplate="Time: %{x}<br>Price: %{y}<br>Liquidity: %{z:.2f}",
        showscale=True
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=60, b=0),
        updatemenus=[{
            "buttons": [
                {
                    "args": [None, {"frame": {"duration": 50, "redraw": True}, "fromcurrent": True}],
                    "label": "Animate",
                    "method": "animate"
                }
            ],
            "direction": "left",
            "pad": {"r": 10, "t": 10},
            "showactive": True,
            "type": "buttons",
            "x": 0.1,
            "xanchor": "left",
            "y": 1.1,
            "yanchor": "top"
        }]
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================
# 3D LIQUIDITY SCATTER CLOUD
# =============================
def plot_liquidity_scatter(metrics_df):
    scatter_df = metrics_df.copy()
    scatter_df["side"] = np.where(scatter_df["imbalance"] > 0, "Bid", "Ask")
    colors = {"Bid": "#00ffe7", "Ask": "#ff00ea"}
    fig = go.Figure()
    for side in ["Bid", "Ask"]:
        sub = scatter_df[scatter_df["side"] == side]
        fig.add_trace(go.Scatter3d(
            x=sub["time_bin"],
            y=sub["price"],
            z=sub["bid_depth"] if side == "Bid" else sub["ask_depth"],
            mode="markers",
            marker=dict(
                size=6,
                color=colors[side],
                opacity=0.85,
                line=dict(width=0.5, color="#10151c"),
                symbol="circle"
            ),
            name=side
        ))
    fig.update_layout(
        title="3D Liquidity Scatter Cloud",
        autosize=True,
        width=1200,
        height=700,
        paper_bgcolor="#10151c",
        plot_bgcolor="#10151c",
        font=dict(color="#00ffe7", size=16),
        scene=dict(
            xaxis=dict(title="Time Bin", backgroundcolor="#181f2a", color="#00ffe7"),
            yaxis=dict(title="Price", backgroundcolor="#181f2a", color="#00ffe7"),
            zaxis=dict(title="Liquidity Volume", backgroundcolor="#181f2a", color="#00ffe7"),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
            aspectmode="manual", aspectratio=dict(x=2, y=1, z=0.7)
        ),
        margin=dict(l=0, r=0, t=60, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================
# IMBALANCE HEATMAP
# =============================
def plot_imbalance_heatmap(metrics_df):
    pivot = metrics_df.pivot(index="price", columns="time_bin", values="imbalance")
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            colorscale=[
                [0, '#ff00ea'],
                [0.5, '#181f2a'],
                [1, '#00ffe7']
            ],
            colorbar=dict(title="Imbalance", tickvals=[pivot.values.min(), 0, pivot.values.max()], ticktext=["Ask", "Neutral", "Bid"]),
            zmin=-np.max(np.abs(pivot.values)),
            zmax=np.max(np.abs(pivot.values)),
        )
    )
    fig.update_layout(
        title="Order Book Imbalance Heatmap",
        autosize=True,
        width=1200,
        height=700,
        paper_bgcolor="#10151c",
        plot_bgcolor="#10151c",
        font=dict(color="#00ffe7", size=16),
        xaxis=dict(title="Time Bin", color="#00ffe7"),
        yaxis=dict(title="Price", color="#00ffe7"),
        margin=dict(l=0, r=0, t=60, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================
# MAIN VISUALIZATION
# =============================
st.markdown("""
---
""")

st.header("Liquidity Visualization")

plot_liquidity_surface(metrics_df, liquidity_type)
plot_liquidity_scatter(metrics_df)
plot_imbalance_heatmap(metrics_df)

st.markdown("""
---
""")

st.caption("Powered by Streamlit & Plotly | Neon Market Microstructure Theme | Advanced Crypto Liquidity Analytics")
