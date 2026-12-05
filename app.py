import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="UPI Sentinel",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------------------------
# THEME
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0B1220;
    color: #F1F5F9;
}

[data-testid="stHeader"] {
    background: #0B1220 !important;
}

[data-testid="stSidebar"] {
    background: #0E1929;
    border-right: 1px solid #26354A;
}

[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #F1F5F9 !important;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif;
    color: #F8FAFC !important;
}

[data-testid="stMetric"] {
    background: #111C2E;
    border: 1px solid #26354A;
    padding: 18px;
    border-radius: 10px;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}

.panel {
    background: #111C2E;
    border: 1px solid #26354A;
    border-radius: 10px;
    padding: 18px;
    margin-bottom: 15px;
}

.muted {
    color: #CBD5E1;
    font-size: 14px;
}

hr {
    border-color: #26354A;
}

.stButton button {
    border-radius: 7px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    comparison = pd.read_csv("outputs/comparison.csv")
    alerts = pd.read_csv("outputs/scored_alerts.csv")

    alerts["flagged"] = (
        alerts["flagged"].astype(str).str.lower() == "true"
    )

    alerts["is_fraud"] = pd.to_numeric(
        alerts["is_fraud"], errors="coerce"
    ).fillna(0)

    alerts["risk_score"] = pd.to_numeric(
        alerts["risk_score"], errors="coerce"
    ).fillna(0)

    alerts["amount"] = pd.to_numeric(
        alerts["amount"], errors="coerce"
    ).fillna(0)

    return comparison, alerts


try:
    comparison, df = load_data()
except Exception as e:
    st.error("Could not load the project data.")
    st.code(str(e))
    st.info(
        "Run python pipeline.py first. "
        "Make sure outputs/comparison.csv and "
        "outputs/scored_alerts.csv exist."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("# 🛡️ UPI SENTINEL")
    st.caption("INTELLIGENT FRAUD DETECTION NETWORK")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Detection Analytics",
            "Network Intelligence",
            "Investigation Centre"
        ]
    )

    st.divider()

    st.markdown("**SYSTEM STATUS**")
    st.markdown("🟢 Detection engine loaded")
    st.markdown("🟢 Behaviour profiling loaded")
    st.markdown("🟢 Network analysis loaded")

    st.divider()
    st.caption("UPI Sentinel | Hackathon Prototype")
    st.caption("Data: Simulated transactions")


# --------------------------------------------------
# COMMON HELPERS
# --------------------------------------------------

def page_header(title, subtitle):
    st.markdown(f"# {title}")
    st.markdown(
        f'<p class="muted">{subtitle}</p>',
        unsafe_allow_html=True
    )
    st.divider()


def style_chart(fig, title="", height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        title=dict(
            text=title,
            font=dict(color="#F8FAFC", size=16, family="Space Grotesk")
        ),
        paper_bgcolor="#111C2E",
        plot_bgcolor="#111C2E",
        font=dict(color="#F1F5F9", size=12, family="DM Sans"),
        margin=dict(l=25, r=25, t=55, b=30),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F1F5F9", size=12),
            title=dict(font=dict(color="#F8FAFC", size=12))
        ),
        xaxis=dict(
            gridcolor="#26354A",
            zerolinecolor="#26354A",
            tickfont=dict(color="#CBD5E1"),
            title_font=dict(color="#F1F5F9")
        ),
        yaxis=dict(
            gridcolor="#26354A",
            zerolinecolor="#26354A",
            tickfont=dict(color="#CBD5E1"),
            title_font=dict(color="#F1F5F9")
        )
    )
    return fig


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    page_header(
        "UPI Sentinel",
        "Context-aware financial fraud detection and risk intelligence"
    )

    total = len(df)
    flagged = int(df["flagged"].sum())
    fraud = int(df["is_fraud"].sum())
    false_alerts = int(
        ((df["flagged"]) & (df["is_fraud"] == 0)).sum()
    )
    fraud_caught = int(
        ((df["flagged"]) & (df["is_fraud"] == 1)).sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Transactions analysed", f"{total:,}")
    c2.metric("High-risk alerts", f"{flagged:,}")
    c3.metric("Fraud detected", f"{fraud_caught:,}")
    c4.metric("False alerts", f"{false_alerts:,}")

    st.markdown("### Detection performance")

    c1, c2 = st.columns(2)

    with c1:
        fig = go.Figure(data=[
            go.Pie(
                labels=["Fraud detected", "Fraud missed",
                        "False alerts", "Other transactions"],
                values=[
                    fraud_caught,
                    fraud - fraud_caught,
                    false_alerts,
                    max(0, total - fraud - false_alerts)
                ],
                hole=0.65,
                textfont=dict(color="#F8FAFC")
            )
        ])

        fig.update_traces(
            marker=dict(
                colors=["#F16C6C", "#7C3540",
                        "#F0B44D", "#26C6A3"]
            )
        )

        fig = style_chart(fig, title="Transaction composition")
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with c2:
        fig = px.histogram(
            df,
            x="risk_score",
            color="flagged",
            nbins=25,
            color_discrete_map={
                True: "#F16C6C",
                False: "#26C6A3"
            },
            labels={
                "risk_score": "Risk score",
                "flagged": "Flagged"
            }
        )

        fig = style_chart(fig, title="Risk score distribution")
        st.plotly_chart(fig, use_container_width=True, theme=None)

    st.markdown("### Model performance comparison")

    test_comparison = comparison[
        comparison["data"] == "test"
    ]

    fig = px.bar(
        test_comparison,
        x="system",
        y="false_alerts",
        color="system",
        text="false_alerts",
        labels={
            "system": "Detection system",
            "false_alerts": "False alerts"
        }
    )

    fig.update_traces(textfont=dict(color="#F8FAFC"))
    fig = style_chart(fig, title="False alerts on test data")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True, theme=None)

    st.caption(
        "Prototype evaluation on simulated data. "
        "Results are experimental and not representative of live banking systems."
    )


# --------------------------------------------------
# DETECTION ANALYTICS
# --------------------------------------------------

elif page == "Detection Analytics":

    page_header(
        "Detection Analytics",
        "Compare baseline detection with personalised and network-aware intelligence"
    )

    st.markdown("### Model comparison")

    metric = st.selectbox(
        "Select evaluation metric",
        [
            "precision",
            "recall",
            "f1",
            "false_alerts",
            "alerts",
            "fraud_caught"
        ]
    )

    test_data = comparison[
        comparison["data"] == "test"
    ]

    fig = px.bar(
        test_data,
        x="system",
        y=metric,
        color="system",
        text=metric,
        labels={
            "system": "Detection system",
            metric: metric.replace("_", " ").title()
        }
    )

    fig.update_traces(textfont=dict(color="#F8FAFC"))
    fig = style_chart(fig, title=f"{metric.replace('_', ' ').title()} by detection system", height=400)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True, theme=None)

    st.markdown("### Evaluation results")

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Generalisation check")

    seed_data = comparison[
        comparison["data"].isin(["test", "new seed 7"])
    ]

    fig = px.bar(
        seed_data,
        x="system",
        y="recall",
        color="data",
        barmode="group",
        labels={
            "system": "Detection system",
            "recall": "Recall",
            "data": "Evaluation dataset"
        }
    )

    fig = style_chart(fig, title="Recall across evaluation datasets", height=400)
    st.plotly_chart(fig, use_container_width=True, theme=None)

    st.info(
        "Thresholds were selected using validation data with an 80% "
        "recall target. Actual test recall varies. The displayed "
        "results are from simulated datasets."
    )


# --------------------------------------------------
# NETWORK INTELLIGENCE
# --------------------------------------------------

elif page == "Network Intelligence":

    page_header(
        "Network Intelligence",
        "Explore suspicious sender–receiver relationships and money movement patterns"
    )

    flagged_df = df[df["flagged"] == True].copy()

    if len(flagged_df) == 0:
        st.warning("No flagged transactions available.")
        st.stop()

    st.markdown("### Transaction network")

    max_nodes = min(100, len(flagged_df))

    n = st.slider(
        "Number of flagged transactions to visualise",
        min_value=10,
        max_value=max_nodes,
        value=min(40, max_nodes)
    )

    graph_data = flagged_df.head(n)

    G = nx.DiGraph()

    for _, row in graph_data.iterrows():
        sender = str(row["sender_id"])
        receiver = str(row["receiver_id"])

        G.add_edge(
            sender,
            receiver,
            amount=float(row["amount"])
        )

    if G.number_of_nodes() > 0:

        positions = nx.spring_layout(
            G,
            seed=42,
            k=0.8,
            iterations=50
        )

        edge_x = []
        edge_y = []

        for source, target in G.edges():
            x0, y0 = positions[source]
            x1, y1 = positions[target]

            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.2, color="#64748B"),
            hoverinfo="none"
        )

        node_x = []
        node_y = []
        node_text = []
        node_colors = []

        for node in G.nodes():
            x, y = positions[node]

            node_x.append(x)
            node_y.append(y)

            incoming = G.in_degree(node)
            outgoing = G.out_degree(node)

            node_text.append(
                f"Account: {node}<br>"
                f"Incoming connections: {incoming}<br>"
                f"Outgoing connections: {outgoing}"
            )

            if incoming >= 3:
                node_colors.append("#F16C6C")
            elif outgoing >= 2:
                node_colors.append("#F0B44D")
            else:
                node_colors.append("#26C6A3")

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(
                size=13,
                color=node_colors,
                line=dict(width=1, color="#F8FAFC")
            )
        )

        fig = go.Figure(
            data=[edge_trace, node_trace]
        )

        fig.update_layout(
            template="plotly_dark",
            title=dict(
                text="Directed transaction network",
                font=dict(color="#F8FAFC", size=16)
            ),
            showlegend=False,
            height=600,
            paper_bgcolor="#111C2E",
            plot_bgcolor="#111C2E",
            font=dict(color="#F8FAFC"),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=10, r=10, t=55, b=10)
        )

        st.plotly_chart(fig, use_container_width=True, theme=None)

        st.markdown("""
        **Network interpretation**

- Red: accounts with multiple incoming connections.
- Amber: accounts with multiple outgoing connections.
- Teal: other accounts in the displayed network.
- Arrows represent the direction of money movement.
        """)

    st.markdown("### Receiver behaviour")

    receiver_summary = (
        flagged_df.groupby("receiver_id")
        .agg(
            transactions=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            average_risk=("risk_score", "mean")
        )
        .reset_index()
        .sort_values("transactions", ascending=False)
        .head(10)
    )

    st.dataframe(
        receiver_summary,
        use_container_width=True,
        hide_index=True
    )

    if "pass_through_ratio" in df.columns:

        fig = px.scatter(
            flagged_df,
            x="receiver_forward_ratio",
            y="pass_through_ratio",
            size="amount",
            color="risk_score",
            hover_data=["sender_id", "receiver_id"],
            color_continuous_scale="Turbo",
            labels={
                "receiver_forward_ratio": "Receiver forward ratio",
                "pass_through_ratio": "Sender pass-through ratio",
                "risk_score": "Risk score"
            }
        )

        fig = style_chart(fig, title="Money forwarding behaviour")
        st.plotly_chart(fig, use_container_width=True, theme=None)


# --------------------------------------------------
# INVESTIGATION CENTRE
# --------------------------------------------------

elif page == "Investigation Centre":

    page_header(
        "Investigation Centre",
        "Inspect individual transactions, risk scores and model explanations"
    )

    st.markdown("### Search transactions")

    search = st.text_input(
        "Search by transaction ID, sender or receiver",
        placeholder="Enter transaction ID or account..."
    )

    filtered = df.copy()

    if search:
        mask = (
            filtered["transaction_id"].astype(str).str.contains(
                search, case=False, na=False
            )
            |
            filtered["sender_id"].astype(str).str.contains(
                search, case=False, na=False
            )
            |
            filtered["receiver_id"].astype(str).str.contains(
                search, case=False, na=False
            )
        )

        filtered = filtered[mask]

    col1, col2 = st.columns(2)

    with col1:
        scenario_options = ["All"] + sorted(
            filtered["scenario"].dropna().astype(str).unique().tolist()
        )

        scenario = st.selectbox(
            "Scenario",
            scenario_options
        )

    with col2:
        status = st.selectbox(
            "Transaction status",
            ["All", "Flagged", "Not flagged"]
        )

    if scenario != "All":
        filtered = filtered[
            filtered["scenario"].astype(str) == scenario
        ]

    if status == "Flagged":
        filtered = filtered[filtered["flagged"] == True]
    elif status == "Not flagged":
        filtered = filtered[filtered["flagged"] == False]

    min_risk = st.slider(
        "Minimum risk score",
        0,
        100,
        0
    )

    filtered = filtered[
        filtered["risk_score"] >= min_risk
    ]

    st.caption(f"{len(filtered):,} matching transactions")

    display_columns = [
        "transaction_id",
        "sender_id",
        "receiver_id",
        "amount",
        "risk_score",
        "flagged",
        "is_fraud"
    ]

    st.dataframe(
        filtered[display_columns].head(200),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Transaction investigation")

    if len(filtered) > 0:

        selected_id = st.selectbox(
            "Select a transaction",
            filtered["transaction_id"].astype(str).tolist()
        )

        selected = filtered[
            filtered["transaction_id"].astype(str) == selected_id
        ].iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Risk score",
            f"{selected['risk_score']:.2f}/100"
        )

        b.metric(
            "Transaction amount",
            f"₹{selected['amount']:,.2f}"
        )

        c.metric(
            "Detection status",
            "FLAGGED" if selected["flagged"] else "NOT FLAGGED"
        )

        st.markdown("#### Transaction details")

        details = {
            "Transaction ID": selected["transaction_id"],
            "Sender": selected["sender_id"],
            "Receiver": selected["receiver_id"],
            "Scenario": selected["scenario"],
            "Fraud label": selected["is_fraud"],
            "Historical transactions": selected["history_count"],
            "Personal z-score": selected["personal_zscore"],
            "Adaptive threshold": selected["adaptive_threshold"],
            "Receiver unique senders": selected["receiver_unique_senders"],
            "Pass-through ratio": selected["pass_through_ratio"]
        }

        st.json(details)

        st.markdown("#### Model explanation")

        if selected["flagged"]:
            st.error(
                str(selected["reason"])
            )
        else:
            st.success(
                "This transaction was not flagged by the detection system."
            )

    else:
        st.warning("No transactions match your filters.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "UPI Sentinel | Experimental hackathon prototype | "
    "All displayed transaction data is simulated."
)