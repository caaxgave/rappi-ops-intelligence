"""Streamlit entry point for Rappi Ops Intelligence."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

import pandas as pd
from src.bot.agent import OpsAgent
from src.bot.prompts import WELCOME_MESSAGE
from src.insights.analyzer import compute_metrics, detect_anomalies
from src.insights.reporter import generate_executive_report
from src.utils.data_loader import load_all_raw_csvs, preprocess_dataframe

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="Rappi Ops Intelligence",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _get_agent() -> OpsAgent:
    """Return (or create) the singleton OpsAgent stored in session state."""
    if "agent" not in st.session_state:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            st.error(
                "⚠️ **OPENAI_API_KEY** not set. "
                "Add it to your `.env` file or as an environment variable and restart the app."
            )
            st.stop()
        st.session_state.agent = OpsAgent(api_key=api_key)
    return st.session_state.agent  # type: ignore[return-value]


def _get_chat_history() -> list[dict[str, str]]:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": WELCOME_MESSAGE}
        ]
    return st.session_state.chat_history  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Sidebar — data explorer
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    with st.sidebar:
        st.title("🗂️ Data Explorer")
        st.markdown("---")

        datasets = {}
        try:
            raw = load_all_raw_csvs()
            datasets = {k: preprocess_dataframe(v) for k, v in raw.items()}
        except Exception as exc:
            st.warning(f"Could not load datasets: {exc}")

        if datasets:
            dataset_name = st.selectbox("Select dataset", list(datasets.keys()))
            df = datasets[dataset_name]

            st.metric("Rows", f"{len(df):,}")
            st.metric("Columns", len(df.columns))

            with st.expander("Preview (first 5 rows)"):
                st.dataframe(df.head(), use_container_width=True)

            with st.expander("KPI Metrics"):
                metrics = compute_metrics(df)
                if metrics:
                    metrics_df = pd.DataFrame(metrics).T.round(2)
                    st.dataframe(metrics_df, use_container_width=True)
                else:
                    st.info("No numeric columns found.")

            with st.expander("Anomaly Detection"):
                anomalies = detect_anomalies(df)
                if anomalies:
                    for col, items in anomalies.items():
                        st.warning(f"**{col}**: {len(items)} anomalous value(s)")
                else:
                    st.success("No anomalies detected.")

            st.markdown("---")
            if st.button("📄 Generate Report"):
                report = generate_executive_report(df, dataset_name=dataset_name)
                st.download_button(
                    label="⬇️ Download report (.md)",
                    data=report,
                    file_name=f"report_{dataset_name}.md",
                    mime="text/markdown",
                )
                with st.expander("Report preview"):
                    st.markdown(report)
        else:
            st.info(
                "No CSV files found in `data/raw/`.\n\n"
                "Upload your operational CSV files there and restart the app."
            )

        st.markdown("---")
        if st.button("🗑️ Clear chat"):
            st.session_state.pop("chat_history", None)
            if "agent" in st.session_state:
                st.session_state.agent.reset()
            st.rerun()


# ---------------------------------------------------------------------------
# Main chat interface
# ---------------------------------------------------------------------------

def render_chat() -> None:
    st.title("🚀 Rappi Ops Intelligence")
    st.markdown(
        "Chat with your operations data using natural language. "
        "Upload CSVs to `data/raw/` and explore metrics, anomalies, and reports."
    )
    st.markdown("---")

    history = _get_chat_history()

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about your operations data…")
    if user_input:
        history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        agent = _get_agent()
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    reply = agent.chat(user_input)
                except Exception as exc:
                    reply = f"❌ An error occurred: {exc}"
            st.markdown(reply)
        history.append({"role": "assistant", "content": reply})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
