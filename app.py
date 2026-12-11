import datetime
import os

import plotly.express as px
import streamlit as st

from src.copilot import ask_llm_copilot, classify_failure_risk, generate_rule_based_advice
from src.explain import explain_startup
from src.predict import load_model
from src.ui_style import apply_custom_theme, render_hero, style_plotly

st.set_page_config(
    page_title="AI Startup Co-Pilot & Failure Predictor",
    page_icon="🚀",
    layout="wide",
)

apply_custom_theme()
render_hero(
    badge="DEPI Graduation Project • AI & Data Science",
    title="🚀 AI Startup Co-Pilot & Failure Predictor",
    subtitle="Predict startup outcome indicators with Tuned LightGBM, inspect exact TreeSHAP feature drivers, and get actionable AI Co-Pilot guidance.",
)


@st.cache_resource
def get_model():
    return load_model()


try:
    bundle = get_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


def _clean_text(value: str) -> str | None:
    stripped = (value or "").strip()
    return stripped if stripped else None


# ===========================
# Sidebar: Optional LLM Co-Pilot Config
# ===========================
with st.sidebar:
    st.header("🤖 AI Co-Pilot Settings")
    st.caption(
        "The built-in Co-Pilot works offline. Optionally configure Gemini or OpenAI for open-ended Q&A."
    )
    llm_provider = st.selectbox("LLM Provider (Optional)", ["Built-in (Offline)", "Gemini", "OpenAI"])
    default_key = ""
    if llm_provider == "Gemini":
        default_key = os.getenv("GEMINI_API_KEY", "")
        if not default_key and hasattr(st, "secrets"):
            try:
                default_key = st.secrets.get("GEMINI_API_KEY", "")
            except Exception:
                default_key = ""
    elif llm_provider == "OpenAI":
        default_key = os.getenv("OPENAI_API_KEY", "")
        if not default_key and hasattr(st, "secrets"):
            try:
                default_key = st.secrets.get("OPENAI_API_KEY", "")
            except Exception:
                default_key = ""

    api_key = ""
    if llm_provider != "Built-in (Offline)":
        api_key = st.text_input(f"{llm_provider} API Key", value=default_key, type="password")

    st.divider()
    st.info(
        "**Model Architecture**\n"
        "- Classifier: Tuned LightGBM (`sqrt-balanced`)\n"
        "- Explainability: Native TreeSHAP (`pred_contrib`)\n"
        "- Test Macro ROC-AUC: `0.845`\n"
        "- Dataset: Crunchbase (~2015 snapshot)"
    )


# ===========================
# Startup Input Form
# ===========================
with st.form("startup_form"):
    st.markdown('<div class="section-header">1. Startup Profile</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        category = st.text_input("Market Categories (`|` separated)", "Software|Mobile")
        funding = st.number_input("Total Funding (USD)", min_value=0.0, value=2_500_000.0, step=50_000.0)
        funding_unknown = st.checkbox("Funding amount unknown", value=False)
        rounds = st.number_input("Funding Rounds", min_value=0, value=2, step=1)

    with col2:
        country = st.text_input("Country Code (3-letter, e.g. USA, GBR, EGY)", "USA")
        state = st.text_input("State Code (optional)", "CA")
        region = st.text_input("Region (optional)", "SF Bay Area")
        city = st.text_input("City (optional)", "San Francisco")

    with col3:
        founded = st.date_input("Founded Date", value=datetime.date(2012, 3, 1))
        first = st.date_input("First Funding Date", value=datetime.date(2013, 1, 15))
        last = st.date_input("Last Funding Date", value=datetime.date(2014, 6, 30))
        dates_unknown = st.checkbox("Dates unknown / skip date inputs", value=False)

    submitted = st.form_submit_button("🔍 Analyze & Predict Startup Risk", type="primary", use_container_width=True)

if submitted:
    if not dates_unknown and not (founded <= first <= last):
        st.error("Dates must follow chronological order: Founded <= First Funding <= Last Funding.")
    else:
        raw_inputs = {
            "category_list": _clean_text(category),
            "funding_total_usd": None if funding_unknown else float(funding),
            "funding_rounds": int(rounds),
            "country_code": _clean_text(country),
            "state_code": _clean_text(state),
            "region": _clean_text(region),
            "city": _clean_text(city),
            "founded_at": None if dates_unknown else str(founded),
            "first_funding_at": None if dates_unknown else str(first),
            "last_funding_at": None if dates_unknown else str(last),
        }
        try:
            explanation = explain_startup(bundle, **raw_inputs)
            st.session_state["last_inputs"] = raw_inputs
            st.session_state["last_explanation"] = explanation
            st.session_state.pop("last_llm_answer", None)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ===========================
# Results, TreeSHAP & AI Co-Pilot
# ===========================
if "last_explanation" in st.session_state:
    explanation = st.session_state["last_explanation"]
    raw_inputs = st.session_state["last_inputs"]
    probs = explanation["probabilities"]
    predicted = max(probs, key=probs.get)
    closed_score = probs.get("closed", 0.0)
    risk_tier, risk_emoji = classify_failure_risk(closed_score)

    st.divider()
    st.markdown('<div class="section-header">2. Outcome Prediction & Risk Indicators</div>', unsafe_allow_html=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Predicted Status", predicted.upper())
    m2.metric("Failure Risk (`closed`)", f"{closed_score:.1%}", delta=f"{risk_emoji} {risk_tier}", delta_color="off")
    m3.metric("Operating", f"{probs.get('operating', 0.0):.1%}")
    m4.metric("Acquired", f"{probs.get('acquired', 0.0):.1%}")
    m5.metric("IPO", f"{probs.get('ipo', 0.0):.1%}")

    prob_df = [{"Status": k.upper() if k == "ipo" else k.title(), "Indicator Score": v} for k, v in probs.items()]
    color_map = {
        "Operating": "#22C55E",
        "Closed": "#EF4444",
        "Acquired": "#3B82F6",
        "IPO": "#A855F7",
    }
    fig_prob = px.bar(
        prob_df,
        x="Status",
        y="Indicator Score",
        color="Status",
        color_discrete_map=color_map,
        text_auto=".1%",
        title="Model Outcome Indicator Scores",
    )
    fig_prob.update_layout(yaxis_range=[0, 1], showlegend=False)
    style_plotly(fig_prob)
    st.plotly_chart(fig_prob, use_container_width=True)

    st.caption(
        "⚠️ Model scores are uncalibrated risk indicators based on historical Crunchbase (~2015) patterns, "
        "not guaranteed probabilities of future startup outcomes."
    )

    # ===========================
    # TreeSHAP Explainability
    # ===========================
    st.divider()
    st.markdown('<div class="section-header">3. TreeSHAP Explainability (Local Feature Drivers)</div>', unsafe_allow_html=True)

    class_options = list(probs.keys())
    default_idx = class_options.index("closed") if "closed" in class_options else 0
    explain_class = st.selectbox(
        "Select outcome class to explain with TreeSHAP:",
        options=class_options,
        index=default_idx,
        format_func=lambda c: f"{c.upper()} ({probs[c]:.1%})" + (" — Predicted" if c == predicted else ""),
    )

    shap_df = explanation["shap_by_class"][explain_class].head(12).copy()
    shap_df["Direction"] = shap_df["shap_value"].apply(
        lambda v: f"Increases {explain_class} likelihood" if v >= 0 else f"Decreases {explain_class} likelihood"
    )
    shap_plot_df = shap_df.iloc[::-1]

    fig_shap = px.bar(
        shap_plot_df,
        x="shap_value",
        y="label",
        orientation="h",
        color="Direction",
        color_discrete_map={
            f"Increases {explain_class} likelihood": "#EF4444" if explain_class == "closed" else "#22C55E",
            f"Decreases {explain_class} likelihood": "#22C55E" if explain_class == "closed" else "#EF4444",
        },
        title=f"Top 12 TreeSHAP Contributions for '{explain_class.upper()}' (log-odds)",
        labels={"shap_value": "SHAP Contribution (log-odds)", "label": "Feature"},
    )
    fig_shap.add_vline(x=0, line_dash="dash", line_color="#94A3B8")
    style_plotly(fig_shap)
    st.plotly_chart(fig_shap, use_container_width=True)

    with st.expander("Inspect Detailed TreeSHAP Values"):
        st.dataframe(
            shap_df[["label", "value", "shap_value"]].rename(
                columns={"label": "Feature", "value": "Transformed Value", "shap_value": "SHAP (log-odds)"}
            ),
            hide_index=True,
            use_container_width=True,
        )

    # ===========================
    # AI Co-Pilot Advisor
    # ===========================
    st.divider()
    st.markdown('<div class="section-header">4. 🤖 AI Startup Co-Pilot Advisor</div>', unsafe_allow_html=True)

    advice = generate_rule_based_advice(raw_inputs, explanation)
    risk_css_class = "risk-high" if "High" in advice["risk_tier"] else ("risk-moderate" if "Moderate" in advice["risk_tier"] else "risk-low")
    st.markdown(
        f"""
        <div class="risk-card {risk_css_class}">
            <h3 style="margin-top:0; margin-bottom:0.4rem; color:#F8FAFC;">{advice['risk_emoji']} Executive Assessment — {advice['risk_tier']}</h3>
            <p style="margin:0; color:#E2E8F0;">{advice['summary']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_risk, c_prot = st.columns(2)
    with c_risk:
        with st.container(border=True):
            st.markdown("**Top Risk Drivers (`closed`)**")
            if advice["risk_drivers"]:
                for item in advice["risk_drivers"]:
                    st.markdown(f"- {item}")
            else:
                st.write("No strong upward risk drivers detected.")

    with c_prot:
        with st.container(border=True):
            st.markdown("**Top Protective Signals**")
            if advice["protective_drivers"]:
                for item in advice["protective_drivers"]:
                    st.markdown(f"- {item}")
            else:
                st.write("No strong downward risk drivers detected.")

    with st.container(border=True):
        st.markdown("**Strategic Recommendations**")
        for rec in advice["recommendations"]:
            st.markdown(f"- {rec}")

    st.markdown("**Ask the AI Co-Pilot**")
    q_col, btn_col = st.columns([4, 1])
    with q_col:
        user_q = st.text_input(
            "Ask a question about this startup's risks, funding strategy, or SHAP drivers:",
            placeholder="e.g., What should this startup prioritize before raising its next round?",
            label_visibility="collapsed",
        )
    with btn_col:
        ask_clicked = st.button("Ask Co-Pilot", type="primary", use_container_width=True)

    if ask_clicked:
        if not user_q.strip():
            st.warning("Please enter a question first.")
        elif llm_provider != "Built-in (Offline)" and api_key.strip():
            with st.spinner(f"Consulting {llm_provider} Co-Pilot..."):
                try:
                    ans = ask_llm_copilot(
                        provider=llm_provider,
                        api_key=api_key.strip(),
                        question=user_q.strip(),
                        inputs=raw_inputs,
                        explanation=explanation,
                    )
                    st.session_state["last_llm_answer"] = ans
                except Exception as exc:
                    st.warning(f"{llm_provider} call failed ({exc}). Showing built-in guidance instead.")
                    st.session_state["last_llm_answer"] = (
                        f"{advice['summary']}\n\n" + "\n".join(f"- {r}" for r in advice["recommendations"])
                    )
        else:
            st.session_state["last_llm_answer"] = (
                f"**Built-in Co-Pilot Response to:** *{user_q.strip()}*\n\n"
                f"{advice['summary']}\n\n**Recommended Focus Areas:**\n"
                + "\n".join(f"- {r}" for r in advice["recommendations"])
                + "\n\n*(Tip: Select Gemini or OpenAI in the sidebar and enter an API key for open-ended LLM responses.)*"
            )

    if "last_llm_answer" in st.session_state:
        st.info(st.session_state["last_llm_answer"])
