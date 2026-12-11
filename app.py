
import streamlit as st
from src.predict import load_model, predict_startup

st.set_page_config(
    page_title="AI Startup Predictor",
    page_icon="🚀",
    layout="centered"
)

st.title("🚀 AI Startup Co-Pilot")
st.write("Predict startup status using funding and company information.")

@st.cache_resource
def get_model():
    return load_model()

try:
    bundle = get_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

with st.form("startup_form"):
    category = st.text_input(
        "Startup categories",
        "Software|Mobile"
    )
    funding = st.number_input(
        "Total funding (USD)",
        min_value=0.0,
        value=2500000.0
    )
    rounds = st.number_input(
        "Funding rounds",
        min_value=0,
        value=2
    )
    country = st.text_input("Country code", "USA")
    state = st.text_input("State code", "CA")
    region = st.text_input("Region", "SF Bay Area")
    city = st.text_input("City", "San Francisco")

    founded = st.date_input(
        "Founded at",
        value="2012-03-01"
    )
    first = st.date_input(
        "First funding",
        value="2013-01-15"
    )
    last = st.date_input(
        "Last funding",
        value="2014-06-30"
    )

    submitted = st.form_submit_button("Predict Status")

if submitted:
    if not (founded <= first <= last):
        st.error("Dates must follow chronological order.")
    else:
        try:
            results = predict_startup(
                bundle,
                category_list=category,
                funding_total_usd=funding,
                funding_rounds=rounds,
                country_code=country,
                state_code=state,
                region=region,
                city=city,
                founded_at=str(founded),
                first_funding_at=str(first),
                last_funding_at=str(last)
            )

            predicted = max(results, key=results.get)

            st.subheader(f"Predicted status: {predicted.title()}")
            st.bar_chart(results)

            st.caption(
                "Model scores are not calibrated probabilities. "
                "Predictions are based on historical startup data."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
