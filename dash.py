import streamlit as st
import pandas as pd
import pickle
import datetime

# -------------------------------
# Load the trained model (full pipeline)
# -------------------------------
model_path = "best_model1.pkl"  # update this if your file has a different name
with open(model_path, "rb") as file:
    model = pickle.load(file)

# -------------------------------
# Streamlit App UI
# -------------------------------
st.set_page_config(page_title="Air Quality Prediction", page_icon="🌫️", layout="centered")

st.title("🌫️ Air Quality Prediction App")
st.markdown("This app predicts **Air Quality Index (AQI)** or related metrics using your trained model pipeline.")

st.divider()

# -------------------------------
# User Input Section
# -------------------------------
st.header("📥 Enter Input Data")

col1, col2 = st.columns(2)
with col1:
    country = st.text_input("🌍 Country", placeholder="e.g., India")

with col2:
    status = st.selectbox(
        "🌡️ Status",
        ["Good", "Moderate", "Unhealthy", "Unhealthy for Sensitive Groups", "Hazardous"]
    )

aqi_value = st.number_input("💨 AQI Value", min_value=0.0, max_value=1000.0, step=1.0)
date = st.date_input("📅 Date", datetime.date.today())

# -------------------------------
# Prepare Input Data
# -------------------------------
input_data = pd.DataFrame({
    "Country": [country],
    "Status": [status],
    "AQI Value": [aqi_value],
    "Date": [pd.to_datetime(date).toordinal()]  # numeric format
})

st.subheader("📊 Input Data Preview")
st.dataframe(input_data)

# -------------------------------
# Prediction Section
# -------------------------------
if st.button("🔮 Predict AQI Level"):
    try:
        prediction = model.predict(input_data)
        st.success(f"✅ Prediction: **{prediction[0]}**")

    except ValueError as e:
        st.error(f"⚠️ Prediction Error: {e}")
        st.info(
            "💡 Tip: Make sure your `.pkl` file includes the **entire preprocessing + model pipeline**, "
            "not just the raw model. That way, the app automatically encodes categorical features."
        )
    except Exception as e:
        st.error(f"🚨 Unexpected Error: {e}")

st.divider()
st.caption("Developed with ❤️ using Streamlit")

