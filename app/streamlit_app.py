import streamlit as st
import numpy as np
import pandas as pd
import joblib
import sys
import os
import pycountry
import json
import streamlit.components.v1 as components               


# Charger les données ELO réelles
@st.cache_data
def load_elo_data():
    df = pd.read_csv("data/processed/elo_results.csv")
    return df

df_elo = load_elo_data()

# Convertir en JSON pour le frontend
teams_json = df_elo.to_json(orient="records")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.team_features import get_team_features

# ----------------------------
# Load trained model
# ----------------------------
model = joblib.load("src/worldcup_final_model.pkl")

# teams list for dropdown
df = pd.read_csv("data/processed/clean_results.csv")

teams = sorted(
    list(
        set(df["home_team"])
        .union(
            set(df["away_team"])
        )
    )
)

# ----------------------------
# Build REAL features
# ----------------------------
def build_features(team1, team2):

    t1 = get_team_features(team1)
    t2 = get_team_features(team2)

    return np.array([[
        t1["elo"],
        t2["elo"],
        t1["elo"] - t2["elo"],
        t1["form"],
        t2["form"],
        0
    ]])

# ----------------------------
# Prediction
# ----------------------------
def predict(team1, team2):

    x = build_features(team1, team2)

    proba = model.predict_proba(x)[0]

    return proba

# ----------------------------
# UI
# ----------------------------
st.title("🏆 World Cup 2026 AI Predictor")

st.write("Real ML model using Elo + Form + Historical Data")

team1 = st.selectbox("Select Team 1", teams)
available_teams = [t for t in teams if t != team1]

team2 = st.selectbox(
    "Select Team 2",
    available_teams
)

if st.button("Predict Match"):

    proba = predict(team1, team2)

    st.subheader("Prediction Results")

    st.write(f"🏠 {team1} win: {round(proba[0]*100,2)}%")
    st.write(f"🤝 Draw: {round(proba[1]*100,2)}%")
    st.write(f"✈️ {team2} win: {round(proba[2]*100,2)}%")

    st.progress(float(proba[0]))

    # Insight
    st.subheader("📊 Insight")

    t1 = get_team_features(team1)
    t2 = get_team_features(team2)

    if t1["elo"] > t2["elo"]:
        st.success(f"{team1} is stronger based on Elo rating")
    else:
        st.success(f"{team2} is stronger based on Elo rating")

def country_flag(country_name):

    special = {
        "England": "GB",
        "Scotland": "GB",
        "Wales": "GB",
        "USA": "US",
        "South Korea": "KR",
        "North Korea": "KP",
        "Iran": "IR",
        "Vietnam": "VN",
        "Russia": "RU",
        "DR Congo": "CD",
        "Congo": "CG",
        "Ivory Coast": "CI",
        "Czech Republic": "CZ"
    }

    try:

        if country_name in special:
            code = special[country_name]

        else:
            country = pycountry.countries.lookup(country_name)
            code = country.alpha_2

        return chr(ord(code[0]) + 127397) + chr(ord(code[1]) + 127397)

    except:
        return "⚽"


st.subheader(
    f"{country_flag(team1)} {team1} VS {country_flag(team2)} {team2}"
)       
