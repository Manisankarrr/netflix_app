import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Netflix ML Dashboard",
    layout="wide"
)

plt.style.use("ggplot")

st.title("Netflix Data Analysis & ML Prediction")

# -------------------------------------------------
# PATH HANDLING
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "netflix_titles.csv")

MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

COUNTRY_ENCODER = os.path.join(BASE_DIR, "models", "country_encoder.pkl")
GENRE_ENCODER = os.path.join(BASE_DIR, "models", "genre_encoder.pkl")
RATING_ENCODER = os.path.join(BASE_DIR, "models", "rating_encoder.pkl")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    country_encoder = joblib.load(COUNTRY_ENCODER)

    genre_encoder = joblib.load(GENRE_ENCODER)

    rating_encoder = joblib.load(RATING_ENCODER)

    return model, country_encoder, genre_encoder, rating_encoder


model, country_encoder, genre_encoder, rating_encoder = load_model()

# -------------------------------------------------
# TABS
# -------------------------------------------------

tab1, tab2 = st.tabs(["Data Analysis", "ML Prediction"])

# =================================================
# TAB 1 — DATA ANALYSIS
# =================================================

with tab1:

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Titles", len(df))
    col2.metric("Movies", len(df[df["type"] == "Movie"]))
    col3.metric("TV Shows", len(df[df["type"] == "TV Show"]))

    st.divider()

    st.subheader("Content Insights")

    col1, col2 = st.columns(2)

    # -----------------------------
    # Chart 1
    # -----------------------------
    with col1:

        fig, ax = plt.subplots(
            figsize=(6,4),
            constrained_layout=True
        )

        df["type"].value_counts().plot(
            kind="bar",
            ax=ax
        )

        ax.set_title("Content Type Distribution")
        ax.set_xlabel("Type")
        ax.set_ylabel("Count")

        ax.tick_params(axis='x', rotation=30)

        st.pyplot(fig, use_container_width=True)

    # -----------------------------
    # Chart 2
    # -----------------------------
    with col2:

        year_counts = df["release_year"].value_counts().sort_index()

        fig, ax = plt.subplots(
            figsize=(6,4),
            constrained_layout=True
        )

        year_counts.plot(ax=ax)

        ax.set_title("Content Growth Over Time")
        ax.set_xlabel("Year")
        ax.set_ylabel("Titles")

        st.pyplot(fig, use_container_width=True)

    st.divider()

    # -----------------------------
    # Chart 3
    # -----------------------------

    st.subheader("Top Countries Producing Content")

    top_countries = df["country"].value_counts().head(10)

    fig, ax = plt.subplots(
        figsize=(7,4),
        constrained_layout=True
    )

    top_countries.plot(kind="bar", ax=ax)

    ax.set_xlabel("Country")
    ax.set_ylabel("Number of Titles")

    ax.tick_params(axis='x', rotation=40)

    st.pyplot(fig, use_container_width=True)


# =================================================
# TAB 2 — ML PREDICTION
# =================================================

with tab2:

    st.header("Predict Netflix Content Rating")

    release_year = st.number_input(
        "Release Year",
        min_value=1950,
        max_value=2030,
        value=2020
    )

    duration = st.number_input(
        "Duration (minutes/seasons)",
        min_value=1,
        max_value=300,
        value=90
    )

    country = st.selectbox(
        "Country",
        country_encoder.classes_
    )

    genre = st.selectbox(
        "Genre",
        genre_encoder.classes_
    )

    if st.button("Predict Rating"):

        country_encoded = country_encoder.transform([country])[0]

        genre_encoded = genre_encoder.transform([genre])[0]

        input_df = pd.DataFrame({

            "release_year": [release_year],
            "country": [country_encoded],
            "duration": [duration],
            "listed_in": [genre_encoded]

        })

        prediction = model.predict(input_df)

        rating = rating_encoder.inverse_transform(prediction)[0]

        st.success(f"Predicted Rating: {rating}")