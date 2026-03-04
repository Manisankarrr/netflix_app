import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Netflix ML Dashboard", layout="wide")

st.title("🎬 Netflix Data Dashboard with ML Prediction")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")

    df['date_added'] = df['date_added'].astype(str).str.strip()
    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

    df['year_added'] = df['date_added'].dt.year
    df = df.dropna(subset=['year_added'])

    df['year_added'] = df['year_added'].astype(int)

    return df

df = load_data()

# -----------------------------
# LOAD ML MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("netflix_model.pkl")
    country_encoder = joblib.load("country_encoder.pkl")
    rating_encoder = joblib.load("rating_encoder.pkl")
    type_encoder = joblib.load("type_encoder.pkl")

    return model, country_encoder, rating_encoder, type_encoder

model, country_encoder, rating_encoder, type_encoder = load_model()

# -----------------------------
# KPI SECTION
# -----------------------------
st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Titles", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Movies", df[df['type']=="Movie"].shape[0])
col4.metric("TV Shows", df[df['type']=="TV Show"].shape[0])

st.markdown("---")

# -----------------------------
# SIDEBAR FILTERS
# -----------------------------
st.sidebar.header("Filters")

content_type = st.sidebar.multiselect(
    "Select Type",
    df['type'].unique(),
    default=df['type'].unique()
)

min_year = int(df['year_added'].min())
max_year = int(df['year_added'].max())

year_range = st.sidebar.slider(
    "Select Year Range",
    min_year,
    max_year,
    (min_year, max_year)
)

filtered_df = df[
    (df['type'].isin(content_type)) &
    (df['year_added'] >= year_range[0]) &
    (df['year_added'] <= year_range[1])
]

# -----------------------------
# SHOW DATA
# -----------------------------
if st.checkbox("Show Filtered Data"):
    st.dataframe(filtered_df)

if filtered_df.empty:
    st.warning("No data for selected filters")
    st.stop()

# -----------------------------
# VISUALIZATION 1
# -----------------------------
st.subheader("📈 Titles Added Over Time")

year_counts = filtered_df['year_added'].value_counts().sort_index()

fig1, ax1 = plt.subplots()
year_counts.plot(kind='line', ax=ax1)
ax1.set_xlabel("Year")
ax1.set_ylabel("Titles Added")

st.pyplot(fig1)

# -----------------------------
# VISUALIZATION 2
# -----------------------------
st.subheader("🎭 Movies vs TV Shows")

type_counts = filtered_df['type'].value_counts()

fig2, ax2 = plt.subplots()
type_counts.plot(kind='bar', ax=ax2)

st.pyplot(fig2)

# -----------------------------
# VISUALIZATION 3
# -----------------------------
st.subheader("🌍 Top Countries")

country_series = filtered_df['country'].dropna().str.split(', ').explode()

top_countries = country_series.value_counts().head(10)

fig3, ax3 = plt.subplots()
top_countries.plot(kind='bar', ax=ax3)

st.pyplot(fig3)

# -----------------------------
# VISUALIZATION 4
# -----------------------------
st.subheader("🎬 Top Genres")

genre_series = filtered_df['listed_in'].dropna().str.split(', ').explode()

top_genres = genre_series.value_counts().head(10)

fig4, ax4 = plt.subplots()
top_genres.plot(kind='bar', ax=ax4)

st.pyplot(fig4)

# -----------------------------
# ML PREDICTION SECTION
# -----------------------------
st.markdown("---")
st.header("🤖 Predict Content Type")

release_year = st.number_input(
    "Release Year",
    min_value=1950,
    max_value=2030,
    value=2020
)

country_input = st.selectbox(
    "Country",
    country_encoder.classes_
)

rating_input = st.selectbox(
    "Rating",
    rating_encoder.classes_
)

if st.button("Predict Content Type"):

    country_encoded = country_encoder.transform([country_input])[0]
    rating_encoded = rating_encoder.transform([rating_input])[0]

    prediction = model.predict([[release_year, country_encoded, rating_encoded]])

    result = type_encoder.inverse_transform(prediction)[0]

    st.success(f"Predicted Content Type: {result}")

# -----------------------------
# DOWNLOAD DATA
# -----------------------------
st.markdown("---")

st.download_button(
    "Download Filtered Data",
    filtered_df.to_csv(index=False),
    "filtered_netflix_data.csv",
    "text/csv"
)