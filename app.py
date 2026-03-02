import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# PAGE CONFIG

st.set_page_config(page_title="Netflix Data Dashboard", layout="wide")

st.title("🎬 Netflix Data Analysis Dashboard")
st.markdown("Interactive Exploratory Data Analysis using Pandas & Matplotlib")

# LOAD DATA

@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")

    # Clean date column properly
    df['date_added'] = df['date_added'].astype(str).str.strip()
    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

    # Extract year safely
    df['year_added'] = df['date_added'].dt.year

    # Drop rows without valid year
    df = df.dropna(subset=['year_added'])

    df['year_added'] = df['year_added'].astype(int)

    return df


df = load_data()


# KPI SECTION

st.subheader("📌 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Titles", df.shape[0])
col2.metric("Total Columns", df.shape[1])
col3.metric("Movies", df[df['type'] == 'Movie'].shape[0])
col4.metric("TV Shows", df[df['type'] == 'TV Show'].shape[0])

st.markdown("---")


# SIDEBAR FILTERS

st.sidebar.header("🔎 Filters")

content_type = st.sidebar.multiselect(
    "Select Type",
    options=df['type'].unique(),
    default=df['type'].unique()
)

# Dynamic year slider

min_year = int(df['year_added'].min())
max_year = int(df['year_added'].max())

selected_year = st.sidebar.slider(
    "Select Year Added Range",
    min_year,
    max_year,
    (min_year, max_year)
)

# Apply filters safely

filtered_df = df[
    (df['type'].isin(content_type)) &
    (df['year_added'] >= selected_year[0]) &
    (df['year_added'] <= selected_year[1])
]


# SHOW RAW DATA

if st.checkbox("Show Filtered Data"):
    st.dataframe(filtered_df)


# EMPTY DATA CHECK

if filtered_df.empty:
    st.warning("No records match the selected filters. Adjust filters.")
    st.stop()


# VISUALIZATION 1: Content Growth

st.subheader("📈 Content Added Over Time")

year_counts = filtered_df['year_added'].value_counts().sort_index()

if not year_counts.empty:
    fig1, ax1 = plt.subplots()
    year_counts.plot(kind='line', ax=ax1)
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of Titles")
    ax1.set_title("Titles Added Per Year")
    st.pyplot(fig1)
else:
    st.warning("No yearly data available.")


# VISUALIZATION 2: Movies vs TV Shows

st.subheader("🎭 Content Type Distribution")

type_counts = filtered_df['type'].value_counts()

if not type_counts.empty:
    fig2, ax2 = plt.subplots()
    type_counts.plot(kind='bar', ax=ax2)
    ax2.set_xlabel("Type")
    ax2.set_ylabel("Count")
    ax2.set_title("Movies vs TV Shows")
    st.pyplot(fig2)
else:
    st.warning("No type data available.")


# VISUALIZATION 3: Top Countries

st.subheader("🌍 Top 10 Countries Producing Content")

country_series = filtered_df['country'].dropna().str.split(', ').explode()
top_countries = country_series.value_counts().head(10)

if not top_countries.empty:
    fig3, ax3 = plt.subplots()
    top_countries.plot(kind='bar', ax=ax3)
    ax3.set_xlabel("Country")
    ax3.set_ylabel("Number of Titles")
    ax3.set_title("Top 10 Countries")
    st.pyplot(fig3)
else:
    st.warning("No country data available.")


# VISUALIZATION 4: Top Genres

st.subheader("🎬 Top 10 Genres")

genre_series = filtered_df['listed_in'].dropna().str.split(', ').explode()
top_genres = genre_series.value_counts().head(10)

if not top_genres.empty:
    fig4, ax4 = plt.subplots()
    top_genres.plot(kind='bar', ax=ax4)
    ax4.set_xlabel("Genre")
    ax4.set_ylabel("Count")
    ax4.set_title("Top Genres")
    st.pyplot(fig4)
else:
    st.warning("No genre data available.")

# KEY INSIGHTS SECTION

st.markdown("---")
st.subheader("🧠 Key Observations")

st.write("""
- Netflix content increased rapidly after 2015.
- Movies dominate the platform compared to TV Shows.
- The United States produces the highest amount of content.
- Drama and International Movies are among the most frequent genres.
""")

# DOWNLOAD FILTERED DATA

st.download_button(
    label="📥 Download Filtered Data as CSV",
    data=filtered_df.to_csv(index=False),
    file_name="filtered_netflix_data.csv",
    mime="text/csv"
)