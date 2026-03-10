import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(path):

    df = pd.read_csv(path)

    df = df[['release_year','country','duration','listed_in','rating']]

    df = df.dropna()

    df['duration'] = df['duration'].str.extract('(\d+)').astype(int)

    country_encoder = LabelEncoder()
    genre_encoder = LabelEncoder()
    rating_encoder = LabelEncoder()

    df['country'] = country_encoder.fit_transform(df['country'])
    df['listed_in'] = genre_encoder.fit_transform(df['listed_in'])
    df['rating'] = rating_encoder.fit_transform(df['rating'])

    X = df[['release_year','country','duration','listed_in']]
    y = df['rating']

    return X,y,country_encoder,genre_encoder,rating_encoder