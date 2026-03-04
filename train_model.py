import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    confusion_matrix,
    classification_report
)

from sklearn.ensemble import RandomForestClassifier


# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("netflix_titles.csv")

print("Dataset shape:", df.shape)


# -----------------------------
# DATA CLEANING
# -----------------------------
df = df[['type', 'release_year', 'country', 'rating']]

df = df.dropna()

print("Shape after cleaning:", df.shape)


# -----------------------------
# ENCODE DATA
# -----------------------------
le_country = LabelEncoder()
le_rating = LabelEncoder()
le_type = LabelEncoder()

df['country'] = le_country.fit_transform(df['country'])
df['rating'] = le_rating.fit_transform(df['rating'])

X = df[['release_year', 'country', 'rating']]
y = le_type.fit_transform(df['type'])


# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# -----------------------------
# MODEL TRAINING
# -----------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel training completed")


# -----------------------------
# PREDICTION
# -----------------------------
y_pred = model.predict(X_test)


# -----------------------------
# EVALUATION METRICS
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

conf_matrix = confusion_matrix(y_test, y_pred)

report = classification_report(y_test, y_pred)


print("\nMODEL EVALUATION")
print("----------------------------")

print("Accuracy:", accuracy)

print("\nMean Squared Error:", mse)

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(report)


# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, "netflix_model.pkl")

joblib.dump(le_country, "country_encoder.pkl")
joblib.dump(le_rating, "rating_encoder.pkl")
joblib.dump(le_type, "type_encoder.pkl")

print("\nModel and encoders saved successfully.")