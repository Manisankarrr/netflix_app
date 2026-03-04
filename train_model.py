import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# LOAD DATASET
# -----------------------------
print("Loading dataset...")

df = pd.read_csv("netflix_titles.csv")

print("Dataset shape:", df.shape)

# -----------------------------
# DATA CLEANING
# -----------------------------
print("\nCleaning dataset...")

# Keep important columns
df = df[['type', 'release_year', 'country', 'rating']]

# Drop missing values
df = df.dropna()

print("Shape after cleaning:", df.shape)

# -----------------------------
# ENCODE CATEGORICAL FEATURES
# -----------------------------
print("\nEncoding categorical variables...")

le_country = LabelEncoder()
le_rating = LabelEncoder()
le_type = LabelEncoder()

df['country'] = le_country.fit_transform(df['country'])
df['rating'] = le_rating.fit_transform(df['rating'])

# Target variable
y = le_type.fit_transform(df['type'])

# Feature variables
X = df[['release_year', 'country', 'rating']]

print("Features used:", X.columns.tolist())

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training size:", X_train.shape)
print("Testing size:", X_test.shape)

# -----------------------------
# MODEL TRAINING
# -----------------------------
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model training complete.")

# -----------------------------
# MODEL PREDICTION
# -----------------------------
print("\nMaking predictions...")

y_pred = model.predict(X_test)

# -----------------------------
# MODEL EVALUATION
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\nModel Evaluation")
print("-------------------------")
print("Accuracy:", round(accuracy, 4))
print("Mean Squared Error:", round(mse, 4))

# SAVE MODEL
print("\nSaving trained model...")

joblib.dump(model, "netflix_model.pkl")

print("Model saved as netflix_model.pkl")

# SAVE ENCODERS
joblib.dump(le_country, "country_encoder.pkl")
joblib.dump(le_rating, "rating_encoder.pkl")
joblib.dump(le_type, "type_encoder.pkl")

print("Encoders saved.")

print("\nTraining pipeline completed successfully.")