import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from preprocess import preprocess_data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR,"data","netflix_titles.csv")
MODEL_DIR = os.path.join(BASE_DIR,"models")

X,y,country_encoder,genre_encoder,rating_encoder = preprocess_data(DATA_PATH)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

model = RandomForestClassifier(
    n_estimators=40,
    max_depth=12,
    random_state=42
)

model.fit(X_train,y_train)

print("Model trained successfully")

joblib.dump(model,os.path.join(MODEL_DIR,"model.pkl"))
joblib.dump(country_encoder,os.path.join(MODEL_DIR,"country_encoder.pkl"))
joblib.dump(genre_encoder,os.path.join(MODEL_DIR,"genre_encoder.pkl"))
joblib.dump(rating_encoder,os.path.join(MODEL_DIR,"rating_encoder.pkl"))

print("Model saved successfully")