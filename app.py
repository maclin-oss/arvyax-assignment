import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.features import build_features
from src.model import load_models, predict_state, predict_intensity
from src.uncertainty import get_uncertainty
from src.decision_engine import decide_what, decide_when
from src.message import generate_message

# Load models once at startup
xgb_state, xgb_intensity, le, tfidf = load_models(model_dir='data')

# Train median for sleep_hours imputation
train = pd.read_csv('./data/train.csv')
TRAIN_MEDIAN = train['sleep_hours'].median()

app = FastAPI(title="ArvyaX Emotional Intelligence API")


# Request schema
class UserInput(BaseModel):
    journal_text      : str
    ambience_type     : str
    duration_min      : int
    sleep_hours       : float
    energy_level      : int
    stress_level      : int
    time_of_day       : str
    previous_day_mood : str
    face_emotion_hint : str = "none"
    reflection_quality: str


# Health check
@app.get("/")
def root():
    return {"status": "ArvyaX API running..."}


# Main prediction endpoint
@app.post("/predict")
def predict(data: UserInput):
    # Convert input to dataframe
    df = pd.DataFrame([data.model_dump()])

    # Build features
    features = build_features(df, tfidf, TRAIN_MEDIAN)

    # Predict state + confidence
    state_labels, proba = predict_state(xgb_state, le, features)
    predicted_state     = state_labels[0]

    # Predict intensity
    predicted_intensity = int(predict_intensity(xgb_intensity, features)[0])

    # Uncertainty
    confidence, uncertain_flag = get_uncertainty(proba)
    confidence     = float(confidence[0])
    uncertain_flag = int(uncertain_flag[0])

    # Decision engine
    what = decide_what(
        predicted_state, predicted_intensity,
        data.stress_level, data.energy_level
    )
    when = decide_when(
        predicted_state, predicted_intensity,
        data.time_of_day, data.energy_level
    )

    # Supportive message
    message = generate_message(predicted_state, what, when)

    return {
        "predicted_state"    : predicted_state,
        "predicted_intensity": predicted_intensity,
        "confidence"         : confidence,
        "uncertain_flag"     : uncertain_flag,
        "what_to_do"         : what,
        "when_to_do"         : when,
        "supportive_message" : message
    }