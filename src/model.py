import numpy as np
import pickle


def load_models(model_dir: str = 'data'):
    """Load all saved models and artifacts."""
    xgb_state     = pickle.load(open(f'{model_dir}/xgb_state_final.pkl', 'rb'))
    xgb_intensity = pickle.load(open(f'{model_dir}/xgb_intensity_final.pkl', 'rb'))
    le            = pickle.load(open(f'{model_dir}/label_encoder.pkl', 'rb'))
    tfidf         = pickle.load(open(f'{model_dir}/tfidf_vectorizer.pkl', 'rb'))

    return xgb_state, xgb_intensity, le, tfidf


def predict_state(xgb_state, le, features: np.ndarray):
    """
    Predict emotional state + confidence.
    Returns predicted label, probability array.
    """
    proba       = xgb_state.predict_proba(features)
    state_idx   = np.argmax(proba, axis=1)
    state_label = le.inverse_transform(state_idx)

    return state_label, proba


def predict_intensity(xgb_intensity, features: np.ndarray):
    """
    Predict intensity (1-5) using regression.
    Clips and rounds to valid range.
    """
    raw = xgb_intensity.predict(features)
    return np.clip(np.round(raw), 1, 5).astype(int)