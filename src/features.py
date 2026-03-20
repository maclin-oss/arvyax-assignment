import numpy as np
import pandas as pd


# Categorical mappings
TIME_MAP = {
    'early_morning': 0, 'morning': 1, 'afternoon': 2,
    'evening': 3, 'night': 4
}

MOOD_MAP = {
    'calm': 0, 'focused': 1, 'neutral': 2,
    'mixed': 3, 'restless': 4, 'overwhelmed': 5
}

FACE_MAP = {
    'happy_face': 0, 'calm_face': 1, 'neutral_face': 2,
    'tired_face': 3, 'tense_face': 4, 'none': -1
}

QUALITY_MAP = {'clear': 2, 'conflicted': 1, 'vague': 0}

AMBIENCE_MAP = {
    'forest': 0, 'ocean': 1, 'rain': 2,
    'mountain': 3, 'cafe': 4
}


def fill_missing(df: pd.DataFrame, train_median: float) -> pd.DataFrame:
    """Fill missing values in dataframe."""
    df = df.copy()

    # Numeric - fill with train median (never fit on test)
    df['sleep_hours'] = df['sleep_hours'].fillna(train_median)

    # Categorical - fill with safe defaults
    df['previous_day_mood']  = df['previous_day_mood'].fillna('neutral')
    df['face_emotion_hint']  = df['face_emotion_hint'].fillna('none')

    return df


def engineer_metadata(df: pd.DataFrame) -> np.ndarray:
    """
    Convert raw dataframe into metadata feature matrix.
    Returns numpy array of shape (n_samples, 14).
    """
    df = df.copy()

    # Encode categoricals
    df['time_enc']     = df['time_of_day'].map(TIME_MAP)
    df['mood_enc']     = df['previous_day_mood'].map(MOOD_MAP)
    df['face_enc']     = df['face_emotion_hint'].map(FACE_MAP)
    df['quality_enc']  = df['reflection_quality'].map(QUALITY_MAP)
    df['ambience_enc'] = df['ambience_type'].map(AMBIENCE_MAP)

    # Derived features
    df['stress_energy_ratio'] = df['stress_level'] / (df['energy_level'] + 1)
    df['sleep_deficit']       = np.clip(7.0 - df['sleep_hours'], 0, None)
    df['is_night_session']    = (df['time_enc'] >= 3).astype(int)
    df['is_vague_text']       = (df['quality_enc'] == 0).astype(int)
    df['face_unknown']        = (df['face_enc'] == -1).astype(int)

    feature_cols = [
        'energy_level', 'stress_level', 'sleep_hours', 'duration_min',
        'time_enc', 'mood_enc', 'face_enc', 'quality_enc', 'ambience_enc',
        'stress_energy_ratio', 'sleep_deficit',
        'is_night_session', 'is_vague_text', 'face_unknown'
    ]

    return df[feature_cols].astype(float).values


def build_features(df: pd.DataFrame, tfidf, train_median: float) -> np.ndarray:
    """
    Full feature pipeline - metadata + TF-IDF combined.
    tfidf must be already fitted (use transform only).
    """
    # Fill missing
    df = fill_missing(df, train_median)

    # Metadata features (14)
    meta = engineer_metadata(df)

    # Text features (500)
    text = tfidf.transform(df['journal_text']).toarray()

    # Combine -> (n_samples, 514)
    return np.hstack([meta, text])