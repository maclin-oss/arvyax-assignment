import numpy as np


def get_confidence(proba: np.ndarray) -> np.ndarray:
    """
    Confidence = max probability across all classes.
    Higher = more sure, Lower = more uncertain.
    """
    return proba.max(axis=1).round(3)


def get_uncertain_flag(confidence: np.ndarray, threshold: float = 0.4) -> np.ndarray:
    """
    Flag predictions where model is unsure.
    confidence < threshold → uncertain_flag = 1
    6 classes → random = 0.167, threshold 0.4 is reasonable.
    """
    return (confidence < threshold).astype(int)


def get_uncertainty(proba: np.ndarray, threshold: float = 0.4):
    """
    Combined function - returns confidence + uncertain_flag.
    Use this in pipeline and app.
    """
    confidence     = get_confidence(proba)
    uncertain_flag = get_uncertain_flag(confidence, threshold)

    return confidence, uncertain_flag