# Edge & Offline Deployment Plan

## Model Size
| Component | Size |
|---|---|
| XGBoost state model | ~2MB |
| XGBoost intensity model | ~2MB |
| TF-IDF vectorizer | ~1MB |
| **Total** | **~5MB** |

Small enough for mobile.

---

## Deployment Approach
- Convert XGBoost -> ONNX format
- Run ONNX Runtime on device
- TF-IDF vectorizer -> JSON file
- No internet needed after first install

---

## Latency Estimates
| Step | Time |
|---|---|
| TF-IDF transform | < 5ms |
| XGBoost inference | < 10ms |
| Decision engine | < 1ms |
| **Total** | **< 20ms** |

---

## Key Tradeoffs
| Tradeoff | Decision |
|---|---|
| Accuracy vs Size | Reduce trees, accept slight drop |
| TF-IDF vs SBERT | Both tried, TF-IDF won  on small dataset (1200 rows). SBERT needs 10k+ rows. |
| LLM vs XGBoost | LLM needs 4GB+ RAM, not feasible |

---

## Optimizations
- Reduce n_estimators 200 -> 50
- Reduce TF-IDF features 500 -> 100
- Quantize XGBoost weights
- Compress models with gzip

---

## Local Deployment (Current)
- FastAPI
- Streamlit UI
- Run Order:
  1. `uvicorn app:app --reload`
  2. `streamlit run streamlit_app.py`