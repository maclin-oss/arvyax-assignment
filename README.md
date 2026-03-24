# ArvyaX ML Internship Assignment

## Overview
An end-to-end emotional intelligence system that understands user
emotional state from noisy journal reflections and guides them
toward better mental states.

---

## Project Structure
```
arvyax-assignment/
├── data/
│   ├── train.csv
│   └── test.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_model.ipynb
│   └── 04_pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── model.py
│   ├── decision_engine.py
│   ├── uncertainty.py
│   └── message.py
├── app.py
├── streamlit_app.py
├── predictions.csv
├── README.md
├── ERROR_ANALYSIS.md
├── EDGE_PLAN.md
└── requirements.txt
```

---

## Setup
```bash
git clone https://github.com/maclin-oss/arvyax-assignment.git
cd arvyax-assignment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## How to Run

**Step 1 — Run notebooks in order:**
```bash
01_eda.ipynb        -> data exploration
02_features.ipynb   -> feature engineering
03_model.ipynb      -> model training
04_pipeline.ipynb   -> predictions generation
```

**Step 2 — Start FastAPI:**
```bash
uvicorn app:app --reload
```

**Step 3 — Start Streamlit UI:**
```bash
streamlit run streamlit_app.py
```

---

## Approach

### Text Features
- TF-IDF (500 features, unigrams + bigrams)
- Handles short noisy text like "it was fine", "felt heavy"

### Metadata Features (14)
- Raw: energy, stress, sleep, duration
- Encoded: time, mood, face hint, quality, ambience
- Derived: stress_energy_ratio, sleep_deficit,
  is_night_session, is_vague_text, face_unknown

### Models
- Emotional state -> XGBoost Classifier (TF-IDF + metadata)
- Intensity -> XGBoost Regressor (ordinal, 1-5)

### Decision Engine
- Rule-based what + when logic
- Fully deterministic, explainable
- No LLM API — fully local

---

## Results

| Metric | Score |
|---|---|
| Validation Accuracy | 62.08% |
| Intensity MAE | 1.21 |
| Uncertain predictions | 55/120 (45.8%) |

### Ablation Study
| Features | Accuracy |
|---|---|
| Metadata only | 17.50% |
| TF-IDF only | 17.08% |
| SBERT + metadata | 57.92% |
| TF-IDF + metadata | 62.08% <- best |

### 5-Fold Cross Validation
- Mean: 53.67% | Std: 0.238
- High variance -> label noise

---

## Key Design Decisions

- **TF-IDF over SBERT** -> empirically better on small dataset (1200 rows)
- **Intensity as regression** -> ordinal order matters (1 < 2 < 3 < 4 < 5)
- **Rule-based decision engine** -> explainable, deterministic
- **Uncertainty flag** -> confidence < 0.4 -> uncertain_flag = 1
- **No external APIs** -> fully local, offline capable
