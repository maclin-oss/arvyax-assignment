import streamlit as st
import requests

# Page config
st.set_page_config(
    page_title="ArvyaX Emotional Intelligence",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 ArvyaX Emotional Intelligence")
st.caption("Understand your emotional state and get guided recommendations.")

st.divider()

# Input form
st.subheader("📝 Your Reflection")

journal_text = st.text_area(
    "Journal Text",
    placeholder="How did the session make you feel?",
    height=100
)

st.subheader("⚙️ Session Details")

col1, col2 = st.columns(2)

with col1:
    ambience_type     = st.selectbox("Ambience", ["forest", "ocean", "rain", "mountain", "cafe"])
    duration_min      = st.slider("Duration (min)", 3, 35, 15)
    sleep_hours       = st.slider("Sleep Hours", 3.5, 8.5, 6.0)
    energy_level      = st.slider("Energy Level", 1, 5, 3)

with col2:
    stress_level      = st.slider("Stress Level", 1, 5, 3)
    time_of_day       = st.selectbox("Time of Day", ["early_morning", "morning", "afternoon", "evening", "night"])
    previous_day_mood = st.selectbox("Previous Day Mood", ["calm", "focused", "neutral", "mixed", "restless", "overwhelmed"])
    face_emotion_hint = st.selectbox("Face Emotion Hint", ["none", "happy_face", "calm_face", "neutral_face", "tired_face", "tense_face"])

reflection_quality = st.selectbox("Reflection Quality", ["clear", "conflicted", "vague"])

st.divider()

# Predict button
if st.button("🔍 Analyse My State", use_container_width=True):

    if not journal_text.strip():
        st.warning("Please enter your journal text!")
    else:
        # Call FastAPI
        payload = {
            "journal_text"      : journal_text,
            "ambience_type"     : ambience_type,
            "duration_min"      : duration_min,
            "sleep_hours"       : sleep_hours,
            "energy_level"      : energy_level,
            "stress_level"      : stress_level,
            "time_of_day"       : time_of_day,
            "previous_day_mood" : previous_day_mood,
            "face_emotion_hint" : face_emotion_hint,
            "reflection_quality": reflection_quality
        }

        with st.spinner("Analysing..."):
            try:
                response = requests.post(
                    "http://127.0.0.1:8000/predict",
                    json=payload
                )
                result = response.json()

                # Results
                st.divider()
                st.subheader("🧠 Results")

                col1, col2, col3 = st.columns(3)
                col1.metric("Emotional State", result['predicted_state'].title())
                col2.metric("Intensity", f"{result['predicted_intensity']} / 5")
                col3.metric("Confidence", f"{result['confidence']*100:.0f}%")

                # Uncertain flag
                if result['uncertain_flag'] == 1:
                    st.warning("⚠️ Model is uncertain about this prediction.")

                st.divider()
                st.subheader("🎯 Recommendation")

                col1, col2 = st.columns(2)
                col1.info(f"**What to do:** {result['what_to_do'].replace('_', ' ').title()}")
                col2.info(f"**When:** {result['when_to_do'].replace('_', ' ').title()}")

                st.divider()
                st.subheader("💬 Message")
                st.success(result['supportive_message'])

            except Exception as e:
                st.error(f"API error: {e}. Make sure FastAPI is running!")