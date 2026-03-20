def generate_message(state: str, what: str, when: str) -> str:
    """
    Rule-based supportive message generator.
    Personalized to predicted state + recommended activity + timing.
    """
    # Clean up underscores for natural language
    what_clean = what.replace('_', ' ')
    when_clean = when.replace('_', ' ')

    messages = {
        'overwhelmed': (
            f"You seem quite overwhelmed. That's okay. "
            f"Let's slow down - try {what_clean} {when_clean}."
        ),
        'restless': (
            f"You seem a little restless. "
            f"Try {what_clean} {when_clean} to settle in."
        ),
        'focused': (
            f"You're in a good headspace. "
            f"{what_clean.title()} {when_clean} sounds great."
        ),
        'calm': (
            f"You're calm and grounded. "
            f"A good time for {what_clean} {when_clean}."
        ),
        'mixed': (
            f"Feelings seem mixed right now. That's normal. "
            f"Try {what_clean} {when_clean} for some clarity."
        ),
        'neutral': (
            f"You seem balanced today. "
            f"Channel that into {what_clean} {when_clean}."
        ),
    }

    return messages.get(state, f"Take a moment for {what_clean} {when_clean}.")