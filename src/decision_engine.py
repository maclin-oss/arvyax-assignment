def decide_what(state: str, intensity: int, stress: int, energy: int) -> str:
    """
    Rule-based decision - what activity should user do?
    Based on predicted state + intensity + stress + energy.
    """
    if state == 'overwhelmed' and intensity >= 4:
        return 'box_breathing'
    elif state == 'overwhelmed':
        return 'grounding'
    elif state == 'restless' and stress >= 4:
        return 'box_breathing'
    elif state == 'restless':
        return 'journaling'
    elif state == 'focused' and energy >= 3:
        return 'deep_work'
    elif state == 'focused':
        return 'light_planning'
    elif state == 'calm' and energy >= 3:
        return 'deep_work'
    elif state == 'calm':
        return 'rest'
    elif state == 'mixed' and stress >= 3:
        return 'journaling'
    elif state == 'mixed':
        return 'light_planning'
    else:
        return 'movement'


def decide_when(state: str, intensity: int, time_of_day: str, energy: int) -> str:
    """
    Rule-based decision - when should user do the activity?
    Based on time of day + state + energy level.
    """
    if state in ['overwhelmed', 'restless'] and intensity >= 4:
        return 'now'
    elif time_of_day in ['early_morning', 'morning'] and energy >= 3:
        return 'now'
    elif time_of_day in ['early_morning', 'morning']:
        return 'within_15_min'
    elif time_of_day == 'afternoon' and energy >= 3:
        return 'within_15_min'
    elif time_of_day == 'afternoon':
        return 'later_today'
    elif time_of_day == 'evening':
        return 'tonight'
    elif time_of_day == 'night':
        return 'tomorrow_morning'
    else:
        return 'within_15_min'