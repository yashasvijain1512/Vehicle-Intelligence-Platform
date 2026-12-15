import re

from app.schemas import Intent

_DAMAGE = ("scratch", "dent", "crack", "rust", "broken", "shattered")
_URGENT = re.compile(r"\b(urgent|urgently|emergency|unsafe)\b", re.IGNORECASE)


def extract_intent(text: str) -> Intent:
    lowered = text.lower()
    damage = [
        word for word in _DAMAGE
        if re.search(rf"\b{word}(?:es|s|ed)?\b", lowered)
    ]
    if damage or re.search(r"\bdamage[ds]?\b", lowered):
        category = "damage"
    elif re.search(r"\b(service|servicing|maintenance|oil change)\b", lowered):
        category = "maintenance"
    elif re.search(r"\b(inspect|inspection|check|diagnose)\b", lowered):
        category = "inspection"
    else:
        category = "general"
    return Intent(
        category=category,
        urgency="urgent" if _URGENT.search(text) else "normal",
        mentioned_damage=damage,
    )
