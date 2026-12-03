"""Deterministic handling of greetings, thanks and "what can you do?".

Without this, "hi" goes through retrieval, scores below the gate and gets the
"I couldn't find this in the knowledge base" fallback, which feels robotic.
Small talk never reaches the LLM, so it is instant, free and can't hallucinate.
Only messages that are *entirely* small talk match; "hi, my VPN is down" goes to RAG.
"""
import re

_GREETING = r"(hi+|hello|hey+|hey there|hiya|good (morning|afternoon|evening)|namaste|namaskar|hola|yo)"
_PREFIX = re.compile(rf"^{_GREETING}( (there|team|bot|assistant|it|all))?\b[\s,!.]*")

_INTENTS: list[tuple[str, re.Pattern]] = [
    ("help", re.compile(
        r"^(help|menu|start|who are you|what are you|what is this|what do you do|"
        r"what can you (do|help( me)? with)|how can you help( me)?|what can i ask( you)?)$")),
    ("thanks", re.compile(
        r"^((ok(ay)? |great |perfect )?(thanks?|thank you|thx|ty|cheers)( so much| very much| a lot)?"
        r"( it worked| that worked| that helped)?|dhanyavaad|dhanyawad|shukriya)$")),
    ("bye", re.compile(r"^(bye|goodbye|see you|see ya|that'?s all|nothing else|no thanks|no thank you)$")),
    ("ack", re.compile(r"^(ok|okay|k|cool|great|got it|fine|alright|sure|nice|perfect|done|noted)$")),
]

REPLIES = {
    "thanks": "You're welcome! Is there anything else I can help you with?",
    "ack": "Great. Let me know if there's anything else I can help with.",
    "bye": "Glad I could help. If anything else comes up, ask here or raise a ticket with the IT service desk.",
}


def detect(text: str) -> str | None:
    """Return 'greeting' | 'help' | 'thanks' | 'bye' | 'ack', or None for a real question."""
    t = re.sub(r"[^\w\s']", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    if not t or len(t) > 60:
        return None
    rest = _PREFIX.sub("", t).strip()
    if not rest:
        return "greeting"
    for name, pattern in _INTENTS:
        if pattern.match(rest):
            return name
    return None


def reply(intent: str, topics: list[str]) -> str:
    """Friendly reply. The topic list comes from the live KB titles, so it never goes stale."""
    if intent in REPLIES:
        return REPLIES[intent]
    bullets = "\n".join(f"- {t}" for t in topics)
    opener = "Hi! " if intent == "greeting" else ""
    return (f"{opener}I'm the Vectra IT assistant. I answer from the official IT knowledge base, "
            f"and I can help with:\n{bullets}\n\n"
            "Ask me a question in your own words. If it isn't covered, I'll tell you and point you to the service desk.")
