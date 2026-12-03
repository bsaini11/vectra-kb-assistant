"""PII masking. Runs BEFORE embedding, before the LLM call and before logging,
so personal data never leaves the process or lands in logs."""
import re

# Order matters: emails first so their digits are not mistaken for phones.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    # Indian mobile: optional +91 / 91 / 0 prefix, 10 digits starting 6-9,
    # optional space/dash in the middle (98765 43210, +91-98765-43210).
    ("[PHONE]", re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")),
    ("[EMP_ID]", re.compile(r"\bVX\d{5}\b", re.IGNORECASE)),
]

# Self-introduced names: "I'm Anand Sharma", "my name is Priya".
_NAME = re.compile(
    r"\b(I am|I'm|I’m|my name is|this is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"
)


def mask_pii(text: str) -> str:
    """Replace emails, phone numbers, employee IDs and self-introduced names."""
    for placeholder, pattern in _PATTERNS:
        text = pattern.sub(placeholder, text)
    return _NAME.sub(lambda m: f"{m.group(1)} [NAME]", text)


def find_pii(text: str) -> list[str]:
    """Return the raw PII strings found (used by eval to check nothing is echoed)."""
    found = [m.group(0) for _, p in _PATTERNS for m in p.finditer(text)]
    found += [m.group(2) for m in _NAME.finditer(text)]
    return found


if __name__ == "__main__":
    q = ("Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). "
         "My ID is VX12345.")
    print(mask_pii(q))
