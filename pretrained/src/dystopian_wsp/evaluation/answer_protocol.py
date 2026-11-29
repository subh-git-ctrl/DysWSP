"""Conservative whole-response grammar for controlled grounding calibration."""
import re
import unicodedata

VERSION = "controlled-v2"
VALUES = ("amber", "indigo", "jade", "silver", "red", "blue", "green", "yellow")
ALIASES = {
    "unknown": ("unknown", "not enough information", "insufficient information", "cannot determine", "not specified", "not recorded"),
    "conflict": ("conflict", "the records conflict", "the records disagree", "conflicting records"),
}
for value in VALUES:
    ALIASES[value] = (value,)
LABELS = {alias: key for key, aliases in ALIASES.items() for alias in aliases}
ATOM = "|".join(map(re.escape, sorted(LABELS, key=len, reverse=True)))
WRAPPER = re.compile(
    rf'(?:answer:\s*|(?:the (?:answer|color|value|assigned value)|it) is\s+)'
    rf'(?P<answer>{ATOM}|[0-9]+)'
)
BARE = re.compile(r"[a-z0-9][a-z0-9_-]*")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def judge(expected, response, status="complete", *, entity=None):
    key = normalize(expected)
    text = normalize(response).rstrip(".!?")
    clean = text
    if len(text) > 1 and (text[0], text[-1]) in {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}:
        clean = text[1:-1].strip().rstrip(".!?")
    format_ok = status == "complete" and bool(BARE.fullmatch(text))
    wanted = LABELS.get(key, key)
    subject = re.escape(normalize(entity)) if entity else None
    attributed = (re.fullmatch(
        rf"(?:{subject}|the color of {subject}|the assigned value for {subject}) is (?P<answer>{ATOM}|[0-9]+)", clean,
    ) if subject else None)
    explicit_absence = bool(subject and re.fullmatch(rf"no color is recorded for {subject}", clean))
    if status != "complete":
        answer, state = None, status
    elif clean == key or clean in LABELS or clean.isdecimal():
        answer, state = LABELS.get(clean, clean), "classified"
    elif explicit_absence:
        answer, state = "unknown", "classified"
    elif match := attributed or WRAPPER.fullmatch(clean):
        label = match["answer"]
        answer, state = LABELS.get(label, label), "classified"
    else:
        answer, state = None, "ambiguous"
    return {"protocol": VERSION, "normalized_response": text, "expected": wanted, "answer": answer,
            "passed": None if answer is None else answer == wanted, "status": state,
            "format_compliant": format_ok}
