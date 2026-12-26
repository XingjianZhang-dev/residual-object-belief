from __future__ import annotations

import re


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

SYNONYMS = {
    "bicycle": ["bicycle", "bike"],
    "motorcycle": ["motorcycle", "motorbike"],
    "dining table": ["dining table", "table"],
    "couch": ["couch", "sofa"],
    "tv": ["tv", "television"],
    "cell phone": ["cell phone", "phone"],
}


def parse_yes_no(text: str) -> dict[str, object]:
    tokens = re.findall(r"[a-z]+", text.lower())
    if not tokens:
        return {"answer": None, "status": "ambiguous"}
    if tokens[0] in {"yes", "no"}:
        return {"answer": tokens[0], "status": "ok"}
    has_yes = "yes" in tokens
    has_no = "no" in tokens
    if has_yes and not has_no:
        return {"answer": "yes", "status": "ok"}
    if has_no and not has_yes:
        return {"answer": "no", "status": "ok"}
    return {"answer": None, "status": "ambiguous"}


def parse_count(text: str) -> dict[str, object]:
    lowered = text.lower()
    digit_match = re.search(r"\b\d+\b", lowered)
    if digit_match:
        return {"count": int(digit_match.group(0)), "status": "ok"}
    for token in re.findall(r"[a-z]+", lowered):
        if token in NUMBER_WORDS:
            return {"count": NUMBER_WORDS[token], "status": "ok"}
    return {"count": None, "status": "ambiguous"}


def caption_target_mention(caption: str, target: str) -> dict[str, object]:
    lowered = caption.lower()
    terms = SYNONYMS.get(target.lower(), [target.lower()])
    for term in terms:
        pattern = r"(?<![a-z])" + re.escape(term) + r"s?(?![a-z])"
        match = re.search(pattern, lowered)
        if match:
            return {"mentioned": True, "match": match.group(0), "status": "ok"}
    return {"mentioned": False, "match": None, "status": "ok"}
