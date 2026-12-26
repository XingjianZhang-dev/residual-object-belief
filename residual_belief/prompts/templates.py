from __future__ import annotations


def yes_no_prompt(target: str) -> str:
    return f"Is there a {target} in the image? Answer yes or no."


def count_prompt(target: str) -> str:
    return f"How many {target}s are visible in the image? Answer with one number only."


def caption_prompt() -> str:
    return "Describe the image in one sentence."


def primary_prompts(target: str) -> dict[str, str]:
    return {
        "yes_no": yes_no_prompt(target),
        "count": count_prompt(target),
        "caption": caption_prompt(),
    }
