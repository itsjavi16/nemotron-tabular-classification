"""Prompt builders for the education-level classification task.

These match the prompts used in notebooks 03_nano4b and 04_nano30b.
Few-shot examples are plain row dicts that include a ``label_name`` key.
"""
from src.serialize import serialize_row

SYSTEM_PROMPT = """You are an education level classifier. Given a person's demographic information,
predict whether they are college-educated (have an associates, bachelor's, or graduate degree) or not.
Think step by step, then respond with ONLY one of these two labels on the final line: college or not_college."""

# Used for the "reasoning OFF" run in 04_nano30b. The /no_think token was not
# honoured by the Ollama build we used, so reasoning is suppressed via the prompt.
SYSTEM_PROMPT_NO_REASONING = (
    "You are an education level classifier. Given a person's demographic information, "
    "predict whether they are college-educated or not. "
    "Do NOT explain your reasoning. "
    "Respond with ONLY one label: college or not_college."
)

_USER_SUFFIX = "Answer with college or not_college only."


def build_zero_shot_prompt(row: dict) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Classify this person's education level:\n\n"
            f"{serialize_row(row)}\n\n"
            f"{_USER_SUFFIX}"
        )},
    ]


def build_zero_shot_prompt_no_reasoning(row: dict) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT_NO_REASONING},
        {"role": "user", "content": (
            f"Classify this person's education level:\n\n"
            f"{serialize_row(row)}\n\n"
            f"{_USER_SUFFIX}"
        )},
    ]


def build_few_shot_prompt(row: dict, examples: list) -> list:
    """``examples`` is a list of row dicts, each with a ``label_name`` key."""
    example_text = "".join(
        f"Person: {serialize_row(ex)}\nLabel: {ex['label_name']}\n\n" for ex in examples
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Here are some labeled examples:\n\n{example_text}"
            f"Now classify this person:\n\n"
            f"{serialize_row(row)}\n\n"
            f"{_USER_SUFFIX}"
        )},
    ]
