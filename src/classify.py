"""LLM text classification for banking customer messages.

The prompt building, the API call and the validation of the answer live here, so that the
notebooks and the tests use exactly the same code.
"""
import json
import time

DEFAULT_MODEL = "openai/gpt-oss-120b"
INVALID = "INVALID"


def build_prompt(text, labels, descriptions=None):
    """Prompt for one message.

    Without descriptions: the zero-shot prompt from notebook 02 (labels in one line).
    With descriptions (dict label -> sentence): the prompt from notebook 03.
    """
    if descriptions:
        cats = "\n".join(f"- {lab}: {descriptions[lab]}" for lab in labels)
        return (
            "Classify the banking customer message into exactly one category.\n"
            f"Categories:\n{cats}\n\n"
            'Answer only with JSON: {"label": "<category>"}\n\n'
            f"Message: {text}"
        )
    return (
        "Classify the banking customer message into exactly one category.\n"
        f"Categories: {', '.join(labels)}\n"
        'Answer only with JSON: {"label": "<category>"}\n\n'
        f"Message: {text}"
    )


def parse_label(content, labels):
    """Read the label from the model's answer. Anything that is not valid JSON with one of
    the allowed labels becomes INVALID, so it is counted as an error instead of being skipped."""
    try:
        label = json.loads(content)["label"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return INVALID
    return label if label in labels else INVALID


def classify(client, text, labels, descriptions=None, model=DEFAULT_MODEL):
    """Call the LLM once. Returns (label, seconds, input tokens, output tokens)."""
    start = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": build_prompt(text, labels, descriptions)}],
        response_format={"type": "json_object"},   # force valid JSON
        temperature=0,                              # reproducible answers
        reasoning_effort="low",                     # fewer reasoning tokens, lower latency
    )
    seconds = time.time() - start
    label = parse_label(resp.choices[0].message.content, labels)
    return label, seconds, resp.usage.prompt_tokens, resp.usage.completion_tokens
