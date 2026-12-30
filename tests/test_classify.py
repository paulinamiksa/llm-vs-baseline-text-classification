"""Unit tests for src/classify.py. They never call the real API: the Groq client is replaced
by a small fake object that returns a prepared answer."""
from types import SimpleNamespace

from src.classify import INVALID, build_prompt, classify, parse_label

LABELS = ["card_arrival", "exchange_rate", "top_up_failed"]


# --- parse_label ---------------------------------------------------------------

def test_valid_answer_returns_label():
    assert parse_label('{"label": "exchange_rate"}', LABELS) == "exchange_rate"


def test_label_outside_the_list_is_invalid():
    assert parse_label('{"label": "card_lost"}', LABELS) == INVALID


# TODO (your turn): broken JSON, JSON without the "label" key, JSON that is not a dict


# --- build_prompt --------------------------------------------------------------

def test_zero_shot_prompt_contains_all_labels_and_the_message():
    prompt = build_prompt("Where is my card?", LABELS)
    assert all(lab in prompt for lab in LABELS)
    assert prompt.endswith("Message: Where is my card?")


# TODO (your turn): the prompt with descriptions contains every description


# --- classify with a fake client ----------------------------------------------

class FakeClient:
    """Mimics client.chat.completions.create(...) and remembers the arguments it got."""

    def __init__(self, content):
        self.content = content
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(prompt_tokens=185, completion_tokens=105),
        )


def test_classify_returns_label_and_tokens():
    client = FakeClient('{"label": "card_arrival"}')
    label, seconds, tin, tout = classify(client, "Where is my card?", LABELS)
    assert (label, tin, tout) == ("card_arrival", 185, 105)
    assert seconds >= 0


# TODO (your turn): classify uses temperature 0 and JSON mode (check client.calls[0])
# TODO (your turn): an invalid answer from the fake client gives INVALID
