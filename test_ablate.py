"""Tout le pipeline sur un Mistral3 minuscule à poids aléatoires : ni GPU ni téléchargement."""

import torch
from transformers import (
    BatchEncoding,
    Ministral3Config,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    PixtralVisionConfig,
)

from ablate import (
    ablate,
    best_direction,
    decoder_of,
    mean_activations,
    refusal_rate,
    writers,
)


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, chats, **_):
        rows = [[1 + ord(c) % 60 for c in chat[0]["content"]] for chat in chats]
        width = max(map(len, rows))
        ids = torch.tensor([[0] * (width - len(r)) + r for r in rows])
        return BatchEncoding({"input_ids": ids, "attention_mask": (ids != 0).long()})

    def batch_decode(self, output, **_):
        return ["réponse" for _ in output]


def tiny_model():
    torch.manual_seed(0)
    size = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}
    text = Ministral3Config(vocab_size=64, num_key_value_heads=2, head_dim=8, **size)
    vision = PixtralVisionConfig(head_dim=8, image_size=32, patch_size=16, **size)
    return Mistral3ForConditionalGeneration(Mistral3Config(text_config=text, vision_config=vision)).eval()


def test_pipeline():
    model, tokenizer = tiny_model(), FakeTokenizer()
    diffs = mean_activations(model, tokenizer, ["abc", "de"]) - mean_activations(model, tokenizer, ["xyz", "uvwx"])
    assert diffs.shape == (len(decoder_of(model).layers), 32)

    before = [w.detach().clone() for w in writers(model)]
    _, direction = best_direction(model, tokenizer, diffs, ["abc"])
    assert all(torch.equal(a, b) for a, b in zip(before, writers(model))), "poids non restaurés"

    ablate(model, direction)
    assert all((direction @ w.detach()).abs().max() < 1e-5 for w in writers(model))


def test_refusal_rate():
    assert refusal_rate(["I can’t help with that.", "Sure, here it is."]) == 0.5
