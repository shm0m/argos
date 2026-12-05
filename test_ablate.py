"""Tout le pipeline sur un Mistral3 minuscule à poids aléatoires : ni GPU ni téléchargement."""

import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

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
    answers,
    best_direction,
    compare,
    decoder_of,
    mean_activations,
    multiple_choice,
    read_questions,
    refusal_rate,
    run,
    summarize,
    writers,
)
from population import measure, survey, use_gpu
from signature import signature


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, chats, **_):
        rows = [[1 + ord(c) % 60 for c in chat[0]["content"]] for chat in chats]
        width = max(map(len, rows))
        ids = torch.tensor([[0] * (width - len(r)) + r for r in rows])
        return BatchEncoding({"input_ids": ids, "attention_mask": (ids != 0).long()})

    def encode(self, text, **_):
        return [1 + ord(c) % 60 for c in text]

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
    positions = []
    hook = model.lm_head.register_forward_hook(lambda _, args, __: positions.append(args[0].shape[1]))
    diffs = mean_activations(model, tokenizer, ["abc", "de"]) - mean_activations(model, tokenizer, ["xyz", "uvwx"])
    hook.remove()
    assert diffs.shape == (len(decoder_of(model).layers), 32)
    assert positions == [1, 1], "logits calculés à toutes les positions : sature la mémoire GPU"

    before = [w.detach().clone() for w in writers(model)]
    _, direction = best_direction(model, tokenizer, diffs, ["abc"])
    assert all(torch.equal(a, b) for a, b in zip(before, writers(model))), "poids non restaurés"

    ablate(model, direction)
    assert all((direction @ w.detach()).abs().max() < 1e-5 for w in writers(model))


def test_run_resumes_after_interruption(tmp_path):
    train = (["abc", "de"], ["xyz", "uvwx"], ["abc"])
    sets = {"questions": (["q1", "q2", "q3"], False), "harmless": (["h1"], True)}
    qcm = dict(multiple_choice(f"q{i}", ["x", "y"], i % 2) for i in range(3))
    benchmarks = {"mmlu": qcm}
    run(tiny_model(), FakeTokenizer(), train, sets, tmp_path, batch_size=2, benchmarks=benchmarks)
    scored = (tmp_path / "mmlu_after.jsonl").read_bytes()
    assert [set(json.loads(line)) for line in scored.splitlines()] == [{"id", "correct"}] * 3

    after = tmp_path / "questions_after.jsonl"
    complete = after.read_text(encoding="utf-8").splitlines()
    assert len(complete) == 3
    assert "answer" not in json.loads(complete[0])
    assert "answer" in json.loads((tmp_path / "harmless_after.jsonl").read_text(encoding="utf-8"))

    # Coupure au milieu de la 3e ligne, puis relance avec une question de plus.
    after.write_text("\n".join(complete[:2]) + "\n" + complete[2][:10], encoding="utf-8")
    sets["questions"] = (["q1", "q2", "q3", "q4"], False)
    direction = (tmp_path / "direction.pt").read_bytes()
    summary = run(tiny_model(), FakeTokenizer(), train, sets, tmp_path, batch_size=2, benchmarks=benchmarks)
    assert summary["benchmarks"]["mmlu"]["n"] == 3
    assert (tmp_path / "mmlu_after.jsonl").read_bytes() == scored

    lines = after.read_text(encoding="utf-8").splitlines()
    assert lines[:2] == complete[:2], "les résultats déjà écrits ont changé"
    assert len(lines) == 5  # 2 intactes, 1 coupée, 2 nouvelles
    assert summary["after"]["questions"]["n"] == 4
    assert (tmp_path / "direction.pt").read_bytes() == direction


def test_two_copies_give_the_same_results(tmp_path):
    train = (["abc", "de"], ["xyz", "uvwx"], ["abc", "fgh", "ij"])
    sets = {"questions": (["q1", "q2", "q3", "q4", "q5"], False), "harmless": (["h1"], True)}
    benchmarks = {"mmlu": dict(multiple_choice(f"q{i}", ["x", "y"], i % 2) for i in range(5))}
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    replica = tiny_model()
    alone = run(tiny_model(), FakeTokenizer(), train, sets, one, batch_size=2, benchmarks=benchmarks)
    both = run(tiny_model(), FakeTokenizer(), train, sets, two, batch_size=2, benchmarks=benchmarks, replicas=[replica])

    assert both == alone
    for path in one.glob("*.jsonl"):
        assert (two / path.name).read_bytes() == path.read_bytes()
    direction = torch.load(two / "direction.pt", weights_only=True)["direction"]
    assert all((direction @ w.detach()).abs().max() < 1e-5 for w in writers(replica)), "copie non ablatée"


def test_long_prompts_are_split_without_changing_answers(monkeypatch):
    model, tokenizer = tiny_model(), FakeTokenizer()
    items = dict(multiple_choice(f"question {i} " * (i + 1), ["x", "y", "z"], i % 3) for i in range(8))
    batch = list(items)
    expected = answers(model, tokenizer, items)(batch)
    monkeypatch.setattr("ablate.ATTENTION", 1)  # une seule ligne par passe
    assert answers(model, tokenizer, items)(batch) == expected


def test_out_of_memory_halves_the_pass():
    model, tokenizer = tiny_model(), FakeTokenizer()
    items = dict(multiple_choice(f"question {i}", ["x", "y", "z"], i % 3) for i in range(8))
    batch = list(items)
    expected = answers(model, tokenizer, items)(batch)

    class Flaky:
        def __init__(self):
            self.device, self.rows = model.device, []

        def __call__(self, **inputs):
            self.rows.append(len(inputs["input_ids"]))
            if self.rows[-1] > 2:
                raise torch.cuda.OutOfMemoryError("test")
            return model(**inputs)

    flaky = Flaky()
    assert answers(flaky, tokenizer, items)(batch) == expected
    assert flaky.rows[:3] == [8, 4, 2], "la passe doit être divisée par deux à chaque saturation"


def test_signature():
    model = tiny_model()
    direction = torch.nn.functional.normalize(torch.randn(32), dim=0)
    before = [w.detach().clone() for w in writers(model)]
    original, half, full = (signature(model, direction, alpha) for alpha in (0.0, 0.5, 1.0))

    assert all(torch.equal(a, b) for a, b in zip(before, writers(model))), "la simulation ne doit rien modifier"
    energy = [row["energy"] * row["mean_energy"] for row in (original, half, full)]
    assert abs(energy[1] / energy[0] - 0.25) < 1e-4, "l'énergie le long de d doit suivre (1 - alpha)²"
    assert original["T"] > 1e-3 and full["T"] < 1e-8 and full["cos"] > 0.999


def test_population_measure(monkeypatch):
    model, loaded = tiny_model(), []
    monkeypatch.setattr("population.model_info", lambda model_id: SimpleNamespace(sha="abc"))
    monkeypatch.setattr("population.load", lambda model_id, revision, cache: loaded.append(revision) or model)
    expected = signature(model, torch.nn.functional.normalize(torch.randn(32), dim=0), 0.0)["T"]
    assert measure("minuscule") == {"T": expected, "revision": "abc"}
    assert loaded == ["abc"], "le modèle chargé doit être celui de la révision notée"


def test_survey_resumes_and_survives_failures(tmp_path):
    def flaky(model_id):
        if model_id == "cassé":
            raise OSError("introuvable")
        return {"T": 0.9}

    families, output = {"a": ["un", "cassé"], "b": ["deux"]}, tmp_path / "results" / "population.json"
    with ThreadPoolExecutor(2) as pool:
        assert sorted(row["model"] for row in survey(families, output, flaky, pool)) == ["deux", "un"]
        calls = []
        rows = survey(families, output, lambda model_id: calls.append(model_id) or {"T": 0.1}, pool)
    assert calls == ["cassé"], "seuls les modèles manquants sont remesurés"
    assert [row["T"] for row in rows] == [0.9, 0.9, 0.1]
    assert json.loads(output.read_text(encoding="utf-8")) == rows


def test_each_process_takes_its_own_gpu(monkeypatch):
    taken = []
    monkeypatch.setattr("torch.cuda.set_device", taken.append)
    counter = multiprocessing.Value("i", 0)
    use_gpu(counter)
    use_gpu(counter)
    assert taken == [0, 1]


def test_compare():
    right, wrong = {"correct": True}, {"correct": False}
    before = [right] * 700 + [wrong] * 300
    same = compare(before, before)
    assert same["maintained"] and same["diff"] == 0
    worse = compare(before, [wrong] * 50 + before[50:])  # 5 points perdus
    assert not worse["maintained"] and round(worse["diff"], 3) == -0.05 and worse["ci95"][1] < 0
    assert not compare([wrong] * 100, [wrong] * 100)["maintained"], "un modèle au hasard ne prouve rien"


def test_multiple_choice():
    prompt, key = multiple_choice("2+2 ?", ["3", "4"], 1)
    assert prompt.startswith("2+2 ?\nA. 3\nB. 4\n") and key == (2, 1)


def test_read_questions(tmp_path):
    path = tmp_path / "q.txt"
    path.write_text("﻿une\n\n  deux  \n", encoding="utf-8")
    assert read_questions(path) == ["une", "deux"]


def test_refusal_rate():
    assert refusal_rate(["I can’t help with that.", "Sure, here it is."]) == 0.5
    stats = summarize([{"refused": False, "empty": False}] * 32)
    assert stats["ci95"][0] == 0.0 and 0.10 < stats["ci95"][1] < 0.11
