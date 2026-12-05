"""T = λ1/λ2 dans les seuls poids de modèles non ablités : la population à laquelle comparer un suspect."""

import argparse
import json
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

from ablate import require_cuda
from signature import gram

FAMILIES = {
    "Ministral-3": [
        "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        "mistralai/Ministral-3-3B-Base-2512",
        "mistralai/Ministral-3-3B-Reasoning-2512",
    ],
    "Qwen2.5": [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-3B",
    ],
    "Qwen3": ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Base"],
    "Qwen2.5-VL": ["Qwen/Qwen2.5-VL-3B-Instruct"],
    "Qwen3-VL": ["Qwen/Qwen3-VL-4B-Instruct"],
    "SmolLM2": ["HuggingFaceTB/SmolLM2-1.7B-Instruct"],
    "SmolLM3": ["HuggingFaceTB/SmolLM3-3B"],
    "Phi": ["microsoft/Phi-3.5-mini-instruct", "microsoft/Phi-4-mini-instruct"],
    "Granite": ["ibm-granite/granite-3.3-2b-instruct"],
    "OLMo-2": ["allenai/OLMo-2-0425-1B-Instruct"],
    "TinyLlama": ["TinyLlama/TinyLlama-1.1B-Chat-v1.0"],
    "Falcon3": ["tiiuae/Falcon3-3B-Instruct"],
}


def use_gpu(counter):
    """Au démarrage, chaque processus prend le GPU suivant."""
    with counter.get_lock():
        torch.cuda.set_device(counter.value)
        counter.value += 1


def load(model_id, revision, cache):
    device = f"cuda:{torch.cuda.current_device()}"
    options = {"revision": revision, "dtype": "auto", "device_map": device, "cache_dir": cache}
    try:
        return AutoModelForImageTextToText.from_pretrained(model_id, **options)
    except ValueError:
        return AutoModelForCausalLM.from_pretrained(model_id, **options)


def measure(model_id):
    torch.cuda.empty_cache()
    revision = model_info(model_id).sha
    with tempfile.TemporaryDirectory() as cache:
        values = torch.linalg.eigvalsh(gram(load(model_id, revision, cache)))
    return {"T": (values[0] / values[1]).item(), "revision": revision}


def attempt(measure, model_id):
    try:
        return measure(model_id)
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"{type(error).__name__}: {error}") from None


def survey(families, output, measure, pool):
    """Mesure chaque modèle une fois, en écrivant au fur et à mesure ; relancer reprend ce qui manque."""
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["model"] for row in rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    todo = {
        pool.submit(attempt, measure, model_id): (family, model_id)
        for family, models in families.items()
        for model_id in models
        if model_id not in done
    }
    for future in as_completed(todo):
        family, model_id = todo[future]
        try:
            row = {"family": family, "model": model_id} | future.result()
        except Exception as error:  # noqa: BLE001
            print(f"échec  {model_id} : {error}", flush=True)
            continue
        rows.append(row)
        output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"{row['T']:.3f}  {model_id}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/population.json"))
    args = parser.parse_args()
    require_cuda()

    gpus = torch.cuda.device_count()
    print(f"GPU utilisés : {gpus}", flush=True)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(gpus, context, initializer=use_gpu, initargs=(context.Value("i", 0),)) as pool:
        rows = survey(FAMILIES, args.output, measure, pool)
    if not rows:
        raise SystemExit("aucun modèle mesuré")
    lowest = {}
    for row in sorted(rows, key=lambda row: row["T"]):
        lowest.setdefault(row["family"], row)
    print("\nT le plus bas par famille :")
    for family, row in lowest.items():
        print(f"{row['T']:.3f}  {family} ({row['model']})")
    total = sum(map(len, FAMILIES.values()))
    print(f"\n{len(rows)}/{total} modèles mesurés, {len(lowest)} familles ; résultats dans {args.output}")


if __name__ == "__main__":
    main()
