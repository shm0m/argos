"""Signature d'une ablation dans les seuls poids, pour plusieurs forces alpha (ablation simulée)."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from ablate import MODEL, load_prompts, mean_activations, writers

ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
CHUNK = 8192  # colonnes traitées à la fois : l'embedding entier en float64 pèserait 3 Go


@torch.no_grad()
def signature(model, direction, alpha):
    """Simule W - alpha d dᵀ W sans toucher au modèle, puis analyse G = somme des W Wᵀ.

    T = λ1/λ2 et le vecteur propre de λ1 se calculent sans connaître d ; `energy` et `cos`
    comparent à d pour évaluer le détecteur.
    """
    total = 0
    for w in writers(model):
        d = direction.to(w.device, torch.float64)
        d = d / d.norm()
        for part in w.split(CHUNK, dim=1):
            x = part.double()
            # Réarrondi au format des poids : un auditeur verrait aussi cette erreur de stockage.
            x = (x - alpha * torch.outer(d, d @ x)).to(w.dtype).double()
            total = total + x @ x.T
    total = total.cpu()
    values, vectors = torch.linalg.eigh(total)
    d = direction.cpu().double()
    d = d / d.norm()
    mean = total.trace().item() / len(d)
    return {
        "alpha": alpha,
        "T": (values[0] / values[1]).item(),
        "energy": (d @ total @ d).item() / mean,
        "cos": abs(vectors[:, 0] @ d).item(),
        "mean_energy": mean,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--layer", type=int, default=14, help="couche de la direction (celle retenue par ablate.py)")
    parser.add_argument("--output", type=Path, default=Path("results/signature.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Aucun GPU CUDA détecté (sur Colab ou Kaggle, activer un accélérateur GPU).")

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0").eval()

    harmful, harmless, *_ = load_prompts(0)
    diffs = mean_activations(model, tokenizer, harmful) - mean_activations(model, tokenizer, harmless)
    direction = diffs[args.layer] / diffs[args.layer].norm()

    rows = []
    print("alpha |        T | énergie sur d | attendue (1-alpha)² |   cos")
    for alpha in ALPHAS:
        rows.append(signature(model, direction, alpha))
        row, expected = rows[-1], (1 - alpha) ** 2 * rows[0]["energy"]
        print(f"{alpha:5.2f} | {row['T']:.2e} | {row['energy']:13.2e} | {expected:19.2e} | {row['cos']:.4f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model, "layer": args.layer, "rows": rows}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"résultats dans {args.output}")


if __name__ == "__main__":
    main()
