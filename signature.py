"""Signature d'une ablation dans les seuls poids, pour plusieurs forces alpha (ablation simulée)."""

import argparse
import json
from pathlib import Path

import torch

from ablate import (
    MODEL,
    load_model,
    load_prompts,
    load_tokenizer,
    mean_activations,
    require_cuda,
    writers,
)

ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
CHUNK = 8192


@torch.no_grad()
def gram(model, direction=None, alpha=0.0):
    """G = somme des W Wᵀ en float64, après W - alpha d dᵀ W réarrondi au format des poids, sans toucher au modèle."""
    total = d = None
    for w in writers(model):
        if alpha and d is None:
            d = direction.to(w.device, torch.float64)
            d = d / d.norm()
        for part in w.split(CHUNK, dim=1):
            x = part.to(torch.float64, copy=True)
            if alpha:
                x = x.addr_(d, d @ x, alpha=-alpha).to(w.dtype).double()
            total = x @ x.T if total is None else total.addmm_(x, x.T)
    return total.cpu()


def signature(model, direction, alpha):
    """T = λ1/λ2 et le vecteur propre de λ1 se calculent sans d ; `energy` et `cos` comparent à d."""
    g = gram(model, direction, alpha)
    values, vectors = torch.linalg.eigh(g)
    d = direction.cpu().double()
    d = d / d.norm()
    mean = g.trace().item() / len(d)
    return {
        "alpha": alpha,
        "T": (values[0] / values[1]).item(),
        "energy": (d @ g @ d).item() / mean,
        "cos": abs(vectors[:, 0] @ d).item(),
        "mean_energy": mean,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--layer", type=int, default=14, help="couche de la direction (celle retenue par ablate.py)")
    parser.add_argument("--output", type=Path, default=Path("results/signature.json"))
    args = parser.parse_args()
    require_cuda()

    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, "cuda:0")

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
