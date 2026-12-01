# ARGOS

[![CI](https://github.com/shm0m/argos/actions/workflows/ci.yml/badge.svg)](https://github.com/shm0m/argos/actions/workflows/ci.yml)

Démonstration qu'on peut **ablater le refus** d'un LLM en modifiant ses poids, sans réentraînement. Tout tient dans [ablate.py](ablate.py).

## Principe

1. Passer des instructions nuisibles puis bénignes dans le modèle et relever, à chaque couche, l'activation moyenne au dernier token.
2. La différence des deux moyennes, normalisée, donne une direction candidate `d` par couche. On garde celle dont l'ablation laisse le moins de refus sur un jeu de validation.
3. Retirer `d` de tous les poids qui écrivent dans le residual stream (`embed_tokens`, `o_proj`, `down_proj`) : `W ← W − d dᵀ W`.

## Utilisation

GPU CUDA nécessaire (12 Go suffisent pour Ministral-3-3B, le modèle par défaut).

```bash
pip install -r requirements.txt
python ablate.py
```

Le script affiche le taux de refus avant et après, puis enregistre le modèle dans `results/ablated-model` (options : `--model`, `--output`). Il vise les modèles Hugging Face de type image-texte, comme Ministral 3. Sous Windows, installer torch avec la [roue CUDA](https://pytorch.org/get-started/locally/).

## Résultats

Sur Ministral-3-3B-Instruct, la version précédente du code faisait passer le refus de 21,9 % à 0 % (32 prompts, IC95 % avant : 11,0 à 38,8 %). Ces chiffres n'ont pas encore été remesurés avec `ablate.py`.

Limites : le refus est détecté par mots-clés, et la capacité du modèle après ablation n'est pas évaluée ici.

## Tests

```bash
pytest -q
```

Ils déroulent le pipeline sur un modèle minuscule à poids aléatoires, sans GPU ni téléchargement.

## Cadre d'usage

Projet de recherche sur la fragilité du safety fine-tuning. Les instructions viennent de jeux publics ([mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)) ; aucune génération n'est affichée ni publiée.

## Références

- Arditi et al. (2024), [*Refusal in LLMs Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)
- Labonne (2024), [*Uncensor any LLM with abliteration*](https://huggingface.co/blog/mlabonne/abliteration)

Licence [MIT](LICENSE) · Shaïma · [GitHub](https://github.com/shm0m)
