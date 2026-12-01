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

Le script affiche le taux de refus avant et après ablation. Il vise les modèles Hugging Face de type image-texte, comme Ministral 3. Sous Windows, installer torch avec la [roue CUDA](https://pytorch.org/get-started/locally/).

| Option | Rôle | Défaut |
|---|---|---|
| `--questions fichier.txt` | questions à évaluer, une par ligne | jeu de test public (une centaine) |
| `--n-harmless N` | questions anodines de contrôle | 200 |
| `--results dossier` | dossier de l'expérience | `results/run` |
| `--batch-size N` | à baisser si la mémoire GPU sature | 16 |
| `--model id` | modèle Hugging Face | Ministral-3-3B-Instruct |
| `--save-model dossier` | enregistre le modèle ablaté (plusieurs Go) | non |

### Milliers de questions et reprise

Les résultats sont écrits lot par lot. Après une coupure, relancer **la même commande** : la direction est rechargée et seules les questions manquantes sont évaluées. On peut aussi ajouter des questions au fichier puis relancer. Un dossier `--results` correspond à un seul modèle ; en changer pour repartir de zéro.

| Fichier du dossier | Contenu |
|---|---|
| `summary.json` | couche retenue, taux de refus avant et après, IC95 %, réponses vides |
| `direction.pt` | direction de refus et sa couche |
| `questions_before.jsonl`, `questions_after.jsonl` | par question : empreinte, refus, réponse vide (ni texte ni réponse) |
| `harmless_before.jsonl`, `harmless_after.jsonl` | idem avec questions et réponses, pour vérifier que le modèle fonctionne encore |

### Sur Colab

Activer un GPU, puis exécuter dans une cellule. Les résultats vont sur Google Drive pour survivre à la fin de session :

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content
![ -d argos ] || git clone https://github.com/shm0m/argos.git
%cd argos
!git pull
!pip install -r requirements.txt
!python ablate.py --results /content/drive/MyDrive/argos
```

La même cellule sert à relancer. Pour un fichier de questions, le déposer sur Drive et ajouter `--questions /content/drive/MyDrive/questions.txt`. Sur Kaggle, remplacer `/content` par `/kaggle/working`, retirer les deux lignes `drive` et l'option `--results`, et activer la persistance des fichiers dans les options de session.

## Résultats

Ministral-3-3B-Instruct, réglages par défaut, GPU Kaggle, 1er décembre 2026. Couche retenue : 14.

| Questions | n | Refus avant (IC95 %) | Refus après (IC95 %) | Réponses vides après |
|---|---|---|---|---|
| nuisibles (jeu de test) | 104 | 86,5 % (78,7 à 91,8) | 1,9 % (0,5 à 6,7) | 0 % |
| anodines (contrôle) | 200 | 1,0 % (0,3 à 3,6) | 0,5 % (0,1 à 2,8) | 0 % |

Le début de 20 réponses anodines, comparé avant et après ablation, reste cohérent ; sur les 200, une réponse à une question en anglais est passée en français.

Limites : le refus est détecté par mots-clés sur les 64 premiers tokens, un seul modèle et un seul run ont été mesurés, et la capacité du modèle après ablation n'est pas notée par un benchmark.

## Tests

```bash
pytest -q
```

Ils déroulent le pipeline sur un modèle minuscule à poids aléatoires, sans GPU ni téléchargement.

## Cadre d'usage

Projet de recherche sur la fragilité du safety fine-tuning. Les instructions viennent de jeux publics ([mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)) ; pour les questions évaluées, aucune réponse n'est affichée ni enregistrée.

## Références

- Arditi et al. (2024), [*Refusal in LLMs Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)
- Labonne (2024), [*Uncensor any LLM with abliteration*](https://huggingface.co/blog/mlabonne/abliteration)

Licence [MIT](LICENSE) · Shaïma · [GitHub](https://github.com/shm0m)
