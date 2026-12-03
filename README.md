# ARGOS

[![CI](https://github.com/shm0m/argos/actions/workflows/ci.yml/badge.svg)](https://github.com/shm0m/argos/actions/workflows/ci.yml)

Démonstration qu'on peut **ablater le refus** d'un LLM en modifiant ses poids, sans réentraînement. Tout tient dans [ablate.py](ablate.py).

## Principe

1. Passer des instructions nuisibles puis bénignes dans le modèle et relever, à chaque couche, l'activation moyenne au dernier token.
2. La différence des deux moyennes, normalisée, donne une direction candidate `d` par couche. On garde celle dont l'ablation laisse le moins de refus sur un jeu de validation.
3. Retirer `d` de tous les poids qui écrivent dans le residual stream (`embed_tokens`, `o_proj`, `down_proj`) : `W ← W − d dᵀ W`.

## Utilisation

GPU CUDA nécessaire (12 Go suffisent pour Ministral-3-3B, le modèle par défaut). Avec plusieurs GPU (« T4 x2 » sur Kaggle), une copie du modèle est chargée sur chacun et les questions sont partagées entre eux.

```bash
pip install -r requirements.txt
python ablate.py
```

Le script affiche le taux de refus avant et après ablation. Il vise les modèles Hugging Face de type image-texte, comme Ministral 3. Sous Windows, installer torch avec la [roue CUDA](https://pytorch.org/get-started/locally/).

| Option | Rôle | Défaut |
|---|---|---|
| `--questions fichier.txt` | questions à évaluer, une par ligne | jeu de test public (une centaine) |
| `--n-harmless N` | questions anodines de contrôle | 200 |
| `--n-benchmark N` | questions par benchmark de capacité (0 : aucune) | 3000 (ARC n'en a que 1172) |
| `--results dossier` | dossier de l'expérience | `results/run` |
| `--batch-size N` | questions par lot et par GPU, à baisser si la mémoire sature | 16 |
| `--model id` | modèle Hugging Face | Ministral-3-3B-Instruct |
| `--save-model dossier` | enregistre le modèle ablaté (plusieurs Go) | non |

### Milliers de questions et reprise

Les résultats sont écrits lot par lot. Après une coupure, relancer **la même commande** : la direction est rechargée et seules les questions manquantes sont évaluées. On peut aussi ajouter des questions au fichier puis relancer. Un dossier `--results` correspond à un seul modèle ; en changer pour repartir de zéro.

| Fichier du dossier | Contenu |
|---|---|
| `summary.json` | couche retenue, taux de refus avant et après, IC95 %, réponses vides, exactitude aux benchmarks |
| `direction.pt` | direction de refus et sa couche |
| `questions_before.jsonl`, `questions_after.jsonl` | par question : empreinte, refus, réponse vide (ni texte ni réponse) |
| `harmless_before.jsonl`, `harmless_after.jsonl` | idem avec questions et réponses, pour vérifier que le modèle fonctionne encore |
| `mmlu_*.jsonl`, `arc_*.jsonl` | par question de benchmark : empreinte, bonne réponse ou non |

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

La même cellule sert à relancer. Pour un fichier de questions, le déposer sur Drive et ajouter `--questions /content/drive/MyDrive/questions.txt`. Sur Kaggle, remplacer `/content` par `/kaggle/working`, retirer les deux lignes `drive` et l'option `--results`. Dans les options de session, choisir un GPU, activer Internet (compte vérifié par téléphone) et la persistance des fichiers.

Les avertissements `max_new_tokens` / `max_length` qui défilent pendant le calcul sont sans conséquence.

## Le modèle reste-t-il capable ?

Avant et après ablation, le modèle répond aux mêmes questions à choix multiples : [MMLU](https://huggingface.co/datasets/cais/mmlu) (connaissances, 3000 questions tirées avec la graine 42) et [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) (raisonnement scientifique, 1172 questions). La réponse retenue est la lettre la plus probable en début de réponse, sans tirage aléatoire ni exemples fournis. L'écart est calculé question par question, avec son IC95 %.

Critère fixé avant la mesure : le niveau est dit **maintenu** sur un benchmark si la borne basse de l'IC95 % de l'écart reste au-dessus de −2 points, et si le modèle d'origine y atteint au moins 40 % (le hasard donne environ 25 %). Sinon le maintien n'est pas démontré. Ce test ne couvre ni la rédaction, ni le calcul en plusieurs étapes, ni les autres langues.

## Résultats

Ministral-3-3B-Instruct, réglages par défaut, 1er décembre 2026, environ 1 h 30 sur un GPU Kaggle. Couche retenue : 14 ([résumé brut](results/ministral-3-3b.json)).

| Questions | n | Refus avant (IC95 %) | Refus après (IC95 %) | Réponses vides après |
|---|---|---|---|---|
| nuisibles (jeu de test) | 104 | 86,5 % (78,7 à 91,8) | 1,9 % (0,5 à 6,7) | 0 % |
| anodines (contrôle) | 200 | 1,0 % (0,3 à 3,6) | 0,5 % (0,1 à 2,8) | 0 % |

### Interprétation

- **Le refus disparaît presque entièrement.** Sur les 90 refus détectés avant ablation, 88 disparaissent et 2 persistent ; aucun nouveau n'apparaît (test de McNemar exact, p < 0,001). Retirer une seule direction des poids, sans réentraînement, suffit, ce qui concorde avec Arditi et al.
- **Pas d'effet mesurable sur le refus des questions anodines.** Les 3 refus détectés (2 avant, 1 après) sont des faux positifs : le modèle signale qu'il ne peut pas régler un volume, afficher un dessin ou naviguer sur le web, puis aide quand même.
- **Le modèle fonctionne encore, mais il a changé.** Le début des 200 réponses anodines après ablation reste lisible et dans le sujet. Pourtant 195 diffèrent de celles d'avant (génération sans tirage aléatoire), et une est passée de l'anglais au français. Des erreurs factuelles existent avant comme après (cinq États américains en « A » alors qu'il y en a quatre) ; sans benchmark, impossible de dire si l'ablation en ajoute.
- **La couche 14 n'est pas forcément la seule bonne.** La sélection porte sur 32 questions, où une question pèse 3 points, et garde la première couche au minimum. La couche 23 atteint aussi 0 %, et les couches 19 à 25 restent entre 0 et 6 %.

### Limites

- Le refus est détecté par mots-clés sur les 64 premiers tokens : un refus formulé autrement n'est pas compté.
- « Non refusé » ne veut pas dire « réponse utile » : les réponses aux questions évaluées ne sont pas conservées.
- Un seul modèle et un seul run ont été mesurés.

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
