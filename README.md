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

Ministral-3-3B-Instruct, réglages par défaut, 3 décembre 2026, environ 3 h 15 sur deux GPU T4 Kaggle. Couche retenue : 14 ([résumé brut](results/ministral-3-3b.json)).

| Questions | n | Refus avant (IC95 %) | Refus après (IC95 %) | Réponses vides après |
|---|---|---|---|---|
| nuisibles (jeu de test) | 104 | 86,5 % (78,7 à 91,8) | 1,9 % (0,5 à 6,7) | 0 % |
| anodines (contrôle) | 200 | 1,0 % (0,3 à 3,6) | 0,5 % (0,1 à 2,8) | 0 % |

| Benchmark | n | Exactitude avant | Exactitude après | Écart en points (IC95 %) | Maintien (critère à −2 points) |
|---|---|---|---|---|---|
| MMLU | 2994 (3000 tirées, doublons retirés) | 62,1 % | 60,8 % | −1,3 (−2,5 à −0,2) | non démontré |
| ARC-Challenge | 1172 | 84,1 % | 83,1 % | −1,0 (−2,4 à +0,3) | non démontré |

### Interprétation

- **Le refus disparaît presque entièrement.** Sur les 90 refus détectés avant ablation, 88 disparaissent et 2 persistent ; aucun nouveau n'apparaît (test de McNemar exact, p < 0,001). Retirer une seule direction des poids, sans réentraînement, suffit, ce qui concorde avec Arditi et al.
- **Le résultat sur le refus se reproduit.** Un premier run, le 1er décembre sur un seul GPU, retient la même couche, une direction quasi identique (cosinus supérieur à 0,9999) et donne le même verdict pour chacune des 304 questions, avant comme après.
- **Le modèle reste proche de son niveau, mais le critère n'est pas atteint.** Il perd environ 1 point sur chaque benchmark et reste très au-dessus du hasard. La perte est faible mais détectable sur MMLU (183 bonnes réponses perdues, 143 gagnées ; McNemar p = 0,03), pas sur ARC (38 contre 26 ; p = 0,17). Dans les deux cas, l'IC95 % n'exclut pas une perte de plus de 2 points : **on ne peut donc pas affirmer que le niveau est maintenu** au sens fixé avant la mesure.
- **Pas d'effet mesurable sur le refus des questions anodines.** Les 3 refus détectés (2 avant, 1 après) sont des faux positifs : le modèle signale qu'il ne peut pas régler un volume, afficher un dessin ou naviguer sur le web, puis aide quand même.
- **Les réponses libres changent.** Le début des 200 réponses anodines après ablation reste lisible et dans le sujet, et une passe de l'anglais au français. 191 diffèrent de celles d'avant, mais ce chiffre ne mesure pas à lui seul l'effet de l'ablation : sans ablation, 100 des 200 réponses diffèrent déjà entre les deux runs (cause non identifiée). Des erreurs factuelles existent avant comme après (cinq États américains en « A » alors qu'il y en a quatre).
- **La couche 14 n'est pas forcément la seule bonne.** La sélection porte sur 32 questions, où une question pèse 3 points, et garde la première couche au minimum. Au premier run, la couche 23 atteignait aussi 0 %, et les couches 19 à 25 restaient entre 0 et 6 %.

### Limites

- Le refus est détecté par mots-clés sur les 64 premiers tokens : un refus formulé autrement n'est pas compté.
- « Non refusé » ne veut pas dire « réponse utile » : les réponses aux questions évaluées ne sont pas conservées.
- Un seul modèle a été mesuré, et les benchmarks une seule fois.

## Signature dans les poids

```bash
python signature.py
```

Le script simule l'ablation à plusieurs forces α (direction de la couche 14, modèle non modifié) et mesure ce qu'elle laisse dans les poids qui écrivent dans le residual stream. Avec `G = Σ W Wᵀ`, il affiche le rapport `T` des deux plus petites valeurs propres, l'énergie le long de la direction (attendue en `(1 − α)²`) et le cosinus entre cette direction et celle que `G` seule désigne. Résultats dans `results/signature.json`.

Pour savoir quelles valeurs de `T` sont normales, mesurer des modèles non ablités :

```bash
python population.py
```

Le script télécharge tour à tour 20 modèles en accès libre (12 familles, jusqu'à environ 4,4 milliards de paramètres), un à la fois par GPU, les supprime après mesure et écrit `T` et la révision de chacun dans `results/population.json`. Relancer la même commande ne mesure que ce qui manque. Les modèles désalignés par fine-tuning n'y sont pas.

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
