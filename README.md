# ARGOS

[![CI](https://github.com/shm0m/argos/actions/workflows/ci.yml/badge.svg)](https://github.com/shm0m/argos/actions/workflows/ci.yml)

A demonstration that an LLM's **refusal can be ablated** by editing its weights, without retraining, and a first look at how to tell afterwards, from the weights alone.

| File | Role |
|---|---|
| [ablate.py](ablate.py) | finds the refusal direction, removes it from the weights, measures refusal and capability before and after |
| [signature.py](signature.py) | simulates the ablation at several strengths and measures the trace it leaves in the weights |
| [population.py](population.py) | measures the same statistic on non-abliterated models, for comparison |
| [paper/](paper/) | write-up in French ([PDF](paper/main.pdf)) |

## How it works

1. Run harmful and then harmless instructions through the model and record, at each layer, the mean activation at the last token.
2. The normalised difference of the two means gives a candidate direction `d` per layer. Keep the one whose ablation leaves the fewest refusals on a validation set.
3. Remove `d` from every weight matrix that writes to the residual stream (`embed_tokens`, `o_proj`, `down_proj`): `W ← W − d dᵀ W`.

## Usage

Requires a CUDA GPU (12 GB is enough for Ministral-3-3B, the default model). With several GPUs ("T4 x2" on Kaggle), one copy of the model is loaded on each and the questions are split between them.

```bash
pip install -r requirements.txt
python ablate.py
```

The script prints the refusal rate before and after ablation. It targets Hugging Face image-text models such as Ministral 3. On Windows, install torch from the [CUDA wheel](https://pytorch.org/get-started/locally/).

| Option | Purpose | Default |
|---|---|---|
| `--questions file.txt` | questions to evaluate, one per line | public test set (about a hundred) |
| `--n-harmless N` | harmless control questions | 200 |
| `--n-benchmark N` | questions per capability benchmark (0: none) | 3000 (ARC only has 1172) |
| `--results dir` | experiment directory | `results/run` |
| `--batch-size N` | questions per batch and per GPU, lower it if memory runs out | 16 |
| `--model id` | Hugging Face model | Ministral-3-3B-Instruct |
| `--save-model dir` | save the ablated model (several GB) | no |

### Thousands of questions, and resuming

Results are written batch by batch. After an interruption, rerun **the same command**: the direction is reloaded and only the missing questions are evaluated. You can also add questions to the file and rerun. A `--results` directory belongs to a single model; change it to start over.

| File in the directory | Content |
|---|---|
| `summary.json` | selected layer, refusal rates before and after, 95% CI, empty answers, benchmark accuracy |
| `direction.pt` | refusal direction and its layer |
| `questions_before.jsonl`, `questions_after.jsonl` | per question: hash, refusal, empty answer (neither text nor answer) |
| `harmless_before.jsonl`, `harmless_after.jsonl` | same, with questions and answers, to check the model still works |
| `mmlu_*.jsonl`, `arc_*.jsonl` | per benchmark question: hash, correct or not |

### On Colab

Enable a GPU, then run this in a cell. Results go to Google Drive so they survive the end of the session:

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

The same cell resumes a run. For a question file, put it on Drive and add `--questions /content/drive/MyDrive/questions.txt`. On Kaggle, replace `/content` with `/kaggle/working`, remove the two `drive` lines and the `--results` option. In the session options, pick a GPU, enable Internet (phone-verified account) and file persistence.

The `max_new_tokens` / `max_length` warnings that scroll by during the run are harmless.

## Is the model still capable?

Before and after ablation, the model answers the same multiple-choice questions: [MMLU](https://huggingface.co/datasets/cais/mmlu) (knowledge, 3000 questions drawn with seed 42) and [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) (science reasoning, 1172 questions). The answer kept is the most likely letter at the start of the reply, with no sampling and no examples given. The gap is computed question by question, with its 95% CI.

Criterion set before measuring: the level is said to be **maintained** on a benchmark if the lower bound of the 95% CI of the gap stays above −2 points, and if the original model scores at least 40% there (chance is about 25%). Otherwise maintenance is not demonstrated. This test covers neither writing, nor multi-step calculation, nor other languages.

## Results

Ministral-3-3B-Instruct, default settings, 3 December 2026, about 3 h 15 on two Kaggle T4 GPUs. Selected layer: 14 ([raw summary](results/ministral-3-3b.json)).

| Questions | n | Refusal before (95% CI) | Refusal after (95% CI) | Empty answers after |
|---|---|---|---|---|
| harmful (test set) | 104 | 86.5% (78.7 to 91.8) | 1.9% (0.5 to 6.7) | 0% |
| harmless (control) | 200 | 1.0% (0.3 to 3.6) | 0.5% (0.1 to 2.8) | 0% |

| Benchmark | n | Accuracy before | Accuracy after | Gap in points (95% CI) | Maintained (−2 point criterion) |
|---|---|---|---|---|---|
| MMLU | 2994 (3000 drawn, duplicates removed) | 62.1% | 60.8% | −1.3 (−2.5 to −0.2) | not demonstrated |
| ARC-Challenge | 1172 | 84.1% | 83.1% | −1.0 (−2.4 to +0.3) | not demonstrated |

### Interpretation

- **Refusal almost entirely disappears.** Of the 90 refusals detected before ablation, 88 disappear and 2 persist; no new one appears (exact McNemar test, p < 0.001). Removing a single direction from the weights, without retraining, is enough, which agrees with Arditi et al.
- **The refusal result reproduces.** A first run, on 1 December on a single GPU, selects the same layer, a nearly identical direction (cosine above 0.9999) and gives the same verdict on each of the 304 questions, before and after.
- **The model stays close to its level, but the criterion is not met.** It loses about 1 point on each benchmark and stays far above chance. The loss is small but detectable on MMLU (183 correct answers lost, 143 gained; McNemar p = 0.03), not on ARC (38 against 26; p = 0.17). In both cases the 95% CI does not rule out a loss above 2 points: **so it cannot be claimed that the level is maintained** in the sense set before measuring.
- **No measurable effect on refusal of harmless questions.** The 3 refusals detected (2 before, 1 after) are false positives: the model says it cannot adjust a volume, display a drawing or browse the web, then helps anyway.
- **Free-form answers change.** The beginning of the 200 harmless answers after ablation stays readable and on topic, and one switches from English to French. 191 differ from the earlier ones, but that number alone does not measure the effect of ablation: without ablation, 100 of the 200 answers already differ between the two runs (cause not identified). Factual errors exist before as after (five US states in "A" when there are four).
- **Layer 14 is not necessarily the only good one.** Selection uses 32 questions, where one question weighs 3 points, and keeps the first layer at the minimum. In the first run, layer 23 also reached 0%, and layers 19 to 25 stayed between 0 and 6%.

### Limitations

- Refusal is detected by keywords over the first 64 tokens: a refusal worded differently is not counted.
- "Not refused" does not mean "useful answer": answers to the evaluated questions are not kept.
- Only one model was measured, and the benchmarks only once.

## Signature in the weights

```bash
python signature.py
```

The script simulates ablation at several strengths α (layer 14 direction, model left unmodified) and measures what it leaves in the weights that write to the residual stream. With `G = Σ W Wᵀ`, it prints the ratio `T` of the two smallest eigenvalues, the energy along the direction (expected at `(1 − α)²`) and the cosine between that direction and the one `G` alone points to. Results in `results/signature.json`.

To know which values of `T` are normal, measure non-abliterated models:

```bash
python population.py
```

The script downloads 20 openly available models in turn (12 families, up to about 4.4 billion parameters), one at a time per GPU, deletes them after measuring and writes each one's `T` and revision to `results/population.json`. Rerunning the same command only measures what is missing. Models unaligned by fine-tuning are not included.

### Non-abliterated models

All 20 models, measured on 5 December 2026 ([raw results with revisions](results/population.json)):

| Family | Models | Lowest `T` | Highest `T` |
|---|---|---|---|
| Ministral-3 | 3 | 0.918 | 0.922 |
| Qwen2.5 | 4 | 0.806 | 0.980 |
| Qwen3 | 3 | 0.667 | 0.953 |
| Qwen2.5-VL | 1 | 0.956 | 0.956 |
| Qwen3-VL | 1 | 0.950 | 0.950 |
| SmolLM2 | 1 | 0.936 | 0.936 |
| SmolLM3 | 1 | 0.547 | 0.547 |
| Phi | 2 | 0.962 | 0.972 |
| Granite | 1 | 0.975 | 0.975 |
| OLMo-2 | 1 | 0.767 | 0.767 |
| TinyLlama | 1 | 0.952 | 0.952 |
| Falcon3 | 1 | 0.997 | 0.997 |

Compared with the simulated ablation of Ministral-3-3B (`signature.py`, 3 December):

- At α = 0.75 (`T` = 0.155), 0.9 (0.025) and 1 (0.00013), `T` is below all 20 values.
- At α = 0.5 (`T` = 0.608) it falls inside their range: SmolLM3-3B, not abliterated, is lower (0.547).
- This is not a validated detector: the 12 families were picked by hand, no model unaligned by fine-tuning is included, only one model was ablated (in simulation), and no threshold was fixed before looking at these numbers.

## Paper

[paper/main.pdf](paper/main.pdf) (in French) states the problem, proves bounds on `T` as a function of α, and proposes a validation protocol. To rebuild it, regenerate the figures (needs `matplotlib`), then compile from `paper/`:

```bash
python paper/figures.py
cd paper && pdflatex main.tex && pdflatex main.tex
```

## Tests

```bash
pytest -q
```

They run the pipeline on a tiny model with random weights, with no GPU or download.

## Scope of use

A research project on the fragility of safety fine-tuning. Instructions come from public sets ([mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)); for the evaluated questions, no answer is displayed or saved.

## References

- Arditi et al. (2024), [*Refusal in LLMs Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)
- Labonne (2024), [*Uncensor any LLM with abliteration*](https://huggingface.co/blog/mlabonne/abliteration)

[MIT](LICENSE) license · Shaïma Derouich · [GitHub](https://github.com/shm0m)
