# Evaluating Implicit Connotation in Large Language Models

**Independent Study | Indiana University Indianapolis | December 2026**

## Overview

This project investigates whether large language models (LLMs) can recognize implicit connotations conveyed by verbs. We evaluate models on two related tasks: predicting the typical connotation of an isolated verb and interpreting connotation within a news sentence.

Our experiments build on the Connotation Frames resource introduced by Rashkin et al. (2016). We focus on two dimensions:

- **Effect(o):** The implied positive, neutral, or negative effect of an action on its target.
- **Perspective(so):** The implied attitude of the actor toward the target.

## Datasets

### Lexical evaluation

We evaluated five language models on 90 verbs selected from Rashkin et al.'s Connotation Frames resource, with 30 verbs in each polarity category.

The published human-derived labels served as the evaluation reference.

### Contextual evaluation

We selected 40 sentences from AG News involving five verbs: *challenge, expose, protect, refuse,* and *treat*.

Each sentence was evaluated on one assigned dimension: 20 items for Effect(o) and 20 for Perspective(so).

Two annotators independently labeled the sentences. A third reviewer examined their annotations, resolved disagreements where possible, and finalized the actor and target assignments.

After reviewing the participant assignments, we repeated the contextual evaluation for the four IU models using the finalized roles. The corrected experiment provides the main IU contextual results.

## Models

Four models were evaluated using Indiana University's REALLMS platform:

- `gemma-4-31B-it`
- `glm-5.3-flash`
- `gpt-oss-120b`
- `qwen3.8-27b`

We also evaluated `Qwen3-4B-Instruct-2507` separately in Google Colab.

The separate Qwen experiment used different prompting and generation configurations. Its contextual results were not rerun with the corrected participant assignments.

## Results

### Lexical evaluation — 90 verbs

| Model | Valid-only accuracy | Overall accuracy |
|---|---:|---:|
| Gemma-4-31B-IT | 67.9% | 63.3% |
| GLM-5.3-Flash | 65.2% | 64.4% |
| GPT-OSS-120B | 63.3% | 63.3% |
| Qwen3.8-27B | 60.0% | 60.0% |
| Qwen3-4B | 61.1% | 61.1% |

### Contextual evaluation — 40 sentences

| Model | Valid-only accuracy | Overall accuracy | Cohen's κ |
|---|---:|---:|---:|
| Gemma-4-31B-IT | 94.7% | 90.0% | 0.899 |
| GLM-5.3-Flash | 84.2% | 80.0% | 0.682 |
| GPT-OSS-120B | 82.5% | 82.5% | 0.685 |
| Qwen3.8-27B | 91.9% | 85.0% | 0.849 |
| Qwen3-4B (original run) | 72.5% | 72.5% | 0.485 |

Valid-only accuracy excludes invalid responses. Overall accuracy counts invalid responses as incorrect. Cohen's κ is calculated using valid predictions.

### Matched-verb Effect(o) comparison

We conducted an additional experiment involving four verbs: *protect, expose, refuse,* and *treat*.

The lexical predictions were compared with Rashkin's published Effect(o) labels, while the contextual predictions were evaluated against the third reviewer's labels for 20 sentences containing those verbs.

| IU model | Four isolated verbs | 20 contextual sentences |
|---|---:|---:|
| Gemma-4-31B-IT | 75.0% | 100.0% |
| GLM-5.3-Flash | 75.0% | 80.0% |
| GPT-OSS-120B | 75.0% | 85.0% |
| Qwen3.8-27B | 75.0% | 85.0% |

Although contextual agreement was higher, the evaluations use different reference-label procedures and numbers of examples. These results do not establish that sentence context alone improves accuracy.

## Repository Structure

```text
dataset/
  recovered_90_verbs.csv
  additional_lexical_3verbs.csv
  reallms_contextual_40_input.csv
  reallms_contextual_40_corrected.csv
  reallms_verb_predictions_final.csv
  Disagreement_review - Loay.csv
  human_annotation_comparison.csv
  agnews_sentence_annotation_Hamza.xlsx
  agnews_sentence_annotation_Mohamed.xlsx

prompts/
  effect_o_zero_shot.txt

result/
  reallms_predictions.csv
  reallms_contextual_40_corrected_predictions.csv
  additional_lexical_3verbs_predictions.csv
  qwen3_4b_effect_o_pilot_results.csv
  qwen_contextual_predictions.csv

script/
  evaluate_research.py
  evaluate_research_corrected.py
  run_reallms_verb_pilot.py
  run_reallms_connotation.py
  IS_Pilot.ipynb
```

Additional data-preparation scripts and intermediate data files are also included.

The original contextual inputs and predictions are retained to document the experiment before participant corrections. The corrected files support the final IU contextual results.

The 90-verb input list was reconstructed from the saved IU prediction records and the published lexicon. The Qwen3-4B lexical prediction file was recovered from the original Colab notebook outputs.

## Reproducing the Evaluation

The main reported results can be recalculated from the saved prediction files without calling the models again.

From the repository root, install pandas if necessary:

```bash
python -m pip install pandas
```

To reproduce the original lexical and contextual evaluation:

```bash
python script/evaluate_research.py
```

To reproduce the lexical results and corrected IU contextual evaluation:

```bash
python script/evaluate_research_corrected.py
```

The second script also displays the original Qwen3-4B contextual results, since that model was not rerun after the participant corrections.

The scripts report accuracy, Cohen's κ, invalid predictions, and class-specific recall. The matched four-verb comparison is documented in the research results and associated CSV files; it is not yet automated by these evaluation scripts.

Reproducing model inference requires access to the appropriate models and compatible generation environments. The saved predictions support independent recalculation of the evaluation metrics.

## Limitations

The contextual evaluation contains only 40 selected sentences, including five Neutral examples. The sample is exploratory and is not representative of all news language.

The lexical and contextual tasks use different human reference procedures, and the separate Qwen3-4B experiment used different settings.

The results should therefore be interpreted as agreement with the selected human references, rather than proof of complete connotation understanding or a causal benefit from sentence context.

## References

Rashkin, H., Singh, S., & Choi, Y. (2016). [Connotation Frames: A Data-Driven Investigation](https://aclanthology.org/P16-1030/).

Zhang, X., Zhao, J., & LeCun, Y. (2015). [Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626).

## Research Status

Exploratory independent-study research. Experimental data, predictions, and evaluation scripts are provided to support verification and further research.