# Evaluating Implicit Connotation in Large Language Models

**Independent Study | Indiana University Indianapolis | December 2026**

This project studies whether instruction-following large language models (LLMs) can identify **implicit connotations**: attitudes and effects suggested by an action even when they are not stated directly. We evaluate two related tasks using the Connotation Frames resource of Rashkin et al. (2016) and a small, human-annotated sample of sentences from AG News.

## Research questions

1. Can LLMs reproduce published human judgments about the typical effect of an isolated verb?
2. Can LLMs identify implied effects and attitudes when a verb occurs in a real sentence?
3. What do model disagreements, human annotation uncertainty, and invalid responses reveal about evaluation reliability?

## Tasks and data

**Lexical task.** We selected **90 verbs** from the published Connotation Frames resource: 30 each with Positive, Neutral, and Negative reference labels for **Effect(o)**, the implied effect of an event on its target.

**Contextual task.** We searched AG News for occurrences of 19 selected verbs, yielding 12,476 candidate sentences (12,467 after cleaning and deduplication). Sentence embeddings and clustering supported selection of 20 diverse contexts per verb (380 candidates). We then constructed an exploratory set of **40 sentences** involving five verbs: *challenge, expose, protect, refuse,* and *treat*. Of these 40 evaluation items, **20 were assigned Effect(o)** and **20 Perspective(so)** (the actor's implied attitude toward the target). This was a deliberately selected sample, not a random sample representative of all news text.

Two annotators independently labeled the 40 assigned items and checked the actor and target. A third reviewer examined their judgments and supplied reviewed labels. The third reviewer's labels are the primary contextual reference; a provisional human-majority comparison is reported separately. The initial annotators agreed on 27 of 39 comparable items (69.2%).

## Models

Four models were evaluated through Indiana University's REALLMS platform:

- `gemma-4-31B-it`
- `glm-5.3-flash`
- `gpt-oss-120b`
- `qwen3.8-27b`

A separate experiment evaluated `Qwen3-4B-Instruct-2507`. The separate Qwen run used a related but not identical contextual prompt and different generation settings, so scores should not be interpreted as a fully controlled model comparison. The experiments used prompting rather than task-specific fine-tuning.

## Main findings

- In the lexical evaluation, the four IU models' reported agreement with the published reference labels ranged from **60.0% to 67.9%**; the separate Qwen3-4B run achieved **61.1%**.
- In the contextual evaluation, agreement with the third reviewer's labels ranged from **80.0% to 94.4%** for valid IU-model outputs; Qwen3-4B achieved **72.5%**.
- Models sometimes agreed with each other while disagreeing with the published labels, and Neutral cases were particularly challenging.
- Contextual scores are **not evidence of a causal improvement from adding context**: the two evaluations used different examples, dimensions, and human reference procedures.

**Verification status:** The IU lexical summary statistics were recovered from an earlier analysis and must be independently checked against the raw 90-verb prediction records before an external research submission. Invalid outputs and the small contextual sample also limit interpretation.

## Repository contents

The public repository is intended to include:

- `data/`: the final lexical and contextual evaluation inputs, and human annotation records where sharing is permitted;
- `prompts/`: prompts used for the final experiments;
- `scripts/`: data preparation and annotation-analysis scripts required for reproduction;
- `run_reallms_connotation.py` and `run_reallms_verb_pilot.py`: model evaluation scripts;
- `results/`: raw predictions and final analyses, including invalid outputs;
- `paper/`: the research report, if included.

Not every intermediate candidate file is needed in the public repository. **File availability and exact paths should be checked against the final published tree.**

## Reproducibility

1. Install the Python dependencies used by the retained scripts (record their verified versions in `requirements.txt`).
2. Obtain the source data in accordance with the original dataset licenses and access terms.
3. Inspect the retained scripts and prompts for the required paths, model access, and configuration.
4. Recreate the evaluation inputs or use the released final inputs, then run the lexical and contextual model evaluations.
5. Recalculate agreement scores from the saved predictions, preserving invalid responses and the distinction between reviewed labels and provisional majority labels.

Exact shell commands and software versions will be added once the scripts and dependencies are verified. Access to IU REALLMS may be required to rerun the IU models; saved predictions permit offline analysis.

## Data sharing and privacy

Do not commit API keys, access tokens, local credentials, or private IU infrastructure configuration. Check the redistribution terms of Connotation Frames and AG News before publishing their contents. Obtain consent before publicly sharing annotators' identifiable files; anonymize filenames and metadata if appropriate.

## References

- Rashkin, H., Singh, S., & Choi, Y. (2016). [Connotation Frames: A Data-Driven Investigation](https://aclanthology.org/P16-1030/). ACL.
- Sap, M., Prasettio, M. C., Holtzman, A., Rashkin, H., & Choi, Y. (2017). [Connotation Frames of Power and Agency in Modern Films](https://aclanthology.org/D17-1247/). EMNLP.
- Zhang, X., Zhao, J., & LeCun, Y. (2015). [Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626). NeurIPS. (AG News dataset source.)

## Status

Exploratory independent-study research. The repository is a research artifact, not a validated benchmark or a claim of causal effects from context.
