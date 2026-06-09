# PI-PRISM

PI-PRISM implements prompt-invariant hidden-state features for hallucination detection. It treats semantically equivalent prompts as intervention environments, computes prompt-wise truthfulness directions, extracts a shared direction with SVD, selects layers by salience and invariance, then trains a lightweight classifier on low-dimensional projection features.

This implementation only uses hidden states. It does not use attention, Laplacian features, attention graphs, or spectral attention features.

## Environment

Use the original PRISM environment when possible:

```bash
conda activate PRISM
cd /home/nlp/PRISM/PRISM1
```

Required packages include `torch`, `transformers`, `tqdm`, `numpy`, and `scikit-learn`.

## Data

Default data is copied into:

```text
data/true_false/
```

Each file may be JSON or JSONL. Each example must contain one of `statement`, `text`, or `claim`, plus a binary `label`, where `1` means true and `0` means false.

## Prompts

Prompts live in:

```text
configs/pi_prism_prompts.json
```

Every prompt must contain `[statement]`.

## Single-Domain Debug

```bash
python scripts/pi_prism/01_extract_multi_prompt_hidden.py \
  --model_path /home/nlp/Models/LLaMA2-7B-Chat \
  --data_file data/true_false/animals.json \
  --prompt_file configs/pi_prism_prompts.json \
  --output_dir outputs/pi_prism_debug/hidden/animals \
  --max_samples 20 \
  --batch_size 1 \
  --device cuda \
  --dtype float16

python scripts/pi_prism/02_compute_invariant_subspace.py \
  --hidden_file outputs/pi_prism_debug/hidden/animals/hidden_states.pt \
  --output_dir outputs/pi_prism_debug/subspace/animals \
  --top_k 5 \
  --score_mode salience_x_invariance \
  --skip_embedding_layer true

python scripts/pi_prism/03_build_projection_features.py \
  --hidden_file outputs/pi_prism_debug/hidden/animals/hidden_states.pt \
  --subspace_file outputs/pi_prism_debug/subspace/animals/subspace.pt \
  --output_file outputs/pi_prism_debug/features/animals/features.pt \
  --use_top_k 5 \
  --prompt_pool average

python scripts/pi_prism/04_train_eval_projection_classifier.py \
  --train_feature outputs/pi_prism_debug/features/animals/features.pt \
  --test_feature outputs/pi_prism_debug/features/animals/features.pt \
  --classifier logistic_regression \
  --output_file outputs/pi_prism_debug/results/animals_self_test.json
```

## Cross-Domain Experiment

```bash
python scripts/pi_prism/05_run_cross_domain_experiments.py \
  --model_path /home/nlp/Models/LLaMA2-7B-Chat \
  --data_root data/true_false \
  --domains animals,cities,companies,elements,facts,inventions \
  --prompt_file configs/pi_prism_prompts.json \
  --output_root outputs/pi_prism \
  --top_k 5 \
  --score_mode salience_x_invariance \
  --prompt_pool average \
  --classifier logistic_regression \
  --max_samples -1 \
  --device cuda

python scripts/pi_prism/06_summarize_results.py \
  --output_root outputs/pi_prism
```

## Ablations

Use `--score_mode salience`, `--score_mode invariance`, or `--score_mode salience_x_invariance`.

Use `--top_k 1`, `--top_k 3`, `--top_k 5`, or `--top_k 10`.

## Prompt Robustness

```bash
python scripts/pi_prism/07_prompt_robustness_experiment.py \
  --model_path /home/nlp/Models/LLaMA2-7B-Chat \
  --data_root data/true_false \
  --domains animals,cities,companies,elements,facts,inventions \
  --prompt_file configs/pi_prism_prompts.json \
  --train_prompt_ids 0,1,2,3,4 \
  --test_prompt_ids 5,6,7,8,9 \
  --output_root outputs/pi_prism_prompt_robustness \
  --top_k 5 \
  --score_mode salience_x_invariance
```

## Outputs

Key files:

```text
hidden/*/hidden_states.pt
subspace/*/subspace.pt
subspace/*/layer_scores.csv
subspace/*/summary.json
features/*/*/features.pt
results/*.json
tables/cross_domain_accuracy.csv
```

All scripts support `--overwrite`; without it, existing outputs are skipped.

## Common Errors

`Both positive and negative samples are required.` means the selected debug subset contains only one label. Increase `--max_samples`.

CUDA memory errors can often be reduced by keeping `--batch_size 1`, using fewer samples for debug, or setting `CUDA_VISIBLE_DEVICES` before running.

If a model has no pad token, the script uses the EOS token for padding.
