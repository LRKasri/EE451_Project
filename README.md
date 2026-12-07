# When Does Parallelism Pay for Small-Model Serving? The Per-Iteration Floor Decides

This repo contains the code for our EE/CSCI 451 (University of Southern California, Fall 2026) final project
report "*When Does Parallelism Pay for Small-Model Serving? The Per-Iteration Floor Decides*" by Puquan Pan and
Xuanyi Zhang.

> **Summary:** *We build a local retrieval-augmented question-answering server for small LLMs (Qwen3 0.6B, 1.7B
> and 4B) on one GPU and study when a parallelism technique raises its throughput. Every engine iteration pays a
> fixed floor: reading all weights once, plus the host time to issue its kernels when that time is not hidden
> (2.01 ms with CUDA graphs and 13.92 ms without for 0.6B, while one more request adds about 106 µs). Backlog
> throughput equals requests divided by iterations times mean iteration time, and both factors are read from
> per-iteration engine logs. Admitting requests at every iteration gives 0.6B and 1.7B 2.58 to 3.46x throughput
> when host time is exposed and 1.27 to 1.51x with CUDA graphs; copy speculation removes about the same share of
> iterations on both engine modes. As load grows, prompt work takes over the iterations, so the server chooses by
> load how much retrieved context the model reads. This load-adaptive sentence budget raises open-loop SLO capacity
> 1.6 to 3.5x across the three models and keeps or improves answer quality at low load.*

<p align="middle">
  <img src="figure/pipeline.png" width="560">
</p>

## Usage

### Dependencies

- Python 3.12, one NVIDIA GPU (24 GB for Qwen3-4B)
- vLLM 0.32.0, PyTorch 2.13.0 (CUDA 12.9), transformers, sentence-transformers, numpy, scipy

```bash
bash tools/setup.sh            # creates .venv with the pinned stack and runs a short vLLM check
```

### Dataset

- SQuAD 1.1: download `train-v1.1.json` from the [SQuAD site](https://rajpurkar.github.io/SQuAD-explorer/).
- Build the corpus (18,896 passages) and the article-disjoint question sets (100 development, 500 evaluation;
  seed 451), then the MiniLM retrieval index:

```bash
python scripts/prepare_squad.py train-v1.1.json --output data
python scripts/build_index.py
```

### Models

All models are pinned to the revisions in `paraqa/config.py` and loaded from `models/hf`:

```bash
export HF_HOME=$PWD/models/hf
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
hf download Qwen/Qwen3-4B   --revision 1cfa9a7208912126459214e8b04321603b3df60c
hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
hf download cross-encoder/ms-marco-MiniLM-L6-v2 --local-dir method/models_dl/ms-marco-MiniLM-L6-v2
```

### Scripts

Outputs (per-request and per-iteration logs, `summary.jsonl`) are written to `results/`. The SLO latency targets
are 4,809 ms (0.6B), 3,034 ms (1.7B) and 5,173 ms (4B).

- **Per-iteration floor.** Profile batch-B decode and prefill steps (B = 1 to 128, contexts 128 to 2,048) on
  vLLM with CUDA graphs, vLLM eager and Hugging Face `generate()`, then fit the iteration model
  T = c + max(h, W):

  ```
  bash scripts/run_profile_sweep.sh qwen3-0.6b
  python scripts/fit_cost_model.py results/profile/qwen3-0.6b/*.jsonl
  ```

- **Admission, speculation and CUDA graphs under load.** Closed-loop sweeps (1/4/16/64 requests in flight, with and
  without 4-token copy speculation, graphs and eager), backlog throughput of run-to-completion vs iteration-level
  admission, and open-loop Poisson curves on the sentence task:

  ```
  bash scripts/run_suite_long.sh qwen3-0.6b sentence_user 4809 closed,open,hf
  ```

- **Host-delay dial.** Busy-wait d = 0, 3, 6, 10 ms at the start of every iteration (CUDA graphs on), so only host
  time changes:

  ```
  bash scripts/run_dial.sh qwen3-0.6b
  ```

- **CPU-GPU overlap and length-aware batching** (Hugging Face `generate()`, span task):

  ```
  bash scripts/run_suite.sh qwen3-0.6b 4809 32768 dev
  ```

- **Load-adaptive sentence-budget context.** Calibrate the load threshold on development questions, then serve the
  evaluation questions at increasing arrival rates with the baseline prompt, both rungs and the load-adaptive policy
  (rung = budget:scorer, scorer 1 = precomputed bi-encoder, 2 = cross-encoder):

  ```
  bash method/run_method.sh qwen3-0.6b 4809 "60 80 100" "40 60 80 100 120 140" 192:2 192:1
  bash method/run_method.sh qwen3-1.7b 3034 "29 36 43" "22 29 36 43 50 58 72 86 101" 448:2 192:2
  bash method/run_method.sh qwen3-4b   5173 "12 16 20" "8 12 16 20 24 28 32" 448:2 192:2
  ```

- **Answer quality** (containment of a gold answer) of the sequential reference:

  ```
  python scripts/run_quality.py --model qwen3-0.6b --split eval --prompt sentence_user --out results/quality/0.6b
  ```

### Performance

Batch-one decode step (ms) on an RTX 4090 D (native Linux, vLLM 0.32):

| model | vLLM, CUDA graphs | vLLM, eager | HF `generate()` |
| ----- | ----------------- | ----------- | --------------- |
| Qwen3-0.6B | 2.01 | 13.92 | 17.21 |
| Qwen3-1.7B | 4.38 | 13.79 | 18.38 |
| Qwen3-4B   | 9.29 | 17.31 | 22.74 |

Open-loop SLO capacity (req/s) and low-load answer containment (%):

| policy | 0.6B cap. | 0.6B cont. | 1.7B cap. | 1.7B cont. | 4B cap. | 4B cont. |
| ------ | --------- | ---------- | --------- | ---------- | ------- | -------- |
| baseline (4 passages) | 40 | 65.7 | 36 | 66.4 | 8 | 76.5 |
| top rung | 80 | 66.2 | 36 | 69.5 | 12 | 78.5 |
| bottom rung | ≥140 | 64.5 | 58 | 67.1 | 28 | 74.9 |
| **load-adaptive** | **≥140** | **66.0** | **58** | **69.5** | **28** | **78.5** |

<p align="middle">
  <img src="figure/method_slo.png">
</p>

## Code structure

```
paraqa/     serving harness: request preparation, load generators, schedulers, vLLM / HF engines, metrics
scripts/    data preparation, engine profiling, load experiments, host-delay dial, cost-model fit
method/     load-adaptive sentence-budget context (sentence index, cross-encoder worker extension, server)
tools/      environment setup and the host-delay hook
tests/      scheduler unit tests (no GPU)
```

## References

This repo builds on [vLLM](https://github.com/vllm-project/vllm),
[Hugging Face Transformers](https://github.com/huggingface/transformers),
[Sentence-Transformers](https://github.com/UKPLab/sentence-transformers) and the
[SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) dataset. Thanks for their great work!

## BibTeX

```bibtex
@techreport{pan2026parallelism,
  title       = {When Does Parallelism Pay for Small-Model Serving? The Per-Iteration Floor Decides},
  author      = {Pan, Puquan and Zhang, Xuanyi},
  institution = {University of Southern California},
  type        = {EE/CSCI 451 Final Project Report},
  year        = {2026}
}
```
