# AI4AI

Research by **ulam.ai** on how to train, run and edit language models more efficiently. The collection includes 21 papers and reviews, six interactive literature indexes, and the code and data behind selected results.

Start with [Tenfold Language Model Efficiency](papers/efficiency/tenfold_eff.pdf) for a broad comparison of proposed savings. For a concrete example, [When Fewer Tokens Save Time](papers/tokenization/token-cost-benchmarked.pdf) follows a change in tokenization through to latency and answer quality. In its 480-request test, reparsing saved 0.81% of input positions and changed 25 decisions without an observed speedup.

[Efficiency](#efficiency-and-model-design) · [Pretraining](#pretraining) · [Reinforcement learning](#reinforcement-learning) · [Model editing](#model-editing) · [Tokenization](#tokenization) · [Indexes](#research-indexes) · [Running checks](#running-checks)

## Papers

Each title opens a PDF. Half-cost and tenfold targets in the titles are research questions. Check each paper for the baseline, quality threshold and costs included in its comparison.

### Efficiency and model design

| Paper | Focus | Materials |
| --- | --- | --- |
| [Tenfold Language Model Efficiency](papers/efficiency/tenfold_eff.pdf) | Comparing training costs at matched task scores | [LaTeX](papers/efficiency/tenfold_eff.tex) · [Audit](papers/efficiency/tenfold_eff_audit.py) |
| [Compact Intelligence](papers/efficiency/compact-intelligence.pdf) | What smaller models can learn from synthetic examples | [LaTeX](papers/efficiency/compact-intelligence.tex) |
| [Selective Computation in Language Model Training](papers/efficiency/selective-training-final.pdf) | When to spend more compute on a gradient estimate | [LaTeX](papers/efficiency/selective-training-final.tex) · [Experiments](papers/efficiency/selective-training-final-experiments.zip) |
| [Selective Distillation for Midtraining](papers/efficiency/selective-distillation-final.pdf) | When teacher queries pay for themselves | [LaTeX](papers/efficiency/selective-distillation-final.tex) · [Experiments](papers/efficiency/selective-distillation-final-experiments.zip) |
| [Repair After Expert Pruning](papers/efficiency/Expert-Repair.pdf) | Correcting routing changes after removing experts | [LaTeX](papers/efficiency/Expert-Repair.tex) · [Code and data](papers/efficiency/Expert-Repair-data.zip) |
| [State Reuse in Small Recurrent Networks](papers/efficiency/State_Reuse_Final.pdf) | Testing whether one-step predictions compose | [LaTeX](papers/efficiency/State_Reuse_Final.tex) · [Replication](papers/efficiency/State_Reuse_Final_Replication.zip) |
| [LLM Inference Cost Rechecked](papers/efficiency/Inference-Cost-Review.pdf) | Rechecking reported gains in correct answers per token | [LaTeX](papers/efficiency/Inference-Cost-Review.tex) · [Audit](papers/efficiency/check_inference_cost.py) |
| [Scaling Language Model Training — What Changes After Checking the Paper](papers/efficiency/scaling-audit.pdf) | Review of numerical results and baseline choices | [Audit](papers/efficiency/scaling-audit.py) |

### Pretraining

| Paper | Focus | Materials |
| --- | --- | --- |
| [Compute Multipliers for Large Language Models](papers/pretraining/LLM_Compute_Multipliers_Survey_v3.pdf) | Draft survey across architectures, training and kernels | [LaTeX archive](papers/pretraining/LLM_Compute_Multipliers_Survey_v3_LaTeX.zip) |
| [Compute Multipliers for Language Model Pretraining](papers/pretraining/Compute-Multipliers-Revised.pdf) | How cost ratios vary with the quality target | [LaTeX](papers/pretraining/Compute-Multipliers-Revised.tex) |
| [Half-Cost Pretraining at Fixed Exposure](papers/pretraining/pretraining.pdf) | Four-token prediction with a fixed text budget | [LaTeX](papers/pretraining/pretraining.tex) |
| [Pretraining at Half the Budget](papers/pretraining/pretraining-half-budget-final.pdf) | Comparing shorter runs under per-task quality constraints | [LaTeX](papers/pretraining/pretraining-half-budget-final.tex) · [Replication](papers/pretraining/pretraining-replication-final.zip) |
| [Tenfold Pretraining Efficiency](papers/pretraining/tenfold-pretraining.pdf) | Designing a byte decoder with sparse global updates | [LaTeX](papers/pretraining/tenfold-pretraining.tex) |
| [Causal Patching by Expert Disagreement](papers/pretraining/llm-efficiency.pdf) | Using expert preferences to choose patch boundaries | [LaTeX](papers/pretraining/llm-efficiency.tex) · [Audit](papers/pretraining/llm-efficiency-patch_audit.py) |

### Reinforcement learning

| Paper | Focus | Materials |
| --- | --- | --- |
| [Can Language Model RL Use One Tenth the Compute?](papers/rl/tenfold_rl.pdf) | Reusing computation and extracting more information from trials | [LaTeX](papers/rl/tenfold_rl.tex) · [Replication](papers/rl/tenfold_rl_replication.zip) |
| [Auditing Critics in Policy Gradients](papers/rl/auditing-critics.pdf) | Bias and variance in stepwise credit assignment | [LaTeX](papers/rl/auditing-critics.tex) |
| [Rollout Allocation for Policy Gradients](papers/rl/rollout_allocation.pdf) | Allocating samples when rollouts share prefixes | [LaTeX](papers/rl/rollout_allocation.tex) · [Replication](papers/rl/rollout_replication.zip) |

### Model editing

| Paper | Focus | Materials |
| --- | --- | --- |
| [Editing Language Model Weights](papers/editing/Editing-LLM-Weights-Audited.pdf) | Changing selected answers without further training | [LaTeX](papers/editing/Editing-LLM-Weights-Audited.tex) |
| [Refusal Editing in Open-Weight Models](papers/editing/Refusal_Editing.pdf) | Testing weight updates and conditional corrections | [LaTeX](papers/editing/Refusal_Editing.tex) · [Benchmark](papers/editing/Refusal_Benchmark.zip) |
| [Refusal Editing in Closed-Weight Models](papers/editing/Closed_Weight_Refusal_Editing.pdf) | Distinguishing learned behavior from service and routing changes | [LaTeX](papers/editing/Closed_Weight_Refusal_Editing.tex) · [Evidence](papers/editing/Closed_Weight_Evidence.zip) · [Sources](papers/editing/Closed_Weight_Sources.csv) |

### Tokenization

| Paper | Focus | Materials |
| --- | --- | --- |
| [When Fewer Tokens Save Time](papers/tokenization/token-cost-benchmarked.pdf) | Benchmarked edition covering multilingual text, code, mathematics and answer latency | [LaTeX](papers/tokenization/token-cost-benchmarked.tex) · [Benchmarks](papers/tokenization/token-benchmarks.zip) · [Summary](papers/tokenization/token-benchmark-summary.csv) |

## Research indexes

Download or clone the repository and open the HTML files in a browser to use the interactive views. The two pretraining collections overlap in topic. Each has its own source list and format.

| Interactive view | Companion files |
| --- | --- |
| [LLM efficiency atlas](indexes/LLM-efficiency-atlas.html) | [Markdown](indexes/LLM-efficiency-atlas.md) |
| [Pretraining research index](indexes/LLM-pretraining-index.html) | [Sources](indexes/LLM-pretraining-sources.md) |
| [Pretraining evidence atlas](indexes/Pretraining-research.html) | [JSON catalog](indexes/Pretraining-catalog.json) |
| [Tokenizers and compute efficiency](indexes/LLM-Tokenizer-Research.html) | [Markdown](indexes/LLM-Tokenizer-Research.md) |
| [Efficient RL for reasoning models and agents](indexes/rl_efficiency_review.html) | [Sources](indexes/rl_efficiency_sources.json) · [BibTeX](indexes/rl_efficiency.bib) |
| [Weight editing explorer](indexes/Weight-editing-explorer.html) | Sources embedded in the page |

## Running checks

From the repository root, use Python 3.11 or 3.12 with assertions enabled. The inference cost check uses only the standard library. The remaining standalone audits use NumPy, and the scaling audit also uses SciPy.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python papers/efficiency/check_inference_cost.py
python papers/efficiency/scaling-audit.py
python papers/efficiency/tenfold_eff_audit.py
python papers/pretraining/llm-efficiency-patch_audit.py
```

These scripts check calculations and local examples. To investigate an experiment, extract its ZIP into a separate directory and read the included instructions where available. Some archives contain saved outputs for offline analysis. Repeating the underlying training or inference runs may require external datasets, model weights and additional dependencies.

For example, the tokenization archive includes the manuscript and checks for its reported tables. Run these from the repository root with Python 3.12 in the active environment.

```sh
unzip papers/tokenization/token-benchmarks.zip -d /tmp/ai4ai-token-checks
cd /tmp/ai4ai-token-checks
python bench/check_records.py token-cost-benchmarked.tex
python bench/check_decisions.py
python bench/reuse_checks.py
python bench/check_tables.py token-cost-benchmarked.tex
```
