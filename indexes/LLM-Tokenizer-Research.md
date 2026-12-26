# Tokenizers and compute efficiency in language models

20 December 2026  ·  254 entries  ·  195 distinct paper links  ·  181 GitHub repositories

## Findings

For general English, the most persuasive controlled results here save about a quarter to a third of tokens. Reductions over half are concentrated in specialized representations and model changes. Different methods save compute in different parts of a request.

### General English · 30% shorter sequences

**CoBPE**  ·  [Paper](https://arxiv.org/abs/2610.05597) · [schwartz-lab-NLP/cobpe](https://github.com/schwartz-lab-NLP/cobpe)

At 780M and 1.3B, CoBPE gained 1.2 points on average at matched training compute. It combines lexical items with punctuation and grammatical modifiers. The model must learn to predict these together.

### Measured English time · 24.6% less time

**Thunder-Tok**  ·  [Paper](https://arxiv.org/html/2506.15138v2)

A 560M model on one RTX 5090 processed the same 1,000 English targets in 187.43 seconds vs 248.65 for BPE and 196.74 for SuperBPE. The time per token barely changed. This isolates encoding length from open-ended task quality.

### Smaller model · 9B beat 27B on one test

**Gemma 2 · language adaptation by embedding relearning**  ·  [Paper](https://aclanthology.org/2026.eacl-long.357/)

On multilingual math the adapted 9B scored 30.4%, up from 16.4%. The original 27B reached 22.4% and adapted 27B reached 32.2%. Both vocabulary choice and embedding training changed.

### Pretraining · ~48% less training time

**PatchTrain · patch-level training**  ·  [Paper](https://arxiv.org/abs/2407.12665) · [shaochenze/PatchTrain](https://github.com/shaochenze/PatchTrain)

For two thirds of the data, train on groups of four tokens. Finish at full resolution. At 2.7B, six-task accuracy averaged 53.5% vs 53.1%. The 0.523× time estimate combines measured stage throughputs. Deployment is unchanged.

### Structured responses · ~2× faster generation

**TASC-ft**  ·  [Paper](https://arxiv.org/html/2602.24174v1)

On EUR-LEX, 1,000 new entries reduced validation label tokens by about 62%. Fine-tuned Qwen2.5-0.5B generated labels about twice as fast at similar F1. A 7B Mistral model saved much less time.

### Multilingual transfer · 54% shorter on XCOPA

**ZeTT · Zero-Shot Tokenizer Transfer**  ·  [Paper](https://arxiv.org/abs/2405.07883) · [bminixhofer/zett](https://github.com/bminixhofer/zett)

A hypernetwork built new Mistral-7B embeddings. Average XCOPA accuracy rose 54.6% to 57.1% over nine languages. Five other languages lost 8–15 points on multilingual MMLU.

### Model memory · 48% fewer inference FLOPs

**SCONE**  ·  [Paper](https://arxiv.org/html/2502.01637v3) · [llmsresearch/scone](https://github.com/llmsresearch/scone)

The 1B model averaged 57.0% over six tests vs 56.8% for a 1.9B model. Its cache needed 7.67 TB on disk. The 1.3B option tied the larger model with 41.76 GB of host RAM. Both lowered time per token by about a quarter.

### Active model size · +5.4 points over dense

**N-gram PLE**  ·  [Paper](https://arxiv.org/abs/2612.13575)

With a 1B backbone, retrieving short token patterns at many layers raised the mean over 11 tasks. The equally sized Engram addition gained 0.7 points. Extra lookup parameters consume memory. The SSD experiment is preliminary.

### Document retrieval · 70% fewer operations

**OSCAR**  ·  [Paper](https://arxiv.org/abs/2504.07109) · [naver/pisco](https://github.com/naver/pisco)

Across six retrieval tests, the 7B model needed 6.15 vs 20.33 trillion operations including the compressor. Both scored 68%. The 24B baseline also scored 68%, so this test does not show that compression closed a size gap.

### Agents using search · 56% less elapsed time

**Coca-Cola**  ·  [Paper](https://arxiv.org/abs/2611.06500) · [THU-Agent/Coca-cola](https://github.com/THU-Agent/Coca-cola)

With GLM-4.7-Flash and a GLM-Z1-9B compressor on 2Wiki, agent tokens fell 89.24%, time fell from 106.37 to 46.83 seconds and exact match rose 26.5% to 28%. Tool output is passed as learned vectors.

### Reasoning · 73% fewer output tokens

**Extra-CoT**  ·  [Paper](https://proceedings.mlr.press/v306/tang26h.html) · [Mwie1024/Extra-CoT](https://github.com/Mwie1024/Extra-CoT)

After training a model to choose its reasoning budget, Qwen3-1.7B went from 1,675 to 452 tokens on MATH-500 at 64.2% vs 64.8% accuracy. A fixed aggressive budget achieved only 47.8%.

### Long cached prompts · 2.1–2.4× faster first token

**GraphTok**  ·  [Paper](https://arxiv.org/abs/2610.13325) · [Msiavashi/GraphTok](https://github.com/Msiavashi/GraphTok)

A GPU tokenizer produced the same token IDs and cut the mean wait before the first token in prefix-cached vLLM. This addresses repeated input processing. The model still writes the same number of output tokens.

### Unchanged target · 2.4–5.1× throughput

**DFlash**  ·  [Paper](https://arxiv.org/html/2602.06036v2) · [z-lab/dflash](https://github.com/z-lab/dflash)

On one B200 using Qwen3-8B and SGLang, the target verified blocks from a smaller draft model. Speedups for HumanEval and MATH-500 varied with concurrency. Compare against an optimized server with the same sampling settings.

### Negative result · 20–80% longer runs

**Beyond Token Savings**  ·  [Paper](https://arxiv.org/abs/2609.32961)

On Terminal-Bench, some Qwen policies that used one-third as many tokens took longer. Agent retries, tools, cache misses and extra compression calls can overwhelm an apparent saving.

## How to choose an experiment

### I can train a new language model

Compare BPE and SuperBPE at equal vocabulary size first. Use the same raw validation text. If you can modify the output layer, add CoBPE. Evaluate patch training in a separate run.

- SuperBPE · [Paper](https://arxiv.org/html/2503.13423v3) · [PythonNut/superbpe](https://github.com/PythonNut/superbpe)
- CoBPE · [Paper](https://arxiv.org/abs/2610.05597) · [schwartz-lab-NLP/cobpe](https://github.com/schwartz-lab-NLP/cobpe)
- PatchTrain · patch-level training · [Paper](https://arxiv.org/abs/2407.12665) · [shaochenze/PatchTrain](https://github.com/shaochenze/PatchTrain)
- FLORES tokenizer validation · [edu-llm/tokenizer-flores-validation](https://github.com/edu-llm/tokenizer-flores-validation)
- Compute Optimal Tokenization · [Paper](https://arxiv.org/abs/2605.01188) · [facebookresearch/compute-optimal-tokenization](https://github.com/facebookresearch/compute-optimal-tokenization)

### I can fine-tune an open model

Measure fragmentation in your languages and recurring output formats. Add stable phrases, protect values and identifiers, then compare against a control using the same extra training budget.

- ZeTT · Zero-Shot Tokenizer Transfer · [Paper](https://arxiv.org/abs/2405.07883) · [bminixhofer/zett](https://github.com/bminixhofer/zett)
- AgentVocab · [Paper](https://proceedings.mlr.press/v306/bian26c.html) · [Starry-159/AgentVocab](https://github.com/Starry-159/AgentVocab)
- TASC-ft · [Paper](https://arxiv.org/html/2602.24174v1)
- Liquid AI in-place expansion · [Paper](https://arxiv.org/html/2607.15232v1)
- VocabX · [Report](https://huggingface.co/blog/Dharma-AI/vocabx-vocabulary-specialization)

### I have a GPU server and want the same output distribution

Measure the time before generation and the time spent generating separately. If tokenizing long repeated prompts dominates, test exact front ends. If generation dominates, test a compatible verified drafter.

- GraphTok · [Paper](https://arxiv.org/abs/2610.13325) · [Msiavashi/GraphTok](https://github.com/Msiavashi/GraphTok)
- Delta Tokenizer · [Paper](https://arxiv.org/abs/2610.19801) · [asu-idi/toktier](https://github.com/asu-idi/toktier)
- DFlash · [Paper](https://arxiv.org/html/2602.06036v2) · [z-lab/dflash](https://github.com/z-lab/dflash)
- EAGLE-3 · [Paper](https://arxiv.org/abs/2503.01840) · [SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE)
- Speculative decoding in vLLM · [Paper](https://arxiv.org/abs/2601.11580)

### I only have a hosted text API

Measure usage after the provider tokenizes the final messages. Try selecting useful context and compacting repeated data fields. Test exact copying, missing keys and cache hits. Keep an uncompressed fallback.

- TOON and TRON evaluation · [Paper](https://arxiv.org/abs/2605.29676) · [toon-format/toon](https://github.com/toon-format/toon)
- SWE-Pruner · [Paper](https://arxiv.org/abs/2601.16746) · [Ayanami1314/swe-pruner](https://github.com/Ayanami1314/swe-pruner)
- LLMLingua-2 · [Paper](https://arxiv.org/abs/2403.12968) · [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)
- Code-Compression Bench · [daseinlabs/code-compression-bench](https://github.com/daseinlabs/code-compression-bench)
- Beyond Token Savings · [Paper](https://arxiv.org/abs/2609.32961)

### I need a smaller model to match a larger one

Run an adapted larger model as a control. Compare dense and active parameters, extra CPU RAM or SSD, pretraining work and quality on unfamiliar tasks. Look at per-task regressions.

- Gemma 2 · language adaptation by embedding relearning · [Paper](https://aclanthology.org/2026.eacl-long.357/)
- SCONE · [Paper](https://arxiv.org/html/2502.01637v3) · [llmsresearch/scone](https://github.com/llmsresearch/scone)
- H-Net · [Paper](https://arxiv.org/abs/2507.07955) · [goombalab/hnet](https://github.com/goombalab/hnet)
- Chorus · [Paper](https://arxiv.org/abs/2611.23386) · [dualverse-ai/chorus](https://github.com/dualverse-ai/chorus)
- MultiLevelOT · [Paper](https://arxiv.org/abs/2412.14528) · [2018cx/Multi-Level-OT](https://github.com/2018cx/Multi-Level-OT)
- Byte-Prefix Marginalization (BPM) · [Report](https://bpm-opd.github.io/) · [K1XE/BPM](https://github.com/K1XE/BPM)

### I want to challenge a result

Use controlled checkpoints, verify round trips and run task-level comparisons. Inspect independent reproductions and check whether heavy compression breaks retrieval of recent or rare facts.

- TokSuite · [Paper](https://arxiv.org/abs/2512.20757) · [r-three/TokSuite](https://github.com/r-three/TokSuite)
- TokEval · [Paper](https://arxiv.org/abs/2608.18062) · [cimeister/tokenizer-intrinsic-evals](https://github.com/cimeister/tokenizer-intrinsic-evals)
- Tokenizer Myths and Where to Find Them · [Paper](https://arxiv.org/abs/2611.04215)
- Engram on small Qwen models · [Repository](https://github.com/t-hertel/Engram/blob/main/paper.md) · [t-hertel/Engram](https://github.com/t-hertel/Engram)
- TorchTune BLT retrofit · [ianbarber/ttblt](https://github.com/ianbarber/ttblt)
- Soft compression under new knowledge · [Paper](https://arxiv.org/abs/2612.00825)

## Benchmark protocol

1. **Fix the unit of work.** Pin one raw corpus and a held-out task set. Separate English, multilingual text, code, math, JSON and long retrieval inputs. Count common text in bytes and tokens. Test lossless round trips where promised.
2. **Use the right controls.** For pretraining run equal-FLOP and equal-raw-data comparisons. Record updates and effective context in bytes. For retrofits use the same starting weights, examples and fine-tuning budget, including the original tokenizer control.
3. **Time complete requests.** On the same hardware and engine report median and p95 latency, first-token delay, output characters per second, throughput, peak GPU memory, host RAM and disk. Repeat at one request and at the intended concurrency with cache cold and warm.
4. **Measure the same capability.** Use paired tasks, accuracy by domain, exact copying and tool success. Pick a tolerable accuracy loss in advance. Use uncertainty intervals and multiple seeds. A non-significant difference alone cannot establish equivalence.
5. **Charge for failures.** Divide total device time or total expense, including setup amortization, retries, tools and compressors, by the number of tasks solved. Compare that number with the baseline and inspect failures that changed sides.

## Coverage and limitations

Compiled on 20 December 2026. The literature search covered arXiv, conference proceedings, ACL Anthology, project reports, code repositories and independent tests. The year refers to the linked research or edition. Undated repositories are labeled n.d.

Entries cover approaches, tools and checks. A shared study can have two implementation records. The 195 distinct paper links exclude blogs, repository-only reports and reading lists. The 181 GitHub projects are counted by owner and repository, including supporting tools and independent implementations. Bibliographies linked by other sites are excluded from these totals.

The figures are reported results, with straightforward conversions and rounded ratios. No model was trained, no benchmark was rerun and no linked package was installed. Source links to preprints may change as authors revise them. A paper listing does not imply peer review.

GitHub labels describe the link check only. Page viewed means a public project page or file was retrieved. Archived projects are marked where the page displayed an archive notice. Owner listing and indexed denote indirect evidence. Code completeness, licensing and reproduction still need review.

Where an abstract page was unavailable, the source was located through search indexing or an alternate edition. These entries are marked in the catalog. No link means no implementation is linked here. Some papers and their code use different project names.

Token count is a sequence statistic. FLOPs count operations. Throughput measures work per second. Time to first token covers the wait before output begins. End-to-end time includes the rest of the response. Numbers across different studies are not directly comparable.

## Directory

- [Segmentation](#segmentation) (31)
- [Multilingual](#multilingual) (11)
- [Vocabulary transfer](#vocabulary-transfer) (11)
- [Domain adaptation](#domain-adaptation) (14)
- [Byte models](#byte-models) (23)
- [Latent grouping](#latent-grouping) (13)
- [Embedding design](#embedding-design) (10)
- [Sparse memory](#sparse-memory) (17)
- [Distillation](#distillation) (12)
- [Prompt compression](#prompt-compression) (9)
- [Structured inputs](#structured-inputs) (2)
- [Latent context](#latent-context) (11)
- [Reasoning](#reasoning) (7)
- [Verified decoding](#verified-decoding) (6)
- [Tokenizer engines](#tokenizer-engines) (27)
- [Evaluation tools](#evaluation-tools) (14)
- [Evaluation studies](#evaluation-studies) (16)
- [Experimental code](#experimental-code) (12)
- [Reading lists](#reading-lists) (8)

## Segmentation

### CoBPE · 2026

**Token count** · [Paper](https://arxiv.org/abs/2610.05597) · [schwartz-lab-NLP/cobpe](https://github.com/schwartz-lab-NLP/cobpe)

Combines a base word with modifiers such as articles and punctuation. The model predicts these components jointly. At 780M and 1.3B parameters, 30% shorter sequences and +1.2 mean downstream points vs BPE at matched training compute.

*Limit.* Requires new input embeddings and joint output prediction. Paper training scripts available. README lists weights as forthcoming.

### SuperBPE · 2025

**Token count** · [Paper](https://arxiv.org/html/2503.13423v3) · [PythonNut/superbpe](https://github.com/PythonNut/superbpe)

Learn subwords first and then let merges cross spaces to encode frequent phrases. At 8B, about 18.3 kB fit in 3,000 vs 4,096 tokens. The mean over 30 tests rose from 39.8 to 43.8. The more aggressive setting used 2,756.

*Limit.* The strongest score used 27% fewer tokens. Shorter training sequences and more updates also helped. HumanEval pass@10 fell 15.9 to 13.4.

### BottomUpLL · 2026

**Analysis** · [Paper](https://aclanthology.org/2026.emnlp-main.2307/)

Builds a vocabulary by adding merges selected for their gain in unigram likelihood. At 32k entries on 47,384 held-out documents, 4.496 bytes per token vs 4.549 for BPE and 3.937 for UnigramLM.

*Limit.* Bottom-up methods often improved bits per byte relative to top-down ones. BLiMP showed no consistent advantage.

### BPE merge-budget selection · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2610.26225)

Treats vocabulary size as a model selection problem using corpus statistics. Synthetic text can help estimate rare pair frequencies. The authors report smaller models with little downstream degradation across several corpora, particularly useful for limited training data.

*Limit.* Fewer vocabulary entries can make sequences longer. Measure total cost before deployment.

Source via index or alternate edition

### CNF-MCE · 2026

**Token count** · [Paper](https://arxiv.org/abs/2610.01127)

Counts candidate substrings, filters them by actual use and finds the lowest-cost segmentation globally. At 250k entries on English web text, compression rate rose 30% vs qwen250k, equivalent to about 23% fewer tokens.

*Limit.* At 1.8B and 8B, the 11-task average was comparable to BPE. A larger vocabulary can raise the output cost.

Source via index or alternate edition

### ConvexTok · 2026

**Token count** · [Paper](https://arxiv.org/abs/2605.22821) · [JanTempus/tokenisation_lp](https://github.com/JanTempus/tokenisation_lp)

Uses a linear program to choose the vocabulary as a whole, with a bound on how much further it could improve. On held-out ClimbMix at 32k vocabulary, the deterministic variant used 53.9 vs 54.5 tokens per line for BPE.

*Limit.* The bound concerns its training objective. Gains on the CORE task suite were less consistent than gains in bits per byte.

### JOLT · 2026

**Token count** · [Paper](https://arxiv.org/abs/2607.23362)

Optimizes the vocabulary under the constraint that greedy longest-match decoding must reproduce the selected segmentation. At 32k and 64k vocabulary sizes, the largest held-out gain was 0.78% fewer tokens than BPE across four training scopes.

*Limit.* Only a small gap remained under this decoding rule. Other segmentation rules have different limits.

Source via index or alternate edition

### MDL-SG · 2026

**Quality** · [Paper](https://arxiv.org/abs/2609.31705)

Checks merges on a separate sample and stops when the surviving candidates no longer reduce held-out description length. On WikiText-103, a 2M TinyGPT reached 3.244 test bits per character vs 3.289 for SG-BPE and 3.349 for frequency BPE.

*Limit.* Only 500 updates per model. Plain BPE compressed the text more.

Source via index or alternate edition

### MinGram · 2026

**Token count** · [Paper](https://arxiv.org/abs/2606.27019) · [sanderland/script_tok](https://github.com/sanderland/script_tok)

Seeds a unigram model with BPE, chooses the shortest token path, breaks ties by likelihood and prunes once. Beat BPE and standard Unigram on compression across six languages. Unigram variants including MinGram beat BPE on bits per byte.

*Limit.* Bits per byte measures prediction quality on text. Reasoning and latency need separate tests.

### MorphBPE · 2026

**Quality** · [Paper](https://aclanthology.org/2026.findings-acl.2068/)

Blocks merges that cross morpheme boundaries during tokenizer training, retaining the usual BPE encoding routine. In 300M and 1B models trained across four languages, cross-entropy fell and Belebele reading scores improved in Russian and Arabic.

*Limit.* Needs morphology information at training time. The paper finds little change in token length.

### Pruned BPE · 2026

**Token count** · [Paper](https://arxiv.org/abs/2608.00837) · [Kshao09/Pruned-BPE-Tokenizer](https://github.com/Kshao09/Pruned-BPE-Tokenizer)

Keeps rare pieces inside the merge tree but reallocates their visible vocabulary slots to better-used candidates. At a 40% exposure threshold, token counts fell 0.27–0.36% vs equal-size BPE on English, Chinese and combined corpora.

*Limit.* The reported range is for same-corpus tests. Predictive quality and throughput remain open.

GitHub page viewed · Source via index or alternate edition

### Significance-Gain BPE · 2026

**Quality** · [Paper](https://arxiv.org/abs/2603.19261)

Combines a statistical test of how often adjacent units occur together with an estimate of compression gain. On WikiText-103 slices, a small causal Transformer improved bits per character by about 0.9–1.0% vs frequency-based BPE.

*Limit.* The larger reported perplexity gains depend on tokenization. Bits per character gives a fairer comparison.

### SupraTok · 2026

**Token count** · [Paper](https://aclanthology.org/2026.tacl-1.80/)

Rank potential cross-word merges by association. Optional filtering selects tokenizer training text. On WikiText-103 the 12-layer experiment averaged 847 vs 1,109 tokens per document. HellaSwag rose from 32.0 to 35.3 at a fixed token budget.

*Limit.* The reported 2.1× speed gain over SuperBPE is for fitting the tokenizer. Model latency was estimated.

### ToaST · 2026

**Token count** · [Paper](https://arxiv.org/abs/2605.22705)

Splits text into binary trees and selects a vocabulary that minimizes the number of pieces needed to cover them. Over 11% more bytes per token on English at 40,960+ entries. At 1.56B, mean CORE was 0.2632 vs 0.2446 for BPE.

*Limit.* The models trained on 5.9B tokens each. ToaST saw about 11% more raw text. Fine-tuned chat scores were close.

Source via index or alternate edition

### TopDownComp · 2026

**Analysis** · [Paper](https://aclanthology.org/2026.emnlp-main.2307/)

Starts with a large vocabulary and prunes entries according to their effect on the token count. At 32k entries on 47,384 held-out documents, 4.386 bytes per token vs 3.937 for UnigramLM and 4.549 for BPE.

*Limit.* Beat the other top-down method on compression but lagged BPE, despite targeting the same objective.

### BoundlessBPE · 2025

**Token count** · [Paper](https://arxiv.org/abs/2504.00178) · [kensho-technologies/boundlessbpe](https://github.com/kensho-technologies/boundlessbpe)

Lets two fully merged pieces, such as adjacent words, join into one token during the same vocabulary training run. On MiniPILE the authors report about 20% more bytes per token than standard methods, equivalent to about 17% fewer tokens.

*Limit.* The study measures compression and token frequency balance. Downstream quality and serving speed need testing.

### GreedTok · 2025

**Quality** · [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/605e59e78284907aa4fce5280838def3-Abstract-Conference.html) · [PreferredAI/pcatt](https://github.com/PreferredAI/pcatt)

Greedily chooses vocabulary entries to cover useful spans in a partition of the training text. Beat BPE and Unigram on compression. In 1B model comparisons with BPE, bits per byte improved under both data and token controls.

*Limit.* Better text prediction alone does not establish a general reasoning gain or a measured speedup.

### Length-MAX · 2025

**Speed** · [Paper](https://arxiv.org/abs/2511.20849)

Weights candidates by frequency times length and approximates the resulting graph partitioning problem. On FineWeb, 14–18% fewer tokens vs BPE at 10k–50k entries. Reported GPT-2 inference latency fell 12.7–13.7% across three sizes.

*Limit.* Preprint experiments span 124M to 1.3B parameters. Larger-model memory figures are projections.

### BPE-knockout · 2024

**Quality** · [Paper](https://aclanthology.org/2024.naacl-long.324/) · [bauwenst/BPE-knockout](https://github.com/bauwenst/BPE-knockout)

Uses annotated word structure to remove problematic merges from a trained BPE vocabulary while preserving dependent merges. Improved word-boundary alignment in English, Dutch and German and token-level task performance with Dutch RoBERTa.

*Limit.* Requires morphological supervision. Evidence centers on language structure and encoder tasks.

### MultiTok · 2024

**Token count** · [Paper](https://arxiv.org/abs/2410.21548) · [noelkelias/multitok](https://github.com/noelkelias/multitok)

Learns repeated word groups with a variable-length dictionary inspired by Lempel–Ziv–Welch compression. One IMDb run compressed training data by 17% and achieved 74.7% classification accuracy vs 73.9% with the BERT tokenizer.

*Limit.* This setting used single words at test time. More aggressive compression lowered accuracy.

### PathPiece · Tokenization Is More Than Compression · 2024

**Analysis** · [Paper](https://aclanthology.org/2024.emnlp-main.40/) · [kensho-technologies/pathpiece](https://github.com/kensho-technologies/pathpiece)

Uses shortest-path search to minimize the number of tokens for a given vocabulary and allowed boundaries. In a 350M model comparison, the top six tokenizers had no statistically significant accuracy differences.

*Limit.* Minimum token count for one vocabulary does not guarantee the best vocabulary or downstream accuracy.

### PickyBPE · 2024

**Token count** · [Paper](https://aclanthology.org/2024.emnlp-main.925/) · [pchizhov/picky_bpe](https://github.com/pchizhov/picky_bpe)

Retires intermediate token pieces that mostly occur inside larger merges, freeing slots during training. With 8,192 joint entries and a 0.6 threshold, newstest2016 used 1.1% fewer English and 0.8% fewer German tokens than BPE.

*Limit.* A small translation test. The main benefit is less vocabulary waste.

### Scaffold-BPE · 2024

**Quality** · [Paper](https://arxiv.org/abs/2404.17808) · [Aaron-LHR/Scaffold-BPE](https://github.com/Aaron-LHR/Scaffold-BPE)

Dynamically removes rare intermediate pieces from emitted sequences while retaining them as steps toward common longer tokens. With 468M parameters trained on 300B tokens, zero-shot PIQA accuracy rose from 68.35% to 69.53% vs BPE. HellaSwag rose 0.13 points.

*Limit.* Quality gains vary by task. These are accuracy results at equal training token counts.

### MorphPiece · 2023

**Quality** · [Paper](https://arxiv.org/abs/2307.07262)

Uses meaningful word parts to segment text and trains a causal language model on those units. MorphGPT reportedly matched or beat GPT-2 on most tested evaluations, including a suite spanning GLUE and MTEB, with about half the iterations.

*Limit.* A cross-model comparison. Iteration count alone cannot show equal training compute or isolate the tokenizer’s effect.

### SaGe · 2023

**Quality** · [Paper](https://aclanthology.org/2023.eacl-main.45/) · [MeLeLBGU/SaGe](https://github.com/MeLeLBGU/SaGe)

Uses word context when selecting subword entries so occurrences of a token share more consistent surroundings. Reported improvements on English GLUE classification and named entity recognition, plus Turkish inference and entity recognition.

*Limit.* Primarily evaluated on understanding tasks. Compression was a secondary goal.

### FLOTA · 2022

**Quality** · [Paper](https://aclanthology.org/2022.acl-short.43/) · [valentinhofmann/flota](https://github.com/valentinhofmann/flota)

Selects long pieces from an existing vocabulary to approximate the structure of words and avoid unnecessary splits. The authors report better classification and whitespace-noise robustness in tests covering BERT, GPT-2 and XLNet.

*Limit.* Evidence comes from morphology and classification experiments. Check generative behavior before changing segmentation.

### Joint tokenizer optimization · 2021

**Quality** · [Paper](https://aclanthology.org/2021.findings-acl.21/) · [tatHi/optok4at](https://github.com/tatHi/optok4at)

Uses downstream losses to train the tokenizer alongside the model or to improve the segmentation used with a trained model. English Twitter classification reached 78.88 F1 vs 75.98 for SentencePiece and 78.52 for OpTok.

*Limit.* Task-specific training is required. The paper draws some baseline values from prior work.

### VOLT · 2021

**Compute** · [Paper](https://aclanthology.org/2021.acl-long.571/) · [Jingjing-NLP/VOLT](https://github.com/Jingjing-NLP/VOLT)

Uses optimal transport to select a vocabulary and its size without training a translation model for each candidate. On WMT14 English–German, vocabulary search cost fell from 384 to 30 GPU-hours vs BPE search. Vocabulary size fell 70% with a 0.5 BLEU gain.

*Limit.* Savings apply to vocabulary search. A smaller vocabulary can still require more tokens per sentence.

### BPE-Dropout · 2020

**Quality** · [Paper](https://aclanthology.org/2020.acl-main.170/) · [VProv/BPE-Dropout](https://github.com/VProv/BPE-Dropout)

Randomly skips some possible merges during training so the same word appears with different segmentations. Inference uses ordinary BPE. In machine translation, gains reached 2.3 BLEU over deterministic BPE and 0.9 over earlier subword regularization.

*Limit.* A training regularizer. Skipped merges can lengthen sequences and leave inference token count unchanged.

### Dynamic Programming Encoding · 2020

**Quality** · [Paper](https://aclanthology.org/2020.acl-main.275/) · [xlhex/dpe](https://github.com/xlhex/dpe)

A mixed character and subword Transformer scores alternative target segmentations for translation using dynamic programming. Across WMT translation tasks, averaged +0.9 BLEU vs BPE and +0.55 BLEU vs BPE-Dropout.

*Limit.* Requires a separate model to segment parallel training text. No direct generative LLM latency evidence.

### TokenMonster · n.d.

**Token count** · [Repository](https://github.com/alasdairforsythe/tokenmonster/blob/main/benchmark/pretrain.md) · [alasdairforsythe/tokenmonster](https://github.com/alasdairforsythe/tokenmonster)

Explores alternatives to greedy segmentation and supports vocabulary entries that cross multiple words. The developer’s OpenWebText experiments report 13% more characters per token with multiword entries, alongside 5% lower SMLQA performance.

*Limit.* Developer benchmark using GPT-2-sized models. The comparison is between tokenizer settings.

## Multilingual

### Thunder-Tok · 2026

**Speed** · [Paper](https://arxiv.org/html/2506.15138v2)

Filter incomplete Unicode and word fragments from a large set of candidates, then prune by likelihood. On 1,000 fixed English sentences a 560M model used 18,771 vs 25,045 BPE tokens. Time fell from 248.65 to 187.43 seconds on an RTX 5090.

*Limit.* The Korean test took 204.15 vs 222.00 seconds. The timing test used fixed targets and a 128k vocabulary.

### Gemma 2 · language adaptation by embedding relearning · 2026

**Quality** · [Paper](https://aclanthology.org/2026.eacl-long.357/)

Train a custom tokenizer for a language group and relearn the embeddings while retaining the main decoder weights. On GSM8K-NTL, adapted Gemma 2 9B scored 30.4% versus 16.4% before adaptation and 22.4% for the original 27B model.

*Limit.* The adapted 27B reached 32.2%. This tests math reasoning across specific language groups.

### Continued BPE and leaf pruning · 2026

**Speed** · [Paper](https://aclanthology.org/2026.findings-eacl.341/) · [taidopurason/tokenizer-extension](https://github.com/taidopurason/tokenizer-extension)

Continue an existing BPE merge list on new text. Remove low-use leaves so the remaining merges stay reachable. In Estonian adaptation of Llama 3.2 1B and 3B, changing the tokenizer cut continued training time by 26% versus the original vocabulary.

*Limit.* The 1B model stayed competitive. The 3B model dipped on English-to-Estonian translation and Estonian Belebele.

### Havon v4 and v5 · 2026

**Token count** · [Paper](https://arxiv.org/abs/2611.13059) · [HavonAI/indic-token-tax](https://github.com/HavonAI/indic-token-tax)

Combine script-aware segmentation with a multiword phase on many languages. At the same 200,019 vocabulary size as o200k, v4 used 6.1% fewer English tokens and won on 161 of 204 FLORES languages.

*Limit.* Compression only. Adding code data still left v5 using 3–22% more tokens on code than o200k. Repository covers the broader project.

### LangMAP · 2026

**Analysis** · [Paper](https://aclanthology.org/2026.emnlp-main.2170/)

Learn a distribution over shared tokens for each language. Select the most likely segmentation without a language label at inference. Tests with Qwen2.5 0.5B and Llama 3.2 1B found better alignment with morphemes and code syntax, but few significant task-score changes.

*Limit.* Requires language labels for fitting. Cleaner boundaries alone gave limited evidence of model-level benefits.

### Low-resource vocabulary expansion (Align) · 2026

**Speed** · [Paper](https://aclanthology.org/2026.cl-1.9/) · [gucci-j/lowres-cve](https://github.com/gucci-j/lowres-cve)

Weight new embeddings by their alignment frequencies with original tokens, then adapt using 30,000 target-language sentences. For Burmese summarization, the authors report 3.52× higher tokens/s with Llama 3 8B and 1.57× with Gemma 2 9B over their original versions.

*Limit.* Token units changed. Burmese multiple-choice scores fell, and higher throughput need not mean faster correct answers.

### Modular BPE and Unigram (Kyutai) · 2026

**Token count** · [Paper](https://aclanthology.org/2026.findings-emnlp.1019/) · [kyutai-labs/modular-tokenization](https://github.com/kyutai-labs/modular-tokenization)

Train a multilingual model on sampled subsets of a shared vocabulary, then load the needed language subsets at inference. On FLORES Telugu, the extracted tokenizer used 1.01× the monolingual token count versus 1.61× with the Gemma 3 tokenizer, about 37% fewer.

*Limit.* The comparison uses tokenizers on identical text. A deployed model needs compatible training for the selected subsets.

### MUTANT-Indic · 2026

**Speed** · [Paper](https://aclanthology.org/2026.acl-long.2146/) · [ola-krutrim/MUTANT](https://github.com/ola-krutrim/MUTANT)

Use language-aware splitting, balance the multilingual corpus and train both subword and multiword tokens. In 1B models on 200 Indic and English requests, output rose from 118 to 169 tokens/s versus the Llama 4 tokenizer, with comparable benchmark scores.

*Limit.* First-token latency barely changed, from 19.17 to 18.98 ms. Token throughput depends on the token definition.

### Universal tokenizer for language adaptation · 2026

**Quality** · [Paper](https://aclanthology.org/2026.acl-long.141/)

Train the tokenizer on more languages than the initial model training corpus covers to enable later expansion. The 3.3B model study reported up to a 20.2% increase in win rates after continued pretraining versus language-specific tokenizers.

*Limit.* The outcome measures later language adaptation. It does not establish lower inference cost.

### AraToken and Language Extension Pipeline · 2025

**Token count** · [Paper](https://arxiv.org/abs/2512.18399)

Normalize Arabic before SentencePiece training, then initialize additional Qwen3 vocabulary rows from their constituent tokens. Arabic tokenization used 1.199 tokens/word versus 1.35 without normalization. The extension experiment used Qwen3 0.6B.

*Limit.* These raw values imply about 11% fewer tokens per word, below the reported 18%. Normalization may change the original text.

### Multilingual tokenizer choice study · 2024

**Analysis** · [Paper](https://aclanthology.org/2024.findings-naacl.247/)

Compare tokenizer algorithms, vocabulary sizes and language mixes under controlled model training. Across 24 models at 2.6B scale, English-centric vocabularies added up to 68% in training cost in multilingual settings.

*Limit.* The comparison used European languages. Tokens per word alone did not reliably predict task performance.

## Vocabulary transfer

### ZeTT · Zero-Shot Tokenizer Transfer · 2024

**Token count** · [Paper](https://arxiv.org/abs/2405.07883) · [bminixhofer/zett](https://github.com/bminixhofer/zett)

Train a hypernetwork to predict embedding rows for a new tokenizer, then reuse it across compatible model variants. Mistral 7B used 54% shorter sequences on average across nine XCOPA languages. Mean accuracy rose from 54.6% to 57.1%.

*Limit.* Several XCOPA scores were near chance. On five multilingual MMLU languages the swap cost roughly 8–15 accuracy points.

### Liquid AI in-place expansion · 2026

**Token count** · [Paper](https://arxiv.org/html/2607.15232v1)

Extend a 65K BPE vocabulary to 128K. Train new embedding rows, then update all model weights. LFM2-8B-A1B adaptation cut counts by 58% in Hindi, 61% in Vietnamese and 75% in Thai. Global-MMLU improved for Hindi and Vietnamese.

*Limit.* 600B embedding tokens plus 400B full training. Thai quality untested. Estimated English decoding slowed 6–9%.

### Bilingual dictionary transfer (Sakajo et al.) · 2025

**Quality** · [Paper](https://aclanthology.org/2025.findings-acl.1333/) · [sj-h4/dict_trans_tokenizer](https://github.com/sj-h4/dict_trans_tokenizer)

Remove BPE units iteratively so dictionary examples reveal alignments for progressively shorter subwords. On Manchu entity recognition, dictionary-initialized XLM-R achieved 94.69 micro-F1 versus 65.32 for ordinary XLM-R.

*Limit.* Requires a bilingual dictionary. Gains varied sharply by language and did not extend to German in that comparison.

### Model-Aware Tokenizer Transfer (MATT) · 2025

**Quality** · [Paper](https://arxiv.org/abs/2510.21954) · [Goader/matt](https://github.com/Goader/matt)

Train new embeddings to match attention patterns across corresponding text segments, then resume language modeling. In the Ukrainian Gemma 3 12B experiment, seven hours of adaptation recovered about 99% of discriminative and 79% of generative performance.

*Limit.* The score for generative tasks averaged 6.45 versus 8.13 originally. The two task types recovered at different rates.

### TokAlign · 2025

**Quality** · [Paper](https://aclanthology.org/2025.acl-long.207/) · [ZNLP/TokAlign](https://github.com/ZNLP/TokAlign)

Align source and target token IDs using distributional embeddings, rearrange the weights and progressively fine-tune. Pythia models recovered 98% of their original performance on average over six datasets after 5,000 steps with replacement vocabularies.

*Limit.* Recovery varied with vocabulary overlap. This measures quality retained after adaptation.

### TokenSurgeon (orthogonal matching pursuit) · 2025

**Quality** · [Paper](https://arxiv.org/abs/2506.06607) · [arcee-ai/mergekit](https://github.com/arcee-ai/mergekit)

Represent a new token with a sparse combination of shared tokens in a donor model, then reuse the coefficients in the target. Moving the Llama vocabulary into Mistral NeMo 12B without gradient training kept MMLU at 62.2% versus 64.5% originally with 64 anchors.

*Limit.* GSM8K fell from 55.9% to 14.6%. Mismatched number splitting is particularly risky.

### OFA · 2024

**Analysis** · [Paper](https://arxiv.org/abs/2311.08849) · [cisnlp/ofa](https://github.com/cisnlp/ofa)

Initialize unseen subwords using aligned multilingual word vectors and factorize the embedding matrix. With a 401k vocabulary, using 100 latent dimensions cut embedding parameters from 309M to 40M in the RoBERTa and XLM-R study.

*Limit.* Embedding-parameter savings do not map directly to runtime. Quality depends on rank and language.

### Trans-tokenization and HydraTower · 2024

**Quality** · [Paper](https://arxiv.org/abs/2408.04303) · [LAGoM-NLP/transtokenizer](https://github.com/LAGoM-NLP/transtokenizer)

Align tokens using translated text. Add swappable language-specific input and output layers to a shared model. On English-to-Tatar short texts, HydraTower reached 47.3 chrF versus 17.5 for unadapted TowerInstruct.

*Limit.* Requires translation resources and target-language adaptation. Translation quality is specific to the tested language pair.

### FOCUS · 2023

**Quality** · [Paper](https://aclanthology.org/2023.emnlp-main.829/) · [konstantinjdobler/focus](https://github.com/konstantinjdobler/focus)

Use semantic similarity and sparse weights over tokens shared by both vocabularies to initialize new embeddings. After language adaptation, XLM-R averaged 75.9 on XNLI versus 74.5 with random initialization across German, Arabic and Swahili.

*Limit.* This result used encoder models and language-adaptive pretraining on 50 million examples.

### Fast Vocabulary Transfer (FVT) · 2022

**Token count** · [Paper](https://aclanthology.org/2022.emnlp-industry.41/) · [LeonidasY/fast-vocabulary-transfer](https://github.com/LeonidasY/fast-vocabulary-transfer)

Build a vocabulary for the target domain and initialize new tokens by averaging their source-token embeddings. Domain tokenization reduced mean input length by 32% on the ADE medical classification data in a BERT study.

*Limit.* The study also tested distillation. Its combined speed results cannot be attributed to vocabulary transfer alone.

### WECHSEL · 2022

**Compute** · [Paper](https://aclanthology.org/2022.naacl-main.293/) · [CPJKU/wechsel](https://github.com/CPJKU/wechsel)

Use aligned word vectors to transfer English embeddings into a vocabulary trained for the target language. The RoBERTa and GPT-2 transfer study reports up to 64× less training effort than training comparable models from scratch.

*Limit.* The result assumes an existing English checkpoint. It measures adaptation effort, with no corresponding inference claim.

## Domain adaptation

### AgentVocab · 2026

**Speed** · [Paper](https://proceedings.mlr.press/v306/bian26c.html) · [Starry-159/AgentVocab](https://github.com/Starry-159/AgentVocab)

Mine recurring function signatures, JSON syntax and content in tool traces, then adapt a model in two LoRA stages. Per-turn latency fell 17.7% on τ-bench and 19.5% on τ²-bench versus the original baseline, with comparable aggregate task scores.

*Limit.* Requires representative tool traces and fine-tuning. The figures exclude any claim about speed on free-form chat.

### TASC-ft · 2026

**Speed** · [Paper](https://arxiv.org/html/2602.24174v1)

Add frequent combinations of output tokens and teach the model to emit them during fine-tuning. Adding 1,000 entries cut EUR-LEX reference output tokens by 62%. After fine-tuning, Qwen2.5-0.5B generated labels about twice as fast at similar F1.

*Limit.* Table 6 reports 2.1×. Appendix C.4 quotes 2.31×. Mistral-7B latency improved only from 1,280 to 1,130 ms.

### AdaptBPE · 2026

**Speed** · [Paper](https://aclanthology.org/2026.eacl-long.119/) · [vijini/Adapt-BPE](https://github.com/vijini/Adapt-BPE)

Replace low-use BPE entries with frequent domain units under a fixed vocabulary budget. On 1,000 English-to-French EMEA translations, shrinking the Llama vocabulary to 15k cut compute time 8.4% despite 3.6% more tokens.

*Limit.* The smaller output layer helped here. Evaluate translation quality and runtime for each vocabulary size.

### BitTokens · 2026

**Quality** · [Paper](https://proceedings.mlr.press/v306/kreitner26a.html) · [KreitnerL/BitTokens](https://github.com/KreitnerL/BitTokens)

Represent a floating-point number at one position by encoding its IEEE 754 bits in the embedding. Small models learned highly accurate algorithms on the tested arithmetic operations. A long numeric string can occupy a single position.

*Limit.* Training and numeric handling change. Floating-point encodings do not preserve arbitrary original spelling, units or infinite precision.

### Source-Attributed BPE (SA-BPE) · 2026

**Analysis** · [Paper](https://aclanthology.org/2026.acl-long.1812/) · [pchizhov/sa-bpe](https://github.com/pchizhov/sa-bpe)

Weight candidate code merges by the number of repositories and languages using them to discourage project-specific names. The log-repository variant used 20,552 distinct tokens on Java versus 19,585 with BPE. Compression barely changed, from 3.90 to 3.91.

*Limit.* The gain is vocabulary coverage. Faster generation remains unproven.

### VocabAdapt · 2026

**Speed** · [Paper](https://aclanthology.org/2026.acl-long.2088/) · [gb-kgp/VocabReplace-Then-Expand](https://github.com/gb-kgp/VocabReplace-Then-Expand)

Replace underused tokens before adding terms for legal and medical summaries. Update selected parameters. Llama 3.1 8B and Qwen2.5 7B study reports 35–55% less training time than continued pretraining and better summary similarity.

*Limit.* The test emphasizes fragmented specialist terms. The time savings apply to training.

### VocabX · 2026

**Token count** · [Report](https://huggingface.co/blog/Dharma-AI/vocabx-vocabulary-specialization)

Prune unused vocabulary and merge repeated output structures by cost. Keep the decision fields separate. On 500 Portuguese essay grading requests, Qwen3-4B went from 350 to 101 output tokens. The internal score rose from 0.703 to 0.810.

*Limit.* Vendor report on a narrow JSON task. Combining the actual grade with its wrapper instead dropped the score to 0.689.

### zip2zip++ · 2026

**Quality** · [Paper](https://arxiv.org/abs/2610.13605) · [epfl-dlab/zip2zip-plus-plus](https://github.com/epfl-dlab/zip2zip-plus-plus)

Refine the online dictionary and preserve number boundaries. Train the model to use composite tokens. After supervised tuning, Phi-3-14B scored 69% vs 70% for the matched uncompressed model on GSM8K.

*Limit.* HumanEval dropped from 57% to 31%, MATH-500 from 39% to 30%. The repo includes paired test outcomes.

### AdaptiVocab · 2025

**Token count** · [Paper](https://arxiv.org/abs/2503.19693) · [itay-nakash/AdaptiVocab](https://github.com/itay-nakash/AdaptiVocab)

Replace low-value tokens with common domain phrases. Initialize their vectors from weighted averages and fine-tune. Mistral 7B and Llama 2 7B averaged over 25% fewer input and output tokens across Earth sciences, history of physics, and games and toys.

*Limit.* Quality held on the authors’ narrow tests. Replacing tokens can affect coverage elsewhere.

### E-commerce vocabulary customization · 2025

**Speed** · [Paper](https://arxiv.org/abs/2509.26124)

Extend BPE with domain spans only when they cannot make a sequence longer. Train the model on the revised vocabulary. Llama 3.1 8B on one H100 served 20.7% more requests/s at 300 words and 29.2% more at 3,000 words with 20% shorter token sequences.

*Limit.* General and e-commerce quality held up after continued training. The throughput test fixed input and output word counts.

### zip2zip · 2025

**Speed** · [Paper](https://arxiv.org/html/2506.01084v2) · [epfl-dlab/zip2zip](https://github.com/epfl-dlab/zip2zip)

Build a local dictionary of repeated strings while reading and generating text. Phi-3-14B decoding throughput rose 9.6–48.1% across tested lengths. The model learned to use dynamically assigned entries.

*Limit.* GSM8K fell from 52% in the continued-training control to 25% with zip2zip. Base model scored 84%.

### Code tokenizer specialization (Dagan et al.) · 2024

**Token count** · [Paper](https://proceedings.mlr.press/v235/dagan24a.html) · [gautierdag/tokenizer-bench](https://github.com/gautierdag/tokenizer-bench)

Train BPE on code with alternative punctuation and whitespace splitting rules. Transfer embeddings and continue training. A 256k vocabulary using GPT-4-style splitting compressed code by over 25% versus Llama tokenization without losing coding performance.

*Limit.* In the 1.5B model tests, switching tokenizers needed about 50B training tokens to regain competitive quality.

### CodeBPE and CodeUnigramLM · 2023

**Token count** · [Paper](https://arxiv.org/abs/2308.00683)

Group punctuation runs in source code before subword tokenization. Keep punctuation separate from identifier text. Average sequence length fell from 97 to 80.7 tokens in the PLBART study, about 17%, without lower downstream scores.

*Limit.* More aggressive merging could reduce quality. The experiment used an encoder–decoder model.

### Multi-Word Tokenization (MWT) · 2023

**Token count** · [Paper](https://aclanthology.org/2023.emnlp-industry.58/) · [LeonidasY/fast-vocabulary-transfer](https://github.com/LeonidasY/fast-vocabulary-transfer)

Add frequent phrases as whole tokens and merge them left to right. Optionally pair with an in-domain vocabulary. In BERT classification, 1,000 frequent bigrams cut sequence length about 20%. Combining with domain adaptation approached 50% on ADE.

*Limit.* The largest reductions depend on the dataset. Reported speedups with early truncation involve a separate input-length decision.

## Byte models

### H-Net · 2025

**Compute** · [Paper](https://arxiv.org/abs/2507.07955) · [goombalab/hnet](https://github.com/goombalab/hnet)

Learn where to group bytes, then pass groups into a more expensive inner model. An 870M two-stage model and 1.3B Transformer both averaged 55.5% over seven tasks, using 0.43 vs 0.69 evaluation GFLOPs per byte.

*Limit.* Needs a new architecture. The original implementation could train up to twice as slowly. Repository links to pretrained checkpoints.

### Adaptive Targeted Dynamic Chunking (ATDC) · 2026

**Quality** · [Paper](https://arxiv.org/abs/2605.30080)

Raises the target compression ratio as training progresses so the model learns easy segmentations first. On FineWeb-Edu, 1.3B H-Net improved from 0.766 to 0.760 bits/byte. Its seven-task mean rose from 51.1 to 51.7.

*Limit.* Chunk size changed little, from 4.35 to 4.37 bytes. The main gain was training stability.

### Aligned byte chunks for low-resource transfer · 2026

**Quality** · [Paper](https://arxiv.org/abs/2608.27658)

Aligns grouped bytes to a frozen model’s subword vectors and uses part-of-speech supervision to refine boundaries. Across six languages, the authors report up to 13.3% improvement in part-of-speech tagging.

*Limit.* Word-level morphology tests give little evidence about free-form generation or elapsed time.

Source via index or alternate edition

### ByteFlow Net · 2026

**Quality** · [Paper](https://arxiv.org/abs/2603.03583)

Uses the coding rate of internal vectors to choose byte boundaries with a fixed number of chunks per sequence. At 1.3B scale after 500B training token equivalents, six-task zero-shot accuracy averaged 63.19% vs 60.15% for LLaMA with BPE.

*Limit.* Three-run means from custom pretraining. The result measures quality at this scale, with no demonstrated 2× decoding gain.

### Dynamic multi-byte prediction (LCA-MBP) · 2026

**Tool** · [Paper](https://arxiv.org/abs/2608.15454) · [skai-research/lca-multibyte](https://github.com/skai-research/lca-multibyte)

Predicts a variable number of bytes in parallel, aligning each prediction window to learned segments. The released 374M models support experiments on FineWeb-Edu with segment-aligned parallel decoding and speculative verification.

*Limit.* Small hierarchical models. Compare bytes per second and task results against a subword baseline before extrapolating.

### Fast BLT · 2026

**Compute** · [Paper](https://arxiv.org/abs/2605.08044)

Predicts byte blocks by diffusion or uses a local model to draft bytes for verification. BLT-D-4 cut estimated weight traffic by over 50% vs vanilla BLT at similar scores on the paper’s generation tests.

*Limit.* Weight traffic is a proxy for small-batch decoding. Larger blocks reduced code quality. The baseline was byte-level BLT.

### Novelty patching · 2026

**Quality** · [Paper](https://arxiv.org/abs/2610.22100)

Uses the last two bytes to estimate whether upcoming text repeats context and allocates patches to novel spans. At 50M parameters on a 1.9 GB math corpus, final-answer accuracy rose from 60% to 90% vs entropy patching at ~11% patch rate.

*Limit.* Three seeds on a narrow task. No clear benefit at 1M parameters and no gain on source code.

Source via index or alternate edition

### Scratchpad Patching · 2026

**Token count** · [Paper](https://arxiv.org/abs/2605.09630)

Updates partial patches with temporary states. Only completed patches persist in the central attention cache. At ~2B parameters, 16-byte patches reduced stored positions 16× vs raw bytes and about 4.3× vs the tokenizer baseline on validation text.

*Limit.* Eight-task mean 54.2 vs 55.9 for tokenized. Estimated compute per byte was about 41% higher than tokenized.

### Autoregressive U-Net (AU-Net) · 2025

**Quality** · [Paper](https://arxiv.org/abs/2506.14761) · [facebookresearch/lingua](https://github.com/facebookresearch/lingua)

Pools bytes into words, then groups of two and four words. Deeper layers predict further ahead. Shallow models roughly tied BPE on language modeling at matched training compute while retaining access to individual bytes.

*Limit.* Deeper hierarchies are exploratory. Each level still incurs costs for encoding and decoding.

### Bolmo · 2025

**Speed** · [Paper](https://arxiv.org/abs/2512.15586) · [allenai/bolmo-core](https://github.com/allenai/bolmo-core)

Converts an OLMo checkpoint in two stages. Local byte layers group and decode patches around the pretrained core. Bolmo 7B overtook OLMo 3 7B near 6.6 bytes per patch on an H100 at batch size 1.

*Limit.* At equal compression it decoded about 125 vs 150 bytes/s. Increasing compression requires retraining and can reduce accuracy.

### FlexiTokens · 2025

**Quality** · [Paper](https://arxiv.org/abs/2507.12720) · [skai-research/flexitokens](https://github.com/skai-research/flexitokens)

Learns byte boundaries with a flexible compression objective that can adapt during fine-tuning. Reported gains up to 10 percentage points over BPE or learned-tokenizer baselines on multilingual tagging and generation tasks.

*Limit.* Peak gains depend on language and task. Requires adaptation and a byte-based model.

### H-Net++ · 2025

**Quality** · [Paper](https://arxiv.org/abs/2508.05628)

Adds attention across chunks, document-level context and handling for Persian orthography to hierarchical byte grouping. On Persian, the authors report a 5.4-point ParsGLUE gain over GPT-2-fa and 73.8% F1 on morphological boundaries.

*Limit.* Single-language preprint with language-specific rules. No general serving speedup established.

### Hierarchical Autoregressive Transformers · 2025

**Speed** · [Paper](https://arxiv.org/abs/2501.10322)

Builds word vectors from characters, runs the main network on words and uses a small character decoder. A 3B-scale model trained 1.9× faster on German Occiglot after English pretraining and performed better on German tests.

*Limit.* The English tokenizer fragmented German heavily. This measures continued training after a language shift.

### Hierarchical BPE patching · 2025

**Quality** · [Paper](https://arxiv.org/abs/2510.15517)

Marks BPE boundaries explicitly and uses a second BPE pass to control how many characters are grouped. On Chinese SkyPile, BPE patches averaged 3.62 bytes at 1.20 bits/byte vs 3.06 at 1.24 for space patches.

*Limit.* Small models after 4,800 steps. The competing entropy model was trained on other data.

### Multiscale Byte Language Model (MBLM) · 2025

**Tool** · [Paper](https://arxiv.org/abs/2502.14553) · [ai4sd/multiscale-byte-lm](https://github.com/ai4sd/multiscale-byte-lm)

Stacks local and global decoders using Transformer or Mamba blocks to process very long byte sequences. A 350M three-level model trained on windows of about 5 million bytes on a single GPU.

*Limit.* Context capacity alone says little about retrieval or reasoning across that span. Includes multimodal experiments.

### Byte Latent Transformer (BLT) · 2024

**Compute** · [Paper](https://arxiv.org/abs/2412.09871) · [facebookresearch/blt](https://github.com/facebookresearch/blt)

Starts a patch when next-byte uncertainty rises. Only the global network runs once per patch. Eight-byte patches approached 50% lower estimated inference FLOPs. The 8B seven-task win (61.1 vs 60.0) used a different setting.

*Limit.* The winning model averaged 4.5 training bytes per patch and took extra inference steps. The two results cannot be combined.

### MambaByte · 2024

**Speed** · [Paper](https://arxiv.org/abs/2401.13660) · [kyegomez/MambaByte](https://github.com/kyegomez/MambaByte)

Processes raw bytes with a recurrent state-space model. A smaller subword model can draft text for byte-level verification. Speculative decoding ran 2.6× faster than ordinary MambaByte and reached similar decoding efficiency to subword Mamba.

*Limit.* The speedup is relative to byte-by-byte generation. Linked implementation is third-party.

### SpaceByte · 2024

**Quality** · [Paper](https://arxiv.org/abs/2404.14408) · [kjslag/spacebyte](https://github.com/kjslag/spacebyte)

Activates large global layers only at selected bytes such as spaces. Small layers process each byte. On PG-19, the 793M + 184M model scored 0.918 bits/byte vs 0.908 for a 1B subword Transformer at similar inference FLOPs/byte.

*Limit.* Lower is better. The hand-coded boundaries depend on the writing system and domain.

### MEGABYTE · 2023

**Speed** · [Paper](https://arxiv.org/abs/2305.07185) · [lucidrains/MEGABYTE-pytorch](https://github.com/lucidrains/MEGABYTE-pytorch)

Runs a global model once per fixed-size patch and uses a smaller local Transformer within each patch. On PG-19 a 1.5B model generated 8,192 positions 40% faster than a 350M byte Transformer at lower perplexity.

*Limit.* The comparison uses a byte baseline. The larger model still requires more weight storage. Linked code is third-party.

### Causal Charformer · 2022

**Speed** · [Paper](https://arxiv.org/abs/2205.14086)

Prevents future characters leaking through the grouping layer so a decoder can use grouped characters. In machine translation, the authors report roughly 30% faster training than earlier character downsampling approaches.

*Limit.* No clear translation-quality advantage over prior downsampling. Evaluated on translation tasks.

### MANTa · 2022

**Speed** · [Paper](https://arxiv.org/abs/2212.07284)

Learns a differentiable byte segmentation and passes a shorter sequence of block embeddings to an encoder-decoder. MANTa-LM trained about 4× faster than byte-level T5 Small and 5× faster than ByT5 Small.

*Limit.* Training remained about 2.3× slower than pretokenized subword T5 Small.

### ByT5 · 2021

**Analysis** · [Paper](https://arxiv.org/abs/2105.13626) · [google-research/byt5](https://github.com/google-research/byt5)

Uses raw bytes in a modified T5 encoder-decoder and provides a baseline for measuring the cost of skipping tokenization. Despite better noise robustness, inference on GEM-XSum summarization was 3.7–6.4× slower than mT5.

*Limit.* Raw bytes lengthen sequences. The slowdown varies by input and output lengths.

GitHub archived

### Charformer (GBST) · 2021

**Speed** · [Paper](https://arxiv.org/abs/2106.12672) · [google-research/google-research](https://github.com/google-research/google-research/blob/master/charformer/README.md)

Scores overlapping blocks of bytes and pools them into learned subword representations. On English C4, 203M Charformer at 3× downsampling trained at 15 steps/s vs 8.2 for 200M byte T5 on 16 TPU v3 chips.

*Limit.* Encoder-decoder pretraining throughput at 1,024 input bytes. Causal decoding requires special treatment.

## Latent grouping

### PatchTrain · patch-level training · 2024

**Compute** · [Paper](https://arxiv.org/abs/2407.12665) · [shaochenze/PatchTrain](https://github.com/shaochenze/PatchTrain)

Trains on four-token groups for two thirds of the data, then switches back to ordinary tokens. At 2.7B on the Pile, estimated training cost halved, with six-task accuracy 53.5 vs 53.1. Timing on eight A100s suggests 52.3% of runtime.

*Limit.* Training only. WikiText-103 perplexity rose from 7.1 to 7.2. The runtime estimate combines the two phases.

### Dynamic Chunking Diffusion Model (DCDM) · 2026

**Quality** · [Paper](https://arxiv.org/abs/2605.15676)

Groups tokens by learned semantic similarity and denoises them in parallel within each group. At 1.5B, the three-test mean over MATH, GSM8K and HumanEval was 28.17 vs 27.12 for fixed-block diffusion.

*Limit.* The fixed-block model performed better on WinoGrande. Chunking changes the denoising order. It does not shorten the final text.

### K-Token Merging · 2026

**Speed** · [Paper](https://arxiv.org/abs/2604.15153) · [shsjxzh/K-Token-Merging](https://github.com/shsjxzh/K-Token-Merging)

Use a learned projection plus a residual to combine fixed-size groups of input embeddings. On CommitPackFT, merging input pairs cut latency from 0.789 to 0.624 s for Qwen Coder 7B. Perplexity rose from 1.263 to 1.277.

*Limit.* Half the prompt positions translated into 21% less time. Memory rose 6.6%. Requires adaptation. Output vocabulary unchanged.

### SemToken · 2026

**Speed** · [Paper](https://aclanthology.org/2026.starsem-conference.1.pdf) · [FastLM/SemToken](https://github.com/FastLM/SemToken)

Use semantic similarity and information density to merge redundant spans in long contexts. The paper reports 2.4× compression and 1.9× speedup on average in Table 3. It lists a 0.7% perplexity increase there.

*Limit.* Low confidence. Nearby text says 2.3× speedup. Tables 1 and 4 also show different retained fractions. Reproduce before using.

### Shorter Sequences, Faster Models · 2026

**Compute** · [Paper](https://arxiv.org/html/2612.02368v1)

Compress a block of embeddings before the Transformer. Train the different positions within the block. At 537M and 2× internal compression, WikiText bits per byte increased 0.3%. Training throughput rose 1.11× at 8K and 1.50× at 64K.

*Limit.* Quality evaluated only through 537M and 8K context. The 7B throughput tests used random weights.

### SubSegGPT and SubSegDeBERTa · 2026

**Quality** · [Paper](https://arxiv.org/abs/2609.01151)

Jointly learns segmentation with causal prediction or masked-word prediction under limited data budgets. In BabyLM 2026, SubSegGPT beat fixed-tokenizer baselines on Strict-small. SubSegDeBERTa led the authors’ Strict submissions.

*Limit.* Small-data pretraining results. Sample efficiency and serving latency are separate outcomes.

Source via index or alternate edition

### Dynamic Large Concept Models (DLCM) · 2025

**Quality** · [Paper](https://arxiv.org/abs/2512.24617)

Learns variable boundaries and reallocates compute to a larger network operating on concepts averaging four tokens. After training on 1T tokens, mean accuracy on 12 zero-shot tasks was 43.92% vs 41.23% for a LLaMA-style baseline at matched inference FLOPs.

*Limit.* Four tokens per concept describes the middle layers. Task gains varied and training data was proprietary.

### Transformer SSLM · 2025

**Analysis** · [Paper](https://arxiv.org/abs/2511.09197) · [francois-meyer/transformer-sslm](https://github.com/francois-meyer/transformer-sslm)

Learns subword segmentation during both Transformer pretraining and fine-tuning. Study of isiXhosa, Setswana and English found four learning stages with finer boundaries during fine-tuning.

*Limit.* Useful for adaptation studies. Finer segmentation can increase sequence length.

### Large Concept Models (LCM) · 2024

**Tool** · [Paper](https://arxiv.org/abs/2412.08821) · [facebookresearch/large_concept_model](https://github.com/facebookresearch/large_concept_model)

Predicts whole-sentence SONAR embeddings, then decodes each sentence back to text. Meta trained 1.6B and 7B models for next-sentence prediction and evaluated multilingual summarization and summary expansion.

*Limit.* The sentence encoder and decoder add costs. Sentence-level compression can lose exact wording.

### Dynamic token pooling · 2022

**Speed** · [Paper](https://arxiv.org/abs/2211.09761) · [PiotrNawrot/dynamic-pooling](https://github.com/PiotrNawrot/dynamic-pooling)

Compresses variable spans in the middle layers of a character Transformer using learned or supervised boundary predictions. On text8, 4× internal shortening trained 2.5× faster than a plain Transformer on a GV100 and improved bits per character.

*Limit.* Fixed pooling saw similar speed gains. The learned boundaries primarily improved quality at that speed.

### Subword Segmental Language Model (SSLM) · 2022

**Quality** · [Paper](https://arxiv.org/abs/2210.06525) · [francois-meyer/subword-segmental-lm](https://github.com/francois-meyer/subword-segmental-lm)

Learns to split words into subwords while optimizing autoregressive language modeling. Outperformed BPE-based models on average across four Nguni languages and improved unsupervised morphological segmentation.

*Limit.* Narrow language study. Training the segmenter adds work and may produce finer splits.

### CANINE · 2021

**Quality** · [Paper](https://arxiv.org/abs/2103.06874)

Downsamples character sequences before the deep Transformer stack and restores character-level outputs. On multilingual TyDi QA, the encoder scored 2.8 F1 points above mBERT with 28% fewer parameters.

*Limit.* Encoder-only QA result. It cannot establish generative model equivalence.

### Hourglass Transformer · 2021

**Speed** · [Paper](https://arxiv.org/abs/2110.13711) · [google/trax](https://github.com/google/trax/blob/master/trax/models/research/hourglass.py)

Shortens the hidden sequence at fixed intervals, processes it in the middle layers, then restores full resolution. On enwik8 at 34M parameters, Hourglass matched Transformer-XL at 1.128 bits/character while training at 1.00 vs 0.56 steps/s.

*Limit.* Small character-model benchmark. End-to-end generation latency can differ from training speed.

GitHub archived

## Embedding design

### N-gram PLE · 2026

**Quality** · [Paper](https://arxiv.org/abs/2612.13575)

Index many layers by short token sequences. A separate gate per channel chooses which retrieved features to use. In the 1B group, 11-task means were 32.50 dense, 33.21 Engram and 37.90 N-gram PLE at about 2B total parameters for both sparse models.

*Limit.* Table 4. Extra memory is substantial. The SSD prefetch demonstration is a prototype.

Source via index or alternate edition

### COUNT · 2026

**Compute** · [Paper](https://arxiv.org/abs/2610.20456) · [IanMagnusson/COUNT](https://github.com/IanMagnusson/COUNT)

Use offline n-gram counts in host RAM to combine the model’s own output vectors as extra inputs. A 1B model reached validation loss comparable to a baseline using 57% more pretraining compute. Swapping the counts also enabled domain adaptation.

*Limit.* Loss comparison. The public implementation omits runtime optimizations used for paper throughput.

GitHub page viewed · Source via index or alternate edition

### Low-Bit N-Gram Embeddings · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2610.31646) · [dualverse-ai/lowbit-ngram](https://github.com/dualverse-ai/lowbit-ngram)

Quantize n-gram tables and allocate the saved memory to additional entries. Four-bit tables saved about 75% of table memory and kept over 99% of the validation-loss gain in models trained from scratch.

*Limit.* These percentages refer to lookup tables and incremental gains. Large existing models showed smaller table savings of 47–55%.

GitHub indexed · Source via index or alternate edition

### MoME · 2026

**Quality** · [Paper](https://arxiv.org/abs/2609.15126) · [jojo23333/Mixutre-Of-Memory-Embedding](https://github.com/jojo23333/Mixutre-Of-Memory-Embedding)

Learn several memory slots for each token and use context to decide which senses to retrieve. On nanochat, Llama-3/MobileLLM and Qwen3 variants, the paper reports gains over single-value, bigram and STEM baselines under matched budgets.

*Limit.* The scaling evidence centers on small models. Routing and extra table capacity still cost resources.

GitHub owner listing · Source via index or alternate edition

### NGM · 2026

**Quality** · [Paper](https://arxiv.org/abs/2605.16893) · [PioneerQyw/NGM](https://github.com/PioneerQyw/NGM)

Combine nearby pretrained token embeddings and inject the result through a cosine gate. The model weights stay frozen. Updated paper reports higher ten-task means on all six Qwen3 and Llama-3.2 backbones without additional training.

*Limit.* On an RTX 5090, Qwen3-8B decode latency rose 1.9–2.3% at 256–1,024 prompt tokens and 9.9% at 2,048.

GitHub owner listing

### STEM · 2026

**Compute** · [Paper](https://arxiv.org/abs/2601.10639) · [Infini-AI-Lab/STEM](https://github.com/Infini-AI-Lab/STEM)

Use token lookup instead of the feedforward up-projection, keeping the gate and down-projection dense. 350M group, half of layers converted. Eight-task mean rose from 49.72 to 54.20 and per-token compute fell from 0.74 to 0.67 GFLOPs.

*Limit.* Table 3. Total parameters rose from 370M to 1.85B. The strongest setting varied by scale.

### X-GRAM · 2026

**Quality** · [Paper](https://arxiv.org/abs/2604.21724) · [Longyichen/X-gram](https://github.com/Longyichen/X-gram)

Give frequent patterns more table capacity, mix rare patterns and gate the retrieved features by depth. Across 0.73B and 1.15B tests, best reported average gains were 4.4 points over the plain backbone and 3.2 over retrieval baselines.

*Limit.* Best-case gains. Smaller tables compare memory designs and do not imply shorter sequences.

### Over-Tokenized Transformer · 2025

**Quality** · [Paper](https://arxiv.org/abs/2501.16975)

Use a large sparse input vocabulary for successive token combinations, while retaining a normal output vocabulary. At 400B training tokens, 400M dense OLMo2 plus a 12.8M-entry input vocabulary matched 1B baseline training loss.

*Limit.* The 400M excludes the very large extra embedding tables. Training loss alone does not demonstrate parity on tasks.

### T-FREE · 2024

**Quality** · [Paper](https://arxiv.org/abs/2406.19223) · [bimri/precious](https://github.com/bimri/precious)

Represent words via sparse character triplets, sharing features across related spellings. The authors report competitive downstream scores with over 85% fewer parameters in the embedding layers.

*Limit.* The saving applies only to embedding layers. The linked Precious library provides a small third-party implementation.

### N-Grammer · 2022

**Quality** · [Paper](https://arxiv.org/abs/2207.06366) · [lucidrains/n-grammer-pytorch](https://github.com/lucidrains/n-grammer-pytorch)

Form n-grams from discretized latent representations and feed their embeddings to a Transformer. The authors report gains over Transformer and Primer on C4 language modeling and SuperGLUE classification.

*Limit.* Adds feature lookups at existing positions. The linked PyTorch implementation is independent of the authors’ JAX model.

## Sparse memory

### SCONE · 2025

**Compute** · [Paper](https://arxiv.org/html/2502.01637v3) · [llmsresearch/scone](https://github.com/llmsresearch/scone)

Use a separate training model to learn vectors for common token sequences, then cache them in host memory or on disk. On six tasks OLMo 1B with SCONE scored 57.0% vs 56.8% for 1.9B dense at 48% fewer inference FLOPs. The 1.3B version tied at 56.8%.

*Limit.* 1B used 7.67 TB disk. 1.3B used 41.76 GB host RAM and decoded in 4.83 vs 6.45 ms/token. Linked repo is unofficial.

### Chorus · 2026

**Quality** · [Paper](https://arxiv.org/abs/2611.23386) · [dualverse-ai/chorus](https://github.com/dualverse-ai/chorus)

Look up one shared set of n-gram tables and adapt it separately at each layer. ClimbMix, nine layers. A 1.2B table reached 0.9229 bits/byte vs 0.9273 for 9.6B-table Engram. Lower is better.

*Limit.* The 8× ratio covers table size. On a separate 1B backbone, 22-task normalized mean was 0.2007 vs 0.1831 for Engram. Single seed at 1B.

### Conditional Program · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2610.21810)

Encode each lookup row with a short code and scale. Reconstruct only rows required for the current input. The DeepSeek table shrank from 203 GB to 51 GB. At two bits, output divergence fell 41–63% vs round-to-nearest quantization.

*Limit.* The comparison measures storage and output distributions. A speed improvement depends on reconstruction overhead.

Source via index or alternate edition

### Engram · 2026

**Quality** · [Paper](https://arxiv.org/abs/2601.07372) · [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)

Look up recent token patterns in sparse tables and inject gated representations into selected layers. At 27B, the authors report +3.4 MMLU and +5.0 BBH against a mixture of experts with equal parameters and computation.

*Limit.* No reduction in sequence length. The official GitHub is a demo with mock attention and expert components.

### Engram on small Qwen models · 2026

**Analysis** · [Repository](https://github.com/t-hertel/Engram/blob/main/paper.md) · [t-hertel/Engram](https://github.com/t-hertel/Engram)

An independent replication tests training only the memory module and joint tuning on Qwen2.5 and Qwen3.5. Perplexity fell 22–30% on held-out text in four experiments. HellaSwag, PIQA and ARC-Challenge showed no consistent improvement.

*Limit.* Repository study on 0.5B–4B models and one RTX 4090. Small-scale adaptation differs from large-scale pretraining.

### Large Lookup Layers (L³) · 2026

**Quality** · [Paper](https://arxiv.org/abs/2601.21461)

Each token routes to a fixed subset of learned vectors. Context determines how to combine them. At 1.5B active parameters, two lookup layers raised the five-task mean from 51.93 to 53.84 and cut WikiText-2 perplexity from 18.83 to 16.72.

*Limit.* Table 1. Total size increased from 1.5B to 4.6B. The dense 2.6B model still scored 55.59.

### Lngram · 2026

**Quality** · [Paper](https://arxiv.org/abs/2605.24869) · [zyaaa-ux/Lngram](https://github.com/zyaaa-ux/Lngram)

Learn discrete codes from hidden states and use sequences of codes to address a memory table. A 23-layer version scored 52.07% vs 51.46% for 24-layer MoE across five tasks, with 400M vs 420M active parameters.

*Limit.* Table 1. MMLU and PIQA fell. The authors flag convergence issues for the multi-table implementation.

### Lngram v2 · 2026

**Quality** · [Paper](https://arxiv.org/abs/2609.03426) · [zyaaa-ux/Lngram](https://github.com/zyaaa-ux/Lngram)

Separate memory width, number of routes and backbone width. Use grouped queries for reading. The authors report fewer total and active memory parameters than v1 with comparable or better modeling quality, including tests at 30B scale.

*Limit.* Tests include vision-language models. The memory savings concern a component of the network.

### Memory Attention · 2026

**Quality** · [Paper](https://arxiv.org/abs/2609.28399)

Form attention values from per-layer token memory plus the contextual keys. This supports offloading the tables. On the larger 24-layer model, the seven-task average rose from 49.06 to 50.22 at 20B training tokens.

*Limit.* Table 2. Parameters grew from 1.364B to 2.836B. ARC-Easy and PIQA declined.

### Memory Grafting · 2026

**Quality** · [Paper](https://arxiv.org/abs/2605.20948)

Store a donor model’s representations of frequent suffixes. A smaller recipient retrieves them through exact matching, with a hashed fallback. At 2.8B recipient scale, average score was 53.86 vs 52.43 for Engram and 51.95 for the MoE baseline.

*Limit.* Matched recipient budgets exclude the cost of obtaining the donor and constructing the offline memory.

### STAPLE · 2026

**Speed** · [Report](https://infini-ai-lab.github.io/STAPLE/) · [Infini-AI-Lab/STAPLE](https://github.com/Infini-AI-Lab/STAPLE)

Add token-indexed residuals to a pretrained model. Keep most of the new embeddings in host RAM. On OLMo-2 1B the ten-task mean was 45.59 vs 44.65 for MoE conversion and 44.39 dense. Decoding was 2× as fast as the MoE conversion.

*Limit.* The full version totals 10.94B parameters including host memory and ran within 1.5% of dense throughput. Needs continued training.

### TN-gram · 2026

**Quality** · [Paper](https://arxiv.org/abs/2606.08347)

Share tensor factors between overlapping patterns of different lengths. An 18-layer GPT used 48M added parameters vs 60M for Engram, with CORE scores 0.120 vs 0.115.

*Limit.* Table 1. Validation loss was marginally worse at 1.071 vs 1.070 bits/byte. Savings apply to the added module.

Source via index or alternate edition

### MoLE · 2025

**Quality** · [Paper](https://arxiv.org/abs/2503.15798) · [JieShibo/MoLE](https://github.com/JieShibo/MoLE)

Precompute each lookup expert’s outputs for all input tokens and fetch the needed rows from storage. At 410M active parameters, the eight-task mean was 44.6 for MoLE-4E, 43.9 for MoE-10E and 41.8 for dense.

*Limit.* Table 3. MoLE-4E offloaded 4.9B parameters. PCIe transfer time was estimated from peak bandwidth.

### Memory+ · 2024

**Quality** · [Paper](https://arxiv.org/abs/2412.09764) · [facebookresearch/memory](https://github.com/facebookresearch/memory)

Combine trainable key-value lookup with a dense path. Share a memory pool across layers. 720M backbone beat dense 1.3B on four of five QA metrics. TriviaQA F1 reached 36.67 vs 32.64.

*Limit.* Table 1. The memory model had 2.316B parameters in total. The comparison covers short-form QA.

### Product-Key Memory · 2019

**Speed** · [Paper](https://proceedings.neurips.cc/paper/2019/hash/9d8df73a3cfbf3c5b47bc9b50f214aff-Abstract.html) · [facebookresearch/XLM](https://github.com/facebookresearch/XLM)

Split a query into smaller searches and combine the best subkeys to address a large learned table. A 12-layer, width-1024 model beat a 24-layer baseline in perplexity at nearly double inference speed.

*Limit.* Older language-modeling setup. The external parameter budget and hardware differ from current chat systems.

GitHub archived

### ENGRAFT · n.d.

**Tool** · [fulvian/engraft-ngram](https://github.com/fulvian/engraft-ngram)

Learn removable fact overlays for an existing n-gram table and test them in llama.cpp. In a repository test with 100 invented-world facts and 841 held-out prompts, exact answers rose from 0.5% to 84.1%.

*Limit.* Narrow Italian synthetic benchmark. Only 4 of 83 two-fact questions had both answers correct. Results are self-reported.

### LLM Memory Env · n.d.

**Tool** · [vukrosic/llm-memory-env](https://github.com/vukrosic/llm-memory-env)

Compare lookup modules using shared data and evaluate language modeling, fact recall and sensitivity to the question. Includes experiments across nine published modules and many new combinations. The largest model is roughly 43M parameters.

*Limit.* Community research harness at small scale. The best web-loss variant performed worse on selecting the right relation.

## Distillation

### Byte-Prefix Marginalization (BPM) · 2026

**Quality** · [Report](https://bpm-opd.github.io/) · [K1XE/BPM](https://github.com/K1XE/BPM)

Maps teacher probability mass to matching student byte prefixes during training on student-generated text. Qwen3.5-2B rose from 24.7% to 41.5% mean accuracy on six math and code tasks. Its GLM-Z1-9B teacher scored 63.0%.

*Limit.* The score averages eight samples per task example. Training requires online teacher scoring, and code whitespace needs special handling.

### DWA-KD · 2026

**Quality** · [Paper](https://aclanthology.org/2026.findings-eacl.181/) · [chiiipk/dwa-kd](https://github.com/chiiipk/dwa-kd)

Gives uncertain student predictions extra weight when the teacher is confident. Aligns sequences with dynamic time warping. With Qwen2.5-7B teaching GPT-2 1.5B, four-task mean ROUGE-L reached 22.85 vs 18.27 supervised and 28.38 for the teacher.

*Limit.* Training adds comparisons across sequences and needs hidden states. Text overlap is a narrow performance measure.

### SimpleOPD · 2026

**Quality** · [Paper](https://arxiv.org/abs/2608.14277) · [hhnqqq/SimpleOPD](https://github.com/hhnqqq/SimpleOPD)

Matches identical text spans on student-generated answers and regularizes training to limit runaway answer length. Following distillation from SU-01, Intern-S2-Preview gained 21.2 points on ProofBench to reach 55.2.

*Limit.* Tests the transfer of long-context reasoning into a shorter-context model. The score does not establish a size or speed ratio.

GitHub page viewed · Source via index or alternate edition

### X-Token · 2026

**Quality** · [Paper](https://arxiv.org/abs/2605.21699) · [nvidia-nemo/rl](https://github.com/nvidia-nemo/rl)

Builds a sparse vocabulary projection so even tokens without a direct match can receive a teacher signal. Llama 3.2 1B beat GOLD by 3.82 mean points with a Qwen3-4B teacher and 0.5 points with Phi-4-Mini.

*Limit.* Gains depend on the pairing and how mismatched items such as multi-digit numbers are mapped. Requires teacher scores.

### Approximate Likelihood Matching (ALM) · 2025

**Quality** · [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html) · [bminixhofer/tokenkit](https://github.com/bminixhofer/tokenkit)

Matches model likelihoods on shared text spans even when individual tokens differ. Gemma 2 2B with ALM plus supervised training averaged 53.3% on GSM8K and MATH vs 51.7% supervised alone. The 8B OpenMath2 teacher scored 74.6%.

*Limit.* Zero-shot reasoning results. The gain was larger on GSM8K than MATH, where scores rose from 36.2% to 36.4%.

### Contextual Dynamic Mapping (CDM) · 2025

**Quality** · [Paper](https://aclanthology.org/2025.findings-acl.419/) · [pppa2019/ContexualDynamicMapping](https://github.com/pppa2019/ContexualDynamicMapping)

Uses surrounding text to refine how teacher and student token positions and vocabulary entries align. Phi-3 Mini 3.8B taught Qwen2-0.5B. GSM8K accuracy reached 28.13% vs 27.22% supervised and 64.67% for the teacher.

*Limit.* For this pair the gain was larger on HumanEval+ at 18.90% vs 15.85% supervised. Results depend on task and teacher.

### Cross-tokenizer likelihood scoring (PKL) · 2025

**Quality** · [Paper](https://arxiv.org/abs/2512.14954) · [truongbuu/cross-tokenizer-scoring](https://github.com/truongbuu/cross-tokenizer-scoring)

Uses the teacher to score selected tokens from the student vocabulary and trains on the partial distribution. Five-shot GSM8K with Gemma 2 2B reached 55.6% with PKL plus supervision vs 52.3% originally. Qwen2.5-Math-7B scored 88.4%.

*Limit.* The authors scored a shortlist offline. Reported memory savings in another experiment came from vocabulary trimming.

### DSKD v2 with exact token alignment · 2025

**Quality** · [Paper](https://arxiv.org/abs/2504.11426) · [songmzhang/DSKDv2](https://github.com/songmzhang/DSKDv2)

Initializes projections between hidden states and aligns exact token matches across different segmentations. Qwen2.5-Math-7B taught Llama 3.2 1B. Mean MATH-500 and GSM8K accuracy was 26.41% vs 25.09% supervised and 70.80% for the teacher.

*Limit.* Requires access to both models’ internal states. The student remained far below the teacher on math.

### General On-Policy Logit Distillation (GOLD) · 2025

**Quality** · [Paper](https://huggingfaceh4-on-policy-distillation.hf.space/) · [huggingface/trl](https://github.com/huggingface/trl)

Aligns groups of tokens by the underlying text and treats shared and unmatched vocabulary items separately. Qwen3-4B taught Llama 3.2 1B on Countdown. The student score rose from 0.016 to 0.4235 vs 0.7145 for the teacher.

*Limit.* Hugging Face technical report on a narrow arithmetic task. Results varied with vocabulary overlap, and alignment code changed in 2026.

### Dual-Space Knowledge Distillation (DSKD) · 2024

**Quality** · [Paper](https://aclanthology.org/2024.emnlp-main.1010/) · [songmzhang/DSKD](https://github.com/songmzhang/DSKD)

Projects hidden states between models and uses attention to align positions when token sequences differ. Mistral-7B taught TinyLlama-1.1B. Mean ROUGE-L over five instruction datasets was 26.99 vs 21.68 for supervised training and 29.90 for the teacher.

*Limit.* Requires teacher internals. ROUGE-L measures text overlap with reference answers, a limited test of reasoning.

### MultiLevelOT · 2024

**Quality** · [Paper](https://arxiv.org/abs/2412.14528) · [2018cx/Multi-Level-OT](https://github.com/2018cx/Multi-Level-OT)

Matches distributions using optimal transport at both the token and sequence levels. BLOOMZ-560M scored 62.58 QED F1 vs 60.48 with supervised fine-tuning and 61.68 for the few-shot Llama 2 7B teacher.

*Limit.* The student received task labels and teacher predictions. This comparison shows narrow task performance under different supervision.

### Universal Logit Distillation (ULD) · 2024

**Quality** · [Paper](https://arxiv.org/abs/2402.12030) · [Diabolocom-Research/ULD-Loss](https://github.com/Diabolocom-Research/ULD-Loss)

Matches sorted token probabilities using an optimal transport loss, so the two models can have different vocabulary sizes. With Llama 2 7B Chat teaching mT0-580M, DialogSum ROUGE-Lsum rose from 23.22 with teacher text alone to 23.92 with ULD.

*Limit.* Sorting loses token identity. The student also needs the teacher’s probability distributions during training.

## Prompt compression

### Code-Compression Bench · 2026

**Tool** · [daseinlabs/code-compression-bench](https://github.com/daseinlabs/code-compression-bench)

Replay coding agents under different compression layers and measure cache-aware cost per solved issue. 100 SWE-bench Verified tasks on Sonnet 4.6. Baseline solved 57 at $2.58 per solve, RTK 54 at $3.07 and Parsec 62 at $1.45.

*Limit.* Project-run benchmark with a single scaffold and model. Small paired sample, one comparison ran later.

### SWE-Pruner · 2026

**Token count** · [Paper](https://arxiv.org/abs/2601.16746) · [Ayanami1314/swe-pruner](https://github.com/Ayanami1314/swe-pruner)

A 0.6B selector uses an agent’s current goal to keep relevant lines of source code. SWE-bench Verified, Table 1. GLM-4.6 used 38.3% fewer tokens and resolved 56.6% vs 55.4%. Sonnet 4.5 saved 23.1% and rose 70.6% to 72.0%.

*Limit.* The 54% headline comes from a different evaluation. Small success-rate changes need replication.

### XProvence · 2026

**Quality** · [Paper](https://arxiv.org/abs/2601.18886) · [naver/bergen](https://github.com/naver/bergen)

Prune sentences in the multilingual retrieval reranker, reusing computation already spent ranking documents. Trained on 16 languages. Four multilingual QA suites showed little to no degradation. Bergen supplies evaluation scripts.

*Limit.* Savings depend on using a reranker already. Validate each intended language.

### LLMLingua-2 · 2024

**Speed** · [Paper](https://arxiv.org/abs/2403.12968) · [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)

Distill a bidirectional classifier to decide which input words to keep. MeetingBank, Table 5. End-to-end time fell from 14.9 s to 9.4 s at 2× and 5.2 s at 5× compression with a V100.

*Limit.* Task and hardware specific. Recheck names, numbers and constraints after deletion.

### LLMLingua · 2023

**Token count** · [Paper](https://arxiv.org/abs/2310.05736) · [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)

Use a smaller language model to allocate a compression budget and iteratively remove predictable tokens. Up to 20× prompt compression in tests spanning GSM8K, BBH, ShareGPT and arXiv text.

*Limit.* A peak reduction on redundant prompts. Lossy token removal and the scoring pass can cost more time than they save.

### LongLLMLingua · 2023

**Speed** · [Paper](https://arxiv.org/abs/2310.06839) · [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)

Rank documents for the query, reorder them and remove less relevant passages and words. GPT-3.5 Turbo on LongBench went from 10,295 to 1,822 input tokens, 15.6 to 6.1 s, and 44.0 to 48.3 average score.

*Limit.* Table 2 times include API requests. Position effects and distractor removal may explain some quality gains.

### RECOMP · 2023

**Token count** · [Paper](https://arxiv.org/abs/2310.04408) · [carriex/recomp](https://github.com/carriex/recomp)

Select useful sentences or synthesize a short summary of retrieved documents. Return nothing for unhelpful retrievals. Compressed retrieved material to as little as 6% of its length with small reported losses on language modeling and open-domain QA.

*Limit.* Best-case retained fraction applies to retrieved context. A learned summarizer costs time and may distort facts.

### Selective Context · 2023

**Speed** · [Paper](https://arxiv.org/abs/2310.06201) · [liyucheng09/Selective_Context](https://github.com/liyucheng09/Selective_Context)

Drop low-information spans identified with language-model surprisal. Across long text applications, 50% lower context cost gave 32% less inference time and 36% less inference memory.

*Limit.* BERTScore fell 0.023 and faithfulness 0.038. Test factual details separately.

### OpenProvence · n.d.

**Tool** · [hotchpotch/open_provence](https://github.com/hotchpotch/open_provence)

Train and tune an open sentence pruner for retrieved context. Includes compact models and evaluation recipes. On English MLDR the project reports 93.68% answer presence for both the full text and its xsmall model at threshold 0.05.

*Limit.* Answer presence measures retained evidence. It does not establish final answer quality or service latency.

## Structured inputs

### TOON and TRON evaluation · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2605.29676) · [toon-format/toon](https://github.com/toon-format/toon)

Avoid repeated JSON keys with typed rows and compact notation. The linked TOON project has a CLI, SDK and benchmarks. Five models on four agent benchmarks saved up to 18% with TOON and 27% with TRON, with accuracy costs up to roughly 9 and 14 points.

*Limit.* TOON can fail on parallel tool calls. Try regular tabular inputs first, keep executable outputs in a tested schema.

### RTK · n.d.

**Tool** · [rtk-ai/rtk](https://github.com/rtk-ai/rtk)

Filter repeated lines, aggregate test results and condense diffs before command output reaches a coding agent. The project claims 60–90% fewer output tokens on common development commands and includes a local savings tracker.

*Limit.* Measures command responses. Agent retries or cache misses can reverse total savings, as in Code-Compression Bench.

## Latent context

### OSCAR · 2025

**Compute** · [Paper](https://arxiv.org/abs/2504.07109) · [naver/pisco](https://github.com/naver/pisco)

Compress retrieved documents online with a small query-aware encoder, optionally combining compression with reranking. Mistral-7B, six QA tasks. Mean accuracy stayed 68% while the reported work fell from 20.33 to 6.15 TFLOPs including compression.

*Limit.* Table 1 reports computation. The 24B baseline also scored 68%, as did uncompressed 7B. No general model-size equivalence follows.

### Coca-Cola · 2026

**Speed** · [Paper](https://arxiv.org/abs/2611.06500) · [THU-Agent/Coca-cola](https://github.com/THU-Agent/Coca-cola)

Compress search-tool results into embeddings trained to preserve the agent’s next action. On 2Wiki with GLM-4.7-Flash and GLM-Z1-9B, total agent tokens fell 89.24%, runtime went from 106.37 to 46.83 s and exact match rose from 26.5% to 28%.

*Limit.* November preprint. Four web QA sets and two model pairs yielded 24–56% shorter runtimes. Requires internal embedding access.

### LCLM · Latent Context Language Models · 2026

**Speed** · [Paper](https://arxiv.org/abs/2606.09659) · [LeonLixyz/LCLM](https://github.com/LeonLixyz/LCLM)

A trained 0.6B encoder condenses text by 4×, 8× or 16× for a 4B decoder. The agent can reopen source text. On 64k LongBench, the 4× model beat Qwen3-4B-Instruct-2507 with about 6× faster first token including encoding.

*Limit.* Figure 5 used the fastest of 20 trials on one H200. This is first-token latency. Each variant trained on nearly 400B tokens.

### ICAE for SWE agents · 2026

**Quality** · [Paper](https://arxiv.org/abs/2605.11051) · [JetBrains-Research/ICAE-for-SWE-agents](https://github.com/JetBrains-Research/ICAE-for-SWE-agents)

JetBrains tested an autoencoder across single-turn QA, repository understanding and multi-step software repair. Qwen3-8B on SWE-bench Verified. Effective 2× compression resolved 7 issues versus 19 for the base model and 86 after full fine-tuning.

*Limit.* The fine-tuning budgets differ. Better text similarity than the base model failed to predict real issue resolution.

### Soft compression under new knowledge · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2612.00825)

Stress-test updated facts, new events and unseen web sources. Refine passage vectors at test time by reconstruction. PISCO trailed its raw-passage reader by 22–28 points and xRAG by over 50. Refinement recovered 17–57% of the deficit across methods.

*Limit.* December preprint. Refining each passage adds work. Validate exact entity recall on genuinely new data.

Source via index or alternate edition

### PISCO · 2025

**Token count** · [Paper](https://arxiv.org/abs/2501.16075) · [naver/pisco](https://github.com/naver/pisco)

Distill document representations for offline storage and use them directly in a compatible QA model. 16× document compression with a reported 0–3% accuracy loss on tested retrieval QA datasets.

*Limit.* Requires model tuning and an embedding index. The December 2026 study of new knowledge found larger losses.

### 500xCompressor · 2024

**Token count** · [Paper](https://arxiv.org/abs/2408.03094) · [ZongqianLi/500xCompressor](https://github.com/ZongqianLi/500xCompressor)

Train a separate text compressor that supplies dense context representations to a fixed reader. The authors tested 6× to 480× compression, retaining 62.26–72.89% of uncompressed QA performance.

*Limit.* Substantial accuracy losses at extreme compression. Internal vector storage can be costly.

### xRAG · 2024

**Compute** · [Paper](https://arxiv.org/abs/2405.13792) · [Hannibal046/xRAG](https://github.com/Hannibal046/xRAG)

Project a precomputed retrieval embedding into one input position using a trained bridge to a frozen reader. Reported 3.53× fewer FLOPs than uncompressed RAG and comparable performance on several knowledge-intensive datasets.

*Limit.* One position represents a document. Results depend on retrieval quality and transfer poorly to some unfamiliar sources.

### AutoCompressors · 2023

**Quality** · [Paper](https://arxiv.org/abs/2305.14788) · [princeton-nlp/AutoCompressors](https://github.com/princeton-nlp/AutoCompressors)

Process long documents in segments and carry summary vectors between them as continuous prompts. OPT and Llama 2 experiments trained on up to 30,720 tokens. Compressed demonstrations improved in-context classification in tested settings.

*Limit.* Requires adaptation. Precomputing vectors favors repeated documents over one-off requests.

### Gisting · 2023

**Speed** · [Paper](https://arxiv.org/abs/2304.08467) · [jayelm/gisting](https://github.com/jayelm/gisting)

Change attention masks during training so learned gist tokens can replace reusable instructions. On LLaMA-7B and FLAN-T5-XXL, up to 26× prompt compression and 40% fewer FLOPs translated to a reported 4.2% wall-time gain.

*Limit.* The compressed instruction is only one part of a request. Best for repeated prompts.

### ICAE · 2023

**Token count** · [Paper](https://arxiv.org/abs/2307.06945) · [getao/icae](https://github.com/getao/icae)

Train a lightweight autoencoder to express context as memory slots for a language model. Llama-based experiments reported 4× context compression with about 1% additional trainable parameters.

*Limit.* Requires access to the model’s embeddings and training. See the separate JetBrains multi-step agent study.

## Reasoning

### Extra-CoT · 2026

**Token count** · [Paper](https://proceedings.mlr.press/v306/tang26h.html) · [Mwie1024/Extra-CoT](https://github.com/Mwie1024/Extra-CoT)

Train on several shortened reasoning budgets and use reinforcement learning to choose a budget for each question. On MATH-500, the Qwen3-1.7B learned policy cut output from 1,675 to 452 tokens. Accuracy rose from 64.2% to 64.8%.

*Limit.* At a fixed 0.2 target the score was 47.8%. Results depend on the adaptive policy. Narrow math scope.

### ReCo · 2026

**Speed** · [Paper](https://arxiv.org/abs/2608.04771)

Coordinate cache compression, reflection penalties and early stopping via a reward estimator. Authors report 37–65% fewer generated tokens and 2.08–2.35× end-to-end speedup on three reasoning models across six tests.

*Limit.* Multiple interventions. Compute saved by shrinking the cache alone can be offset by longer generations.

Source via index or alternate edition

### Reversible reasoning codes · 2026

**Token count** · [Paper](https://arxiv.org/abs/2611.27326)

Learn common reasoning spans with BPE, assign special characters, expand the vocabulary and fine-tune. On Llama 3.1 8B and Qwen2.5 14B and 32B, total generated tokens fell 14.7% on average across four tests.

*Limit.* Mean accuracy declined 1.6 points. Decoding the representation is reversible but model quality can change.

Source via index or alternate edition

### Shorthand for Thought · 2026

**Token count** · [Paper](https://arxiv.org/abs/2604.26355) · [Writer/shorthand-for-thought](https://github.com/Writer/shorthand-for-thought)

Learn multiword tokens for predictable patterns in a model’s own reasoning traces, then fine-tune. Across three model families and five math benchmarks, reasoning traces shrank 8.1% on average.

*Limit.* Updated equivalence test at ±2 points showed 2 of 15 equivalent, 11 inconclusive and 2 worse. Count only the reasoning trace.

### CoLaR · 2025

**Token count** · [Paper](https://arxiv.org/abs/2505.16552) · [xiaomi-research/colar](https://github.com/xiaomi-research/colar)

Learn continuous reasoning states for several consecutive token embeddings and predict those states directly. Across four math datasets the authors report 53.3% shorter reasoning with 4.8% performance degradation vs explicit reasoning.

*Limit.* Fewer latent steps can change accuracy and make the intermediate reasoning less inspectable.

### TokenSkip · 2025

**Token count** · [Paper](https://arxiv.org/abs/2502.12067) · [hemingkx/TokenSkip](https://github.com/hemingkx/TokenSkip)

Prune less important tokens in training traces. Teach the model to reason with a requested compression level. On GSM8K, Qwen2.5-14B-Instruct went from 313 to 181 reasoning tokens with under 0.4% reported degradation.

*Limit.* Smaller models can be less tolerant. It changes what the model writes, so test the final answer independently.

### TokenSqueeze · 2025

**Token count** · [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8442d394d8266db6fdf92583a4783e8c-Abstract-Conference.html) · [zhangyx1122/TokenSqueeze](https://github.com/zhangyx1122/TokenSqueeze)

Select reasoning paths of suitable depth from self-generated data and shorten the wording before fine-tuning. DeepSeek-R1-Distill-Qwen-7B used about 50% fewer tokens on MATH500 at similar accuracy.

*Limit.* Selected math benchmark. A token reduction leaves hardware latency and performance on other tasks open.

## Verified decoding

### DFlash · 2026

**Speed** · [Paper](https://arxiv.org/html/2602.06036v2) · [z-lab/dflash](https://github.com/z-lab/dflash)

A diffusion draft model predicts a whole block. The original model verifies the proposed tokens. Qwen3-8B on a B200 with SGLang achieved 4.2× HumanEval and 5.1× MATH-500 throughput at concurrency 1, falling to 2.4× and 2.8× at 32.

*Limit.* Needs a compatible draft model. Does not shorten the response or change its tokenization. Throughput is workload specific.

### Draft vocabulary trimming · 2026

**Speed** · [Paper](https://arxiv.org/abs/2603.05210)

Balance coverage on assistant responses against the compute cost of the draft output head. On domain tasks the paper reports up to 97% smaller draft vocabularies, up to 16% less latency and 20% higher throughput.

*Limit.* Only up to 6.7% throughput gains out of domain. Target sequence length stays unchanged.

### NanoSpec · 2026

**Speed** · [Paper](https://arxiv.org/abs/2605.26444) · [csAugust/NanoSpec](https://github.com/csAugust/NanoSpec)

Predict a small active vocabulary from the current context and gather only those draft rows. The updated paper reports 51.6% less draft time but 1.17–1.29× overall speedup over EAGLE-2 and EAGLE-3 across seven tasks.

*Limit.* Reduces the cost of the draft model. The expensive target still verifies candidates.

### Phrase-level speculative decoding · 2026

**Speed** · [Paper](https://arxiv.org/abs/2611.12464)

A small head proposes a phrase and expands it into target tokens. The frozen target checks each proposed continuation. Qwen3-4B on an A5000 at batch one reached 2.39× GSM8K, 2.44× MATH-500 and 1.54× MT-Bench vs Hugging Face generate.

*Limit.* Greedy output subject to numerical ties. EAGLE-3 with a large tree was faster. Requires a trained draft head.

Source via index or alternate edition

### SpecVocab · 2026

**Speed** · [Paper](https://arxiv.org/abs/2602.13836) · [SamsungLabs/SpecVocab](https://github.com/SamsungLabs/SpecVocab)

Choose a new vocabulary subset at every draft step instead of permanently trimming the vocabulary. Up to 8.1% higher average throughput over EAGLE-3 in the paper’s tests.

*Limit.* Incremental gain over an already accelerated baseline. Savings depend on the cost of the draft output projection.

### EAGLE-3 · 2025

**Speed** · [Paper](https://arxiv.org/abs/2503.01840) · [SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE)

Train a draft head on multiple layers of the target model to predict and verify a token tree. The study reports up to 6.5× speedup. At batch 64 in SGLang its throughput gain was 1.38×.

*Limit.* Useful baseline for newer drafters. The best low-batch result will overstate gains on some busy servers.

## Tokenizer engines

### GraphTok · 2026

**Speed** · [Paper](https://arxiv.org/abs/2610.13325) · [Msiavashi/GraphTok](https://github.com/Msiavashi/GraphTok)

Runs pre-tokenization, merging and ID assembly in one reusable CUDA graph. Short inputs can use a CPU fallback. In prefix-cached vLLM, mean time to first token improved 2.1–2.4×. The authors report exact IDs across five tokenizer families.

*Limit.* NVIDIA GPUs. Improves the waiting time before generation when tokenizing long prompts is the bottleneck. Output token count stays the same.

### daac-bpe · 2026

**Tool** · [Paper](https://arxiv.org/abs/2605.30813) · [vbkaisetsu/daac-bpe](https://github.com/vbkaisetsu/daac-bpe)

Implements incremental BPE with a double-array Aho–Corasick matcher in Rust. Uses an ordered byte vocabulary and can tune its memory layout against a sample corpus. Provides a pure incremental benchmark.

*Limit.* Independent implementation of Incremental BPE. Its core timing excludes pre-tokenization.

### Delta Tokenizer · 2026

**Speed** · [Paper](https://arxiv.org/abs/2610.19801) · [asu-idi/toktier](https://github.com/asu-idi/toktier)

Repairs a session suffix on CPU and splits long new requests into independently tokenizable segments across CPU cores. Reported median time to first token in SGLang chat fell 59% at 100k tokens. At 4M characters, 16 cores encoded 8.2× faster than serial.

*Limit.* The biggest gains depend on long inputs, prefix reuse or frontend congestion. Shares its implementation with TokTier.

### FastBoundlessBPE · 2026

**Speed** · [Paper](https://arxiv.org/abs/2604.05192) · [kensho-technologies/fastboundlessbpe](https://github.com/kensho-technologies/fastboundlessbpe)

Aggregates frequent adjacent pre-token sequences to fit BoundlessBPE and SuperBPE in two phases. Fitting on 1 GB took 603 seconds for BoundlessBPE and 593 seconds for SuperBPE. The earlier BoundlessBPE fit took 4.7 CPU-days.

*Limit.* The 600× headline concerns vocabulary fitting. It says nothing about training or running a language model.

### GPUTOK · 2026

**Speed** · [Paper](https://arxiv.org/abs/2603.02597) · [venugopalkadamba/gpu-tokenizer](https://github.com/venugopalkadamba/gpu-tokenizer)

Uses a CUDA merge kernel, static lookup map and parallel reductions with a Python interface. On the longest WikiText-103 inputs tested, about 1.7× faster than tiktoken and 7.6× faster than Hugging Face GPT-2.

*Limit.* Exactness was checked against its own CPU algorithm. Production tokenizer equivalence requires a separate test.

### Incremental BPE · 2026

**Speed** · [Paper](https://arxiv.org/abs/2605.30813) · [ModelTC/mtc-inc-bpe](https://github.com/ModelTC/mtc-inc-bpe)

Maintains BPE for every prefix and emits stable tokens early during streaming. The ICML paper reports up to about 3× faster tokenization than Hugging Face and lower latency on pathological inputs than tiktoken.

*Limit.* Improves encoding under fixed merges. The maximum applies to particular inputs and reference versions.

### LLBPE · 2026

**Speed** · [Paper](https://arxiv.org/abs/2610.04951)

Represents the sequence as a linked list in GPU arrays to reduce the data copied on each merge. Reports up to 5.2× the earlier GPU tokenizer throughput and 24.6× that of optimized CPU baselines in its tests.

*Limit.* The paper acknowledges discrepancies in output tokens. Treat the speed result as approximate tokenization.

Source via index or alternate edition

### Peek2 · 2026

**Speed** · [Paper](https://arxiv.org/abs/2601.05833)

Replaces a cl100k-like regular expression with a CPU scanner that inspects the next two Unicode scalars. The authors report a 1.11× overall byte-level BPE encoding gain while preserving the original pre-token boundaries.

*Limit.* A narrow improvement to the input processing pipeline. Check the precise splitting rule in use.

### TokTier · 2026

**Speed** · [Paper](https://arxiv.org/abs/2607.29678) · [asu-idi/toktier](https://github.com/asu-idi/toktier)

Reuses per-session token state and checks the boundary before stitching in new IDs. Fresh inputs can use the GPU. Reported vLLM median time to first token fell 16–34%. No divergence was reported in the authors’ differential tests across 17 families.

*Limit.* The Rust interface returns a patch. Reconstructing the full history through Python can absorb the savings.

### BlockBPE · 2025

**Speed** · [Paper](https://arxiv.org/abs/2507.11941)

Moves BPE merges into GPU thread blocks while removing the regular-expression splitting pass. Up to 2× tiktoken throughput and 2.5× Hugging Face Tokenizers throughput on high-batch inputs.

*Limit.* Removing the split stage changes token boundaries. The paper reports a small quality loss.

### LoPT · 2025

**Tool** · [Paper](https://arxiv.org/abs/2511.04952) · [visionshao/LoPT](https://github.com/visionshao/LoPT)

Divides long documents into overlapping pieces and uses character positions to resolve segment boundaries. The repository combines multiprocessing and C++ overlap matching with Hugging Face tokenizers. Compares IDs with single-pass encoding.

*Limit.* Process startup and overlap work matter on shorter prompts. Test parity for the exact tokenizer configuration.

### rs-bpe · 2025

**Tool** · [gweidart/rs-bpe](https://github.com/gweidart/rs-bpe)

Exposes incremental token counts and efficient substring operations in Rust with Python bindings. Supports UTF-8-safe splitting at a token budget and repeated token-count queries over subranges.

*Limit.* Most useful when an application frequently revises chunk boundaries. Confirm the vocabulary and split rules match deployment.

### GitHub bpe and bpe-openai · 2024

**Speed** · [Repository](https://blog.github.com/ai-and-ml/llms/so-many-tokens-so-little-time-introducing-a-faster-more-flexible-byte-pair-tokenizer/) · [github/rust-gems](https://github.com/github/rust-gems)

Uses a linear-time BPE algorithm with a separate convenience layer for OpenAI encodings. GitHub reported nearly 4× its tiktoken comparator and about 10× Hugging Face in a single-threaded Apple M1 o200k_base test.

*Limit.* Historic developer benchmark. Faster modern library versions can change the ranking.

### c-bpe · n.d.

**Tool** · [andrey-savov/c-bpe](https://github.com/andrey-savov/c-bpe)

Ports the rs-bpe algorithms to C with Python bindings. Provides linear-time token counting, UTF-8-safe chunking and a bundled Rust implementation for benchmarking.

*Limit.* A port of rs-bpe. It is an alternative implementation of the same approach, without independent model-quality evidence.

### fast-bpe-rs · n.d.

**Tool** · [zhixiangli/fast-bpe-rs](https://github.com/zhixiangli/fast-bpe-rs)

Rust and Python BPE training with optional Arrow input and configurable splitting patterns. Can isolate the effect of regex boundaries by training multiple vocabularies from the same Arrow dataset.

*Limit.* No merges cross regex chunks. A changed pattern can affect coverage and compatibility.

### fast-bytelevel-bpe-go · n.d.

**Speed** · [yunnian/fast-bytelevel-bpe-go](https://github.com/yunnian/fast-bytelevel-bpe-go)

Optimizes training of byte-level BPE vocabularies from JSONL in Go and exports Hugging Face JSON. Developer benchmark reports 740 vs 4,407 seconds with the Python Hugging Face iterator path for the same 32,779-entry vocabulary and merges.

*Limit.* One local corpus and narrow training setup. Measures fitting the tokenizer rather than language-model training.

### Fastokens · n.d.

**Tool** · [crusoecloud/fastokens](https://github.com/crusoecloud/fastokens)

Loads Hugging Face tokenizer JSON or tiktoken vocabularies in a Rust inference backend. Includes a verification script and integration examples for Transformers and NVIDIA Dynamo. Useful for testing open-weight models.

*Limit.* Some normalizers, pre-tokenizers and auxiliary encoder outputs are unsupported. Verify each model first.

### FFBPE · n.d.

**Tool** · [tokn-ai/ffbpe](https://github.com/tokn-ai/ffbpe)

Bounds memory for BPE training by restricting stored pair occurrences while retaining global counts. Offers Unicode bigram filtering, frequency cutoffs, rare-character fallback and streaming training in Rust and Python.

*Limit.* Inventory shaping can change the vocabulary. Compare the exact and filtered settings separately.

### Gigatoken · n.d.

**Speed** · [marcelroed/gigatoken](https://github.com/marcelroed/gigatoken)

Parallelizes CPU tokenization of very large files and offers Hugging Face and tiktoken interfaces. The developer reports 6.36 GB/s on Apple M4 Max using Qwen 3 and an 11.9 GB OpenWebText file.

*Limit.* The timing comparison uses different file sizes and splitting policies for the baselines. Recheck under matched conditions.

### riptoken · n.d.

**Speed** · [daechoi/riptoken](https://github.com/daechoi/riptoken)

Reads tiktoken vocabularies with a Rust core and exposes parallel Python batch encoding. The developer reports 5.01× tiktoken on English prose and 2.52× on multilingual text with emoji, using o200k_base on Apple Silicon.

*Limit.* Single-threaded local medians. Test on representative document lengths, scripts and CPU topology.

### rustbpe · n.d.

**Tool** · [karpathy/rustbpe](https://github.com/karpathy/rustbpe)

Trains GPT-style BPE vocabularies in Rust with Python bindings and exports merge ranks for tiktoken. Lets a team train on its own documents, vary vocabulary size and evaluate encoding costs before pretraining.

*Limit.* A new vocabulary still requires model training or adaptation. Export compatibility alone does not preserve embeddings.

### SmolToken · n.d.

**Tool** · [svarunid/smoltoken](https://github.com/svarunid/smoltoken)

Uses Rust and Rayon to train custom BPE vocabularies and parallelize encoding or decoding. Useful as a compact implementation for comparing counting and merge-training strategies.

*Limit.* Its roughly 4× training claim uses an educational Rust port as baseline. Compare against production engines separately.

### Splintr · n.d.

**Tool** · [ml-rust/splintr](https://github.com/ml-rust/splintr)

Dispatches byte BPE, SentencePiece BPE, Unigram and WordPiece through one Rust API. Supports bundled vocabularies, Hugging Face JSON and GGUF vocabulary fields. Includes differential testing against reference implementations.

*Limit.* Custom GGUF parsing and uncommon normalizers need verification. A common interface does not guarantee parity for every model.

### tiktoken.cpp · n.d.

**Tool** · [KolosalAI/tiktoken.cpp](https://github.com/KolosalAI/tiktoken.cpp)

Header-only C++ wrapper around tiktoken-style encodings, PCRE2 and UTF-8 utilities. Uses local .tiktoken files and includes release-build benchmarks for native applications.

*Limit.* Check custom regex flags and special-token behavior against the model’s reference tokenizer.

### toktok · n.d.

**Speed** · [hindsightai/toktok](https://github.com/hindsightai/toktok)

Provides Rust and Python interfaces for bundled OpenAI BPE encodings. Repo reports 211.8 vs 13.8 MB/s for tiktoken on 25 MB of The Pile, cl100k_base, one thread and Python 3.11, with IDs checked.

*Limit.* Single-runner comparison on a small sample. No language-model throughput measurement.

### wordchipper · n.d.

**Speed** · [zspacelabs/wordchipper](https://github.com/zspacelabs/wordchipper)

Separates BPE internals and allows specialized finite-state lexers for selected GPT-style vocabularies. Project reports roughly 2–4× Python throughput versus tiktoken across 4–64 cores on its test machine.

*Limit.* Numbers vary by core count, language binding, and lexer. The repository flags its development status.

### ztok · n.d.

**Tool** · [sirus20x6/ztok](https://github.com/sirus20x6/ztok)

Zig toolkit for tokenization, training and comparison of greedy and minimum-token paths. The repository reports perfect matches in 64 of 65 stress-test cells against reference engines.

*Limit.* Documents a T5 code tie-break discrepancy. Optimal segmentation can also differ from the original model input.

## Evaluation tools

### TokSuite · 2025

**Analysis** · [Paper](https://arxiv.org/abs/2512.20757) · [r-three/TokSuite](https://github.com/r-three/TokSuite)

Isolates tokenizer choice by controlling model architecture, initialization, data and training budget. Releases 14 roughly 1B-parameter models and a five-language benchmark for robustness to text perturbations.

*Limit.* A strong controlled baseline. Check the languages and task types before extrapolating to large instruction-tuned models.

### TokEval · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2608.18062) · [cimeister/tokenizer-intrinsic-evals](https://github.com/cimeister/tokenizer-intrinsic-evals)

Measures structural features such as UTF-8 boundaries, numeric place values and code line breaks. In controlled training runs, information metrics correlated with language modeling up to Spearman ρ = 0.80. Structure mattered for specific tasks.

*Limit.* A correlation on one sweep is insufficient to select a tokenizer for every model. Metric definitions changed from the older toolkit.

### MorphScore · 2025

**Analysis** · [Paper](https://arxiv.org/abs/2507.06378) · [catherinearnett/morphscore](https://github.com/catherinearnett/morphscore)

Checks whether tokens respect boundaries between meaningful parts of words across 70 languages. Five models and seven tasks showed little variance explained by morphological alignment alone.

*Limit.* Useful for diagnosing word fragmentation. It has limited support as a general ranking measure.

### Diffusion tokenEval · n.d.

**Tool** · [aneekroy/tokenEval](https://github.com/aneekroy/tokenEval)

Studies tokenizer behavior in SEDD and LLaDA diffusion models using corruption curves and held-out text. Includes Monte Carlo checks, token fragmentation and cross-tokenizer comparisons on English and optional Hindi data.

*Limit.* Full diffusion evaluation requires checkpoints and GPU access. Its word splitter needs adaptation for CJK.

### English, Spanish and Python benchmark · n.d.

**Tool** · [delcenjo/tokenizer-benchmark](https://github.com/delcenjo/tokenizer-benchmark)

Compares a from-scratch BPE implementation, Hugging Face and tiktoken with repeatable corpus preparation. Reports bytes per token, unknown-token rates, fertility and median speed on literary samples and Python standard-library code.

*Limit.* Whitespace words are a weak baseline for source code. Measure full-model latency independently.

### FLORES tokenizer validation · n.d.

**Tool** · [edu-llm/tokenizer-flores-validation](https://github.com/edu-llm/tokenizer-flores-validation)

Fit BPE and continue the identical merge prefix into SuperBPE on a balanced corpus. Evaluate fixed multilingual text. Contains a training and encoding pipeline plus a benchmark runner for comparing token counts by language.

*Limit.* An encode-only test. No evidence that the shorter vocabulary will give better responses.

### Hugging Face tokbench · n.d.

**Tool** · [huggingface/tokbench](https://github.com/huggingface/tokbench)

Times competing implementations with common measurement loops and an ID verification gate. Compares encoding and decoding speeds, withholding a timing when the engine returns different token IDs.

*Limit.* Use for engines implementing the same tokenizer. Intentionally different vocabularies need separate evaluation.

### Multilingual tokenizer pilot · n.d.

**Tool** · [warrenwoolf/multilingual-tokenizer-benchmarking](https://github.com/warrenwoolf/multilingual-tokenizer-benchmarking)

Pairs intrinsic measures with small GPT training experiments in English, Mandarin and Hungarian. Provides a roughly 50M-parameter model workflow with held-out scoring for each supported tokenizer and language.

*Limit.* Fixed training tokens expose unequal text amounts and different embedding costs. Some language-method pairs are skipped.

### Nordic tokenizer evaluation · n.d.

**Tool** · [acbueff/tokenizer-evaluation](https://github.com/acbueff/tokenizer-evaluation)

Checks efficiency, fairness and vocabulary utilization across Nordic and Germanic languages and code. Reports both per-language and global vocabulary usage, fertility and Gini statistics.

*Limit.* A focused regional diagnostic. Validate quality separately on task-specific models and scripts.

### TkTkT · n.d.

**Tool** · [bauwenst/TkTkT](https://github.com/bauwenst/TkTkT)

Provides one Python interface for many subword segmentation and preprocessing algorithms. Tests controlled changes such as stochastic merge removal, reordered merges or ensuring selected strings enter a BPE vocabulary.

*Limit.* An experimental toolkit. A changed segmentation can require retraining even if the output remains readable.

### Tokenizer analysis suite · n.d.

**Tool** · [mariustomek/tokenizer-analysis-suite](https://github.com/mariustomek/tokenizer-analysis-suite)

Compares multiple vocabularies with information metrics, MorphScore and inequality statistics. Handles raw or pretokenized input, JSON and Parquet and produces comparison plots and LaTeX tables.

*Limit.* Gini and morphological scores diagnose uneven behavior. They need validation against downstream tasks.

### Tokenizer benchmark matrix · n.d.

**Tool** · [Systemcluster/tokenizer-bench](https://github.com/Systemcluster/tokenizer-bench)

Sweeps libraries, tokenization models and corpora from a common Python driver. Stores individual timings and supports selecting particular tokenizer, model and dataset combinations.

*Limit.* Some slow configurations are excluded by default. Check token equality separately before comparing speed.

### Tokenizer LM experiments · n.d.

**Tool** · [cimeister/downstream-tokenizer-evals](https://github.com/cimeister/downstream-tokenizer-evals)

Trains comparable small models with different tokenizers on the same ordered documents. Uses live tokenization of raw Parquet data and bits per byte to compare models within a vocabulary-size group.

*Limit.* Training is required. Fixed token windows expose different numbers of source bytes across tokenizers.

### TokenizerBench · n.d.

**Tool** · [kitefishai/TokenizerBench](https://github.com/kitefishai/TokenizerBench)

Provides small input sets covering human languages, programming languages and scientific formulas. Projects can plug in a tokenizer to inspect token counts on comparable short inputs before a larger experiment.

*Limit.* Small samples can overstate differences. Repeat on actual training text and generated outputs.

## Evaluation studies

### Beyond Token Savings · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2609.32961)

Vary what, when and how much to compress in almost 35,000 software-agent runs. On Terminal-Bench, Qwen3.5-35B-A3B policies using about one-third as many tokens could take 20–80% longer.

*Limit.* Averages hide different tasks solved by different policies. Measure cost per success and whole-task time.

### An information-theoretic perspective · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2601.09039)

Compare pretrained and newly trained tokenizers as compressors under changes of vocabulary, domain and corpus size. Examines regularity, capacity use and train-to-test mismatch in addition to sequence length.

*Limit.* An analysis of representation. Downstream accuracy and latency require model-level experiments.

### Compute Optimal Tokenization · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2605.01188) · [facebookresearch/compute-optimal-tokenization](https://github.com/facebookresearch/compute-optimal-tokenization)

Train 988 latent-token models from 50M to 7B while varying bytes per unit at fixed compute. Optimal data size in bytes scaled with model size. The best compression rate decreased as the training budget grew.

*Limit.* The best bytes per token depends on language and scale. The repo shares fit code and source data.

### Effective context and fragmentation · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2605.13485)

Study how splitting a symbol into smaller lossless units changes prediction within a finite context. On Markov sources the optimal finite-context loss can rise even with a larger window covering the relevant history.

*Limit.* A theoretical mechanism for unexpected losses, with no numerical forecast for a particular deployed LLM.

### H-Net scaling study · 2026

**Compute** · [Report](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)

Compare one-stage H-Net against BPE trained on the same corpus. Fit compute-to-loss curves across scales. Cartesia estimates 1.28× efficiency on validation loss and a 2.04× median over 15 in-distribution programming languages.

*Limit.* Lab report based on fitted loss curves. No measured 2× speedup or equivalent coding success follows.

### H-Net transfer study · 2026

**Analysis** · [Report](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)

Fit how validation loss translates into the probability assigned to correct answers. Correct for token boundaries at prompts. Cartesia reports a 2.06× fitted compute advantage over BPE on OLMES answer loss. Removing BPE pretokenization materially changed this comparison.

*Limit.* Soft answer scores differ from exact accuracy. Same research series as the scaling study.

### Lifecycle-optimal tokenization · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2608.11361)

Measure vocabulary choices at different serving batch sizes on A10G and A100 hardware. For the configurations tested, the inference optimum moved from 32K at batch one to 524K at batch 64 or larger.

*Limit.* The quality measure is bits per byte. These optima are specific to model sizes, hardware and the study’s cost assumptions.

Source via index or alternate edition

### No Single Tokenizer Feature · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2610.21679)

Tests the predictive value of intrinsic tokenizer statistics against downstream model quality. Across about 200 models and nine languages, no single measure predicted performance consistently across model families and tasks.

*Limit.* A correlation within one model family or task can still be useful. Validate on the intended workload.

Source via index or alternate edition

### Prompt Compression in the Wild · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2604.02985)

Measure preprocessing and downstream inference separately across 30,000 queries, model setups and three hardware classes. The authors found up to 18% end-to-end speed improvement from LLMLingua under favorable conditions at comparable response quality.

*Limit.* With optimized serving or short prompts, compression overhead often erased the gains.

### Tokenizer Myths and Where to Find Them · 2026

**Analysis** · [Paper](https://arxiv.org/abs/2611.04215)

Compare bits per byte and unigram-normalized loss while controlling vocabulary size and testing untrained models. Bits per byte can already differ before training. The authors report weak prediction of downstream accuracy in their controls.

*Limit.* Use raw-text loss to compare coding cost and task scores to judge usefulness. Neither alone settles capability.

Source via index or alternate edition

### Beyond Text Compression · 2025

**Analysis** · [Paper](https://arxiv.org/abs/2506.03101)

Use small proxy models and vocabulary-frequency statistics to predict how tokenizer changes transfer across model scales. The tested models showed smaller variation on English tasks than on multilingual ones.

*Limit.* Pilot with representative languages. A single English aggregate can obscure severe regressions.

### Speculative decoding in vLLM · 2025

**Analysis** · [Paper](https://arxiv.org/abs/2601.11580)

Compare n-grams, EAGLE, separate draft models and multi-token prediction in the same serving engine. Target verification often dominates runtime. Accepted length varies by request, dataset and position.

*Limit.* Use a production engine and measure latency by batch size instead of extrapolating from accepted tokens.

### SuperBPE training controls · 2025

**Analysis** · [Report](https://superbpe.github.io/faq.html) · [alisawuffles/tokenizers-superbpe](https://github.com/alisawuffles/tokenizers-superbpe)

Vary context length and tokenizer separately. Count updates at fixed compute. At 8B both tokenizers did better at 3,000 vs 4,096 tokens per sequence. The authors model about 50% lower FLOPs at 128K for the most compressed setting.

*Limit.* The long-context saving is a projection. More updates explain some of the quality difference. The repository is a patched tokenizer library.

### Tokenization constraints in reasoning · 2025

**Analysis** · [Paper](https://arxiv.org/abs/2505.14178)

Study symbolic and arithmetic operations when individual digits or symbols are hidden inside tokens. The evaluation identifies cases where obscuring the elementary units impairs systematic generalization.

*Limit.* Include copying, arithmetic and rare strings in addition to language understanding benchmarks.

### Scaling Laws with Vocabulary · 2024

**Analysis** · [Paper](https://arxiv.org/abs/2407.13623) · [sail-sg/scaling-with-vocab](https://github.com/sail-sg/scaling-with-vocab)

Model the trade between vocabulary size, parameter allocation and data seen under a fixed training budget. At 3B and 2.3 × 10²¹ FLOPs, raising the vocabulary from 32K to 43K improved ARC-Challenge from 29.1 to 32.0.

*Limit.* Study concerns pretraining. Output-head latency in the serving regime can change the best vocabulary size.

### Unpacking Tokenization · 2024

**Analysis** · [Paper](https://arxiv.org/abs/2403.06265)

Vary segmentation and fit models on English and Turkish tasks to test the link between compression and accuracy. Compression correlated more strongly with generation than classification, especially on smaller models.

*Limit.* The relationship is conditional on language, task and scaling regime. Compare against the later negative results.

## Experimental code

### Byte vs subword H-Net study · 2026

**Analysis** · [openai/parameter-golf](https://github.com/openai/parameter-golf/blob/main/records/track_non_record_16mb/2026-03-29_HNet_ByteVsSubword_Study/README.md)

A Parameter Golf contributor compared learned chunking of raw bytes and SentencePiece tokens using a shared nine-layer design. In ten minutes on eight H100s, the best byte setup reached 1.4116 bits/byte vs 1.3734 for the best subword run.

*Limit.* Independent non-record entry. The best configurations and seed counts differed. The byte model needed longer to pull ahead.

### Equal-information window pipeline · 2026

**Tool** · [Paper](https://arxiv.org/abs/2404.03626) · [LZhengisme/neural-ac-compression](https://github.com/LZhengisme/neural-ac-compression)

Trains a byte predictor, splits text by entropy and arithmetic-codes the resulting windows for a second language model. The Stack-Edu example produces compressed training data offline. The original paper reported about 5.3 bytes per symbol.

*Limit.* Independent implementation used for proxy compression. The original method trailed subword baselines on perplexity.

### H-Net matched-compute replication · 2026

**Quality** · [bigwolfeman/hnet-research](https://github.com/bigwolfeman/hnet-research)

Recreates one- and two-stage H-Nets and BPE controls at roughly 42M parameters on a single RTX 5090. In the independent study, two-stage validation loss ranged from 1.0905 to 1.0979 bits/byte vs 1.1109 to 1.1156 for BPE.

*Limit.* Three H-Net seeds and two BPE seeds. The older routing algorithm and smaller models limit comparisons with Cartesia.

### Learned byte boundaries with reinforcement learning · 2026

**Quality** · [Paper](https://arxiv.org/abs/2602.13940) · [SamD770/bitter-lesson-tokenization](https://github.com/SamD770/bitter-lesson-tokenization)

Uses discounted rewards to train discrete boundary decisions inside a byte-level U-Net. Includes alternative routers for comparison. On held-out FineWeb, a 147M variant achieved 1.280 bits/byte vs 1.299 for BPE-guided boundaries and 1.386 for the H-Net estimator.

*Limit.* These are prediction losses for different boundary methods at small scale. Task accuracy was too noisy to use.

### Proxy compression for EvaByte · 2026

**Quality** · [Paper](https://arxiv.org/abs/2602.04289) · [LZhengisme/proxy-compression](https://github.com/LZhengisme/proxy-compression)

Trains on a mixture of raw bytes and externally compressed versions of code. The resulting model reads bytes directly. At 14B, the neural proxy scored 29.9% HumanEval+ pass@1 vs 29.3% for BPE and 24.4% for raw bytes at similar training FLOPs.

*Limit.* At 0.5B it trailed both baselines. This changes pretraining and retains byte-level generation.

### Bangweulu SuperBPE · n.d.

**Tool** · [AtfiWiam/C10-team-Bangweulu](https://github.com/AtfiWiam/C10-team-Bangweulu)

Combine cross-word training and a shortest-path encoder for over 30 African languages. Offers corpus building, script-aware preprocessing, training and verification scripts for a multilingual vocabulary.

*Limit.* The preprocessing removes standalone numbers. Keep a separate round-trip and numerical evaluation on unmodified inputs.

### MEGABYTE in Action · n.d.

**Speed** · [shjwudp/megabyte](https://github.com/shjwudp/megabyte)

Compares standard and modified eight-byte patch models against GPT-2 on WikiText-103 using a PyTorch benchmark. The author reports 197.47 KB/s and 1.09 bits/character for the 126M variant vs 143.68 KB/s and 1.10 for 119M GPT-2.

*Limit.* Independent training benchmark. The original patch model scored 1.13 bits/character and decoding speed was not measured here.

### Miniature BLT from scratch · n.d.

**Tool** · [invaderinvalid/blt](https://github.com/invaderinvalid/blt)

Connects an entropy predictor and patch builder to a global Transformer and local cross-attention decoder. Scripts train and generate on a small Shakespeare sample to inspect whether a byte model can memorize boundaries.

*Limit.* Independent teaching example. Its 300-epoch memorization run offers no held-out quality or speed comparison.

### N-gram patch boundary experiments · n.d.

**Tool** · [sagarsrc/exp-byte-latent-transformer](https://github.com/sagarsrc/exp-byte-latent-transformer)

Estimates byte uncertainty from two- to five-gram counts and plots where different entropy rules split text. Four Project Gutenberg books support side-by-side tests of fixed, space-based and adaptive patching without training a neural router.

*Limit.* Independent segmentation experiment. It does not evaluate a full language model or inference time.

### Tiny Shakespeare BLT notebook · n.d.

**Analysis** · [sb-saksham/byte-latent-transformer-implementation](https://github.com/sb-saksham/byte-latent-transformer-implementation)

Tests patch length and entropy-based vs fixed grouping in a laptop-scale 32M BLT implementation. One run reported validation loss rising from 2.496 to 2.503 bits/byte when average patch length grew from four to eight bytes.

*Limit.* Independent toy study. Entropy vs fixed grouping was within noise. The notebook uses synthetic data if offline.

### TorchTune BLT retrofit · n.d.

**Analysis** · [ianbarber/ttblt](https://github.com/ianbarber/ttblt)

Adds local byte layers and an entropy patcher to Qwen2.5 3B and fine-tunes on 363K SlimOrca examples. The author reports 1.7–2.2 bits/byte when given the correct prefix, yet the model failed to generate coherent text independently.

*Limit.* Failed independent experiment. A limited instruction set may be insufficient to train the new byte layers.

### Trainable H-Net reference with nested tensors · n.d.

**Tool** · [main-horse/hnet-old](https://github.com/main-horse/hnet-old)

Implements variable-length H-Net training with nested tensors and compares forward passes against the original implementation. Includes a FineWeb 10BT training script and diagnostics for compression ratios and loss.

*Limit.* Archived independent prototype. The author flags unresolved uncertainty about gradients and distributed training.

GitHub archived

## Reading lists

### Agent context compression survey · 2026

**Tool** · [YerbaPage/Awesome-Agent-Context-Compression](https://github.com/YerbaPage/Awesome-Agent-Context-Compression)

Track work on long-running agents grouped by method, evaluation strategy and failure mode. An updated reading list with papers on agents that repeatedly observe tools and edit context.

*Limit.* Useful for tracing references. Check the original task completion metric before using a token reduction as an efficiency result.

### What Should Our Tokenizer Be? · 2026

**Analysis** · [Directory](https://baojian.github.io/llm-26-fall/docs/tokenizer-papers.html) · [baojian/llm-26-fall](https://github.com/baojian/llm-26-fall/blob/main/docs/tokenizer-reading-list.md)

Course reading guide on vocabulary choices and tokenizer training data for an English–Chinese model. Indexes 249 papers through September 2026 with filters by research question, topic, venue and year.

*Limit.* A secondary discovery index with overlap across this collection. Check the primary papers for claims.

### Prompt compression survey · 2025

**Tool** · [ZongqianLi/Prompt-Compression-Survey](https://github.com/ZongqianLi/Prompt-Compression-Survey)

Organize methods for replacing long text prompts with shorter text or learned embeddings. The repository accompanies a NAACL survey and points to papers on both discrete and continuous compression.

*Limit.* Different methods require different levels of access to the target model.

### Awesome LLM Tokenization · n.d.

**Tool** · [ahmeterdempmk/awesome-llm-tokenization](https://github.com/ahmeterdempmk/awesome-llm-tokenization)

Follow topic links across segmentation, multilingual work, vocabulary design and tokenizer-free models. Research bibliography with links to papers and several related repositories.

*Limit.* Use for discovery. The underlying papers may use incompatible baselines.

### Awesome Tokenizers · n.d.

**Tool** · [NLPOptimize/awesome-tokenizers](https://github.com/NLPOptimize/awesome-tokenizers)

Browse implementations of common tokenization algorithms in multiple programming languages. Useful when choosing an encoding backend for a specific deployment environment.

*Limit.* Some entries are wrappers. Recheck exact token IDs and count tokenizer speed separately from model time.

### Byte-level LLM index · n.d.

**Tool** · [dydact/awesome-byte-llm](https://github.com/dydact/awesome-byte-llm)

Browse hierarchical, recurrent and direct byte models together with predecessor character systems. Catalogues papers, release links and short descriptions for the byte modeling literature.

*Limit.* A secondary discovery index. Its bibliography overlaps the sources in this catalog.

### Efficient reasoning index · n.d.

**Tool** · [zwxandy/Awesome-Efficient-CoT-Reasoning-Summary](https://github.com/zwxandy/Awesome-Efficient-CoT-Reasoning-Summary)

Follow papers on reducing unnecessary reasoning, budget control and stopping a model early. Provides paper, code and method columns for investigating specific ways of changing output length.

*Limit.* Many techniques are lossy. Compare accuracy at the final answer and along the full budget curve.

### Speculative decoding index · n.d.

**Tool** · [NeuraLiying/awesome-speculative-decoding](https://github.com/NeuraLiying/awesome-speculative-decoding)

Compare families of drafters, tree verification and production serving techniques. Links to papers and available models or code. A starting point for finding compatible speculative checkpoints.

*Limit.* Check support for exact sampling, the intended hardware and the specific target checkpoint.
