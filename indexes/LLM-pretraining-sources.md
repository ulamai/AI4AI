# LLM pretraining efficiency

Research index · 20 December 2026

**223 entries · 364 unique links · 165 papers · 167 GitHub repositories · 23 dataset cards**

Which changes get a language model to the same quality with fewer tokens, less compute or less time? Start with the resource you care about. Matching an average can hide regressions on individual skills.

## Where to start

### Halve training time

DeepSpeed reports 130 vs 260 hours. The plain half-run already scored 42.0 vs 42.5 zero-shot. The intervention recovered the gap and improved the ten-shot score by 1.3 points over that half-run. Repeat the curriculum alone first.

[DeepSpeed Data Efficiency](#deepspeed-data-efficiency) · [ESLM runtime audit](#eslm-runtime-audit)

### Spend fewer FLOPs on the student

MATES used 43.3% of random C4 training compute, including selection. Group-MATES tested a related approach on DCLM. Use an already curated control and include every scoring pass.

[MATES](#mates) · [Group-MATES](#group-mates) · [DsDm](#dsdm)

### Keep the architecture fixed

Compare a public blend, metadata prefixes and a pretrained selector separately. MeCo reported ten-task parity at 160B vs 240B tokens. PreSelect’s stronger average concealed losses on four of seven tasks.

[Nanochat · ClimbMix](#nanochat-climbmix) · [MeCo](#meco) · [PreSelect](#preselect)

### Reuse a scarce corpus

Spend generation on the fragments most likely to benefit. Compare the same source documents as originals, cleaned text, grouped rewrites and simple repeated epochs. Measure both distinct source bytes and training tokens.

[DataOrchestra](#dataorchestra) · [ReScraper](#rescraper) · [Synthetic megadocuments](#synthetic-megadocuments) · [What Is a Repeated Token Worth?](#what-is-a-repeated-token-worth)

### Compare smaller and larger models

BeyondWeb’s 3B model came within 0.3 points of its 8B reference. A 110M model matched 1.3B on Wikipedia entity recall. Compare each size with the improved mix too. The large model can benefit just as much.

[BeyondWeb](#beyondweb) · [Cram Less to Fit More](#cram-less-to-fit-more) · [DatologyAI 12B vs 30B](#datologyai-12b-vs-30b) · [FinePhrase](#finephrase)

### Cut cost per raw token

PatchTrain projects 52.3% of baseline time at the same raw token count. Token Superposition Training used fewer GPU-hours while reading more text. Both alter the learning objective, so test these separately from data selection.

[PatchTrain](#patchtrain) · [Token Superposition Training](#token-superposition-training) · [Aurora + output-only TST](#aurora-output-only-tst)

## A pilot for a half-budget run

1. **Set a meaningful target.** Lock a strong baseline, for example your best existing blend or DCLM with your domain mix. Freeze the tokenizer, context, model, batch, optimizer and evaluation prompts. Set acceptable losses in each skill before looking at results.

2. **Measure the easy saving.** Run the baseline at 100% and 50% of the token budget, with learning-rate decay adjusted to each horizon. A midpoint checkpoint from the long run can understate half-budget performance. Record checkpoint curves, throughput and end scores.

3. **Change one ingredient at a time.** At 50%, try a public ClimbMix swap, a scored subset, or a mixture replacing 10% and 30% of the same source material with rewrites. Include a random subset of equal size. For rewriting, keep a control with the same original document IDs. These fractions are test points.

4. **Test transfer before scaling.** Use three paired seeds for finalists. Test held-out web loss or bits per byte, commonsense, factual QA, math, code, long context and any production tasks. Exclude evaluation documents, near duplicates and paraphrases before scoring. Hold out entire task families from selector development.

5. **Calculate the actual multiplier.** Divide baseline cost by candidate cost at the same quality threshold. For GPU-hours include selection, generation, proxy search, training and any changed post-training. Report raw input, active training tokens and unique source bytes separately. For elapsed time measure the critical path including data stalls and preprocessing.

6. **Make the decision.** A 50% student run with extra work equal to 15% of baseline costs 65% overall, a 1.54× gain. Report single-run and amortized results. Replicate on a larger model with both baseline and improved data. Claim parity only if uncertainty intervals fit the predeclared tolerances for every critical skill.

## Scope and counting

This is a curated research map through 20 December 2026. It includes primary papers, preprints, technical reports, experiment logs, dataset cards, tools and reading lists. Sources were selected for practical relevance. A few preprints were checked through indexed abstracts and project materials. Results come from authors or project maintainers. I did not run the repositories or independently reproduce their results.

Counts use distinct destination URLs, GitHub owner/repository pairs, paper links from arXiv, ACL Anthology, ScienceDirect and Ai2, and Hugging Face dataset cards. Several resources can accompany a single study. A GitHub link may lead to a scorer, an evaluation, a partial implementation or an experiment record. Check the release, dependencies and data rights before training.

Filters identify the question a source can inform. They include unsuccessful tests. Clock time covers observed elapsed time or GPU-hours. Projected time from throughput is kept separate. The training tokens filter includes fixed-batch step comparisons. Unique data means the available source pool. Some studies concern only adaptation after pretraining. Dates refer to a paper or logged experiment, with undated tools left blank.

<a id="contents"></a>

## Browse by topic

- [Selection & scoring](#topic-selection-scoring) · 30 entries

- [Mixtures & curricula](#topic-mixtures-curricula) · 36 entries

- [Synthetic data](#topic-synthetic-data) · 28 entries

- [Token objectives & context](#topic-token-objectives-context) · 22 entries

- [Small models & speedruns](#topic-small-models-speedruns) · 24 entries

- [Scaling & audits](#topic-scaling-audits) · 40 entries

- [Corpora & cleaning](#topic-corpora-cleaning) · 30 entries

- [Training infrastructure](#topic-training-infrastructure) · 8 entries

- [Reading lists](#topic-reading-lists) · 5 entries

## Browse by question

### Training tokens

[MIRA-Group](#mira-group) · [Group-MATES](#group-mates) · [PreSelect](#preselect) · [OPUS](#opus) · [DataMan](#dataman) · [DiSF](#disf) · [FineWeb2-HQ](#fineweb2-hq) · [MASS](#mass) · [QuRating](#qurating) · [D4](#d4) · [Verify PPT at Scale](#verify-ppt-at-scale) · [MeCo](#meco) · [DeepSpeed Data Efficiency](#deepspeed-data-efficiency) · [Holistic Data Scheduler](#holistic-data-scheduler) · [KoCo](#koco) · [LAD-PPT](#lad-ppt) · [NCA pre-pretraining](#nca-pre-pretraining) · [Procedural Pretraining](#procedural-pretraining) · [RNN pre-pretraining for noisy text](#rnn-pre-pretraining-for-noisy-text) · [AutoScale](#autoscale) · [Between Circuits and Chomsky](#between-circuits-and-chomsky) · [DoReMi](#doremi) · [Online Data Mixing](#online-data-mixing) · [Skill-It](#skill-it) · [BeyondWeb](#beyondweb) · [Original WRAP](#original-wrap) · [Rho-1](#rho-1) · [DatologyAI 12B vs 30B](#datologyai-12b-vs-30b) · [Laghu](#laghu) · [Olmicro](#olmicro) · [Falcon-H1 3B](#falcon-h1-3b) · [Sample-Efficient NanoGPT](#sample-efficient-nanogpt) · [Whittle](#whittle) · [The Finetuner’s Fallacy](#the-finetuner-s-fallacy)

### Clock time

[DeepSpeed Data Efficiency](#deepspeed-data-efficiency) · [Token Superposition Training](#token-superposition-training) · [Aurora + output-only TST](#aurora-output-only-tst) · [Multi-token prediction on M4](#multi-token-prediction-on-m4) · [Laghu](#laghu) · [Nanochat · ClimbMix](#nanochat-climbmix) · [CloverLM](#cloverlm) · [Modded NanoGPT](#modded-nanogpt) · [NanoGPT Slowrun](#nanogpt-slowrun) · [ESLM runtime audit](#eslm-runtime-audit)

### Training FLOPs

[MATES](#mates) · [ADAPT online reweighting](#adapt-online-reweighting) · [OPUS](#opus) · [BETR](#betr) · [MASS](#mass) · [DsDm](#dsdm) · [D4](#d4) · [DeepSpeed Data Efficiency](#deepspeed-data-efficiency) · [DoReMi](#doremi) · [Token Superposition Training](#token-superposition-training) · [PatchTrain](#patchtrain) · [H-Net](#h-net) · [Byte Latent Transformer](#byte-latent-transformer) · [SpaceByte](#spacebyte) · [DatologyAI 12B vs 30B](#datologyai-12b-vs-30b) · [MiniPLM](#miniplm) · [Rethinking Pre-pretraining](#rethinking-pre-pretraining) · [ESLM runtime audit](#eslm-runtime-audit) · [Distillation Scaling Laws](#distillation-scaling-laws)

### Unique data

[A Bitter Lesson for Data Filtering](#a-bitter-lesson-for-data-filtering) · [DiSF](#disf) · [SPA](#spa) · [SynPro](#synpro) · [Synthetic megadocuments](#synthetic-megadocuments) · [SimpleStories](#simplestories) · [EntiGraph](#entigraph) · [Training-time augmentation](#training-time-augmentation) · [BabySteps](#babysteps) · [NanoGPT Slowrun](#nanogpt-slowrun) · [Qwenfant](#qwenfant) · [Contrastive decoding for synthetic data](#contrastive-decoding-for-synthetic-data) · [Frequency-aware masked diffusion](#frequency-aware-masked-diffusion) · [BERTtime Stories](#berttime-stories) · [GPT-BERT](#gpt-bert) · [Baby Llama](#baby-llama) · [Internal Data Repetition Destroys Language Models](#internal-data-repetition-destroys-language-models) · [Prescriptive Scaling Laws](#prescriptive-scaling-laws) · [Scaling domain data repetition](#scaling-domain-data-repetition) · [Scaling Laws for Mixture Pretraining Under Data Constraints](#scaling-laws-for-mixture-pretraining-under-data-constraints) · [What Is a Repeated Token Worth?](#what-is-a-repeated-token-worth) · [WildAI](#wildai) · [Pre-training under infinite compute](#pre-training-under-infinite-compute) · [Scaling Data-Constrained Language Models](#scaling-data-constrained-language-models)

### Search & preparation

[AutoData](#autodata) · [Capacity-aware mixture law](#capacity-aware-mixture-law) · [DeMix](#demix) · [FastMix](#fastmix) · [MergeMix](#mergemix) · [Olmix](#olmix) · [TReX](#trex) · [Adaptive Data Optimization](#adaptive-data-optimization) · [RegMix](#regmix) · [Multilingual scaling laws](#multilingual-scaling-laws) · [DoReMi](#doremi) · [DataOrchestra](#dataorchestra) · [ReScraper](#rescraper) · [DataDecide](#datadecide) · [Forecasting Downstream Performance with Proxy Metrics](#forecasting-downstream-performance-with-proxy-metrics) · [Leverage Score Sampling](#leverage-score-sampling) · [Demystifying Synthetic Data in LLM Pre-training](#demystifying-synthetic-data-in-llm-pre-training) · [ML Foundations overtraining testbed](#ml-foundations-overtraining-testbed) · [FOLD](#fold) · [Generative Curation and Atlantic-CC](#generative-curation-and-atlantic-cc)

### Model size

[OPUS](#opus) · [DsDm](#dsdm) · [BeyondWeb](#beyondweb) · [FinePhrase](#finephrase) · [Instruction Pre-Training](#instruction-pre-training) · [H-Net](#h-net) · [DatologyAI 12B vs 30B](#datologyai-12b-vs-30b) · [Laghu](#laghu) · [CloverLM](#cloverlm) · [Olmicro](#olmicro) · [Falcon-H1 3B](#falcon-h1-3b) · [Low-Rank Clone](#low-rank-clone) · [MiniPLM](#miniplm) · [Whittle](#whittle) · [Sheared LLaMA](#sheared-llama) · [Baby Llama](#baby-llama) · [Cram Less to Fit More](#cram-less-to-fit-more) · [The Finetuner’s Fallacy](#the-finetuner-s-fallacy)

### Mixed or negative

[PreSelect](#preselect) · [A Bitter Lesson for Data Filtering](#a-bitter-lesson-for-data-filtering) · [AutoData](#autodata) · [OPUS](#opus) · [BETR](#betr) · [DATE-LM](#date-lm) · [Dini et al. ordering controls](#dini-et-al-ordering-controls) · [FinePhrase](#finephrase) · [WRAP++](#wrap) · [Instruction Pre-Training](#instruction-pre-training) · [Aurora + output-only TST](#aurora-output-only-tst) · [Multi-token prediction on M4](#multi-token-prediction-on-m4) · [Falcon-H1 3B](#falcon-h1-3b) · [BERTtime Stories](#berttime-stories) · [Rethinking Pre-pretraining](#rethinking-pre-pretraining) · [ESLM runtime audit](#eslm-runtime-audit) · [Conditional Transfer from Controlled Pretraining Mixtures to Code](#conditional-transfer-from-controlled-pretraining-mixtures-to-code) · [Curriculum Learning for LLM Pretraining](#curriculum-learning-for-llm-pretraining) · [Internal Data Repetition Destroys Language Models](#internal-data-repetition-destroys-language-models) · [Soft Contamination](#soft-contamination) · [The Magic Correlations](#the-magic-correlations) · [What Is a Repeated Token Worth?](#what-is-a-repeated-token-worth) · [WildAI](#wildai) · [Can Small Training Runs Reliably Guide Data Curation?](#can-small-training-runs-reliably-guide-data-curation) · [Demystifying Synthetic Data in LLM Pre-training](#demystifying-synthetic-data-in-llm-pre-training) · [Distillation Scaling Laws](#distillation-scaling-laws) · [The Emperor’s New Clothes in Benchmarking?](#the-emperor-s-new-clothes-in-benchmarking)

### Adaptation

[MIRA-Group](#mira-group) · [OPUS](#opus) · [MASS](#mass) · [DSIR](#dsir) · [Generative Curriculum Learning](#generative-curriculum-learning) · [Skill-It](#skill-it) · [SPA](#spa) · [UltraData-Math](#ultradata-math) · [WRAP++](#wrap) · [EntiGraph](#entigraph) · [Instruction Pre-Training](#instruction-pre-training) · [MathCoder2](#mathcoder2) · [SPLiCe](#splice) · [CREAM](#cream) · [PoSE](#pose) · [ProLong by Princeton](#prolong-by-princeton) · [ProLong dependency miner](#prolong-dependency-miner) · [Rho-1](#rho-1) · [Low-Rank Clone](#low-rank-clone) · [Sheared LLaMA](#sheared-llama) · [The Finetuner’s Fallacy](#the-finetuner-s-fallacy)

<a id="topic-selection-scoring"></a>

## Selection & scoring

<a id="mira-group"></a>

### MIRA-Group

2026 · Study · Specialization · Training tokens · Adaptation

[MIRA: Mid-training Rubric Anchoring for Source-Aware Data Selection](https://arxiv.org/abs/2605.30288)

Distill five source-specific scoring rubrics for 21 code-related sources into cheaper selectors.

**Finding** Qwen2.5-Coder-14B after identical SFT averaged 64.20 at 25B mid-training tokens versus 63.83 at 50B unfiltered. A random 25B subset already reached 63.23.

**Caveat** Mid-training only. The reported aggregate gives equal weight to four categories spanning nine tests. More than 2M records received teacher scores.

**Compare** [Skill-It](#skill-it) · [The Finetuner’s Fallacy](#the-finetuner-s-fallacy)

<a id="webgraphmix"></a>

### WebGraphMix

2026 · Study · Selection · Other evidence

[Hubs or Fringes: Pretraining Data Selection via Web Graph Centrality](https://arxiv.org/abs/2606.11499)

Blend central and peripheral hosts from the Common Crawl link graph, then combine with text quality.

**Finding** Reported 39.8 for uniform sampling, 41.4 for an equal hub and fringe mix, and 43.8 with quality scores. Models up to 1B.

**Available** Indexed paper and abstract.

**Caveat** This is a fixed-budget result. Compare against a quality-only filter and retain specialist topics.

**Compare** [SPOKES](#spokes) · [D4](#d4)

<a id="group-mates"></a>

### Group-MATES

2025 · Study · Adaptive selection · Training tokens

[facebookresearch/Group-MATES](https://github.com/facebookresearch/Group-MATES) · [Group-Level Data Selection for Efficient Pretraining](https://arxiv.org/abs/2502.14709)

Estimate the joint benefit of groups of examples and select within clusters to reduce redundancy.

**Finding** Up to 1.75× token efficiency against random selection on DCLM. Tested from 400M to 3B across 22 tasks.

**Available** Official DCLM pipeline covering influence collection, relational model training, clustering, LM training and evaluation.

**Caveat** Requires rollout data and a learned selector. The repository specifies a noncommercial license.

**Compare** [MATES](#mates) · [DCLM](#dclm)

<a id="preselect"></a>

### PreSelect

2025 · Study · Document scoring · Training tokens · Mixed or negative

[hkust-nlp/PreSelect](https://github.com/hkust-nlp/PreSelect) · [Predictive Data Selection: The Data That Predicts Is the Data That Teaches](https://arxiv.org/abs/2503.00808)

Rank documents by how closely reference models’ compression rankings track their benchmark rankings. Distill that signal into fastText.

**Finding** On a 300B-token RefinedWeb pool, a 1B model averaged 33.4 on seven tests at 30B tokens versus 32.6 for 90B DCLM-selected tokens.

**Available** Official scorer, 100B-token corpus, code for retraining the filter, processing data and training models.

**Caveat** DCLM kept 30% of the pool versus 10% for PreSelect. The 30B run lost four individual tasks to the 90B run. Reuse the scorer to avoid initial labeling cost.

**Compare** [OPUS](#opus) · [Group-MATES](#group-mates)

<a id="mates"></a>

### MATES

2024 · Study · Adaptive selection · Training FLOPs

[cxcscmu/MATES](https://github.com/cxcscmu/MATES) · [MATES: Model-Aware Data Selection for Efficient Pretraining with Data Influence Models](https://arxiv.org/abs/2406.06046)

Probe a checkpoint on candidate examples. Train a small predictor to rank data for each subsequent 10,000-step stage.

**Finding** On C4 the 1B model reached a random-sampling baseline’s nine-task average using 43.3% of its total FLOPs. Selection consumed 11.5% of MATES compute.

**Available** Official LitGPT scripts for probing, scorer training, ranking, C4 pretraining and evaluation.

**Caveat** The comparison uses random C4 sampling and small models. Repeated scoring adds operational overhead.

**Compare** [Group-MATES](#group-mates) · [DsDm](#dsdm) · [PreSelect](#preselect)

<a id="a-bitter-lesson-for-data-filtering"></a>

### A Bitter Lesson for Data Filtering

2026 · Study · Filtering ablations · Unique data · Mixed or negative

[chrismohrii/bitter-lesson-data-filtering](https://github.com/chrismohrii/bitter-lesson-data-filtering) · [A Bitter Lesson for Data Filtering](https://arxiv.org/abs/2605.19407)

Vary filtering strength and the size of the available data pool under a range of compute budgets.

**Finding** With scarce data and enough compute, retaining nominally lower-quality documents sometimes beat aggressive filtering.

**Available** Author configs, sweep instructions, data perturbation scripts and a preprocessed data link. Uses DCLM and Meta Lingua.

**Caveat** A useful test for over-filtering when data is scarce. Results depend on the data pool and available compute.

<a id="adapt-online-reweighting"></a>

### ADAPT online reweighting

2026 · Study · Selection · Training FLOPs

[Rethinking Data Curation in LLM Training: Online Reweighting Offers Better Generalization than Offline Methods](https://arxiv.org/abs/2605.05227)

Change per-example loss weights during training in place of discarding documents outright.

**Finding** Authors found stronger cross-benchmark transfer at equal FLOPs in their experiments.

**Caveat** End-to-end throughput depends on how scores are computed.

<a id="autodata"></a>

### AutoData

2026 · Study · Selection · Search & preparation · Mixed or negative

[WecoAI/AutoData](https://github.com/WecoAI/AutoData) · [AutoData: Agentic Search for Pre-training Data Selection](https://arxiv.org/abs/2609.19754)

Search over selection programs using proxies. The CORE recipe keeps 50% uniform and ranks the rest with diversity, fluency, density and length features plus noise.

**Finding** A search over ClimbMix produced useful filtering rules, but downstream CORE improvements were statistically inconclusive at larger scale.

**Available** Search loop, feature pipeline and nanochat training setup.

**Caveat** The paper’s 27% speedup refers to the prior nanochat dataset change. Include program search cost.

<a id="bergson"></a>

### Bergson

2026 · Study · Attribution tools · Other evidence

[EleutherAI/bergson](https://github.com/EleutherAI/bergson) · [Bergson: An Open Source Library for Data Attribution](https://arxiv.org/abs/2606.11660)

Estimate which pretraining documents affect held-out queries using methods such as MAGIC, SOURCE and TrackStar.

**Finding** Includes comparisons using removal and retraining to check rankings of influential data.

**Available** Official Python library and command line tools with disk-based gradient stores and multi-node support.

**Caveat** Attribution accuracy and query loss are separate from matched-quality pretraining efficiency.

<a id="capabilibara"></a>

### Capabilibara

2026 · Study · Capability attribution · Other evidence

[HCAI-Lab-GT/capabilibara](https://github.com/HCAI-Lab-GT/capabilibara) · [Capability Provenance in Language Models: A Case Study in Social Reasoning](https://arxiv.org/abs/2606.19625)

Aggregate gradient attribution by topic and format to identify parts of a corpus associated with particular reasoning skills.

**Finding** Selective removal supported some associations, but the capability maps varied across models and corpora.

**Available** Author source snapshot for sampling, attribution, aggregation and validation plus four aggregate result files.

**Caveat** The public snapshot omits document-level scores, raw text and production orchestration. It has not been rerun end to end.

<a id="opus"></a>

### OPUS

2026 · Study · Adaptive selection · Training tokens · Training FLOPs · Model size · Mixed or negative · Adaptation

[gszfwsb/OPUS](https://github.com/gszfwsb/OPUS) · [OPUS: Towards Efficient and Principled Data Selection in Large Language Model Pre-training in Every Iteration](https://arxiv.org/abs/2602.05400)

Score each batch by alignment between candidate optimizer updates and a proxy gradient. Sample useful, diverse sequences.

**Finding** On FineWeb with AdamW, 774M at 30B update tokens averaged 41.43 versus 39.60 at 60B random tokens. A 1.5B random model at 60B scored 41.29.

**Available** Official training code, gradient projection, FineWeb preparation, benchmark proxy scripts, Qwen3 continued pretraining and evaluation.

**Caveat** The proxy uses benchmark similarity. The 1.5B AdamW run at 30B missed the 60B baseline, and 4.7% overhead was measured separately with Muon.

**Compare** [BETR](#betr) · [Soft Contamination](#soft-contamination)

<a id="spokes"></a>

### SPOKES

2026 · Study · Selection · Other evidence

[Spokes: Optimizing for Diverse Pretraining Data Selection](https://arxiv.org/abs/2606.15216)

Jointly optimize subset diversity using G-Vendi scores and document quality.

**Finding** Reported +1.5 points on DCLM and +1.4 on FineWeb over random selection when combined, compared to +0.4 and +0.5 for diversity alone.

**Caveat** Building the selection distribution has a cost. No end-to-end speed measurement.

<a id="attentioninfluence"></a>

### AttentionInfluence

2025 · Study · Document scoring · Other evidence

[alexfdom/attention-influence](https://github.com/alexfdom/attention-influence) · [AttentionInfluence: Adopting Attention Head Influence for Weak-to-Strong Pretraining Data Selection](https://arxiv.org/abs/2505.07293)

Rank documents by how much prediction loss increases when retrieval attention heads are masked in a small model.

**Finding** The original paper reports gains of 1.4–3.5 points across five tasks at 7B parameters and 1T training tokens.

**Available** Independent implementation of retrieval probes, head masking, FineWeb preprocessing, scoring and ranking.

**Caveat** The independent repo covers selection. It does not reproduce the 7B run, and repeated phrases may inflate document scores.

<a id="betr"></a>

### BETR

2025 · Study · Selection · Training FLOPs · Mixed or negative

[Language Models Improve When Pretraining Data Matches Target Tasks](https://arxiv.org/abs/2507.12466)

Use training examples from target tasks to train a fast similarity filter for the web corpus.

**Finding** Fitted 2.1× compute multiplier on target tasks. At 7B on 1.4T tokens on DCLM-RefinedWeb, the targeted average rose from 64.8 to 66.5 but the other suite fell from 36.6 to 35.8.

**Caveat** Select using development tasks only. Hold out entire task families for transfer tests.

**Compare** [OPUS](#opus) · [LLM Decontaminator](#llm-decontaminator)

<a id="dataman"></a>

### DataMan

2025 · Study · Document scoring · Training tokens

[pengr/DataMan](https://github.com/pengr/DataMan) · [DataMan: Data Manager for Pre-training Large Language Models](https://arxiv.org/abs/2502.19363)

Annotate 14 quality criteria and 15 domain labels, then select and mix documents by those ratings.

**Finding** The best overall-score filter trained a 1.3B model on 30B tokens that surpassed uniform sampling with 50% more data.

**Available** Official code for annotation, selection, training and evaluation. Four English or Chinese scorer variants are linked.

**Caveat** The scorer’s fine-tuning examples and full 447B-token annotated corpus are unavailable in the release.

<a id="datamask"></a>

### DATAMASK

2025 · Study · Diversity selection · Other evidence

[ByteDance-Seed/DATAMASK](https://github.com/ByteDance-Seed/DATAMASK) · [Joint Selection for Large-Scale Pre-Training Data via Policy Gradient-based Mask Learning](https://arxiv.org/abs/2512.24265)

Learn a selection mask with policy gradients, balancing quality and diversity across candidate documents.

**Finding** Selected about 10% of 15T FineWeb tokens and evaluated the resulting data on 1.5B dense and 7B MoE models.

**Available** Official mask optimizer, three diversity metrics and a link to FineWeb-Mask. Inputs require quality scores and text features.

**Caveat** The reported 98.9% saving compares selection time with an estimated greedy algorithm. It does not measure pretraining time.

<a id="date-lm"></a>

### DATE-LM

2025 · Study · Attribution evaluation · Mixed or negative

[DataAttributionEval/DATE-LM](https://github.com/DataAttributionEval/DATE-LM) · [DATE-LM: Benchmarking Data Attribution Evaluation for Large Language Models](https://arxiv.org/abs/2507.09424)

Compare attribution methods through downstream selection and training experiments.

**Finding** The study found no attribution method that dominated every task or consistently displaced simpler baselines.

**Available** Official pretraining selection benchmark, checkpoint links, workflow documentation and leaderboard.

**Caveat** Use it to assess scorers before investing in large-scale selection. It supplies no universal efficiency factor.

<a id="delt"></a>

### DELT

2025 · Study · Scoring and curriculum · Other evidence

[microsoft/data-efficacy](https://github.com/microsoft/data-efficacy) · [Data Efficacy for Language Model Training](https://arxiv.org/abs/2506.21545)

Reuse learnability and quality scores for both selection and ordering, including the Folding curriculum.

**Finding** Learnability-quality scoring paired with Folding performed best among the paper’s tested variants at fixed scale.

**Available** Official modular scoring, selection, ordering, training and evaluation code, with 2026 follow-up scheduling methods.

**Caveat** Training improvements at a fixed budget do not determine the savings at matched accuracy.

<a id="disf"></a>

### DiSF

2025 · Study · Diversity selection · Training tokens · Unique data

[MediaBrain-SJTU/DiSF](https://github.com/MediaBrain-SJTU/DiSF) · [Combatting Dimensional Collapse in LLM Pre-Training Data via Diversified File Selection](https://arxiv.org/abs/2504.20644)

Choose files that preserve diversity in text embedding space by controlling the spectrum of feature covariance.

**Finding** The authors report about 1.5× training efficiency and 5× data efficiency on nine tasks with 120M to 1.1B models.

**Available** Official SlimPajama feature extraction, DISF selector, TinyLlama pretraining and diagnostic code.

**Caveat** The larger figure concerns unique data. Evaluation and model conversion are marked unfinished in the README.

<a id="fineweb2-hq"></a>

### FineWeb2-HQ

2025 · Study · Multilingual filtering · Training tokens

[epfml/fineweb2-hq](https://github.com/epfml/fineweb2-hq) · [Enhancing Multilingual LLM Pretraining with Model-Based Data Selection](https://arxiv.org/abs/2502.10361)

Train language-specific quality filters for knowledge-rich web text using fastText or a classifier on XLM-RoBERTa embeddings.

**Finding** In Figure 2, the 1B models reached baseline MMLU or CMMLU around 20B versus 119B tokens in English, Chinese, German and French.

**Available** Official dataset building, embedding and MLP filtering scripts, 20-language data release and Nanotron training configs.

**Caveat** One benchmark per language in these curves. Gains were smaller in lower-resource languages. Corpus embedding adds cost.

**Compare** [FineWeb 2](#fineweb-2)

<a id="mass"></a>

### MASS

2025 · Study · Math selection · Training tokens · Training FLOPs · Adaptation

[lijiazheng0917/MASS](https://github.com/lijiazheng0917/MASS) · [MASS: Mathematical Data Selection via Skill Graphs for Pretraining Large Language Models](https://arxiv.org/abs/2503.14917)

Build a graph of mathematical skills from reference examples and prioritize documents covering related skills.

**Finding** Reports 50–70% fewer training tokens at similar math quality. At 9.6B OpenWebMath update tokens, Mistral-7B averaged 58.4 versus 53.6 on nine tasks.

**Available** Official skill extraction, graph construction, ranking, packing and distributed continued-pretraining scripts.

**Caveat** Continued pretraining from existing models. In the 7B OpenWebMath cost breakdown, preprocessing took under 3% of total compute.

<a id="multi-stage-influence"></a>

### Multi-stage influence

2025 · Study · Capability attribution · Other evidence

[colored-dye/multi_stage_influence_function](https://github.com/colored-dye/multi_stage_influence_function) · [Scalable Multi-Stage Influence Function for Large Language Models via Eigenvalue-Corrected Kronecker-Factored Parameterization](https://arxiv.org/abs/2505.05017)

Estimate how pretraining examples affect predictions after fine-tuning using curvature approximations at both stages.

**Finding** The paper demonstrates the approach on Dolly-v2-3B, tracing fine-tuned predictions to pretraining examples.

**Available** Official decoder-only influence utilities, comparison experiments and factual retrieval demonstrations.

**Caveat** Useful for diagnosing transfer. Attribution estimates require validation before being used to prune a corpus.

<a id="weborganizer"></a>

### WebOrganizer

2025 · Study · Domain filtering · Other evidence

[CodeCreator/WebOrganizer](https://github.com/CodeCreator/WebOrganizer) · [Organize the Web: Constructing Domains Enhances Pre-Training Data Curation](https://arxiv.org/abs/2502.10341)

Classify web documents by topic and format, then tune the mix within a quality-filtered pool.

**Finding** Adding optimized domain mixing to FineWeb-Edu filtering raised mean accuracy from 54.2 to 56.2 in the study.

**Available** Official classifiers with and without URLs, taxonomy definitions, labeling scripts and a 200B-token annotated corpus.

**Caveat** The mixture targeted MMLU and HellaSwag. Check held-out tasks and track category coverage.

<a id="dclm"></a>

### DCLM

2024 · Study · Filtering baseline · Other evidence

[mlfoundations/dclm](https://github.com/mlfoundations/dclm) · [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) · [Dataset](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0)

Combine web extraction, heuristic filtering, deduplication and a fastText quality filter in a controlled training benchmark.

**Finding** The 7B baseline reached 64% five-shot MMLU at 2.6T tokens. It provides a stronger control than uniformly sampled text.

**Available** Official pipeline, filtering configurations, data links, LM training and evaluation harness.

**Caveat** CORE and EXTENDED baselines were corrected in September 2025. Match metric versions across runs.

**Compare** [FineWeb and FineWeb-Edu](#fineweb-and-fineweb-edu) · [Nemotron-CLIMB](#nemotron-climb)

<a id="dsdm"></a>

### DsDm

2024 · Study · Influence selection · Training FLOPs · Model size

[MadryLab/DsDm](https://github.com/MadryLab/DsDm) · [DsDm: Model-Aware Dataset Selection with Datamodels](https://arxiv.org/abs/2401.12926)

Estimate which documents will improve representative tasks using proxy-model gradients and a model of data influence.

**Finding** A 1.3B selected model matched the mean performance of a 1.8B model trained on random data at twice the training compute.

**Available** Official C4 candidate loader and precomputed selections for five methods and six tasks, with Git LFS metadata.

**Caveat** The README marks custom selection as pending. The published training multiplier excludes scoring a fresh corpus.

<a id="ghostsuite"></a>

### GhostSuite

2024 · Study · Attribution tools · Other evidence

[Jiachen-T-Wang/GhostSuite](https://github.com/Jiachen-T-Wang/GhostSuite) · [Data Shapley in One Training Run](https://arxiv.org/abs/2406.11011)

Reuse activations and backpropagated gradients to estimate per-example gradient alignment without storing full gradients.

**Finding** The underlying study estimates training-example contributions from a single training run.

**Available** Official online dot-product and offline projection engines, language-model examples and TorchTitan integration.

**Caveat** This is a building block for selection. It requires a validation objective and an integration with the training loop.

<a id="prox"></a>

### ProX

2024 · Study · Document cleaning · Other evidence

[GAIR-NLP/ProX](https://github.com/GAIR-NLP/ProX) · [Programming Every Example: Lifting Pre-training Data Quality Like Experts at Scale](https://arxiv.org/abs/2409.17115)

Use small language models to write cleaning operations for individual documents and chunks, then execute those edits.

**Finding** The paper reports gains above 2% over original or filtered text across several general pretraining datasets.

**Available** Official refinement code and models, DCLM-pro corpus, training and evaluation instructions.

**Caveat** The method adds processing before training. Evaluate the cost of the refiner and audit retained content.

<a id="qurating"></a>

### QuRating

2024 · Study · Document scoring · Training tokens

[princeton-nlp/QuRating](https://github.com/princeton-nlp/QuRating) · [QuRating: Selecting High-Quality Data for Training Language Models](https://arxiv.org/abs/2402.09739)

Train a rater from pairwise judgments and use quality scores as sampling logits to preserve diversity.

**Finding** Educational-value sampling at 30B tokens yielded similar results to uniform sampling for 50% more steps in the 1.3B study.

**Available** Official 1.3B rater, 250K pairwise judgments, 260B-token scored corpus, sampling code and trained models.

**Caveat** Rating the full corpus costs inference. The authors document domain and regional biases in the scores.

<a id="d4"></a>

### D4

2023 · Study · Selection · Training tokens · Training FLOPs

[D4: Improving LLM Pretraining via Document De-Duplication and Diversification](https://arxiv.org/abs/2308.12284)

Cluster document embeddings to remove semantically redundant examples and promote diversity.

**Finding** About 20% efficiency improvement and up to 2% higher mean accuracy across 16 tasks at 6.7B.

**Caveat** Test the incremental effect after standard deduplication. Embedding the pool has a cost.

<a id="dsir"></a>

### DSIR

2023 · Study · Distribution matching · Adaptation

[p-lambda/dsir](https://github.com/p-lambda/dsir) · [Data Selection for Language Models via Importance Resampling](https://arxiv.org/abs/2302.03169)

Use hashed n-gram frequency ratios to sample a corpus resembling a target distribution on CPUs.

**Finding** Matched expert curation across eight target distributions in the original continued-pretraining study.

**Available** Official data-selection package, experiments, example datasets and model links.

**Caveat** The original evidence relies on encoder evaluations. Use as a low-cost sampling baseline for decoder experiments.

[Back to topics](#contents)

<a id="topic-mixtures-curricula"></a>

## Mixtures & curricula

<a id="verify-ppt-at-scale"></a>

### Verify PPT at Scale

2026 · Study · Synthetic warmup · Training tokens

[gucci-j/verify-ppt-at-scale](https://github.com/gucci-j/verify-ppt-at-scale) · [Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](https://arxiv.org/abs/2609.39827)

Test formal-language warmups across model scales and web, code and math blends.

**Finding** Table 15, 3B Marin. A 500-step k-Shuffle Dyck stage then 63B tokens scored 62.3 versus 62.0 at 84B without warmup.

**Available** Nanotron experiments, preprocessing and detailed GPU requirements for large ablations.

**Caveat** The 500-step warm-up costs roughly 1% extra compute. See Rethinking Pre-pretraining for a negative result at different scale and initialization.

**Compare** [Rethinking Pre-pretraining](#rethinking-pre-pretraining)

<a id="meco"></a>

### MeCo

2025 · Study · Metadata conditioning · Training tokens

[princeton-pli/MeCo](https://github.com/princeton-pli/MeCo) · [Metadata Conditioning Accelerates Language Model Pre-training](https://arxiv.org/abs/2501.01956)

Prefix documents with source domains and exclude prefix tokens from loss. Remove tags in the last tenth of updates.

**Finding** On DCLM, a 1.6B model reached a 56.7 ten-task mean in 160B tokens versus 240B normally.

**Available** Training and cooldown configuration, checkpoints and tokenized-data instructions.

**Caveat** Perplexity was worse at 13.3 versus 12.9. Downloading prepared data from S3 may incur charges.

**Compare** [KoCo](#koco)

<a id="deepspeed-data-efficiency"></a>

### DeepSpeed Data Efficiency

2022 · Study · Curriculum and routing · Training tokens · Clock time · Training FLOPs

[deepspeedai/Megatron-DeepSpeed](https://github.com/deepspeedai/Megatron-DeepSpeed) · [deepspeedai/DeepSpeed](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/data-efficiency.md) · [DeepSpeed Data Efficiency: Improving Deep Learning Model Quality and Training Efficiency via Efficient Data Sampling and Routing](https://arxiv.org/abs/2212.03597) · [Tutorial](https://www.deepspeed.ai/tutorials/data-efficiency/)

Ramp sequence length and vocabulary rarity. Skip randomly selected tokens in intermediate layers early in training.

**Finding** Table 3, 1.3B GPT on 64 V100s, 19 tasks. The 300B baseline took 260 h and scored 42.5 zero-shot and 44.0 ten-shot. At a 150B budget in 130 h, ordinary training scored 42.0 and 42.7. Curriculum plus routing scored 42.8 and 44.0.

**Available** Megatron-DeepSpeed code and GPT launchers in examples_deepspeed/data_efficiency/gpt/pretrain.

**Caveat** Curriculum alone reached 42.6 and 43.7 in 129 h. Routing counts layer-adjusted tokens. The full recipe is a time result on an older stack.

**Compare** [Dini et al. ordering controls](#dini-et-al-ordering-controls) · [ESLM runtime audit](#eslm-runtime-audit)

<a id="capacity-aware-mixture-law"></a>

### Capacity-aware mixture law

2026 · Study · Mixtures · Search & preparation

[Capacity-Aware Mixture Law Enables Efficient LLM Data Optimization](https://arxiv.org/abs/2603.08022)

Fit a mixture model using smaller MoEs and extrapolate to 55B total, 1.2B active parameters.

**Finding** Cuts mixture optimization cost by 50% versus the studied alternatives, with up to 3% better downstream performance.

**Caveat** Only the mixture search budget was halved.

<a id="curriculum-guided-layer-scaling"></a>

### Curriculum-Guided Layer Scaling

2026 · Study · Curriculum and architecture · Other evidence

[su-karanps/cgls](https://github.com/su-karanps/cgls) · [Curriculum-Guided Layer Scaling for Language Model Pretraining](https://arxiv.org/abs/2506.11389)

Start shallow and grow transformer depth as the stream shifts toward more difficult material.

**Finding** The study includes a 100M stories-to-web model and a 1.2B model on difficulty-ranked DCLM.

**Available** Data preparation pipeline, classifier integration, progressive stacking and baseline jobs.

**Caveat** A combined architecture and curriculum intervention. The documented setup requires Llama model access.

<a id="data-efficacy-str-and-saw"></a>

### Data Efficacy / STR and SAW

2026 · Study · Ordering · Other evidence

[microsoft/data-efficacy](https://github.com/microsoft/data-efficacy) · [Demystifying Data Organization for Enhanced LLM Training](https://arxiv.org/abs/2605.30334)

Reuse sample scores for cyclic curricula while preserving local variety in batches.

**Finding** Studies ordering in both pretraining and supervised fine-tuning.

**Available** Microsoft data_ordering code plus DELT scoring and selection utilities.

**Caveat** Measure scoring cost if scores are not already available. Compare with shuffling the identical token set.

<a id="dataflex"></a>

### DataFlex

2026 · Study · Online mixing · Other evidence

[OpenDCAI/DataFlex](https://github.com/OpenDCAI/DataFlex) · [DataFlex: A Unified Framework for Data-Centric Dynamic Training of Large Language Models](https://arxiv.org/abs/2603.26164)

Compare dynamic selection, mixture updates and sample weighting in a common training loop.

**Finding** The repository reports mixture experiments on SlimPajama subsets.

**Available** LLaMA-Factory extension with algorithms, trainer abstractions and example configurations.

**Caveat** Use for side-by-side testing. Its methods incur different per-step overheads.

<a id="demix"></a>

### DeMix

2026 · Study · Mixture search · Search & preparation

[Lucius-lsr/DeMix](https://github.com/Lucius-lsr/DeMix) · [Decouple Searching from Training: Scaling Data Mixing via Model Merging for Large Language Model Pre-training](https://arxiv.org/abs/2602.00747)

Train a component model per source. Search ratios by merging weights and evaluating the resulting models.

**Finding** Once training is complete, additional mixtures require only merging and evaluation.

**Available** Merge scripts, links to seven component models, 16 references and the 2T stage-three corpus.

**Caveat** Component runs cost compute. Earlier-stage corpora have described ratios and sources but are unavailable in full.

<a id="dini-et-al-ordering-controls"></a>

### Dini et al. ordering controls

2026 · Study · Ordering · Mixed or negative

[lucadinidue/curriculum_learning](https://github.com/lucadinidue/curriculum_learning) · [On the impact of pretraining data ordering in transformer encoder- and decoder-only language models](https://www.sciencedirect.com/science/article/abs/pii/S0950705126005769)

Compare complexity and inverse curricula to five random orders under matched conditions.

**Finding** Decoder-only models were relatively insensitive to forward order. No consistent overall gain emerged.

**Available** Training and probing scripts, modules, results and token counts for encoder and decoder experiments.

**Caveat** Italian readability measures and the experimental scale limit cross-language extrapolation.

<a id="drop-stable-rampup"></a>

### Drop-Stable-Rampup

2026 · Study · Curricula · Other evidence

[How Should LLMs Consume High-Quality Data? Optimal Data Scheduling via Quality-Aware Functional Scaling Laws](https://arxiv.org/abs/2605.25698)

When switching to clean mid-training data, reduce batch size, keep it stable, then increase it late.

**Finding** A 15B MoE on 108B tokens gained 1.70 points over warmup-stable-decay on the proprietary mix.

**Caveat** The schedule changes optimization as well as data use. This concerns mid-training.

<a id="fastmix"></a>

### FastMix

2026 · Study · Mixture search · Search & preparation

[hrtan/fastmix](https://github.com/hrtan/fastmix) · [FastMix: Fast Data Mixture Optimization via Gradient Descent](https://arxiv.org/abs/2606.14971)

Use alignment between source gradients at the output head and validation gradients to adjust sampling weights.

**Finding** Finds weights while training one proxy model.

**Available** PyTorch proxy training, preprocessing, domain configs, validation and supervised target variants.

**Caveat** Search cost depends on how often validation gradients are computed. Use a separate final test suite.

<a id="generative-curriculum-learning"></a>

### Generative Curriculum Learning

2026 · Study · Curricula · Adaptation

[Generative Curriculum Learning](https://arxiv.org/abs/2612.04319)

Construct seven grades of synthetic problems. In each phase draw 95% from the active grade and 5% from the others.

**Finding** At 1B total tokens the 1.7B Qwen3 configuration gained 5.7 points on GSM8K and 7.2 on MATH-500 pass@8 against shuffling the same data.

**Caveat** Short synthetic math runs with eight attempts. Ordinary curricula on the web did not reliably transfer.

<a id="holistic-data-scheduler"></a>

### Holistic Data Scheduler

2026 · Study · Mixtures · Training tokens

[Holistic Data Scheduler for LLM Pre-training via Multi-Objective Reinforcement Learning](https://arxiv.org/abs/2606.24133)

Use multi-objective reinforcement learning to choose training sources online.

**Finding** On The Pile the authors report 44% fewer iterations to the next-best method’s final validation perplexity.

**Available** Indexed paper and abstract.

**Caveat** Include scheduler overhead. This is a loss milestone and iteration count.

<a id="koco"></a>

### KoCo

2026 · Study · Curricula · Training tokens

[KoCo: Conditioning Language Model Pre-training on Knowledge Coordinates](https://arxiv.org/abs/2604.12397)

Prefix documents with source, functional role and how long their facts remain current.

**Finding** Authors estimate 30% faster convergence at 300M and 600M. Separately, a 1.6B comparison reports 53.48 across ten tasks.

**Caveat** Check label generation cost and use tag-free evaluation. A convergence curve does not establish wall time.

<a id="lad-ppt"></a>

### LAD-PPT

2026 · Study · Synthetic warm-up · Training tokens

[osekilab/LAD-PPT](https://github.com/osekilab/LAD-PPT) · [chemicaltree/acl2026_ppt](https://github.com/chemicaltree/acl2026_ppt) · [Language Acquisition Device in Large Language Models](https://aclanthology.org/2026.acl-long.895/)

Generate sequences with hierarchy, agreement and long-distance dependencies to test alternatives to bracket tasks.

**Finding** A 500-step warm-up matched leading formal-language methods. MP-STRUCT CORE outperformed the Shuffle-Dyck comparison.

**Available** MP-STRUCT generators, C4 preparation, training, evaluations and a reproduction script. A second repository covers formal baselines and ACL experiments.

**Caveat** The study centers on linguistic structure and token efficiency. Broader skill transfer remains uncertain.

<a id="mergemix"></a>

### MergeMix

2026 · Study · Mixtures · Search & preparation

[MergeMix: Optimizing Mid-Training Data Mixtures via Learnable Model Merging](https://arxiv.org/abs/2601.17858)

Learn model-merging weights to predict mid-training source proportions.

**Finding** 8B and 16B experiments reported rank correlation above 0.9 and competitive performance against manual search.

**Caveat** The gain concerns picking a mix. Validate the final weights in a full training run.

<a id="nca-pre-pretraining"></a>

### NCA pre-pretraining

2026 · Study · Synthetic warm-up · Training tokens

[danihyunlee/nca-pre-pretraining](https://github.com/danihyunlee/nca-pre-pretraining) · [Training Language Models via Neural Cellular Automata](https://arxiv.org/abs/2603.10055)

Initialize the transformer by predicting sequences from neural cellular automata before switching to text.

**Finding** The authors report up to 1.6× faster convergence after 164M synthetic tokens in 400M–3B models.

**Available** JAX generators, warm-up, language training and evaluation scripts for language, math and code.

**Caveat** Rethinking Pre-pretraining found strong initialization sensitivity. Recheck against a tuned equal-compute control.

<a id="olmix"></a>

### Olmix

2026 · Study · Mixture search · Search & preparation

[allenai/olmix](https://github.com/allenai/olmix) · [Olmix: A Framework for Data Mixing Throughout LM Development](https://arxiv.org/abs/2602.12237)

Predict a good blend from many small runs. Reuse weights where sources remain unchanged.

**Finding** Across five revisions to the domain list, reusing weights saved 74% of mixture-search compute at comparable performance.

**Available** Proxy-run configurations, CSV ingestion, regressors, ratio proposals and plots.

**Caveat** Savings refer to revising the mixture. Full pretraining costs remain.

<a id="op-mix"></a>

### OP-Mix

2026 · Study · Mixtures · Other evidence

[Always Learning, Always Mixing: Efficient and Simple Data Mixing All the Time](https://arxiv.org/abs/2605.15220)

Simulate candidate mixtures by interpolating low-rank adapters trained on the current model.

**Finding** Reported 6.3% lower average perplexity than no mixing in pretraining.

**Caveat** Larger compute-saving numbers in the paper refer to continual learning.

<a id="procedural-pretraining"></a>

### Procedural Pretraining

2026 · Study · Synthetic warmup · Training tokens

[zlshinnick/procedural-pretraining](https://github.com/zlshinnick/procedural-pretraining) · [Procedural Pretraining: Warming Up Language Models with Abstract Data](https://arxiv.org/abs/2601.21725)

Use short generated algorithmic sequences before ordinary language training.

**Finding** Authors report matching baseline loss using 55%, 67% and 86% of downstream pretraining data on C4, CodeParrot and DeepMind-Math respectively.

**Available** Procedural warmup and transfer scripts for natural text and reasoning tasks.

**Caveat** Loss matching is narrower than general capability. Use a control with equally many updates on ordinary text.

<a id="rnn-pre-pretraining-for-noisy-text"></a>

### RNN pre-pretraining for noisy text

2026 · Study · Synthetic warmup · Training tokens

[guox18/formal-language-prepretraining](https://github.com/guox18/formal-language-prepretraining) · [Synthetic Pre-Pre-Training Improves Language Model Robustness to Noisy Pre-Training Data](https://arxiv.org/abs/2605.10129)

Pretrain briefly on synthetic temporal structure before introducing noisy natural text.

**Finding** A 65M-token warmup reduced natural-text needs by up to 49% at matching final loss in the 1B experiments.

**Available** Noise generation, Pythia 160M and 1B reproduction scripts, reference results and tokenized RNN samples.

**Caveat** The headline is the best case across noise conditions and excludes the initial warmup tokens.

<a id="specialists-learn-faster"></a>

### Specialists Learn Faster

2026 · Study · Curricula · Other evidence

[Specialists Learn Faster: Knowledge Organization in Pre-training Shapes Knowledge Update Efficiency](https://arxiv.org/abs/2610.13835)

Organize information during pretraining by how it should be updated later.

**Finding** Experiments suggest improved updating of current knowledge while preserving historical facts.

**Available** Indexed paper and abstract.

**Caveat** The savings concern later knowledge updates. Full training cost needs a separate comparison.

<a id="tandem"></a>

### TANDEM

2026 · Study · Mixtures · Other evidence

[TANDEM: Bi-Level Data Mixture Optimization with Twin Networks](https://arxiv.org/abs/2606.04401)

Use two networks to measure which sources benefit most from extra data.

**Finding** Evaluated domain reweighting under multiple settings, including limited data.

**Available** Indexed paper and abstract.

**Caveat** Track the cost of the second network when comparing with a fixed mix.

<a id="trex"></a>

### TReX

2026 · Study · Tokenizer mixture · Search & preparation

[HanGyeol-Yoo/TReX](https://github.com/HanGyeol-Yoo/TReX) · [TReX: Tokenizer Regression for Optimal Data Mixture](https://aclanthology.org/2026.eacl-long.298/)

Find language proportions for fitting a multilingual tokenizer via compression regression.

**Finding** Up to 12% better in-domain and out-of-domain compression against tested Llama 3 and uniform mixtures.

**Available** Mixture generation, tokenizer utilities, byte-length statistics and fitting notebooks.

**Caveat** Compression measures text per token. Recheck downstream accuracy and throughput.

<a id="adaptive-data-optimization"></a>

### Adaptive Data Optimization

2025 · Study · Online mixing · Search & preparation

[yidingjiang/ado](https://github.com/yidingjiang/ado) · [Adaptive Data Optimization: Dynamic Sample Selection with Scaling Laws](https://arxiv.org/abs/2410.11820)

Fit domain-specific learning curves online to estimate which source can still improve.

**Finding** Removes the separate proxy stage and reports competitive results at several compute scales.

**Available** Core algorithm in src/data_selectors/ado.py and a cloud TPU training setup.

**Caveat** Needs per-domain losses and sampling controls. The original implementation assumes GCS and TPUs.

<a id="autoscale"></a>

### AutoScale

2025 · Study · Mixture search · Training tokens

[feiyang-k/AutoScale](https://github.com/feiyang-k/AutoScale) · [AutoScale: Scale-Aware Data Mixing for Pre-Training LLMs](https://arxiv.org/abs/2407.20177)

Estimate domain ratios at small scales and model how those ratios change with the final token budget.

**Finding** At 774M on RedPajama the authors report up to 38% faster validation perplexity convergence versus no reweighting.

**Available** Decoder and encoder experiments, data preparation instructions and training scripts.

**Caveat** This figure concerns perplexity convergence. Proxy and fitting expenses are additional.

<a id="between-circuits-and-chomsky"></a>

### Between Circuits and Chomsky

2025 · Study · Synthetic warmup · Training tokens

[michahu/pre-pretraining](https://github.com/michahu/pre-pretraining) · [Between Circuits and Chomsky: Pre-pretraining on Formal Languages Imparts Linguistic Biases](https://aclanthology.org/2025.acl-long.478/)

Transfer structure from shuffled bracket sequences before pretraining on natural language.

**Finding** A 1B Pythia model matched baseline C4 loss in 1.10B vs 1.63B total tokens, about 33% fewer.

**Available** Formal-language training code, sample Pythia checkpoints, and links to C4 run logs.

**Caveat** The repository labels its checkpoints as examples. Test at longer horizons and matched total cost.

<a id="grape"></a>

### GRAPE

2025 · Study · Mixture search · Other evidence

[Olivia-fsm/GRAPE_data_mixture_with_multi_target](https://github.com/Olivia-fsm/GRAPE_data_mixture_with_multi_target) · [GRAPE: Optimize Data Mixture for Group Robust Multi-target Adaptive Pretraining](https://arxiv.org/abs/2505.20380)

Emphasize targets improving slowly, then adjust source weights to help them.

**Finding** Evaluated on six reasoning benchmarks and eight low-resource languages.

**Available** GPT-2 trainer, configuration files and schedulers for ClimbLab, SlimPajama and Wiki40B.

**Caveat** Multi-target adaptation requires clearly defined target groups.

<a id="mixtera"></a>

### Mixtera

2025 · Resource · Mixture infrastructure · Tooling

[eth-easl/mixtera](https://github.com/eth-easl/mixtera) · [Mixtera: A Data Plane for Foundation Model Training](https://arxiv.org/abs/2502.19790)

Compose token streams by source and metadata, updating weights from training feedback.

**Use** Provides a way to run dynamic mixture experiments on shared data.

**Available** Distributed serving, declarative filtering, static or adaptive mixing and reproducible data loading.

**Caveat** Infrastructure performance and efficiency at a fixed quality target are separate measurements.

<a id="nemotron-climb"></a>

### Nemotron-CLIMB

2025 · Study · Mixtures · Other evidence

[Nemotron-CLIMB: CLustering-based Iterative Data Mixture Bootstrapping for Language Model Pre-training](https://arxiv.org/abs/2504.13161) · [Dataset](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)

Cluster embedded documents and search the cluster proportions with proxy models and a predictor.

**Finding** Provides a curated combination for training and continued pretraining, also used in the nanochat experiment.

**Available** Paper and linked dataset.

**Caveat** The shuffled 400B version is a convenient derived release. Check ordering before making comparisons.

<a id="regmix"></a>

### RegMix

2025 · Study · Mixture search · Search & preparation

[sail-sg/regmix](https://github.com/sail-sg/regmix) · [RegMix: Data Mixture as Regression for Language Model Pre-training](https://arxiv.org/abs/2407.01492)

Sample many data mixtures and regress model performance against proportions.

**Finding** A 512-run proxy sweep predicted a mix that performed best against 64 candidates at 1B parameters and 25B tokens.

**Available** Scripts to prepare sources, sample mixtures, train proxies, and fit or infer ratios.

**Caveat** Validate rankings at intermediate scale. Include the embedding parameters when sizing small proxy runs.

<a id="doge"></a>

### DoGE

2024 · Study · Mixture search · Other evidence

[Olivia-fsm/DoGE](https://github.com/Olivia-fsm/DoGE) · [DoGE: Domain Reweighting with Generalization Estimation](https://arxiv.org/abs/2310.15393)

Learn which source gradients improve a target distribution, then transfer the resulting probabilities.

**Finding** Reported better perplexity and few-shot reasoning on six tasks on SlimPajama.

**Available** Proxy and base training scripts for SlimPajama and out-of-domain tests including Wiki40B Catalan.

**Caveat** An out-of-domain target requires a representative development split.

<a id="multilingual-scaling-laws"></a>

### Multilingual scaling laws

2024 · Study · Mixtures · Search & preparation

[Scaling Laws for Multilingual Language Models](https://arxiv.org/abs/2410.12883)

Learn language sampling weights from smaller models.

**Finding** The study reports transfer of sampling ratios from 85M proxies to 1.2B models.

**Caveat** Evaluate separately by language and script. Token counts are tokenizer-dependent.

<a id="doremi"></a>

### DoReMi

2023 · Study · Mixture search · Training tokens · Training FLOPs · Search & preparation

[sangmichaelxie/doremi](https://github.com/sangmichaelxie/doremi) · [huggingface/nanotron](https://github.com/huggingface/nanotron) · [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429)

Use the excess loss of a small proxy over a reference to learn robust domain weights.

**Finding** The 8B study reached the five-task baseline by 75k versus 200k steps. Reference and proxy training cost another 8% of full-run FLOPs.

**Available** PyTorch implementation with Pile example scripts, configs and evaluation. Nanotron provides a second implementation under examples/doremi.

**Caveat** This is a historical Pile comparison centered on QA. Test against a tuned contemporary blend.

<a id="online-data-mixing"></a>

### Online Data Mixing

2023 · Study · Online mixing · Training tokens

[alon-albalak/online-data-mixing](https://github.com/alon-albalak/online-data-mixing) · [Efficient Online Data Mixing For Language Model Pre-Training](https://arxiv.org/abs/2312.02406)

Use a bandit-style policy to update domain sampling probabilities as training progresses.

**Finding** Matched the next-best method’s final perplexity in 19% fewer iterations. The authors report a 1.9% relative gain in five-shot MMLU.

**Available** GPT-NeoX fork. See SmoothedMeanWeightUpdater in data_sampling_utils.py.

**Caveat** The repository labels itself under development. The iteration result depends on the comparator.

<a id="skill-it"></a>

### Skill-It

2023 · Study · Continued pretraining · Training tokens · Adaptation

[HazyResearch/skill-it](https://github.com/HazyResearch/skill-it) · [Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models](https://arxiv.org/abs/2307.14430)

Estimate skill dependencies and upweight likely prerequisites for skills with high validation loss.

**Finding** In continued training of a 3B model on RedPajama, 1B tokens beat uniform-by-source sampling with 3B tokens.

**Available** Trainer, sampling and evaluation code, saved Natural Instructions graphs and sample scripts.

**Caveat** The ratio concerns additional tokens only. README excludes the RedPajama scripts and graph-estimation code.

[Back to topics](#contents)

<a id="topic-synthetic-data"></a>

## Synthetic data

<a id="dataorchestra"></a>

### DataOrchestra

2026 · Study · Synthetic data · Search & preparation

[GAIR-NLP/DataOrchestra](https://github.com/GAIR-NLP/DataOrchestra) · [DataOrchestra: Learning to Orchestrate Per-Example Curation of Pretraining Data](https://arxiv.org/abs/2607.24717)

Choose per chunk among dropping, retaining, cleaning and tailored rewrites. Route only the chunks that need generation.

**Finding** 7B models averaged 47.66 over 11 tasks versus 45.74 for ProX and 44.79 for raw text. In a separate smaller ablation, estimated curation cost fell from 1,236 to 782 EFLOPs versus running all stages.

**Available** Orchestrator training data, tool invocation scripts and prompts.

**Caveat** The cost comparison is for data processing alone. Table 2 reports training results and Table 3 the smaller ablation.

**Compare** [ProX](#prox) · [ReScraper](#rescraper) · [REWIRE](#rewire)

<a id="beyondweb"></a>

### BeyondWeb

2025 · Study · Synthetic data · Training tokens · Model size

[BeyondWeb: Lessons from Scaling Synthetic Data for Trillion-scale Pretraining](https://arxiv.org/abs/2508.10975)

Mix 60% RedPajama and 40% diverse rewrites grounded in quality-filtered DCLM documents.

**Finding** An 8B model reached the 14-task mean of a 180B Nemotron-Synth mix by 66.2B tokens. At 180B, 3B scored 60.8 vs 61.1 for the 8B reference.

**Caveat** Teacher cost is excluded. The initial text and synthesis pipeline differ, and the complete data mixture is proprietary.

**Compare** [FinePhrase](#finephrase) · [Rewriting Scaling Laws](#rewriting-scaling-laws) · [WRAP++](#wrap)

<a id="fineinstructions"></a>

### FineInstructions

2026 · Study · Synthetic data · Other evidence

[FineInstructions: Scaling Synthetic Instructions to Pre-Training Scale](https://arxiv.org/abs/2601.22146) · [Dataset](https://huggingface.co/datasets/fineinstructions/fineinstructions_nemotron)

Turn documents into grounded instructions and responses for training from scratch.

**Finding** Token-for-token gains on free-form response evaluations.

**Available** Paper and linked dataset.

**Caveat** Evaluations benefit from response-format alignment. Check raw text and code separately.

<a id="finephrase"></a>

### FinePhrase

2026 · Study · Web rewriting · Model size · Mixed or negative

[huggingface/finephrase](https://github.com/huggingface/finephrase) · [How Can We Synthesize High-Quality Pretraining Data? A Systematic Study of Prompt Design, Generator Model, and Source Data](https://arxiv.org/abs/2604.13977) · [Dataset](https://huggingface.co/datasets/HuggingFaceFW/finephrase)

Turn web documents into tables, FAQs, tutorials and math problems with SmolLM2-1.7B. Mix with original text.

**Finding** At 21B tokens, 0.5B with 50% table rewrites scored 14.30 vs 13.38 for 6.2B on FineWeb-HQ alone. Table 21 averages nine seeds.

**Available** Generation, prompts, tokenization, training, evaluation and a 486B-token corpus.

**Caveat** Short runs favor small models. With the same rewrites, 6.2B reached 18.61. Commonsense trailed DCLM on some tasks.

**Compare** [BeyondWeb](#beyondweb) · [Demystifying Synthetic Data in LLM Pre-training](#demystifying-synthetic-data-in-llm-pre-training)

<a id="reasoning-core"></a>

### Reasoning Core

2026 · Study · Procedural reasoning · Other evidence

[sileod/reasoning-core](https://github.com/sileod/reasoning-core) · [Reasoning Core: Designing Broad Procedural Data for Completion-Supervised Reasoning Training](https://arxiv.org/abs/2608.05148)

Generate verifiable tasks across logic, planning, math and structured data with adjustable difficulty and compact answers.

**Finding** In the main 3B comparison, this collection led three alternatives on DROP, LogiQA and ARC-Challenge.

**Available** Generators, semantic scorers, paired training experiments and over 10B pre-generated tokens.

**Caveat** The paper used supervised completion training. Pretraining transfer needs a separate experiment.

<a id="reer-pt"></a>

### REER-PT

2026 · Study · Synthetic data · Other evidence

[REER-PT: Reverse-Engineered Reasoning for Perplexity-Guided Pre-training Data Augmentation](https://arxiv.org/abs/2608.30627)

Insert brief reasoning where the next text is hard to predict but inferable. Filter annotations that leak the target.

**Finding** Matched 680M runs showed gains up to 2.07 points on individual tests.

**Caveat** Teacher generation and selection cost extra. Inspect leakage across rewrites.

<a id="rescraper"></a>

### ReScraper

2026 · Study · Web cleaning and rewriting · Search & preparation

[cxcscmu/ReScraper](https://github.com/cxcscmu/ReScraper) · [ReScraper: Unified Scraping and Cleaning of Web Data for Effective LLM Pretraining](https://arxiv.org/abs/2609.34287)

Use a 0.6B model to extract main content, then keep, edit, delete or rewrite. Copy retained text exactly.

**Finding** A 3.8–4.7% relative gain in DCLM Core over the strongest tested baseline at each of three sizes from 400M to 2.8B.

**Available** Model, data links, training examples, execution code, baseline pipelines and DCLM evaluation.

**Caveat** Count inference on the full raw crawl, including all rejected pages.

**Compare** [DataOrchestra](#dataorchestra) · [Generative Curation and Atlantic-CC](#generative-curation-and-atlantic-cc)

<a id="self-play-pretraining-from-zero-data"></a>

### Self-play pretraining from zero data

2026 · Study · Synthetic data · Other evidence

[Self-Play Pretraining with Zero Data](https://arxiv.org/abs/2609.30063)

Let a self-play system propose executable data generators and train a learner from the resulting sequences.

**Finding** Natural-data loss improved with compute despite no natural examples in training.

**Caveat** A transfer experiment. No evidence of a competitive general model at half cost.

<a id="spa"></a>

### SPA

2026 · Study · Domain adaptation · Unique data · Adaptation

[Tangkexian/SPA](https://github.com/Tangkexian/SPA) · [SPA: A Simple but Tough-to-Beat Baseline for Knowledge Injection](https://arxiv.org/abs/2603.22213)

Revisit passages through seven prompt families, including mind maps, critical questions, cases and teaching narratives.

**Finding** QuALITY accuracy reached 57.03% vs 56.22% for EntiGraph and 51.13% for Active Reading.

**Available** Data generation, tokenization, training and evaluation scripts for three QA settings.

**Caveat** The comparison with EntiGraph uses different generators. The advantage emerged at larger augmentation budgets.

<a id="synpro"></a>

### SynPro

2026 · Study · Adaptive rewriting · Unique data

[cxcscmu/SynPro](https://github.com/cxcscmu/SynPro) · [Generating Pretraining Tokens from Organic Data for Data-Bound Scaling](https://arxiv.org/abs/2605.17849)

When learning plateaus, estimate which content the student has yet to absorb. Update rephrasing and reformatting models.

**Finding** Estimated 3.4–5.2× more effective tokens than repeating the same scarce source text at 400M–2B.

**Available** Influence probes, generator training, vLLM inference, tokenization and continued pretraining scripts.

**Caveat** A data scarcity result. The extra probes, generator updates and synthesized tokens all cost compute.

<a id="synth-and-baguettotron"></a>

### SYNTH and Baguettotron

2026 · Study · Synthetic data · Other evidence

[It's All Training: A Fully Synthetic Single-Stage Recipe for LLMs](https://arxiv.org/abs/2609.37891) · [Dataset](https://huggingface.co/datasets/PleIAs/SYNTH)

Expand sections of 58,698 Wikipedia articles into text, questions, reasoning and dialogue in one training stage.

**Finding** The report finds strong factual precision for small models and a 13B mixture of experts on the selected knowledge distribution.

**Available** Public SYNTH corpus and model family.

**Caveat** Compare factual coverage and recall as well as precision. Generating the corpus consumed additional compute.

<a id="synthetic-megadocuments"></a>

### Synthetic megadocuments

2026 · Study · Document grouping · Unique data

[marin-community/marin • issue](https://github.com/marin-community/marin/issues/3905) · [Data-efficient pre-training by scaling synthetic megadocs](https://arxiv.org/abs/2603.18534)

Join multiple rewrites of each source into a long document or expand the text with explanatory rationales.

**Finding** At 32 generations per document, estimated source-data efficiency rose from 1.48× with separate rewrites to 1.80× with grouping.

**Available** Marin experiment record with links to the implementation branch and experiment logs.

**Caveat** The source data budget is fixed. Long-context training and generating 32 versions add compute. Branch contents unconfirmed.

**Compare** [SynPro](#synpro)

<a id="synthetic-persona-pretraining"></a>

### Synthetic Persona Pretraining

2026 · Study · Document augmentation · Other evidence

[epfl-dlab/spp-data](https://github.com/epfl-dlab/spp-data) · [Synthetic Persona Pretraining: Alignment from Token Zero](https://arxiv.org/abs/2608.13482)

Insert first-person reflections based on a written set of principles into Dolma 3 documents from the start of training.

**Finding** Models up to 3B on 500B tokens followed the principles better when reflections began early instead of late.

**Available** Generation pipeline, source IDs, insertion positions, alternative reflection formats and links to training code.

**Caveat** Evidence concerns alignment. There is no demonstrated gain in general ability per FLOP.

<a id="ultradata-math"></a>

### UltraData-Math

2026 · Resource · Math and textbooks · Adaptation

[UltraData-OpenBMB/UltraData-Math](https://github.com/UltraData-OpenBMB/UltraData-Math) · [Dataset](https://huggingface.co/datasets/openbmb/UltraData-Math)

Preserve formulas during extraction, score math pages, then convert selected documents to tutorials, dialogues and QA.

**Use** MiniCPM-1.2B continued training used roughly 100B tokens, 30% target data and 70% general. The team reports gains on GSM8K and MATH500.

**Available** Parser, cleaner, selector, generator and links to data tiers, including 88B refined tokens.

**Caveat** The code pipeline documentation is incomplete. Corpus size measures supply alone.

<a id="wrap"></a>

### WRAP++

2026 · Study · Synthetic data · Mixed or negative · Adaptation

[WRAP++: Web discoveRy Amplified Pretraining](https://arxiv.org/abs/2604.06829)

Find linked document pairs and synthesize questions requiring facts from both.

**Finding** A 6B-token slice of a 100B mid-training mix raised OLMo 3 7B SimpleQA pass@128 from 34.74 to 37.58. The 12-task mean moved from 68.24 to 68.16.

**Caveat** Retrieving an answer in 128 tries differs from first-answer accuracy. This is targeted mid-training.

<a id="fol-pretrain"></a>

### FOL-Pretrain

2025 · Study · Procedural logic · Other evidence

[iglee/fol-traces](https://github.com/iglee/fol-traces) · [FOL-Pretrain: A complexity annotated corpus of first-order logic](https://arxiv.org/abs/2505.14932v1)

Generate rule sets with SymPy, prompt a model for predicate names and produce verified logic traces with complexity labels.

**Finding** The original release describes 3.5B tokens, including 7.5M synthetic examples.

**Available** Rule generator, predicate prompts, batch collection, processing and dataset creation scripts.

**Caveat** A logic testbed. The paper was later revised as FOL-Traces. Broad pretraining gains remain unmeasured.

<a id="megamath"></a>

### MegaMath

2025 · Study · Math and code · Other evidence

[LLM360/MegaMath](https://github.com/LLM360/MegaMath) · [MegaMath: Pushing the Limits of Open Math Corpora](https://arxiv.org/abs/2504.02807)

Extract formulas from web pages, retrieve math-related code and create QA, translated code and interleaved text with code.

**Finding** The 371B-token corpus includes over 80B synthetic tokens. The authors distinguish web data for full runs from Web-Pro for adaptation.

**Available** Web processing pipeline, code pipeline directory and download recipes for distinct subsets.

**Caveat** The code pipeline documentation is incomplete. Corpus size measures supply, not training savings.

<a id="repro"></a>

### RePro

2025 · Study · Web rewriting · Other evidence

[cxcscmu/RePro](https://github.com/cxcscmu/RePro) · [RePro: Training Language Models to Faithfully Recycle the Web for Pretraining](https://arxiv.org/abs/2510.10681)

Train a 1B rewriter with rewards for quality and fidelity to the source. Filter and mix rewritten pages with originals.

**Finding** A 3.7–14.5% relative accuracy gain over original text alone across runs at 400M, 1.4B and 2.8B, using 22 tasks.

**Available** Rewriter training, sample data, inference, filtering, tokenization, pretraining and evaluation scripts.

**Caveat** The reported 2–3× gain measures use of original data. The README marks the recycled corpus as forthcoming.

<a id="rewire"></a>

### REWIRE

2025 · Study · Synthetic data · Other evidence

[Recycling the Web: A Method to Enhance Pre-training Data Quality and Quantity for Language Models](https://arxiv.org/abs/2506.04689) · [Dataset](https://huggingface.co/datasets/facebook/recycling_the_web)

Salvage low-scoring web pages with guided rewriting and mix them with filtered natural text.

**Finding** Gains over filtered text on 22 tasks were 1.0, 1.3 and 2.5 points for 1B, 3B and 7B students.

**Available** Paper and linked dataset.

**Caveat** Charge the teacher cost or start with the released data.

<a id="simplestories"></a>

### SimpleStories

2025 · Study · Controlled synthetic text · Unique data

[simple-stories/simple_stories_generate](https://github.com/simple-stories/simple_stories_generate) · [Parameterized Synthetic Text Generation with SimpleStories](https://arxiv.org/abs/2504.09184)

Vary topic, theme, style and other parameters in story prompts to control linguistic and semantic diversity.

**Finding** Two million stories per language. The authors report higher sample efficiency than TinyStories on their small-model experiments.

**Available** Batch generation, annotated English and Japanese corpora, links to training code and small models.

**Caveat** A useful low-cost test of diversity and repetition. Transfer to broad general knowledge is unproven.

<a id="cosmopedia"></a>

### Cosmopedia

2024 · Project log · Synthetic textbooks · Other evidence

[huggingface/cosmopedia](https://github.com/huggingface/cosmopedia) · [Project notes](https://huggingface.co/blog/cosmopedia) · [Dataset](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia)

Cluster web pages by topic. Vary topic prompts, target audience and style to generate educational text with Mixtral.

**Finding** The team generated 25B tokens and reports its 1B model beat TinyLlama 1.1B on MMLU and both ARC tasks.

**Available** Prompt builders, bulk generation, MinHash, benchmark decontamination, data and a 1B model.

**Caveat** Generation alone exceeded 10,000 H100 hours. The external model comparison does not isolate a training speedup.

<a id="entigraph"></a>

### EntiGraph

2024 · Study · Domain adaptation · Unique data · Adaptation

[ZitongYang/Synthetic_Continued_Pretraining](https://github.com/ZitongYang/Synthetic_Continued_Pretraining) · [Synthetic continued pretraining](https://arxiv.org/abs/2409.07431)

Extract entities and generate passages linking them to teach more relationships from a limited collection.

**Finding** With 1.3M source tokens expanded to 600M synthetic tokens, the 8B model recovered 80% of the QA gain from access to the documents.

**Available** Generator, replay data setup, Llama 3 continued pretraining, QA evaluation, instruction tuning and retrieval examples.

**Caveat** This trades extra generation and training for a lower requirement for original documents.

<a id="igsm"></a>

### iGSM

2024 · Study · Procedural math · Other evidence

[facebookresearch/iGSM](https://github.com/facebookresearch/iGSM) · [Physics of Language Models: Part 2.1, Grade-School Math and the Hidden Reasoning Process](https://arxiv.org/abs/2407.20311)

Generate grade-school word problems from dependency graphs. Control difficulty by changing operation counts and graph complexity.

**Finding** The authors used the generator for controlled studies of reasoning depth and generalization.

**Available** Problem and solution generator, graph metadata, example notebooks and a full-solution checker.

**Caveat** The checker expects a specific format. Reserve unseen graph structures and test transfer to unrelated questions.

<a id="instruction-pre-training"></a>

### Instruction Pre-Training

2024 · Study · Instruction augmentation · Model size · Mixed or negative · Adaptation

[microsoft/LMOps](https://github.com/microsoft/LMOps/blob/main/instruction_pretrain/README.md) · [Instruction Pre-Training: Language Models are Supervised Multitask Learners](https://arxiv.org/abs/2406.14491)

Generate tasks and responses grounded in each passage. Format them alongside the original text for next-token training.

**Finding** After adaptation, Llama 3 8B scored 74.7 on the finance average vs 72.0 for ordinary adaptation and 71.9 for base 70B.

**Available** Conversion code, instruction synthesizer, dataset links and base models. The finance corpus is withheld.

**Caveat** The 8B model still trailed the 70B model on biomedicine, 61.3 vs 63.9. Both 8B variants also used general instructions.

<a id="mathcoder2"></a>

### MathCoder2

2024 · Study · Math and code · Adaptation

[mathllm/MathCoder2](https://github.com/mathllm/MathCoder2) · [MathCoder2: Better Math Reasoning from Continued Pretraining on Model-translated Mathematical Code](https://arxiv.org/abs/2410.08196)

Translate mathematical reasoning steps into executable code. Pair explanations with code and mix with math text.

**Finding** On Llama 3 8B, adding reasoning and code raised MATH from 34.7 to 38.4 and GSM8K from 65.8 to 69.9 in Table 4.

**Available** Processing and continued training scripts, classifiers, model weights and a partial MathCode-Pile release.

**Caveat** A domain-specific ablation. The full 19.2B-token corpus requires some regeneration.

<a id="opencoder"></a>

### OpenCoder

2024 · Study · Code annealing · Other evidence

[OpenCoder-llm/OpenCoder-llm](https://github.com/OpenCoder-llm/OpenCoder-llm) · [OpenCoder: The Open Cookbook for Top-Tier Code Large Language Models](https://arxiv.org/abs/2411.04905)

Clean and deduplicate repositories, retrieve code-related prose, then add algorithmic and synthetic examples late in pretraining.

**Finding** The paper identifies synthetic annealing data as one contributor alongside filtering and code-related text.

**Available** Code cleaning and evaluation tools, metadata, 1.5B and 8B checkpoints and links to the annealing corpus.

**Caveat** The recipe changes multiple ingredients. Separate annealing from the later supervised instruction data.

<a id="original-wrap"></a>

### Original WRAP

2024 · Study · Synthetic data · Training tokens

[Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling](https://arxiv.org/abs/2401.16380)

Mix C4 with stylistically diverse teacher paraphrases, including Q&A and encyclopedia text.

**Finding** About 3× faster convergence on noisy C4. At equal student compute, mean perplexity improved by over 10% on Pile subsets.

**Caveat** The reference is noisy C4, and generation work sits outside the student curve.

<a id="textbook-quality"></a>

### Textbook Quality

2023 · Resource · Synthetic textbooks · Tooling

[VikParuchuri/textbook_quality](https://github.com/VikParuchuri/textbook_quality) · [Dataset](https://huggingface.co/datasets/vikp/textbook_quality_programming)

Expand seed topics into long educational documents. Optionally retrieve source material for each generation.

**Use** The repository links a 70M-token example corpus.

**Available** Parallel generation scripts, configurable search and generation backends, and an example programming dataset.

**Caveat** Independent implementation. No controlled savings result. Check source fidelity, redundant chapters and retrieval cost.

[Back to topics](#contents)

<a id="topic-token-objectives-context"></a>

## Token objectives & context

<a id="token-superposition-training"></a>

### Token Superposition Training

2026 · Study · Objectives · Clock time · Training FLOPs

[Efficient Pre-Training with Token Superposition](https://arxiv.org/abs/2605.06546)

Average embeddings in groups of 16 for roughly the first quarter of updates, predict the next group, then restore next-token training.

**Finding** 10B MoE with 1B active used 4,768 vs 12,311 B200-hours. Final loss was 2.236 vs 2.252, and seven of eight reported downstream scores improved.

**Available** Paper. HST-MiniMind and Aurora in this index are independent variants with modified objectives.

**Caveat** Reads 2T vs 1.05T raw tokens. Dense 3B reached similar loss in 247 vs 443 B200-hours. Two separate code adaptations in the index change the method.

**Compare** [CACT / HST-MiniMind](#cact-hst-minimind) · [Aurora + output-only TST](#aurora-output-only-tst)

<a id="patchtrain"></a>

### PatchTrain

2025 · Study · Patch training · Training FLOPs

[shaochenze/PatchTrain](https://github.com/shaochenze/PatchTrain) · [Beyond Next Token Prediction: Patch-Level Training for Large Language Models](https://arxiv.org/abs/2407.12665)

Group four tokens for the first two thirds of raw text, then switch to next-token prediction.

**Finding** At 2.7B on 360B Pile tokens, the six-task average was 53.5 vs 53.1. Theoretical cost was 50% and projected runtime was 52.3% of baseline using throughput on eight A100s.

**Available** Authors’ Llama module, data prep and separate patch and token launch scripts.

**Caveat** Both arms read the same raw tokens. Perplexity rose from 7.1 to 7.2. The runtime estimate extrapolates from throughput.

**Compare** [Token Superposition Training](#token-superposition-training)

<a id="aurora-output-only-tst"></a>

### Aurora + output-only TST

2026 · Project log · Multi-token objectives · Clock time · Mixed or negative

[harrrshall/nanogpt-aurora-tst](https://github.com/harrrshall/nanogpt-aurora-tst) · [Efficient Pre-Training with Token Superposition](https://arxiv.org/abs/2605.06546)

An output-only future-token objective with a decaying schedule, paired with an optimizer change.

**Finding** At 3,125 steps, validation loss was 3.27681 vs 3.28196 for Aurora alone and 3.29139 for the original control.

**Available** Independent nanoGPT scripts for the control, optimizer-only and combined arms.

**Caveat** 87.3 vs 86.5 minutes for combined vs control. This adaptation omits the paper’s input grouping.

<a id="cact-hst-minimind"></a>

### CACT / HST-MiniMind

2026 · Project log · Patch training · Other evidence

[xiangao0904/HST-MiniMind](https://github.com/xiangao0904/HST-MiniMind) · [Efficient Pre-Training with Token Superposition](https://arxiv.org/abs/2605.06546)

Add a small next-token calibration loss during token superposition, then recover with plain training.

**Finding** Repo reports mean next-token loss 2.91096 at 100k steps vs 2.91560 at 120k for plain TST.

**Available** Independent MiniMind prototype with scripts, settings and two reported trial seeds. Linked paper describes the parent TST method.

**Caveat** Extra work per step. No matched end-to-end time or general benchmark claim.

<a id="fim-memorization-study"></a>

### FIM memorization study

2026 · Study · Data reuse · Other evidence

[tobiasvonarx/memorization-study-fim](https://github.com/tobiasvonarx/memorization-study-fim) · [Memorization Dynamics of Fill-in-the-Middle Pretraining](https://arxiv.org/abs/2605.22981)

Use matched left-to-right and infilling corpora with controlled repetitions to measure what each objective memorizes.

**Finding** FIM recalled more short or partial spans while left-to-right training favored high-confidence long exact continuations.

**Available** Data preparation, Megatron training code, checkpoints, logs and evaluation probes.

**Caveat** Evaluate more than one span length when testing repeated or rewritten data. No compute multiplier measured.

<a id="soft-mtp"></a>

### Soft-MTP

2026 · Study · Multi-token objectives · Other evidence

[JaydenTeoh/Soft-MTP](https://github.com/JaydenTeoh/Soft-MTP) · [Multi-Token Prediction Done Right](https://arxiv.org/abs/2610.38331)

Recover a self-distillation gradient by reusing next-token and multi-token cross-entropy gradients.

**Finding** Across 167M to 1.2B, the authors report lower next-token perplexity and better zero-shot accuracy than standard MTP.

**Available** Official training, evaluation and benchmark code, four model configurations and checkpoints.

**Caveat** The comparison is against another multi-token objective. Added heads still have a cost versus standard next-token training.

<a id="train-once-answer-all"></a>

### Train Once, Answer All

2026 · Study · Experiment design · Other evidence

[sbordt/pretrain-experiments](https://github.com/sbordt/pretrain-experiments) · [Train Once, Answer All: Many Pretraining Experiments for the Cost of One](https://arxiv.org/abs/2509.23383)

Test multiple small data interventions in one training stream, then check whether the interventions interact.

**Finding** Ten experiments shared a 210B-token training study up to 2.7B.

**Available** Official YAML-driven continued training framework with data insertion and evaluation hooks.

**Caveat** Saves exploratory runs. Interactions can bias effects, so confirm the winner with a full independent run.

<a id="training-time-augmentation"></a>

### Training-time augmentation

2026 · Study · Data reuse · Unique data

[michaelchen-lab/data-augmentations-for-pretraining](https://github.com/michaelchen-lab/data-augmentations-for-pretraining) · [Demystifying Training-Time Augmentation for Data-Constrained Language Model Pretraining](https://arxiv.org/abs/2606.16246)

Vary input noise, span order and target offsets during many passes through scarce text.

**Finding** At 150M and 75M unique tokens over 100 epochs, random replacement won the single-method comparison on minimum validation loss.

**Available** Author training and ablation scripts, data extraction and model wrappers.

**Caveat** Addresses overfitting under repetition. No evidence that this halves total updates.

<a id="h-net"></a>

### H-Net

2025 · Study · Adaptive tokenization · Training FLOPs · Model size

[goombalab/hnet](https://github.com/goombalab/hnet) · [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955)

Learn byte-level segmentation jointly with the model using hierarchical, variable-size chunks.

**Finding** Two-stage 870M H-Net matched the 1.3B token Transformer at 55.5 across seven tasks (Tables 1–2).

**Available** Model modules, configurations, pretrained weights and generation code.

**Caveat** Architecture change. The Transformer retained better FineWeb-Edu bits per byte, 0.730 vs 0.743.

<a id="mtp-curriculum"></a>

### MTP curriculum

2025 · Study · Multi-token objectives · Other evidence

[aynetdia/mtp_curriculum](https://github.com/aynetdia/mtp_curriculum) · [Pre-Training Curriculum for Multi-Token Prediction in Language Models](https://aclanthology.org/2025.acl-long.1243/)

Increase or decrease the number of future tokens predicted as training proceeds.

**Finding** Forward scheduling helped small models while retaining speculative decoding. Reverse scheduling favored next-token quality.

**Available** Author Hugging Face Llama training scripts and schedules.

**Caveat** The experimental code does not prioritize memory-efficient sequential head execution.

<a id="packing-for-latent-multi-hop-reasoning"></a>

### Packing for latent multi-hop reasoning

2025 · Study · Context · Other evidence

[Effect of Document Packing on the Latent Multi-Hop Reasoning Capabilities of Large Language Models](https://arxiv.org/abs/2512.14427)

Compare related document packs with isolated documents to study multi-hop transfer.

**Finding** Some packings improved latent reasoning in the study.

**Caveat** The gains required more compute. Measure attention cost and compare a random packing control.

<a id="splice"></a>

### SPLiCe

2025 · Study · Document packing · Adaptation

[ideas-ncbr/publications_2024](https://github.com/ideas-ncbr/publications_2024) · [Structured Packing in LLM Training Improves Long Context Utilization](https://arxiv.org/abs/2312.17296)

Retrieve and pack related shorter documents into long sequences.

**Finding** Long-context gains on Qasper and retrieval tests after 2–6B adaptation tokens in the 3B to 13B experiments.

**Available** Author repository contains SPLiCe_code.zip. Archive contents were not run.

**Caveat** The benefit is long-context use in an already trained model. Charge retrieval and indexing.

<a id="byte-latent-transformer"></a>

### Byte Latent Transformer

2024 · Study · Adaptive tokenization · Training FLOPs

[facebookresearch/blt](https://github.com/facebookresearch/blt) · [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871)

Start a new patch where next-byte uncertainty increases, sending fewer positions through the expensive global network.

**Finding** FLOP-controlled byte-level scaling study up to 8B parameters with competitive performance.

**Available** Meta model code, preparation scripts, configs and debug launch instructions.

**Caveat** Include the entropy model and local networks. Normalize by bytes and compare total GPU time.

<a id="cream"></a>

### CREAM

2024 · Study · Context extension · Adaptation

[wutong4012/CREAM](https://github.com/wutong4012/CREAM) · [An Efficient Recipe for Long Context Extension via Middle-Focused Positional Encoding](https://arxiv.org/abs/2406.07138)

Sample shifted position indices with extra weight on the middle of the target context.

**Finding** Llama 2 7B experiments use 4k adaptation windows for target contexts up to 256k.

**Available** Author training instructions and evaluation assets.

**Caveat** Long-context adaptation. A 64× ratio of windows would misstate the end-to-end saving.

<a id="in-context-pretraining"></a>

### In-context pretraining

2024 · Study · Document ordering · Other evidence

[swj0419/in-context-pretraining](https://github.com/swj0419/in-context-pretraining) · [In-context Pretraining: Language Modeling Beyond Document Boundaries](https://arxiv.org/abs/2310.10638)

Retrieve neighboring documents and traverse their similarity graph to make each packed context coherent.

**Finding** The paper reports relative gains of 8% on in-context learning and 15% on reading comprehension.

**Available** Author embedding, Faiss search and JSONL ordering workflow.

**Caveat** The index costs compute. Reshuffling individual records or blocking cross-document attention can negate the treatment.

<a id="megatron-lm-mtp"></a>

### Megatron-LM MTP

2024 · Resource · Multi-token objectives · Tooling

[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/multi_token_prediction.md) · [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

Add one or more successive prediction modules and scale the auxiliary loss.

**Use** Useful for profiling auxiliary head cost and testing equal-time quality against a single-token control.

**Available** Megatron Core implementation and configuration reference for DeepSeek-style heads.

**Caveat** The linked DeepSeek-V3 report describes the method. The framework defaults do not reproduce the whole training recipe.

<a id="multi-token-prediction-on-m4"></a>

### Multi-token prediction on M4

2024 · Project log · Multi-token objectives · Clock time · Mixed or negative

[kush-3/mtp-language-model](https://github.com/kush-3/mtp-language-model) · [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)

Compare shared-trunk prediction heads with a parameter-matched next-token baseline.

**Finding** In the repo’s roughly 6M experiment, multi-token training lagged by 0.35 nats and processed 18.6k vs 25.6k tokens/s.

**Available** Independent PyTorch implementation with reference runs, tests and depth trade-off analysis. Linked year and paper refer to the original method.

**Caveat** Tiny model with fewer layers on the main path. The original paper saw positive coding gains at 13B.

<a id="pose"></a>

### PoSE

2024 · Study · Context extension · Adaptation

[dwzhu-pku/PoSE](https://github.com/dwzhu-pku/PoSE) · [PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training](https://arxiv.org/abs/2309.10400)

Train short chunks with random gaps in position indices to simulate much longer ranges.

**Finding** Reported LLaMA extension to 128k positions using a 2k training window.

**Available** Author preprocessing and training code, checkpoints and datasets.

**Caveat** Positional range is distinct from reasoning over 128k actual tokens. Test with multi-document questions.

<a id="prolong-by-princeton"></a>

### ProLong by Princeton

2024 · Study · Document packing · Adaptation

[princeton-nlp/ProLong](https://github.com/princeton-nlp/ProLong) · [How to Train Long-Context Language Models (Effectively)](https://arxiv.org/abs/2410.02660)

Mix books and code repositories with strong short documents. Sort lengths for balanced loads and use document-aware attention.

**Finding** Llama 3 8B used 20B continued training tokens at each of 64k and 512k.

**Available** Training scripts, model checkpoints, prepacked 64k and 512k datasets and SFT recipe.

**Caveat** The base model had already been pretrained. Do not equate the released pool sizes to consumed tokens.

<a id="prolong-dependency-miner"></a>

### ProLong dependency miner

2024 · Study · Context selection · Adaptation

[October2001/ProLong](https://github.com/October2001/ProLong) · [Long Context is Not Long at All: A Prospector of Long-Dependency Data for Large Language Models](https://arxiv.org/abs/2405.17915)

Score how much distant context changes perplexity. Discount trivial repetitions and rank long documents by dependency strength and distance.

**Finding** Author experiments improve long-context benchmarks by prioritizing documents with real dependencies.

**Available** JSONL scoring scripts for one process, multiple processes or multiple nodes.

**Caveat** Separate project from Princeton ProLong. Forward passes for scoring add cost.

<a id="rho-1"></a>

### Rho-1

2024 · Study · Token selection · Training tokens · Adaptation

[microsoft/rho](https://github.com/microsoft/rho) · [oelin/selective-language-modeling](https://github.com/oelin/selective-language-modeling) · [Rho-1: Not All Tokens Are What You Need](https://arxiv.org/abs/2404.07965)

Select targets with high excess loss relative to a reference model trained on the desired distribution.

**Finding** Paper reports reaching math baseline scores 5–10× earlier during continued pretraining.

**Available** Microsoft model links, evaluation harness and reproduced math outputs. The oelin project implements the loss independently.

**Caveat** Specialist result. Include the reference pass. The official README documents evaluation and leaves gaps in the pretraining workflow.

**Compare** [ESLM runtime audit](#eslm-runtime-audit)

<a id="spacebyte"></a>

### SpaceByte

2024 · Study · Adaptive tokenization · Training FLOPs

[kjslag/spacebyte](https://github.com/kjslag/spacebyte) · [SpaceByte: Towards Deleting Tokenization from Large Language Modeling](https://arxiv.org/abs/2404.14408)

Apply the most expensive blocks on selected bytes such as word boundaries.

**Finding** The paper reports approximate parity with tokenized Transformers at fixed training and inference compute.

**Available** Author train.py and reproduce directory.

**Caveat** A simple boundary-based comparison for learned patching. Check on scripts without regular spaces.

[Back to topics](#contents)

<a id="topic-small-models-speedruns"></a>

## Small models & speedruns

<a id="datologyai-12b-vs-30b"></a>

### DatologyAI 12B vs 30B

2026 · Technical report · Small models · Training tokens · Training FLOPs · Model size

[Paper](https://www.datologyai.com/downloads/techreport-text-curation-oct26-01a1cec5-5000-7159-8c3a-0f0a89696ff8.pdf) · [Related source](https://www.datologyai.com/blog/text-curation-oct-2026)

Combine domain-specific filtering, redundancy control, selective rewriting and proxy mixture search on the same 39 source datasets.

**Finding** After post-training, a curated 12B MoE at 440B tokens scored 39.1 vs 37.7 for a 30B baseline at 1T. It used about a fifth of the pretraining FLOPs, but the curated 30B achieved 46.8.

**Caveat** Vendor study. The 6.28× claim is interpolated, and total data-generation and tuning costs are not included.

**Compare** [BeyondWeb](#beyondweb) · [FinePhrase](#finephrase)

<a id="laghu"></a>

### Laghu

2026 · Project log · Small model pretraining · Training tokens · Clock time · Model size

[udgamlabs/laghu](https://github.com/udgamlabs/laghu)

Assemble a 52.6B-token pool from 14 public sources. Remove benchmark overlaps with 13-grams and train a 152M model on roughly 71B tokens.

**Finding** The project reports 13.2 hours on eight A100s. On 1,695 fresh Wikipedia and arXiv documents the base model reached 0.919 bits per byte vs SmolLM2-135M at 0.941.

**Available** Rebuild and training scripts, costs, checkpoints and per-item evaluations.

**Caveat** A text prediction comparison across different systems. Math and instruction following remain weak. Some checkpoints are missing.

**Compare** [Nanochat · ClimbMix](#nanochat-climbmix) · [Olmicro](#olmicro)

<a id="nanochat-climbmix"></a>

### Nanochat · ClimbMix

2026 · Project log · Training speed · Clock time

[karpathy/nanochat](https://github.com/karpathy/nanochat) · [Run log](https://github.com/karpathy/nanochat/blob/master/dev/LOG.md) · [Dataset](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)

Switch from FineWeb-Edu to the ClimbMix blend and retune model depth to hit GPT-2’s DCLM CORE score.

**Finding** The March 4 run took 2 h 01 min versus 2 h 46 min on eight H100s, about 27% less time to the same CORE target.

**Available** Tokenizer, data download, training and evaluation scripts, experiment log and timed runs.

**Caveat** Depth dropped from 26 to 24. This compares two complete training recipes.

**Compare** [Nemotron-CLIMB](#nemotron-climb) · [AutoData](#autodata) · [Laghu](#laghu)

<a id="babysteps"></a>

### BabySteps

2026 · Study · BabyLM training · Unique data

[JorgeCMurillo/babylm-baby-steps](https://github.com/JorgeCMurillo/babylm-baby-steps) · [BabySteps at BabyLM 2026: Stronger Optimization and Causal Baselines for Data-Constrained Pretraining](https://aclanthology.org/2026.babylm-main.63/)

Tune optimizer, learning rate and weight averaging before testing curricula and synthetic examples.

**Finding** At 100M words, a 127.6M causal decoder averaged 56.18 vs 52.79 for the official GPT-2 baseline across seven suites.

**Available** Official data preparation, GPT-BERT and causal configurations, training, validation and pinned evaluation scripts.

**Caveat** Architecture and optimizer changed together. Tested data changes did not improve the final GPT-BERT aggregate.

<a id="cloverlm"></a>

### CloverLM

2026 · Project log · Small model pretraining · Clock time · Model size

[IST-DASLab/CloverLM](https://github.com/IST-DASLab/CloverLM) · [Report](https://github.com/IST-DASLab/CloverLM/blob/main/REPORT.md)

Combine ClimbMix, TokenMonster tokenization, 1,024-token context and low-precision NVFP4 training.

**Finding** The 4B model trained on 309.3B tokens and scored 69.6 vs OPT-175B at 69.0 on a four-task zero-shot average.

**Available** PyTorch trainer, evaluation code, run command and external download for 305B tokenized tokens.

**Caveat** Historical baselines and potential contamination limit the comparison. The main run took about 1,600 B300 GPU-hours.

<a id="modded-nanogpt"></a>

### Modded NanoGPT

2026 · Project log · Training speed · Clock time

[KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

Reach a fixed FineWeb validation target with document-aligned batches, length schedules, multi-token prediction and optimizer changes.

**Finding** The README reports 3.28 validation cross-entropy in under 40 seconds on eight H100s using under 330M tokens.

**Available** Runnable training code, dataset utilities, historical records and a separate fixed-architecture optimization track.

**Caveat** Many algorithm and hardware changes contribute. A FineWeb loss target covers one dimension of quality.

<a id="nanogpt-slowrun"></a>

### NanoGPT Slowrun

2026 · Project log · Data efficiency competition · Clock time · Unique data

[qlabs-eng/slowrun](https://github.com/qlabs-eng/slowrun)

Fix 100M FineWeb tokens and test repeated training, shuffling, regularization and architecture changes.

**Finding** In the one-hour track, shuffling each epoch improved validation loss from 3.402 to 3.376 at about 47 minutes.

**Available** Data preparation, baseline trainer, timed and unrestricted tracks, and scripts for individual records.

**Caveat** The limit covers unique source tokens. Repeated passes still consume compute.

<a id="olmicro"></a>

### Olmicro

2026 · Study · Small model pretraining · Training tokens · Model size

[allenai/olmicro](https://github.com/allenai/olmicro) · [Olmicro: Scaling Down to Accelerate the Science of Language Models](https://allenai.org/papers/olmicro)

Use the Olmo 3 32B mix, then 100B tokens of Dolmino and 100B of Longmino with a hybrid recurrent and attention model.

**Finding** Table 16 reports Olmicro 2.7B at 56.6 on OlmoBaseEval after 5.27T tokens vs SmolLM3 3B at 56.9 after 11.2T.

**Available** Five model sizes, training and evaluation code, linked model weights and optimizer states across 1,707 checkpoints.

**Caveat** Architecture and tokenizer differ. The average obscures weaker math and code scores.

<a id="parameter-golf"></a>

### Parameter Golf

2026 · Study · Model size competition · Other evidence

[openai/parameter-golf](https://github.com/openai/parameter-golf) · [Parameter Golf: What Really Works?](https://aclanthology.org/2026.babylm-main.11/)

Optimize FineWeb compression under a 16 MB artifact limit and ten minutes of training on eight H100s.

**Finding** The analysis reports a decline from 1.2244 to 1.058 bits per byte, about 13.6%, across the competition.

**Available** Official trainer, data utilities, experiment records and results. The linked paper independently analyzes submissions.

**Caveat** Compression is the target. Some techniques spend extra test-time compute.

<a id="perturbed-input-distillation"></a>

### Perturbed-input distillation

2026 · Study · Distillation · Other evidence

[Perturbing Inputs Improves Pretraining Distillation](https://arxiv.org/abs/2611.11598)

Distill on noisy or blended inputs early, then switch to clean distillation within the same token budget.

**Finding** At 500M parameters the best variant beat plain distillation by 0.020 nats in mean loss over three seeds.

**Caveat** Both arms use a teacher. Count its forward passes and compare to ordinary pretraining.

<a id="qwenfant"></a>

### Qwenfant

2026 · Study · BabyLM data generation · Unique data

[Leukas/babylm26](https://github.com/Leukas/babylm26) · [Qwenfant: Train Big Character-level BabyLMs on Concise Parallel Text](https://aclanthology.org/2026.babylm-main.49/)

Compress and translate text into a parallel multilingual corpus and train character-level Qwen-style models.

**Finding** The authors report a gain from summarized and translated text before additional model-size and vocabulary changes.

**Available** The README documents summarization, translation, packing, tokenizer training and model training, plus linked data and weights.

**Caveat** Full results also involve LoRA. A word budget can hide extra character-level tokens and teacher inference.

<a id="strong-teacher-not-needed"></a>

### Strong Teacher Not Needed?

2026 · Study · Pretraining distillation · Other evidence

[zlab-princeton/strong-distill](https://github.com/zlab-princeton/strong-distill) · [Strong Teacher Not Needed? On Distillation in LLM Pretraining](https://arxiv.org/abs/2605.23857)

Vary teacher size and training duration while mixing token prediction with teacher probability targets.

**Finding** Small or undertrained teachers improved some larger students when loss weights were tuned.

**Available** MaxText training code, teacher checkpoint conversion, distillation recipes and distribution filtering.

**Caveat** The experiments target Google TPU environments. Benefits varied by evaluation and loss mix.

<a id="contrastive-decoding-for-synthetic-data"></a>

### Contrastive decoding for synthetic data

2025 · Study · BabyLM data generation · Unique data

[janulm/CD-for-Synthetic-Data-Generation](https://github.com/janulm/CD-for-Synthetic-Data-Generation) · [Contrastive Decoding for Synthetic Data Generation in Low-Resource Language Modeling](https://aclanthology.org/2025.babylm-main.2/)

Generate text by contrasting a trained model with an earlier checkpoint. Retrain on 70% original and 30% generated data.

**Finding** Contrastive generation gave the strongest aggregate improvement. Standard sampling gave the best perplexity and BLiMP score.

**Available** Generator, logits processors, corpus mixing and Llama-style training scripts, plus analysis notebook.

**Caveat** The 100M-word experiments require generator training and inference. Gains vary by metric.

<a id="falcon-h1-3b"></a>

### Falcon-H1 3B

2025 · Study · Small models · Training tokens · Model size · Mixed or negative

[Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance](https://arxiv.org/abs/2507.22448) · [Related source](https://allenai.org/papers/olmicro)

Start with 39.70% original sources, 22.08% rewritten web and curated material, 34.72% rewritten code and math, and 3.50% other synthetic data.

**Finding** Ai2 Olmicro Table 16 reports 63.5 average across five clusters at 2.5T tokens vs 62.9 for Olmo Hybrid 7B at 6.13T.

**Caveat** The smaller model trailed by 7.4 points in generative QA. Architectures differ. This is cross-model evidence.

<a id="frequency-aware-masked-diffusion"></a>

### Frequency-aware masked diffusion

2025 · Study · BabyLM objectives · Unique data

[DespoinaKK/babylm-diffusion](https://github.com/DespoinaKK/babylm-diffusion) · [Masked Diffusion Language Models with Frequency-Informed Training](https://arxiv.org/abs/2509.05056)

Mask rare tokens more frequently and vary the diffusion noise schedule during training.

**Finding** On the 100M-word BabyLM Strict track, the authors report competitive scores against GPT-BERT.

**Available** PyTorch code, BPE preparation, masking logic, training jobs, evaluations and linked models.

**Caveat** Diffusion changes the objective and inference cost. Compare common downstream metrics.

<a id="low-rank-clone"></a>

### Low-Rank Clone

2025 · Study · Model compression · Model size · Adaptation

[CURRENTF/LowRankClone](https://github.com/CURRENTF/LowRankClone) · [A Token is Worth over 1,000 Tokens: Efficient Knowledge Distillation through Low-Rank Clone](https://arxiv.org/abs/2505.12781)

Compress teacher weights with learned low-rank projections and align intermediate activations.

**Finding** The study uses 20B tokens for the compression stage with pretrained Llama and Qwen teachers.

**Available** Training scripts, model conversion, data preprocessing, fine-tuning, evaluation and linked checkpoints.

**Caveat** The teachers were already instruction tuned. The 20B figure excludes their original training.

<a id="miniplm"></a>

### MiniPLM

2025 · Study · Pretraining distillation · Training FLOPs · Model size

[thu-coai/MiniPLM](https://github.com/thu-coai/MiniPLM) · [MiniPLM: Knowledge Distillation for Pre-Training Language Models](https://arxiv.org/abs/2410.17215)

Compare a 1.8B teacher with a 104M reference offline to select useful examples for multiple students.

**Finding** The 500M student matched standard online distillation on mean zero-shot accuracy using 2.2× fewer training-time FLOPs.

**Available** Corpus scoring, selection and training scripts, plus links to the original 100B and selected 50B token sets and models.

**Caveat** Charge the offline scoring separately. Retaining half the source pool does not prove a twofold student training speedup.

<a id="sample-efficient-nanogpt"></a>

### Sample-Efficient NanoGPT

2025 · Project log · Data efficiency competition · Training tokens

[lapp0/sample-efficient-nanogpt](https://github.com/lapp0/sample-efficient-nanogpt)

Repeat intermediate layers within a forward pass to use more computation on each input token.

**Finding** The recurrent run reached 3.2701 validation loss at 668.47M tokens vs a 747.11M-token earlier qualifying run.

**Available** Independent speedrun fork with data loader, training command, run details and logs.

**Caveat** Extra layer passes increase compute per token. This is a historical comparison within this fork.

<a id="smollm2"></a>

### SmolLM2

2025 · Study · Small model pretraining · Other evidence

[huggingface/smollm](https://github.com/huggingface/smollm) · [SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model](https://arxiv.org/abs/2502.02737)

Use small pilot runs to revise the web, math, code and instruction mix at each stage.

**Finding** The team trained a 1.7B model for about 11T tokens and released FineMath, Stack-Edu and SmolTalk.

**Available** The text directory includes curation, pretraining configurations and evaluations, with linked weights and datasets.

**Caveat** A small deployment footprint can require a large training budget.

<a id="whittle"></a>

### Whittle

2025 · Study · Model compression · Training tokens · Model size

[whittle-org/whittle](https://github.com/whittle-org/whittle) · [Where to Begin: Efficient Pretraining via Subnetwork Selection and Distillation](https://arxiv.org/abs/2510.07227)

Search for a subnetwork within an existing teacher, inherit its weights and distill during continued pretraining.

**Finding** The paper reports up to 9.2× fewer student tokens to reach comparable Pythia validation perplexity.

**Available** LitGPT library, examples, architecture search, pruning, distillation and evaluation workflows.

**Caveat** The result assumes a pretrained parent model. Count search and teacher inference costs separately.

<a id="berttime-stories"></a>

### BERTtime Stories

2024 · Study · BabyLM data generation · Unique data · Mixed or negative

[nikitas-theo/BERTtimeStories](https://github.com/nikitas-theo/BERTtimeStories) · [BERTtime Stories: Investigating the Role of Synthetic Story Data in Language Pre-training](https://arxiv.org/abs/2410.15365)

Blend GPT-Neo story completions, TinyStories and BabyLM text, then train an LTG-BERT encoder.

**Finding** Synthetic stories occasionally helped individual scores but generally hurt linguistic understanding.

**Available** Generation, preprocessing and training code, prompts, configuration files and evaluation instructions.

**Caveat** Useful negative control for narrow synthetic data. Results concern encoders and small corpora.

<a id="gpt-bert"></a>

### GPT-BERT

2024 · Study · BabyLM objectives · Unique data

[ltgoslo/gpt-bert](https://github.com/ltgoslo/gpt-bert) · [GPT or BERT: why not both?](https://aclanthology.org/2024.conll-babylm.24/)

Combine causal and masked prediction in a shared transformer trained on a fixed corpus.

**Finding** Hybrid training beat either objective alone in the BabyLM study.

**Available** Corpus and tokenizer tools, training code, configurations and links to 10M-word and 100M-word models and datasets.

**Caveat** The repository flags incomplete evaluation code. Gains under a data limit do not establish time savings.

<a id="sheared-llama"></a>

### Sheared LLaMA

2024 · Study · Model compression · Model size · Adaptation

[princeton-nlp/LLM-Shearing](https://github.com/princeton-nlp/LLM-Shearing) · [Sheared LLaMA: Accelerating Language Model Pre-training via Structured Pruning](https://arxiv.org/abs/2310.06694)

Prune a larger checkpoint and vary the domain mix according to losses during recovery training.

**Finding** The authors obtained 1.3B and 2.7B models from Llama 2 7B using about 50B additional tokens.

**Available** Structured pruning and continued training code, plus pruned and recovered checkpoints.

**Caveat** The starting model already saw 2T tokens. This estimate covers incremental training.

<a id="baby-llama"></a>

### Baby Llama

2023 · Study · Pretraining distillation · Unique data · Model size

[timinar/BabyLlama](https://github.com/timinar/BabyLlama) · [Baby Llama: knowledge distillation from an ensemble of teachers trained on a small dataset with no performance penalty](https://arxiv.org/abs/2308.02019)

Train a GPT-2 and Llama ensemble on the same 10M words, then distill it into a 58M model.

**Finding** The 58M student outperformed both teachers and the comparable undistilled student on the reported evaluation.

**Available** Cleaning and tokenizer notebook, teacher configurations, training script and ensemble distillation code.

**Caveat** Teacher training and forward passes add compute. Evidence is specific to the BabyLM regime.

[Back to topics](#contents)

<a id="topic-scaling-audits"></a>

## Scaling & audits

<a id="rethinking-pre-pretraining"></a>

### Rethinking Pre-pretraining

2026 · Study · Synthetic warm-up · Training FLOPs · Mixed or negative

[Rethinking Pre-pretraining](https://arxiv.org/abs/2610.40051)

Charge four pre-pretraining curricula to the same overall compute budget and vary initialization.

**Finding** No curriculum beat plain language modeling in matched runs, including an 881M model at 50B tokens. A reproduced 5.4% perplexity gain vanished under changed initialization.

**Available** Controlled replication with natural-text and repeated-text baselines.

**Caveat** Different scales and setups from the positive 3B Marin study. Test both initializations.

**Compare** [Verify PPT at Scale](#verify-ppt-at-scale) · [Procedural Pretraining](#procedural-pretraining)

<a id="datadecide"></a>

### DataDecide

2025 · Study · Proxy reliability · Search & preparation

[allenai/DataDecide](https://github.com/allenai/DataDecide) · [DataDecide: How to Predict Best Pretraining Data with Small Experiments](https://arxiv.org/abs/2504.11393)

Predict corpus rankings with small runs and likelihood-based evaluation.

**Finding** A 150M model ranked around 80% of corpus pairs correctly for a 1B target across 25 corpora. Eight scaling-law baselines failed to improve the cost-accuracy frontier.

**Available** Training and evaluation scripts, results, scaling fits and checkpoint links.

**Caveat** The target is 1B. Confirm the top two mixes at a larger size before committing.

**Compare** [Can Small Training Runs Reliably Guide Data Curation?](#can-small-training-runs-reliably-guide-data-curation) · [The Magic Correlations](#the-magic-correlations)

<a id="eslm-runtime-audit"></a>

### ESLM runtime audit

2025 · Study · Evaluation · Clock time · Training FLOPs · Mixed or negative

[ESLM: Risk-Averse Selective Language Modeling for Efficient Pretraining](https://arxiv.org/abs/2505.19893)

Measure wall-clock time at the same validation loss when changing which tokens participate in learning.

**Finding** Table 7, 124M on SlimPajama targeting 2.60 loss. Ordinary training took 5.33h vs 9.91h and 11.73h for two ESLM variants and 17.91h for Rho-1.

**Caveat** This implementation lost hardware efficiency. Check the end-to-end time of your own kernels before scaling.

**Compare** [Rho-1](#rho-1) · [PatchTrain](#patchtrain)

<a id="conditional-transfer-from-controlled-pretraining-mixtures-to-code"></a>

### Conditional Transfer from Controlled Pretraining Mixtures to Code

2026 · Study · Synthetic mixtures · Mixed or negative

[OhadRubin/synth_tasks](https://github.com/OhadRubin/synth_tasks) · [Conditional Transfer from Controlled Pretraining Mixtures to Code](https://arxiv.org/abs/2610.11548)

Fix 70% general Python and vary procedural synthetic exercises and OpenCodeInstruct.

**Finding** After fixed fine-tuning, HumanEval pass@20 reached 22.6 with 22.5% OpenCodeInstruct and 7.5% curated tasks, versus 19.5 with 30% OpenCodeInstruct.

**Available** Generators for 27 task families, task taxonomy and paper. Direct arXiv access was intermittent during review.

**Caveat** This is a narrow pass@20 test. The loss-based scheduler underperformed fixed mixtures.

<a id="cram-less-to-fit-more"></a>

### Cram Less to Fit More

2026 · Study · Capacity and factual recall · Model size

[Cram Less to Fit More: Training Data Pruning Improves Memorization of Facts](https://arxiv.org/abs/2604.08519)

Prune and rebalance facts with training loss to fit the smaller model’s memory.

**Finding** A 110M model learned 1.3× as many entity facts as standard training and matched a 1.3B reference on this metric.

**Available** ICML 2026 paper with Wikipedia and semi-synthetic experiments.

**Caveat** The target was memorization on annotated Wikipedia. Check broader factual coverage and reasoning separately.

**Compare** [The Finetuner’s Fallacy](#the-finetuner-s-fallacy)

<a id="curriculum-learning-for-llm-pretraining"></a>

### Curriculum Learning for LLM Pretraining

2026 · Study · Learning dynamics · Mixed or negative

[Curriculum Learning for LLM Pretraining: An Analysis of Learning Dynamics](https://arxiv.org/abs/2601.21698)

Compare three linguistically ordered curricula to shuffled data from 14M to 1B parameters.

**Finding** Ordering changed time spent in shared learning phases. Stability differences shrank as models grew.

**Available** Training-dynamics study and reverse-order ablation.

**Caveat** Early stability gains on tiny models may disappear at the intended size.

<a id="forecasting-downstream-performance-with-proxy-metrics"></a>

### Forecasting Downstream Performance with Proxy Metrics

2026 · Study · Proxy reliability · Search & preparation

[McGill-NLP/proxy-metrics](https://github.com/McGill-NLP/proxy-metrics) · [Forecasting Downstream Performance of LLMs With Proxy Metrics](https://arxiv.org/pdf/2605.18607)

Aggregate token entropy, rank and top-k accuracy on expert reasoning traces.

**Finding** The authors report ranking 25 pretraining corpora for roughly 1/10,000 of direct target evaluation compute.

**Available** Candidate-model scoring, expert trajectory generation and proxy evaluation scripts.

**Caveat** This reduces search cost. The winning model must still be trained and independently evaluated.

<a id="infolaw"></a>

### InfoLaw

2026 · Study · Repetition · Other evidence

[InfoLaw: Information Scaling Laws for Large Language Models with Quality-Weighted Mixture Data and Repetition](https://arxiv.org/abs/2605.02364)

Fit loss using mixture weights, model size, consumed tokens and exposure frequency.

**Finding** Tests reached 7B parameters and 425B tokens. The authors report 0.15% mean absolute prediction error in loss.

**Available** Quality-weighted scaling model and evaluation grids.

**Caveat** Small prediction errors can still reverse close rankings. The reported accuracy concerns loss forecasting.

<a id="internal-data-repetition-destroys-language-models"></a>

### Internal Data Repetition Destroys Language Models

2026 · Study · Repetition · Unique data · Mixed or negative

[Internal Data Repetition Destroys Language Models](https://arxiv.org/abs/2606.24998)

Vary exact duplicate frequency while holding the share of compute spent on duplicates fixed.

**Finding** With duplicates consuming 10% of compute, one 344M run at the most harmful repetition level matched a no-repeat run with just 67% of its FLOPs.

**Available** Controlled duplication experiments and fitted compute-equivalent losses. Direct arXiv access was intermittent during review.

**Caveat** Worst observed pattern in that setting. Do not apply a blanket 33% saving to real crawls.

<a id="leverage-score-sampling"></a>

### Leverage Score Sampling

2026 · Study · Filtering tradeoffs · Search & preparation

[mazailin/LevDataDiversity](https://github.com/mazailin/LevDataDiversity) · [Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling](https://arxiv.org/abs/2609.32484)

Use embedding diversity to retain underrepresented documents.

**Finding** The authors report up to 72× faster selection than DiSF. A web quality classifier dropped code-relevant examples.

**Available** Embedding, leverage-score selection and GPU file-selection scripts.

**Caveat** The 72× figure applies to subset selection alone. Benchmark gains were much smaller.

<a id="llmsurgeon"></a>

### LLMSurgeon

2026 · Study · Mixture auditing · Other evidence

[Yaxin9Luo/LLMSurgeon](https://github.com/Yaxin9Luo/LLMSurgeon) · [LLMSurgeon: Diagnosing Data Mixture of Large Language Models](https://arxiv.org/abs/2605.30348)

Estimate domain shares from sampled model text and correct systematic classifier confusions.

**Finding** The method estimated known domain mixtures under the study’s controlled prompts and taxonomy.

**Available** Calibrated estimator and LLMScan benchmark on eight models.

**Caveat** This is an indirect estimate under label-shift assumptions. It cannot verify the exact recipe of a closed model.

<a id="prescriptive-scaling-laws"></a>

### Prescriptive Scaling Laws

2026 · Study · Repetition · Unique data

[justinlovelace/data-constrained-scaling](https://github.com/justinlovelace/data-constrained-scaling) · [Prescriptive Scaling Laws for Data Constrained Training](https://arxiv.org/abs/2605.01640)

Fit an overfitting penalty and select model size plus epoch count for a finite corpus.

**Finding** Found regimes where more repetition was counterproductive and extra parameters were preferred.

**Available** Runs CSV, fitted law library, budget allocator, trainer and figure scripts.

**Caveat** Recalibrate on the actual corpus and architecture before committing to a training plan.

<a id="rewriting-scaling-laws"></a>

### Rewriting Scaling Laws

2026 · Study · Generation cost · Other evidence

[Rewriting Scaling Laws for Synthetic Data with Compute and Data Constraints](https://arxiv.org/abs/2610.31867)

Account for rewrite generation inside the compute budget.

**Finding** The estimated optimal rewrite fraction increased from under 10% at 3×10¹⁸ FLOPs to 32% at 10²².

**Available** Compute- and data-constrained studies plus fitted curves.

**Caveat** The objective was held-out loss. The best share can differ with the generator, domain and target tasks.

<a id="scaling-domain-data-repetition"></a>

### Scaling domain data repetition

2026 · Study · Repetition · Unique data

[Scaling Domain Data Repetition in LLM Pretraining](https://arxiv.org/abs/2608.14071)

Tune domain repeat counts on smaller models at similar tokens per parameter.

**Finding** Lower-loss domains often tolerated more reuse. Source size alone was a weak predictor of the optimum.

**Caveat** Use validation curves per domain. Do not prescribe the same repeat limit everywhere.

<a id="scaling-laws-for-mixture-pretraining-under-data-constraints"></a>

### Scaling Laws for Mixture Pretraining Under Data Constraints

2026 · Study · Repetition · Unique data

[Scaling Laws for Mixture Pretraining Under Data Constraints](https://arxiv.org/abs/2605.12715)

Mix a scarce target corpus into a large generic corpus and vary exposure.

**Finding** Some target domains could be reused 15–20 times when mixed with abundant generic data.

**Available** Experiments across more than 2,000 runs and a repetition-aware scaling model.

**Caveat** Target-domain loss can improve even when whole-corpus repetition would hurt. Repeated tokens consume training time.

<a id="soft-contamination"></a>

### Soft Contamination

2026 · Study · Benchmark leakage · Mixed or negative

[AriSpiesberger/Soft-Contamination-Prevelance](https://github.com/AriSpiesberger/Soft-Contamination-Prevelance) · [Soft Contamination Means Benchmarks Test Shallow Generalization](https://arxiv.org/abs/2602.12413)

Detect semantic benchmark duplicates and compare transfer within and across benchmarks.

**Finding** Under realistic contamination rates, some held-out scores rose by 10–11 points. Gains transferred poorly to related tests.

**Available** Embedding, annotation, fine-tuning and analysis pipelines with paired examples.

**Caveat** The controlled intervention was fine-tuning. Use it as a warning when judging final model scores.

<a id="the-finetuner-s-fallacy"></a>

### The Finetuner’s Fallacy

2026 · Study · Domain specialization · Training tokens · Model size · Adaptation

[The Finetuner's Fallacy: When to Pretrain with Your Finetuning Data](https://arxiv.org/abs/2603.16177)

Repeat a small specialty corpus throughout pretraining and retain a matched fine-tuning stage.

**Finding** Up to 1.75× pretraining-token efficiency at matched domain performance. A 1B specialized model beat a 3B baseline in a domain far from web text.

**Available** Three-domain comparison and overfitting analysis.

**Caveat** Measure the target domain and retained general skills independently.

<a id="the-implicit-curriculum-hypothesis"></a>

### The Implicit Curriculum Hypothesis

2026 · Study · Learning dynamics · Other evidence

[KaiserWhoLearns/ElementalTask](https://github.com/KaiserWhoLearns/ElementalTask) · [What do Language Models Learn and When? The Implicit Curriculum Hypothesis](https://arxiv.org/abs/2604.08510)

Track when simple skills and compositions first cross accuracy thresholds.

**Finding** Skill acquisition order correlated at ρ = 0.81 across 45 model pairs spanning 410M to 13B parameters.

**Available** Task suite, datasets, evaluation configurations, analysis and results.

**Caveat** Useful for early checkpoints. Observing an order does not establish that forcing it speeds training.

<a id="the-magic-correlations"></a>

### The Magic Correlations

2026 · Study · Transfer after fine-tuning · Mixed or negative

[The Magic Correlations: Understanding Knowledge Transfer from Pretraining to Supervised Fine-Tuning](https://arxiv.org/abs/2602.11217)

Compare accuracy and confidence rankings across pretraining mixtures before and after supervised fine-tuning.

**Finding** Predictive value changed by task and model size. Accuracy and confidence sometimes showed opposite trends.

**Available** Cross-stage evaluation protocols and paper.

**Caveat** Apply the same post-training recipe to the finalists before using base-model rankings to select a winner.

<a id="what-is-a-repeated-token-worth"></a>

### What Is a Repeated Token Worth?

2026 · Study · Repetition · Unique data · Mixed or negative

[What Is a Repeated Token Worth? The Scaling Geometry of Multi-Epoch Pretraining](https://arxiv.org/abs/2610.05591)

Vary unique data per parameter, epoch count and the spacing between repeated samples.

**Finding** A second epoch was often valuable. At equal counts, consecutive shard replay raised loss by up to 0.46 bits per byte.

**Available** Multi-epoch study with source-specific ablations.

**Caveat** A fixed corpus and a corpus growing with model size lead to different optimal epoch counts.

<a id="wildai"></a>

### WildAI

2026 · Study · Synthetic mixtures · Unique data · Mixed or negative

[pangramlabs/WildAI](https://github.com/pangramlabs/WildAI) · [How Much Is an AI Token Worth? Scaling Laws for Wild AI-Generated Web Text](https://arxiv.org/abs/2609.40295)

Control the fraction of detector-labeled AI text already present in crawls.

**Finding** Additional AI text helped initially when human text was scarce but often hurt almost immediately at high human-data budgets.

**Available** Training and fitting code, results and links to the 83B-token dataset and 800 models.

**Caveat** Naturally occurring AI text differs from deliberate source-grounded rewrites. Labels depend on a detector.

<a id="can-small-training-runs-reliably-guide-data-curation"></a>

### Can Small Training Runs Reliably Guide Data Curation?

2025 · Study · Proxy reliability · Mixed or negative

[Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice](https://arxiv.org/abs/2512.24503)

Vary the optimizer settings used to rank candidate corpora.

**Finding** Small learning-rate changes can reverse the order of data recipes. Lower proxy learning rates tracked tuned large runs better in this study.

**Available** Paper with proxy experiments and tuning comparisons.

**Caveat** Repeat a promising small-model comparison at multiple learning rates under equal search budgets.

<a id="demystifying-synthetic-data-in-llm-pre-training"></a>

### Demystifying Synthetic Data in LLM Pre-training

2025 · Study · Synthetic mixtures · Search & preparation · Mixed or negative

[Demystifying Synthetic Data in LLM Pre-training: A Systematic Study of Scaling Laws, Benefits, and Pitfalls](https://arxiv.org/abs/2510.01631)

Sweep natural text, web rewrites, generated textbooks and generator sizes.

**Finding** Roughly 30% high-quality rewrites often worked well. A 70B generator failed to beat 8B on the reported 1B-student comparison.

**Available** Scaling study, prompts and ablations in §§4–5.

**Caveat** The 5–10× headline uses validation loss versus unfiltered web. The 1B-model scaling curves were validated at 200B training tokens, then extrapolated.

<a id="distillation-scaling-laws"></a>

### Distillation Scaling Laws

2025 · Study · Teacher cost · Training FLOPs · Mixed or negative

[Distillation Scaling Laws](https://arxiv.org/abs/2502.08606)

Optimize teacher and student compute separately for single-use versus reused teachers.

**Finding** With one student and a teacher that must be trained from scratch, ordinary direct training generally won. Existing teachers can change the result.

**Available** Experimental curves and teacher-allocation analysis.

**Caveat** Include teacher inference and amortize training only over students actually planned.

<a id="ml-foundations-overtraining-testbed"></a>

### ML Foundations overtraining testbed

2025 · Study · Scaling evidence · Search & preparation

[mlfoundations/scaling](https://github.com/mlfoundations/scaling) · [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540)

Estimate scaling behavior past the usual compute-optimal token budget and compare downstream scores.

**Finding** The 104-model comparison spans 11M to 6.9B parameters across three corpora. It predicted loss for two large runs with 300× cheaper experiments.

**Available** 104 models, eight loss measurements and 46 downstream evaluations per model, weights and exploration notebooks.

**Caveat** A resource for fitting baselines. Overtraining often spends extra compute to reduce inference costs.

<a id="pre-training-under-infinite-compute"></a>

### Pre-training under infinite compute

2025 · Study · Repetition · Unique data

[Pre-training under infinite compute](https://arxiv.org/abs/2509.14786)

Reuse finite data with tuned regularization, ensembles and student distillation.

**Finding** A fitted 200M-token regime reported roughly 5.17× greater unique-data efficiency for the combined interventions.

**Caveat** Deliberately consumes extra compute. Relevant only when the constraint is unique data.

<a id="removing-noise-not-finding-gold"></a>

### Removing Noise, not Finding Gold

2025 · Study · Filtering tradeoffs · Other evidence

[Removing Noise, not Finding Gold: Quality Filtering for Large-Scale Pretraining](https://arxiv.org/abs/2510.00866)

Compare classifier-selected data with direct training on the high-quality reference distribution.

**Finding** Training on classifier-selected documents could beat training on the reference set itself, even when it was sufficiently large.

**Available** ICML 2026 study of classifier filtering and proxy utility.

**Caveat** Reference-set loss and downstream quality did not necessarily improve together.

<a id="the-emperor-s-new-clothes-in-benchmarking"></a>

### The Emperor’s New Clothes in Benchmarking?

2025 · Study · Benchmark leakage · Mixed or negative

[ASTRAL-Group/BDC-mitigation-assessment](https://github.com/ASTRAL-Group/BDC-mitigation-assessment) · [The Emperor's New Clothes in Benchmarking? A Rigorous Examination of Mitigation Strategies for LLM Benchmark Data Contamination](https://arxiv.org/abs/2503.16402)

Evaluate benchmark revisions for fidelity and resistance to contamination at the question level.

**Finding** Across ten models and five benchmarks, none of 20 tested fixes consistently preserved fidelity and resisted contamination.

**Available** ICML 2025 assessment code, examples and experimental protocols.

**Caveat** Pair revised public tasks with genuinely fresh problems.

<a id="llm-decontaminator"></a>

### LLM Decontaminator

2023 · Study · Benchmark leakage · Other evidence

[lm-sys/llm-decontaminator](https://github.com/lm-sys/llm-decontaminator) · [Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850)

Look for reworded, translated and semantically overlapping benchmark items.

**Finding** Simple text overlap checks missed paraphrases. The study found 8–18% HumanEval overlap in the examined pretraining sources.

**Available** Retrieval and detection pipeline plus benchmark evaluation code.

**Caveat** Check both the original and the rewritten versions. Semantic matches require adjudication.

<a id="scaling-data-constrained-language-models"></a>

### Scaling Data-Constrained Language Models

2023 · Study · Repetition · Unique data

[huggingface/datablations](https://github.com/huggingface/datablations) · [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)

Measure returns to repeating data and changing model size under a fixed supply of unique text.

**Finding** At fixed compute, up to four passes had little effect on loss versus fresh data in the tested setup.

**Available** Hugging Face model and data links, preprocessing details and analysis for roughly 400 runs.

**Caveat** This saves unique data. It does not reduce processed tokens by fourfold.

<a id="bigcode-evaluation-harness"></a>

### BigCode Evaluation Harness

Resource · Evaluation · Tooling

[bigcode-project/bigcode-evaluation-harness](https://github.com/bigcode-project/bigcode-evaluation-harness)

Check code-generation ability after each mixture change.

**Available** Generation and benchmark evaluation scripts.

**Caveat** Keep generation settings consistent. Isolate any generated program execution.

<a id="generative-curation-reproduction"></a>

### Generative Curation reproduction

Resource · Evaluation · Tooling

[marin-community/generative-curation](https://github.com/marin-community/generative-curation) · [Source](https://atlantic-cc.org/)

Inspect the curation study’s claims and recompute its figures from a cached run.

**Available** Offline cache, claim registry and figure code.

**Caveat** Rebuilding figures is cheaper than retraining the models.

<a id="helm"></a>

### HELM

Resource · Evaluation · Tooling

[stanford-crfm/helm](https://github.com/stanford-crfm/helm)

Measure multiple task types with a common framework.

**Available** Scenarios, metrics and reports.

**Caveat** Predefine capability weights before ranking the mixtures.

<a id="infini-gram"></a>

### Infini-gram

Resource · Evaluation · Tooling

[liujch1998/infini-gram](https://github.com/liujch1998/infini-gram)

Inspect exact substring occurrences at corpus scale.

**Available** Index construction and search.

**Caveat** Exact overlap is a lower bound on semantic contamination.

<a id="irsl"></a>

### IRSL

Resource · Evaluation · Tooling

[aims-foundations/irsl](https://github.com/aims-foundations/irsl)

Use item response theory to study how task scores change with training compute.

**Available** Evaluation scripts and response matrices for 25 models from six families, with up to 359 checkpoints.

**Caveat** Use the curves to check whether changes are detectable at your proxy size.

<a id="lm-evaluation-harness"></a>

### LM Evaluation Harness

Resource · Evaluation · Tooling

[EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

Use reproducible tasks to evaluate base and adapted models.

**Available** Tasks and evaluation code.

**Caveat** Differences in length normalization or prompting can reverse small gains.

<a id="long-form-factuality"></a>

### Long-form factuality

Resource · Evaluation · Tooling

[google-deepmind/long-form-factuality](https://github.com/google-deepmind/long-form-factuality)

Audit factual precision of generated prose beyond short multiple-choice tests.

**Available** Factual evaluation code.

**Caveat** Judge and retrieval quality affect the result. Inspect a human-labeled sample.

<a id="olmes"></a>

### OLMES

Resource · Evaluation · Tooling

[allenai/olmes](https://github.com/allenai/olmes)

Hold prompts, few-shot examples and scoring constant across trials.

**Available** Evaluation framework and standardized tasks.

**Caveat** Record the exact task versions and scoring protocol.

<a id="pythia"></a>

### Pythia

Resource · Evaluation · Tooling

[EleutherAI/pythia](https://github.com/EleutherAI/pythia)

Study the learning of facts across sizes and intermediate checkpoints on shared data.

**Available** Model suite and learning-dynamics resources.

**Caveat** A historical baseline for studying transfer and memorization.

<a id="wimbd"></a>

### WIMBD

Resource · Evaluation · Tooling

[allenai/wimbd](https://github.com/allenai/wimbd)

Audit a large corpus for frequencies, duplicates and benchmark overlap.

**Available** Search and corpus analysis tools.

**Caveat** Use the same normalization on evaluation and training data.

[Back to topics](#contents)

<a id="topic-corpora-cleaning"></a>

## Corpora & cleaning

<a id="fold"></a>

### FOLD

2026 · Study · Deduplication · Search & preparation

[FOLD: Fuzzy Online Deduplication for Very Large Evolving Datasets via Approximate Nearest Neighbor Search](https://arxiv.org/abs/2606.03001)

Index evolving documents for approximate nearest-neighbor duplicate detection.

**Finding** At 30M documents, reported up to 8× deduplication throughput with 0.94–0.97 recall relative to the reference.

**Caveat** This concerns preparation throughput. It says nothing about model time to quality.

<a id="frequency-aware-substring-deduplication"></a>

### Frequency-aware substring deduplication

2026 · Study · Deduplication · Other evidence

[Scalable Frequency- and Length-Aware Subdocument Deduplication for Large Language Model Pretraining](https://arxiv.org/abs/2608.03089)

Set copy limits for repeated spans based on length and frequency across the corpus.

**Finding** Improved aggregate results on FineWeb-Edu and web data containing code in the tested configurations.

**Caveat** Validate on repetitive formats where short repeated phrases carry meaning.

<a id="generative-curation-and-atlantic-cc"></a>

### Generative Curation and Atlantic-CC

2026 · Study · Corpora · Search & preparation

[marin-community/atlantic-cc](https://github.com/marin-community/atlantic-cc) · [Generative Curation Yields Bigger and Better Data for Pretraining LLMs](https://arxiv.org/abs/2612.02061) · [Dataset](https://huggingface.co/datasets/commoncrawl/atlantic-cc-v1.0) · [Related source](https://atlantic-cc.org/)

Distill an LLM’s extraction and keep decisions into a fastText, transformer and BERT cascade.

**Finding** 17.1T released tokens. The cascade agreed with 94.6% of the teacher’s filtering decisions and improved bits per byte in tested models.

**Available** Data release, pipeline and filters.

**Caveat** A larger yield is not a training speedup. Test task scores separately from text loss.

**Compare** [Generative Curation reproduction](#generative-curation-reproduction)

<a id="ultra-fineweb"></a>

### Ultra-FineWeb

2025 · Study · Corpora · Other evidence

[Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data](https://arxiv.org/abs/2505.05427) · [Dataset](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)

Use inexpensive feedback on selection quality to improve the positive and negative examples for a filter.

**Finding** The paper reports stronger downstream results from verified selection on its web data.

**Available** Paper and linked dataset.

**Caveat** Compare with a matched, curated web pool. Check whether verification targets overlap held-out tasks.

<a id="fineweb-and-fineweb-edu"></a>

### FineWeb and FineWeb-Edu

2024 · Study · Corpora · Other evidence

[The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) · [Dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

Compare extraction, cleaning and educational selection on Common Crawl.

**Finding** The educational subset raises knowledge-heavy task accuracy and provides a useful public text baseline.

**Available** Paper and linked dataset.

**Caveat** An English educational corpus underweights many forms of natural language and code.

<a id="nemotron-cc"></a>

### Nemotron-CC

2024 · Study · Corpora · Other evidence

[Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset](https://arxiv.org/abs/2412.02595) · [Dataset](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2)

Combine classifier ensembles, less aggressive heuristic filtering and rephrasing to support long training runs.

**Finding** A high-quality subset improved MMLU by 5.6 points over DCLM at 8B parameters and 1T tokens.

**Available** Paper and linked dataset.

**Caveat** The linked v2 corpus is a successor. The paper’s specific gains apply to the original recipe.

<a id="bigcode-dataset"></a>

### BigCode Dataset

Resource · Corpus pipelines · Tooling

[bigcode-project/bigcode-dataset](https://github.com/bigcode-project/bigcode-dataset)

Construct code corpora and preprocess repository files.

**Available** The Stack preparation pipeline.

**Caveat** Split by repository and near-duplicate family before measuring code transfer.

<a id="bigscience-roots"></a>

### BigScience ROOTS

Resource · Corpus pipelines · Tooling

[bigscience-workshop/data-preparation](https://github.com/bigscience-workshop/data-preparation)

Trace multilingual collection and cleaning decisions to individual sources.

**Available** Source-specific processing scripts.

**Caveat** Legacy source access varies. Reconstruct only the needed subsets.

<a id="bsade"></a>

### bsade

Resource · Deduplication · Tooling

[liujch1998/bsade](https://github.com/liujch1998/bsade)

Detect shared substrings with suffix arrays while retaining one copy.

**Available** C++ engine plus preprocessing and writeback scripts.

**Caveat** High RAM requirements. Inspect shard boundaries and boilerplate retention.

<a id="ccnet"></a>

### CCNet

Resource · Corpus pipelines · Tooling

[facebookresearch/cc_net](https://github.com/facebookresearch/cc_net)

Separate Common Crawl by language and language-model perplexity.

**Available** Web processing scripts.

**Caveat** Useful as a historical comparator. Check whether a language model rejects minority dialects.

<a id="data-juicer"></a>

### Data-Juicer

Resource · Corpus pipelines · Tooling

[datajuicer/data-juicer](https://github.com/datajuicer/data-juicer)

Compose and compare cleaning operations with configurable processing rules.

**Available** Operators and recipes.

**Caveat** Keep a sample of each rejected category for manual inspection.

<a id="datatrove"></a>

### DataTrove

Resource · Corpus pipelines · Tooling

[huggingface/datatrove](https://github.com/huggingface/datatrove)

Run modular extraction, filtering, fuzzy deduplication and tokenization at scale.

**Available** Pipeline components and worked examples.

**Caveat** Start with a fixed input shard to estimate retention, processing time and output quality.

<a id="dolma"></a>

### Dolma

Resource · Corpus pipelines · Tooling

[allenai/dolma](https://github.com/allenai/dolma)

Build a staged text processing pipeline with document-level tags and mixing.

**Available** Corpus toolkit and inspection code.

**Caveat** Keep tags alongside text so that filters can be reversed.

<a id="dolma-3"></a>

### Dolma 3

Resource · Corpus pipelines · Tooling

[allenai/dolma3](https://github.com/allenai/dolma3) · [Dataset](https://huggingface.co/datasets/allenai/dolma3_mix-150B-1025)

Compare separate pretraining, mid-training and long-context recipes.

**Available** Reconstruction configurations and Hugging Face path helper.

**Caveat** Some configuration paths reference internal storage.

<a id="finemath"></a>

### FineMath

Resource · Corpora · Tooling

[Dataset](https://huggingface.co/datasets/HuggingFaceTB/finemath)

Select math-rich text using multiple quality thresholds and compare strict versus broad retention.

**Use** Use as a math component or a controlled filtering ablation.

**Available** Dataset card and access instructions.

**Caveat** Keep math evaluation text and source derivatives out of the training mix.

<a id="fineweb-2"></a>

### FineWeb 2

Resource · Corpus pipelines · Tooling

[huggingface/fineweb-2](https://github.com/huggingface/fineweb-2) · [FineWeb2: One Pipeline to Scale Them All -- Adapting Pre-Training Data Processing to Every Language](https://arxiv.org/abs/2506.20920) · [Dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)

Apply language-specific rules to a multilingual crawl.

**Available** Code and per-language settings.

**Caveat** Compare per-language retention instead of assuming a global threshold transfers.

<a id="google-text-deduplication"></a>

### Google text deduplication

Resource · Deduplication · Tooling

[google-research/deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets)

Use suffix arrays to detect long common substrings in training and evaluation data.

**Available** Exact substring tooling and scripts.

**Caveat** Misses paraphrases. Useful for comparing train and test splits.

<a id="mineru"></a>

### MinerU

Resource · Corpus pipelines · Tooling

[opendatalab/MinerU](https://github.com/opendatalab/MinerU)

Extract text, tables and mathematical expressions into structured output.

**Available** Document parsers and conversion utilities.

**Caveat** Compare on the same document pages as the simpler extraction baseline.

<a id="nemo-curator"></a>

### NeMo Curator

Resource · Corpus pipelines · Tooling

[NVIDIA-NeMo/Curator](https://github.com/NVIDIA-NeMo/Curator)

Scale extraction, filtering and deduplication using distributed compute.

**Available** Text curation operators and workflows.

**Caveat** Profile the preprocessing cost separately from student training.

<a id="nemotron-cc-math"></a>

### Nemotron-CC-Math

Resource · Corpora · Tooling

[Dataset](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1)

Use math-focused web data as a separately weighted stream.

**Use** Compare against FineMath and OpenWebMath at the same retained budget.

**Available** Dataset card and access instructions.

**Caveat** Control for overlapping web sources and duplicate notation.

<a id="olmocr"></a>

### olmOCR

Resource · Corpus pipelines · Tooling

[allenai/olmocr](https://github.com/allenai/olmocr)

Recover scientific papers and structured documents from PDFs.

**Available** PDF linearization pipeline.

**Caveat** Check equations and reading order before paying for large-scale extraction.

<a id="openwebmath"></a>

### OpenWebMath

Resource · Corpora · Tooling

[Dataset](https://huggingface.co/datasets/open-web-math/open-web-math)

Extract math from web pages while preserving mathematical notation.

**Use** Useful as a raw reference for math selection, including MASS.

**Available** Dataset card and access instructions.

**Caveat** Equation extraction and benchmark overlap can dominate apparent performance.

<a id="proof-pile-2"></a>

### Proof-Pile-2

Resource · Corpora · Tooling

[Dataset](https://huggingface.co/datasets/EleutherAI/proof-pile-2)

Mix mathematical papers, code and web mathematics.

**Use** Broad math baseline for controlled studies of code and mathematical transfer.

**Available** Dataset card and access instructions.

**Caveat** Trace component sources before combining with other web math corpora.

<a id="puffer"></a>

### PUFFER

Resource · Deduplication · Tooling

[Zyphra/puffer](https://github.com/Zyphra/puffer) · [Source](https://www.zyphra.com/our-work/puffer)

Maintain MinHash indexes incrementally and allow a dataset to be withdrawn.

**Available** CPU deduplication code.

**Caveat** Useful for a growing corpus where a full rerun over all crawls is expensive.

<a id="redpajama"></a>

### RedPajama

Resource · Corpus pipelines · Tooling

[togethercomputer/RedPajama-Data](https://github.com/togethercomputer/RedPajama-Data) · [Dataset](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2)

Reuse web-quality signals to compare classifiers and create baselines.

**Available** Data preparation code and quality annotations.

**Caveat** Report the exact subset, filtering criteria and crawl.

<a id="semdedup"></a>

### SemDeDup

Resource · Deduplication · Tooling

[facebookresearch/SemDeDup](https://github.com/facebookresearch/SemDeDup)

Cluster embeddings and identify semantically redundant items.

**Available** Archived research implementation.

**Caveat** Adapt carefully for text. General similarity can remove distinct facts.

<a id="semhash"></a>

### SemHash

Resource · Deduplication · Tooling

[MinishLab/semhash](https://github.com/MinishLab/semhash)

Filter semantic repeats or match documents across sets.

**Available** Library with text and multimodal examples.

**Caveat** Calibrate the threshold against known duplicates and hard negatives.

<a id="stack-edu"></a>

### Stack-Edu

Resource · Corpora · Tooling

[Dataset](https://huggingface.co/datasets/HuggingFaceTB/stack-edu)

Use educationally filtered source code to test whether didactic examples improve transfer.

**Use** A focused code stream to compare with a broader sample from The Stack.

**Available** Dataset card and access instructions.

**Caveat** Check language coverage and deduplicate by repository.

<a id="text-dedup"></a>

### text-dedup

Resource · Deduplication · Tooling

[ChenghaoMou/text-dedup](https://github.com/ChenghaoMou/text-dedup)

Compare MinHash, SimHash, Bloom filters and substring matching.

**Available** Configurable implementations.

**Caveat** Match the number of retained tokens when you compare methods.

<a id="the-stack-v2"></a>

### The Stack v2

Resource · Corpora · Tooling

[Dataset](https://huggingface.co/datasets/bigcode/the-stack-v2)

Sample source code from a broad programming corpus.

**Use** Use repository-level sampling and splits to test code quality versus coverage.

**Available** Dataset card and access instructions.

**Caveat** Check the access procedure and per-source conditions. Guard against forks and copied solutions.

[Back to topics](#contents)

<a id="topic-training-infrastructure"></a>

## Training infrastructure

<a id="gpt-neox"></a>

### GPT-NeoX

Resource · Training infrastructure · Tooling

[EleutherAI/gpt-neox](https://github.com/EleutherAI/gpt-neox)

Rebuild Pythia-like runs for curriculum or warmup comparisons.

**Available** Parallel training code.

**Caveat** Check tokenizer and initialization against the paper being reproduced.

<a id="levanter"></a>

### Levanter

Resource · Training infrastructure · Tooling

[marin-community/levanter](https://github.com/marin-community/levanter)

Reproduce controlled training and data mixing in JAX.

**Available** Named-tensor modeling and distributed training.

**Caveat** Systems toolkit. Measure throughput on your hardware.

<a id="marin"></a>

### Marin

Resource · Training infrastructure · Tooling

[marin-community/marin](https://github.com/marin-community/marin)

Coordinate public data experiments, model training and evaluation.

**Available** Experiment configurations and reproducible workflows.

**Caveat** Inspect data dependencies and TPU requirements before adopting a full run.

<a id="mosaic-streaming"></a>

### Mosaic Streaming

Resource · Training infrastructure · Tooling

[mosaicml/streaming](https://github.com/mosaicml/streaming)

Stream a reproducible blend of sharded datasets.

**Available** Streaming and dataset conversion tools.

**Caveat** Check effective source weights after resuming and packing.

<a id="nanochat-jp"></a>

### Nanochat JP

Resource · Multilingual training · Tooling

[tohoku-nlp/nanochat-jp](https://github.com/tohoku-nlp/nanochat-jp) · [Dataset](https://huggingface.co/datasets/tohoku-nlp/nanochat-jp-pretrain)

Test transfer of a pretraining recipe to Japanese with a Unigram tokenizer and Japanese task suites.

**Available** Pretraining, supervised and reinforcement learning scripts, evaluation bundle and tokenizer.

**Caveat** Changing both the tokenizer and language changes the cost per byte. Compare within language first.

<a id="olmo-core"></a>

### OLMo-core

Resource · Training infrastructure · Tooling

[allenai/Olmo-core](https://github.com/allenai/Olmo-core)

Build PyTorch experiments with OLMo components.

**Available** Training and data pipeline components.

**Caveat** Track tokenizer and architecture differences across recipes.

<a id="openlm"></a>

### OpenLM

Resource · Training infrastructure · Tooling

[mlfoundations/open_lm](https://github.com/mlfoundations/open_lm)

Train controlled medium-size models on selected corpora.

**Available** Research training stack used for DCLM.

**Caveat** Keep training hyperparameters and batch accounting fixed.

<a id="pretrain-by-alexliap"></a>

### Pretrain by alexliap

Resource · Controlled experiments · Tooling

[alexliap/pretrain](https://github.com/alexliap/pretrain)

Stop training at a fixed token count. Compare packing and continued training configurations.

**Available** PyTorch, Accelerate and Hydra code with resume tests, tokenizer training and experiment records.

**Caveat** Check whether token counts include padding and skipped targets before using the runs for a comparison.

[Back to topics](#contents)

<a id="topic-reading-lists"></a>

## Reading lists

<a id="data-recipes-reading-list"></a>

### Data recipes reading list

Resource · Further reading · Tooling

[sneha-rk/data-recipes](https://github.com/sneha-rk/data-recipes)

Follow applied discussions and papers about constructing training data across stages.

**Available** Links to papers and technical posts.

**Caveat** Use for discovery and check results in the primary report.

<a id="llm-data-preparation"></a>

### LLM Data Preparation

Resource · Further reading · Tooling

[haolpku/Awesome-LLM-Data-Preparation](https://github.com/haolpku/Awesome-LLM-Data-Preparation)

Find research on acquisition, selection, synthesis and training.

**Available** Survey companion.

**Caveat** The scope includes post-training. Separate those studies when estimating savings.

<a id="llm-data"></a>

### LLM × Data

Resource · Further reading · Tooling

[OpenDataBox/awesome-data-llm](https://github.com/OpenDataBox/awesome-data-llm)

Trace data-engineering studies by phase of training.

**Available** Survey companion and bibliography.

**Caveat** Distinguish continued pretraining from learning from scratch.

<a id="openeurollm-catalogue"></a>

### OpenEuroLLM catalogue

Resource · Further reading · Tooling

[OpenEuroLLM/training-data-catalogue](https://github.com/OpenEuroLLM/training-data-catalogue)

Identify candidate sources by language and provenance.

**Available** Multilingual data inventory.

**Caveat** Review availability, attribution and duplication for each candidate.

<a id="pretraining-data-engineering"></a>

### Pretraining Data Engineering

Resource · Further reading · Tooling

[Ruiqi327/Awesome-LLM-Pretraining-Data-Engineering](https://github.com/Ruiqi327/Awesome-LLM-Pretraining-Data-Engineering)

Track papers from extraction through training, scheduling and audits.

**Available** Classified bibliography with links.

**Caveat** Discovery resource only. Follow each link to check its evidence.

[Back to topics](#contents)
