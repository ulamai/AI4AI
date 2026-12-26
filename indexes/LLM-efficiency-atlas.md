# LLM efficiency atlas

20 December 2026  
200 entries · 168 papers and reports · 169 distinct GitHub repositories · 21 audits

## Reading guide

[Training & optimization](#training) · [Complete model designs](#systems) · [Experts & lookup memory](#memory) · [Recurrent & hybrid layers](#sequence) · [Tokenization & compression](#compression) · [Depth & weight sharing](#depth) · [Reasoning length](#reasoning) · [Pruning & distillation](#transfer) · [Prompt & cache efficiency](#context) · [Parallel generation](#decode) · [Precision & sparsity](#sparsity) · [Reproduction & tools](#lab)

The same percentage can describe fewer training tokens, lower mathematical cost, less memory or less time. Use the measurement that matches your constraint.

### Spend less on predictable tokens

If raw text is scarce, start with the 3-to-1 recurrent and attention pattern in Olmo Hybrid. If GPU time is scarce and text is abundant, test grouping tokens early in training. In the 10B superposition run, the model read 2T raw tokens instead of 1.05T while using 4,768 rather than 12,311 B200-hours. PatchTrain also grouped adjacent tokens, but held the underlying data fixed. Its 50% reduction refers to estimated arithmetic operations. Its estimate of elapsed time comes from measured phase speeds.

[Olmo Hybrid 7B](#r004) · [Token Superposition Training](#r003) · [PatchTrain](#r007) · [Aurora and token superposition](#r178) · [Optimizer comparison audit](#r031)

### Separate stored weights from active weights

Sharing experts across layers cut a 7.12B model to 3.50B at nearly equal early accuracy. EMO instead restricts the pool of available experts for a given domain. Both can save memory without halving the arithmetic per generated token. When throughput matters, Puzzle measured the speed of candidate blocks on the intended GPU, then distilled a smaller model. Its 2.07× result compares optimized batches on one H100.

[Tying the Loop](#r002) · [EMO](#r008) · [Puzzle](#r006) · [Small LLMs — Pruning vs. Training from Scratch](#r132) · [ShortGPT](#r129)

### Try a table alongside a pretrained model

STAPLE added a learned table to the existing feedforward computation. With OLMo-2 1B as the starting point, it beat an eight-expert variant by 0.94 points over ten tests and delivered 2.04× its throughput at batch 64. Against the dense model it was slightly slower. Its 19.73 GB lookup tables lived in host RAM. An independent Engram retrofit found much lower perplexity without reliable task gains. Test factual recall and reasoning separately.

[STAPLE](#r001) · [STEM](#r048) · [Engram](#r041) · [Engram on small models](#r015) · [Memory Layers at Scale](#r038) · [Memory Grafting](#r042)

### Choose between reading less and storing less

For a long document used once, measure time until the first generated token. For a document used repeatedly, measure the cost of constructing the cache once and reusing it for every question. Compression can delete precisely the sentence needed for one question while preserving an overall average. Compare paired outcomes, including how often a previously correct answer becomes wrong.

[FlashPrefill V2](#r005) · [Fast KVzip](#r136) · [KVzap](#r137) · [KVDiagnosis](#r141) · [End-to-End Test-Time Training](#r062) · [Sparse Delta Memory](#r039)

### Count every forward pass

S-GRPO reduced generated length by 61.5% against ordinary GRPO at nearly identical average accuracy in a math-heavy study. An alternative is to reason in hidden states. Count those positions, all loop iterations and the final text. In a December 2026 experiment, several quantized latent systems retained most accuracy even after the latent vectors stopped varying across questions. Always compare against a fixed prefix and a simpler early-stop rule.

[S-GRPO](#r009) · [Latent-GRPO](#r111) · [CRISP](#r020) · [Q-Latent](#r011) · [Do Loops Count as Reasoning Steps?](#r108) · [PonderLM-2](#r023)

### Test the same decoder under different loads

With lossless speculative decoding the original model verifies draft tokens. This can improve generation speed without shortening the answer. SpecSearch reports DFlash at 3.50× ordinary throughput under low concurrency and 0.76× under high concurrency with short outputs on an RTX 5090. For a looped model, the Late Entry paper’s 5.20× gain over sequential decoding became a 26% gain against a stronger blocked baseline.

[DFlash](#r018) · [SpecSearch](#r010) · [PARD-2](#r145) · [DMTP](#r144) · [Late Entry · Wake verification](#r105) · [SPEED-Bench](#r161)

### Use the strongest available baseline

Qwen3.8-Flash-Next beat its larger predecessor on 8 of 14 base-model tests at roughly one ninth of estimated training FLOPs. The comparison spans generations and recipes. A cleaner experiment in the same paper held the 25B MoE model scale and training schedule fixed. Mean accuracy rose from 49.87 to 53.81 across nine benchmarks when full attention gave way to a Gated DeltaNet hybrid. That is a quality gain at a common budget. The paper does not isolate a ninefold speedup from one layer.

[Qwen3.8-Flash-Next](#r019) · [Next Olmo preview](#r034) · [Nemotron 3.5 Super](#r035) · [Marin MoE V1](#r028) · [Marin’s 80 MoE experiments](#r012)

### Look for the failures, too

Marin’s log classifies 80 experiments. Sixteen passed their stated criterion and 32 failed. The others were mixed, promising, incomplete or unevaluated. Issue 4999 combined several changes and estimated 1.21–1.52× effective speed over four scales. An independent H-Net project likewise shows why cost needs two readings. The two-stage model compressed text better per FLOP but took 73 versus 50 ms per step on one RTX 5090. These small experiments are useful for choosing the next test.

[Marin’s 80 MoE experiments](#r012) · [H-Net reproduction on RTX 5090](#r014) · [Parameter Golf byte H-Net](#r079) · [MoE on a laptop GPU](#r190) · [NanoGPT speedrun](#r176)

## How to compare implementations

**Define success before measuring** — Pick the tasks and an acceptable accuracy change per task. Keep difficult questions, code, long-context retrieval and representative real work separate. Report the worst regression alongside the mean.

**Measure a training run two ways** — Compare time and accelerator-hours to a fixed validation target. Then check held-out tasks at equal time. Count the teacher, offline data generation, recovery stages and optimizer overhead separately. For new tokenizers, compare raw bytes and bits per byte.

**Measure a serving run three ways** — Record time to first token, generation time per token and total request time. Include draft verification, failed attempts, tool calls and hidden steps. Match hardware, precision, prompts and sampling, and sweep short and long requests at idle and under load.

**Report cost per correct answer** — Divide total accelerator-seconds over all attempts, including failures, by the number of correct answers. For unequal hardware, also compare actual cost or energy per correct answer. Include maximum host RAM, accelerator memory and cache size.

**Verify that gains combine** — Run the baseline, A, B and A+B independently. If generation takes 60% of a request and becomes 3× faster, the complete request is only 1.67× faster. Overlapping savings cannot simply be multiplied.

**Test robustness** — Keep a held-out test split and use paired outputs on identical questions. Compare several seeds or sampling repeats where practical and report uncertainty. Save versions, prompts and hardware details with each score.

## Scope and evidence

This is a curated literature and repository review through 20 December 2026. Studies were selected for a concrete architectural idea, a useful comparison, code, or a test of an efficiency claim. Some older papers establish baselines. It is not a systematic census.

All numbers are reported by the cited authors or repository maintainers, or simple ratios of those numbers. This review did not run the linked research code, train models or independently replicate timings. The evidence labels are editorial descriptions of the comparison.

Year identifies a study, a release or the snapshot reviewed for a maintained project. A GitHub link may lead to a kernel, a demo, a reading list or an independent port. See the accompanying scope note. MixerLoop’s published code link could not be opened directly.

Each entry has one main topic and a primary metric. The category totals count records. Multiple studies can use a common repository, and one implementation can test multiple papers. The repository count uses unique owner and project pairs. Paper and report totals exclude GitHub pages.

- **Matched** — Direct comparison with a stated control or budget. Other variables may still differ.

- **Mixed** — Several factors changed, or results rely on a fitted comparison or another generation of models.

- **Early** — Pilot, prototype or narrow result that needs more testing.

- **Audit** — A check on a result, a negative finding or an evaluation study.

- **Tool** — An implementation, benchmark or reading list for further work.

<a id="training"></a>

## Training & optimization

<a id="r002"></a>

### R002 · Tying the Loop

2026 · Total parameters · Matched

Share the same experts across four neighboring layers while keeping their attention and routing weights independent.

After 15.7B tokens, tied OLMoE averaged 47.5% versus 47.4% on six tasks with 3.50B versus 7.12B parameters. Training throughput rose 23.7% on four H200s.

**Limit** — Active compute stayed constant. A larger local batch helped throughput. The matched runs covered only early pretraining.

**Repository** — Author training, ablation and evaluation scripts for OLMoE, Qwen3-MoE and DeepSeekMoE.

[Study](https://arxiv.org/pdf/2606.16825) · [epfml/looped-moe](https://github.com/epfml/looped-moe)

<a id="r003"></a>

### R003 · Token Superposition Training

2026 · Training GPU-hours · Mixed

Start by averaging groups of neighboring token embeddings and predicting whole groups. Finish with ordinary next-token prediction.

The 10B MoE used 4,768 versus 12,311 B200-hours for standard training. MMLU rose from 37.4 to 39.0.

**Limit** — The model consumed 2T versus 1.05T raw tokens. This training technique leaves the deployed architecture unchanged.

**Repository** — Independent MiniMind prototype with ordinary and superposition training configurations. The paper’s Appendix A supplies reference code.

[Study](https://nousresearch.com/token-superposition) · [xiangao0904/HST-MiniMind](https://github.com/xiangao0904/HST-MiniMind) · [Research paper](https://arxiv.org/abs/2605.06546)

<a id="r004"></a>

### R004 · Olmo Hybrid 7B

2026 · Training tokens · Matched

Replace three of every four attention layers with Gated DeltaNet recurrent layers. Keep full attention in the fourth.

Matched Olmo 3 7B with 49% fewer pretraining tokens on MMLU and 35% fewer for Common Crawl loss. Six further tasks saved 19–58%.

**Limit** — Slight model and training changes include 7.0B versus 6.8B parameters. Training throughput was similar in initial tests.

**Repository** — Official pretraining, midtraining and long-context scripts under src/scripts/official/OLMo-hybrid.

[Study](https://arxiv.org/html/2604.03444v4) · [allenai/OLMo-core](https://github.com/allenai/OLMo-core)

<a id="r021"></a>

### R021 · Training nGPT

2026 · Training tokens · Mixed

Normalize parameter and activation vectors to unit length and control how far each optimizer step rotates the weights.

The 30B hybrid Mamba–Transformer MoE matched the validation loss of the same unnormalized architecture trained with AdamW using roughly half the tokens.

**Limit** — The study changes the optimizer and schedule too. Matching validation loss leaves downstream reasoning and elapsed time open.

**Repository** — NVIDIA’s original nanoGPT-based implementation predates the 30B hybrid recipe.

[Study](https://huggingface.co/papers/2608.01284) · [NVIDIA/ngpt](https://github.com/NVIDIA/ngpt) · [Paper versions](https://arxiv.org/abs/2608.01284)

<a id="r022"></a>

### R022 · Canon layers at scale

2026 · Training tokens · Matched

Add lightweight learned mixing over nearby tokens within Transformer blocks.

An 8B Transformer needed about 30% fewer pretraining tokens for the same MMLU accuracy as the baseline. The broader study spans 64 runs.

**Limit** — The reported saving is specific to MMLU. Differences shrank in much smaller runs.

**Repository** — Maintained author repository with training configurations, data generators, model implementations and evaluation results.

[Study](https://arxiv.org/abs/2611.24963) · [zhuzeyuan/PhysicsLM4](https://github.com/zhuzeyuan/PhysicsLM4)

<a id="r023"></a>

### R023 · PonderLM-2

2026 · Training tokens · Matched

Feed one hidden state back into the model before predicting each visible token, adding an internal computation step.

At 1.4B, matched Pythia-1.4B loss with 62% fewer training tokens. After 300B tokens, scored 58.5% versus Pythia-2.8B’s 57.3% on nine zero-shot tasks.

**Limit** — The extra internal step roughly doubles inference FLOPs at fixed model size. Pretraining also costs more per token.

**Repository** — Official Llama and GPT-NeoX implementations, comparison models and scripts. Published at ICML 2026.

[Study](https://arxiv.org/pdf/2509.23184) · [LUMIA-Group/PonderLM-2](https://github.com/LUMIA-Group/PonderLM-2)

<a id="r024"></a>

### R024 · Block Attention Residuals

2026 · Training compute · Matched

Let each layer assign learned weights to earlier block outputs based on the input.

The authors’ scaling curves show that standard residual connections required 1.25× as much compute to reach the same loss, implying 20% savings.

**Limit** — Fitted loss comparisons may overstate wall-clock gains. Accessing earlier outputs costs memory and communication.

**Repository** — Official paper, diagrams and PyTorch-style pseudocode only.

[Study](https://arxiv.org/abs/2603.15031) · [MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals)

<a id="r025"></a>

### R025 · Manifold-Constrained Hyper-Connections (mHC)

2025 · Quality at similar compute · Matched

Maintain several residual streams. Constrain how layers mix them so signals stay stable through depth.

At 27B parameters, BBH rose from 43.8 to 51.0 and GSM8K from 46.7 to 53.8 versus the standard residual baseline.

**Limit** — Four streams added 6.7% training time with optimized kernels. This is a quality gain at modest extra cost.

**Repository** — DeepSeek’s kernel library includes Sinkhorn normalization and residual mixing for mHC. Full pretraining requires a separate framework.

[Study](https://arxiv.org/html/2512.24880v1) · [deepseek-ai/TileKernels](https://github.com/deepseek-ai/TileKernels)

<a id="r026"></a>

### R026 · Expanded Hyper-Connections (xHC)

2026 · Training compute · Matched

Read 16 residual streams but update only four per sublayer. Mix neighboring token features to diversify each update.

Matched-loss fits put baseline compute at 1.50× and mHC at 1.19× the xHC cost. At 18B, xHC averaged four points above mHC.

**Limit** — Memory traffic and implementation overhead reduce time savings. The authors used private data for the larger training comparison.

**Repository** — Author repository includes Megatron-LM training, comparison configurations and Triton kernels. It excludes xHC-Flash.

[Study](https://arxiv.org/abs/2607.14530) · [aHapBean/xHC](https://github.com/aHapBean/xHC)

<a id="r027"></a>

### R027 · MoE-mini

2026 · Training compute · Matched

Use a scaling study to select many small experts and activate 12 of 384 routed experts plus one shared expert.

On the same 1T training tokens, 0.85B active parameters scored 45.5 overall versus 44.0 for a dense 6.11B baseline. Estimated compute advantage exceeded 7×.

**Limit** — The sparse model stores 17.5B parameters. The paper estimates FLOPs and leaves wall-clock performance unmeasured.

[Study](https://proceedings.iclr.cc/paper_files/paper/2026/file/32b640528f5b67975562210f00c131ed-Paper-Conference.pdf) · [Earlier version · Ling-mini-beta](https://arxiv.org/html/2507.17702v4)

<a id="r028"></a>

### R028 · Marin MoE V1

2026 · Training compute · Mixed

Route each token to four of 64 experts, balance expert loads and tune the training schedule using smaller models.

At 10²³ training FLOPs, Open Athena estimates 6.7× compute efficiency and 3.6× time efficiency versus its dense baseline at matched Paloma loss.

**Limit** — The dense comparison uses a fitted scaling law. Several architecture and training changes contribute to the result.

**Repository** — Open training framework with scaling studies and V1 reference results under experiments/grug/moe.

[Study](https://openathena.ai/blog/pretraining-speedup/) · [marin-community/marin](https://github.com/marin-community/marin)

<a id="r029"></a>

### R029 · MoE-to-dense distillation

2026 · Distillation time · Matched

Select and combine experts from a trained mixture into dense layers. Distill the resulting smaller network using the original as teacher.

After roughly 4B distillation tokens, the method beat matched-size dense-to-dense pruning by 6.3 average accuracy points and ran training 1.6× faster.

**Limit** — Requires an existing MoE teacher. The result compares compression methods and leaves the original teacher’s training cost outside the comparison.

**Repository** — Official expert scoring, pruning and distillation tools for Qwen3, DeepSeek and other model families.

[Study](https://arxiv.org/abs/2605.28207) · [krafton-ai/moe-to-dense](https://github.com/krafton-ai/moe-to-dense)

<a id="r030"></a>

### R030 · Moonlight and distributed Muon

2025 · Training compute · Mixed

Orthogonalize hidden-layer matrix updates and adjust the scale and weight decay for larger models.

The paper’s scaling study estimates around 2× compute efficiency against AdamW and demonstrates training of a 16B MoE with 3B active.

**Limit** — A fitted estimate depends on the underlying tuning and data budgets. See the optimizer audit.

**Repository** — Distributed optimizer implementation, checkpoints and model documentation.

[Study](https://arxiv.org/abs/2502.16982) · [MoonshotAI/Moonlight](https://github.com/MoonshotAI/Moonlight)

<a id="r031"></a>

### R031 · Optimizer comparison audit

2025 · Training compute · Audit

Compare ten optimizers at four model sizes across data budgets, tuning each optimizer’s own hyperparameters.

For many alternatives, the apparent speedup against tuned controls shrank to about 1.1× at 1.2B. Rankings can change near the end of training.

**Limit** — A comparison at 1.2B cannot settle rankings at 100B. Use the full target schedule to assess gains.

[Study](https://arxiv.org/abs/2509.02046)

<a id="r032"></a>

### R032 · Muon Hyperball

2026 · Training tokens · Matched

Control the matrix norm directly during updates to stabilize angular learning rates across shapes.

At up to 1.2B parameters, authors estimate 20–30% token-equivalent speedup against weight-decay baselines on Qwen3-style models.

**Limit** — A token-equivalent gain is a loss-based measure. Optimizer time per step still matters.

[Study](https://arxiv.org/abs/2606.16899)

<a id="r033"></a>

### R033 · Muon with latent attention and MoE

2025 · Training compute · Mixed

Stress-test optimizer scaling in models with latent attention and routed expert layers at larger batch sizes.

In the reported experiments Muon reached the target loss with about 48–52% of the AdamW training budget.

**Limit** — Depends on the target loss and batch regime. The repository is a general optimizer implementation.

**Repository** — Reference Muon optimizer for hidden matrices, separate from the paper’s experimental setup.

[Study](https://arxiv.org/abs/2509.24406) · [KellerJordan/Muon](https://github.com/KellerJordan/Muon)

<a id="systems"></a>

## Complete model designs

<a id="r019"></a>

### R019 · Qwen3.8-Flash-Next

2026 · Training compute · Mixed

Combine recurrent layers, sparse global attention, sparse experts, gated residuals and host-memory lookup tables.

The 6B-active base model beat 17B-active Qwen3.7-Plus on 8 of 14 tests using about one third the training tokens and one ninth the estimated FLOPs.

**Limit** — 125B backbone plus 51B lookup parameters. The training recipe changed too. The 9× estimate is a cross-generation comparison.

**Repository** — Associated TileLang linear attention kernel library. Base-model results are in Table 11 of the paper.

[Study](https://arxiv.org/abs/2608.30320) · [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA) · [Model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)

<a id="r034"></a>

### R034 · Next Olmo preview

2026 · Training compute · Mixed

Use seven Kimi Delta Attention layers for each full-attention layer, plus document-aware sparse experts.

Ai2 reported preliminary parity or better versus Olmo 3 32B at about 70% less training compute. Model size is 72.6B total and 4.1B active.

**Limit** — Early developer report from December 2026. Post-training was still in progress when published.

[Study](https://allenai.org/blog/google-cloud-neurips) · [7B comparison](https://allenai.org/blog/olmohybrid)

<a id="r035"></a>

### R035 · Nemotron 3.5 Super

2026 · Total parameters · Mixed

Combine Mamba, attention and sparse experts with distillation, then specialize via mid-training.

120B total and 12B active versus Ultra’s 550B and 55B. SWE-bench Pro scored 51.78 versus 49.66 and GPQA Diamond 89.52 versus 86.99.

**Limit** — IFBench fell from 82.94 to 70.86 and MMLU-ProX from 83.10 to 76.91. Several training stages changed.

[Study](https://arxiv.org/abs/2610.38095)

<a id="r036"></a>

### R036 · DeepSeek-V4.1-Flash

2026 · Cache memory · Mixed

Project global keys and values out of a causal encoder so most prompt tokens can skip the decoder. Compress and share the cache.

Uses 8B active parameters during prompt processing and 16B during generation. Global cache is 890 bytes per token, about one quarter of V4-Flash.

**Limit** — The prefill and decode numbers describe different operations. The 552B backbone still requires substantial storage.

[Study](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

<a id="r037"></a>

### R037 · Kimi K3

2026 · Training compute · Mixed

Combine Kimi Delta Attention with attention over block outputs and 16 selected experts out of 896.

The team estimates 2.5× scaling efficiency versus K2, with a mix of architecture, optimization and data changes.

**Limit** — Loss-based scaling estimate. The model still activates 104B parameters out of 2.8T.

[Study](https://arxiv.org/abs/2607.24653)

<a id="memory"></a>

## Experts & lookup memory

<a id="r001"></a>

### R001 · STAPLE

2026 · Decoding throughput · Matched

Keep the trained feedforward network and add token-indexed residual embeddings. Host memory holds the large tables.

Ten-task mean 45.59 versus 44.65 for an upcycled MoE on OLMo-2 1B. B200 decode throughput at batch 64 was 34.7K versus 17.0K tokens/s.

**Limit** — 256-token context, 19.73 GB of host tables plus 1 GB GPU cache. Dense reached 35.2K tokens/s. Batch-one gain over MoE was 58%.

**Repository** — TorchTitan conversion, warmup, mid-training, baselines and ten-task evaluation.

[Study](https://arxiv.org/abs/2610.12599) · [Infini-AI-Lab/STAPLE](https://github.com/Infini-AI-Lab/STAPLE)

<a id="r008"></a>

### R008 · EMO

2026 · Resident weights · Matched

Restrict routing to expert pools associated with documents, so related skills share experts.

The 14B model with 1B active lost about 1 or 3 percentage points when retaining 25% or 12.5% of experts respectively.

**Limit** — Subset selection is task-specific. Resident memory can fall much more than per-token arithmetic.

**Repository** — Training scripts, 1T-token models, 130B-token ablations and subset selection.

[Study](https://arxiv.org/abs/2605.06663) · [allenai/EMO](https://github.com/allenai/EMO)

<a id="r015"></a>

### R015 · Engram on small models

2026 · Quality evaluation · Audit

Attach lookup tables to already-trained Qwen models from 0.5B to 4B, testing frozen and fine-tuned variants.

Independent runs lowered perplexity by about 24–30% without consistent HellaSwag, PIQA or ARC-Challenge gains.

**Limit** — A retrofit with limited training differs from joint pretraining at 27B. This challenges transfer to small models.

**Repository** — Community paper, code, figures and consolidated experiment JSON.

[t-hertel/Engram](https://github.com/t-hertel/Engram)

<a id="r038"></a>

### R038 · Memory Layers at Scale

2024 · Training compute · Matched

Replace selected dense feedforward layers with a very large, sparsely accessed key-value table.

On downstream evaluations the memory models beat dense models with over twice the compute budget. Largest table studied had 128B parameters.

**Limit** — Factual tasks benefit most. Budget for table storage and distributed lookup communication.

**Repository** — Meta Lingua implementation, data preparation and training jobs.

[Study](https://arxiv.org/abs/2412.09764) · [facebookresearch/memory](https://github.com/facebookresearch/memory)

<a id="r039"></a>

### R039 · Sparse Delta Memory

2026 · Long-context recall · Matched

Use product keys to read and update only a small part of a large recurrent state.

8B RULER mean across 4K–131K goes from 34.2 for Gated DeltaNet to 50.2 at matched FLOPs. Full attention scores 61.2.

**Limit** — The larger state costs memory. In the 8B test, training steps took 16% longer than Gated DeltaNet. At 131K, decoding ran at 1.3× full attention throughput.

**Repository** — Model code, Triton and CUDA kernels, task-level tables.

[Study](https://arxiv.org/abs/2607.07386) · [facebookresearch/sparse-delta-memory](https://github.com/facebookresearch/sparse-delta-memory)

<a id="r040"></a>

### R040 · MemoryDecoder at Scale

2026 · Total parameters · Mixed

Pair a frozen small model with a separate trainable memory model.

Repository reports a 37.34 average over 17 tests for Pythia-410M plus 6.9B memory, ahead of Pythia-12B using 39% fewer parameters.

**Limit** — Include the whole memory model in the cost. The score belongs to the combined system.

**Repository** — Memory training, preprocessing, retrieval and evaluation launchers.

[Study](https://arxiv.org/abs/2607.27919) · [LUMIA-Group/MemoryDecoder-at-Scale](https://github.com/LUMIA-Group/MemoryDecoder-at-Scale)

<a id="r041"></a>

### R041 · Engram

2026 · Quality at fixed compute · Matched

Prefetch embeddings of short token sequences from a separate table while the network runs.

In the reported 27B comparison at equal parameters and FLOPs, MMLU gained 3.4 points, BBH 5.0 and HumanEval 3.0.

**Limit** — Capacity allocation matters. Qwen found no clear gains from replacing experts with embeddings at a fixed budget in its own tests.

**Repository** — Official demonstration script and paper. Full training reproduction requires more code.

[Study](https://arxiv.org/abs/2601.07372) · [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)

<a id="r042"></a>

### R042 · Memory Grafting

2026 · Quality at fixed compute · Early

Cache an offline teacher’s hidden vectors for common token sequences, and use gated lookup during training and inference.

At 2.8B scale the reported average is 53.86 against 52.43 with Engram and 51.95 with regular MoE at matched recipient budgets.

**Limit** — Account separately for the donor model, offline construction and memory bandwidth.

[Study](https://arxiv.org/abs/2605.20948)

<a id="r043"></a>

### R043 · PEER

2024 · Training compute · Matched

Route tokens to a small selection of one-neuron experts out of more than a million via product keys.

Better loss versus computation than dense and coarser expert layers on the paper’s language modeling tests.

**Limit** — Fine routing can be expensive in real time. The linked PyTorch implementation is independent.

**Repository** — Community PEER layer with usage example.

[Study](https://arxiv.org/abs/2407.04153) · [lucidrains/PEER-pytorch](https://github.com/lucidrains/PEER-pytorch)

<a id="r044"></a>

### R044 · Product-Key Memory

2019 · Quality at fixed compute · Matched

Search two smaller key sets and combine their top candidates to retrieve from a huge table.

The original design added up to a billion parameters with little extra arithmetic, establishing a baseline for later sparse memory studies.

**Limit** — Older language modeling and translation tests. Memory capacity and traffic remain substantial.

**Repository** — Original XLM codebase with a section on product-key layers.

[Study](https://arxiv.org/abs/1907.05242) · [facebookresearch/XLM](https://github.com/facebookresearch/XLM)

<a id="r045"></a>

### R045 · LLaMA-MoE v2

2024 · Active parameters · Mixed

Split a pretrained dense network’s attention or feedforward layers into routable experts, then restore performance through post-training.

Provides a way to test different granularities at the same activation level without pretraining each network from scratch.

**Limit** — The original dense model and recovery training still cost compute. Sparsification can reduce accuracy.

**Repository** — Partitioning, tuning instructions and model links.

[Study](https://arxiv.org/abs/2411.15708) · [OpenSparseLLMs/LLaMA-MoE-v2](https://github.com/OpenSparseLLMs/LLaMA-MoE-v2)

<a id="r046"></a>

### R046 · MegaBlocks

2022 · Training throughput · Mixed

Use sparse blocks to process imbalanced expert assignments without dropping tokens.

Authors reported up to 40% faster training than Tutel MoE and up to 2.4× versus the dense Megatron-LM baseline.

**Limit** — Different reference systems. The repository was archived in October 2026 and is read-only.

**Repository** — Archived sparse training library and expert layers.

[Study](https://arxiv.org/abs/2211.15841) · [databricks/megablocks](https://github.com/databricks/megablocks)

<a id="r047"></a>

### R047 · nanoMoE

2026 · Experiment tooling · Tool

Compare dense and sparse expert GPTs in a compact fork of nanoGPT.

A small codebase for testing routers and load-balancing loss with dense controls.

**Limit** — Educational implementation. Use a current optimized baseline before projecting training time.

**Repository** — Community training and configuration code.

[wolfecameron/nanoMoE](https://github.com/wolfecameron/nanoMoE)

<a id="r048"></a>

### R048 · STEM

2026 · Inference compute · Matched

Replace a feedforward input projection with a token-indexed lookup in each layer, keeping the gate and output projection dense.

Replaces about a third of the original feedforward projection weights with lookups. Authors report gains over dense controls and fewer operations per token.

**Limit** — The new tables still require storage. Starting from a pretrained model makes replacing existing projections riskier than adding a residual path.

**Repository** — Official Meta Lingua training scripts and configuration files.

[Study](https://arxiv.org/abs/2601.10639) · [Infini-AI-Lab/STEM](https://github.com/Infini-AI-Lab/STEM)

<a id="r049"></a>

### R049 · AdaMoE

2024 · Active parameters · Early

Let routers select null experts that skip arithmetic, so different tokens use different amounts of computation.

Offers a small change to standard top-k routing for testing token-level variations in expert count.

**Limit** — Balance real and null choices. Route selection and dispatch still take time.

**Repository** — Preliminary code for two experiments in the findings paper.

[Study](https://aclanthology.org/2024.findings-emnlp.361/) · [SJTU-DENG-Lab/AdaMoE](https://github.com/SJTU-DENG-Lab/AdaMoE)

<a id="r050"></a>

### R050 · Composing weight and data sparsity

2026 · Quality at fixed compute · Early

Route tokens to a combination of real and empty experts using a load-balancing objective.

At matched expected FLOPs, the authors saw better loss and task results in vision-language training. More vision tokens used null slots.

**Limit** — Image-heavy sequences provide redundancy that may differ from text-only models.

[Study](https://arxiv.org/abs/2601.15370)

<a id="r051"></a>

### R051 · SpecPrefetch

2026 · Decode speed · Matched

Predict which experts must be fetched next while letting the original router decide which ones actually execute.

Up to 20% higher decoding throughput on a Snapdragon 8 Elite versus a tuned offloading runtime.

**Limit** — Evaluated on multimodal MoEs. Benefits shrink when all the experts already fit on device.

**Repository** — Official expert prediction implementation and model resources.

[Study](https://arxiv.org/abs/2607.24787) · [wei390/SpecPrefetch](https://github.com/wei390/SpecPrefetch)

<a id="sequence"></a>

## Recurrent & hybrid layers

<a id="r013"></a>

### R013 · Cyclic Flow Attention (CyFA)

2026 · Training throughput · Matched

Move stored information through memory slots on a learned clock to separate newer from older associations.

At 400M parameters, FDA retrieval scored 42.60 vs 26.07 for KDA. Training throughput was 1.37× KDA at 8K context.

**Limit** — At 2K the core operation took under half the time. The full training speedup was smaller.

**Repository** — Official PyTorch model and training code

[Study](https://arxiv.org/abs/2609.36259) · [Chyxx/CyclicFlowAttention](https://github.com/Chyxx/CyclicFlowAttention)

<a id="r052"></a>

### R052 · Kimi Linear

2025 · Prefill latency · Matched

Mix three recurrent Kimi Delta Attention layers with one global attention layer. The recurrent gates can forget individual features.

At 1.4T training tokens, 128K RULER scored 84.3 vs 81.3 for full MLA. At 1M context, prefill was 2.9× faster.

**Limit** — The widely quoted 6.3× decode figure assumes extra batching. Short prompts saw little benefit.

**Repository** — Model guide, 48B checkpoints and links to KDA kernels

[Study](https://arxiv.org/abs/2510.26692) · [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear)

<a id="r053"></a>

### R053 · Gated DeltaNet-2

2026 · Recall at matched state size · Matched

Use distinct gates to erase old associations and write new ones within fixed recurrent memory.

At 1.3B parameters and 100B tokens, recurrent 4K multi-key retrieval scored 37.8 vs 28.0 for KDA. Mean accuracy rose from 52.28 to 53.11.

**Limit** — Limited absolute retrieval accuracy and slightly higher processing costs than KDA.

**Repository** — PyTorch release and FineWeb-Edu training recipe

[Study](https://arxiv.org/abs/2605.22791) · [NVlabs/GatedDeltaNet-2](https://github.com/NVlabs/GatedDeltaNet-2)

<a id="r054"></a>

### R054 · Mamba-3

2026 · Recurrent memory · Matched

Use complex-valued recurrent states and multiple inputs and outputs per update to improve state tracking.

Comparable perplexity to Mamba-2 with half the recurrent state. At 1.5B, the multi-input variant beat Gated DeltaNet by 1.8 points on mean downstream accuracy.

**Limit** — The state comparison excludes weights and other memory. Results depend on the variant and kernels.

**Repository** — Model layers and GPU kernels. Mamba-3 installation from source is documented.

[Study](https://arxiv.org/abs/2603.15569) · [state-spaces/mamba](https://github.com/state-spaces/mamba)

<a id="r055"></a>

### R055 · Kalman Delta Networks

2026 · Perplexity · Matched

Track uncertainty per channel or head to decide how strongly each observation should update associative memory.

Controlled 750M and 1.3B experiments improved perplexity and generally improved average accuracy over linear attention baselines.

**Limit** — Keeps a full associative matrix. Only the extra uncertainty estimate is compact.

**Repository** — Kernels, reference PyTorch recurrences and 1.3B configurations

[Study](https://arxiv.org/abs/2609.07816) · [ngocbh/kalman-delta-networks](https://github.com/ngocbh/kalman-delta-networks)

<a id="r056"></a>

### R056 · Gated KalmaNet

2025 · Long-context accuracy · Mixed

Estimate uncertainty across features to correct memory using a regression model that discounts older information.

Reports over 10% relative improvement on long-context retrieval-augmented generation and LongQA tasks up to 128K versus state-space baselines.

**Limit** — Full covariance updates add work. The reported gain concerns accuracy, with no universal latency claim.

**Repository** — Hybrid training and inference toolkit with 8B and 32B model links

[Study](https://arxiv.org/abs/2511.21016) · [awslabs/hybrid-model-factory](https://github.com/awslabs/hybrid-model-factory)

<a id="r057"></a>

### R057 · Preconditioned DeltaNet

2026 · Recall and perplexity · Early

Adjust memory updates based on how each dimension contributes to prediction error.

At 340M and 1B, improved synthetic recall and language modeling over corresponding unmodified delta-rule recurrences.

**Limit** — Requires custom kernels. Larger-model wall time and downstream transfer remain uncertain.

**Repository** — Triton kernels, baseline configurations and distributed training scripts

[Study](https://arxiv.org/abs/2604.21100) · [ntumm120/preconditioned-deltanet](https://github.com/ntumm120/preconditioned-deltanet)

<a id="r058"></a>

### R058 · Gated Slot Attention-2

2026 · Retrieval accuracy · Matched

Correct both keys and values through a shared set of memory slots.

At 1.3B and 100B tokens, ranked highest on aggregate synthetic RULER retrieval among the recurrent and hybrid models tested.

**Limit** — Training throughput was about 12.6% lower than Gated DeltaNet-2.

**Repository** — FLA layer implementation with linked attention operators

[Study](https://arxiv.org/abs/2610.02816) · [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gsa2.py)

<a id="r059"></a>

### R059 · Parallax

2026 · Perplexity at equal compute · Matched

Learn an extra query projection that estimates how nearby keys and values vary together.

At 0.6B and 1.7B, perplexity improved under both equal-parameter and equal-compute comparisons. Prototype decode kernels matched or beat FlashAttention-2 and 3.

**Limit** — Depends on optimizer and hardware. Local linear regression still reads the key-value cache.

**Repository** — Hopper kernels, PyTorch reference, parity checks and benchmark harness

[Study](https://arxiv.org/abs/2605.29157) · [Yifei-Zuo/Parallax](https://github.com/Yifei-Zuo/Parallax)

<a id="r060"></a>

### R060 · RWKV-7 Goose

2025 · Decode memory · Mixed

Use a matrix state with learned vector gates and update rates so memory stays fixed as context grows.

A 2.9B model was competitive with contemporary 3B English models and led the authors’ multilingual comparisons.

**Limit** — Training data and token counts differ. Fixed state constrains precise recall as the number of facts grows.

**Repository** — RWKV model, training and inference implementations

[Study](https://arxiv.org/abs/2503.14456) · [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM)

<a id="r061"></a>

### R061 · Negative eigenvalues in linear RNNs

2024 · State tracking · Early

Allow recurrent updates to reverse signs, making it easier to track changes such as toggling between two states.

Modified Mamba and DeltaNet learned parity where positive-only variants failed. Language modeling remained competitive at 1.3B.

**Limit** — Controlled state tracking is a narrower goal than broad language comprehension.

**Repository** — Research implementation and experiments for modified recurrent layers

[Study](https://arxiv.org/abs/2411.12537) · [automl/unlocking_state_tracking](https://github.com/automl/unlocking_state_tracking)

<a id="r062"></a>

### R062 · End-to-End Test-Time Training

2025 · Prefill latency · Matched

Teach a sliding-window transformer to absorb older text by updating weights during prompt processing.

At 3B, 128K prefill on one H100 was 2.7× faster than full attention, with similar scaling of language modeling loss.

**Limit** — Full attention remained much better at exact retrieval. Meta-training was costly and the speed measurement covers prefill.

**Repository** — Official JAX code and experiment configurations up to 3B

[Study](https://arxiv.org/abs/2512.23675) · [test-time-training/e2e](https://github.com/test-time-training/e2e)

<a id="r063"></a>

### R063 · In-Place Test-Time Training

2026 · Long-context adaptation · Early

Use each feedforward block’s output projection as temporary memory updated with a next-token objective.

The authors adapted an existing 4B model for tasks up to 128K context, avoiding a complete pretraining run.

**Limit** — Updates add work during inference. The 4B study and available 8B configurations address different setups.

**Repository** — VeOmni training, checkpoint conversion, inference and evaluation for Qwen3 and Llama

[Study](https://arxiv.org/abs/2604.06169) · [ByteDance-Seed/In-Place-TTT](https://github.com/ByteDance-Seed/In-Place-TTT)

<a id="r064"></a>

### R064 · Universal Test-Time Training

2026 · Recall at matched compute · Matched

Let layers share temporary weights, so deep layers can pass earlier information to shallow layers in the next chunk.

At equal active compute and state size, shared expert memory improved RULER by 2.6 points at 124M and 2.1 at 760M over separate memories.

**Limit** — Absolute RULER scores were only 15.5 and 27.9. Small-scale evidence.

**Repository** — Dense and routed memory models with 32K language modeling experiments

[Study](https://arxiv.org/abs/2610.05484) · [Zefan-Cai/uTTT](https://github.com/Zefan-Cai/uTTT)

<a id="r065"></a>

### R065 · Modular TTT

2026 · Ablation study · Audit

Separate test-time learning into configurable components to isolate which updates improve memory.

At 410M and 1.45B, after 100B tokens the best variant performed similarly to Gated DeltaNet. Deeper memory networks often harmed accuracy.

**Limit** — Shows where extra complexity fails to help. No large speed multiplier demonstrated.

**Repository** — Operators, training and evaluation scripts, Llama and Gated DeltaNet baselines

[Study](https://arxiv.org/abs/2608.07110) · [ByteDance-Seed/Modular-TTT](https://github.com/ByteDance-Seed/Modular-TTT)

<a id="r066"></a>

### R066 · Compress and Attend Transformer (CAT)

2025 · Generation throughput · Matched

Train one model across chunk sizes, then adjust compression of past chunks at inference without retraining.

Generation throughput was 1.4–3.7× dense attention. CAT-4 surpassed dense recall on the reported real-world tests at 1.45× throughput.

**Limit** — The fastest setting sacrifices recall. Peak tokens per second were measured across batch sizes on fixed hardware.

**Repository** — Training code, PyTorch generation and pretrained CAT and dense baselines

[Study](https://arxiv.org/abs/2511.05313) · [rajesh-lab/cat-transformer](https://github.com/rajesh-lab/cat-transformer)

<a id="r067"></a>

### R067 · You Only Cache Once (YOCO)

2024 · Prefill latency · Mixed

Generate one global key-value cache for later layers to reuse, so prompt processing can skip the second stack.

H100 profiling reported 2.87× faster prefill at 32K and 71.8× at 1M versus a grouped-query transformer.

**Limit** — The largest gain is specific to million-token prefill versus a 2024 baseline. Retrieval tests cover limited capabilities.

**Repository** — Microsoft model directory with checkpoints and evaluation commands

[Study](https://arxiv.org/abs/2405.05254) · [microsoft/unilm](https://github.com/microsoft/unilm/blob/master/YOCO/README.md)

<a id="r068"></a>

### R068 · Mixture of Block Attention

2025 · Attention latency · Matched

Select the most relevant blocks of keys and values separately for each query.

On Llama-8B models at 1M context, the attention layer ran up to 6.5× faster during prefill than full FlashAttention.

**Limit** — Only the attention layer was timed. Feedforward computations remain unchanged.

**Repository** — Reference and efficient block attention implementations

[Study](https://arxiv.org/abs/2502.13189) · [MoonshotAI/MoBA](https://github.com/MoonshotAI/MoBA)

<a id="r069"></a>

### R069 · Native Sparse Attention

2025 · Attention kernel speed · Matched

Combine compressed summaries, fine-grained block selection and local windows in one trainable attention mechanism.

At 64K on eight A100s, the attention kernel reached 9× forward and 6× backward speedups over Triton FlashAttention-2.

**Limit** — Whole-model training also pays for other layers. The linked implementation is independent.

**Repository** — Community Triton implementation with fused blocks, selection and training support

[Study](https://arxiv.org/abs/2502.11089) · [fla-org/native-sparse-attention](https://github.com/fla-org/native-sparse-attention)

<a id="r070"></a>

### R070 · RADLADS

2025 · Conversion tokens · Mixed

Transfer an existing transformer’s attention and outputs into an RWKV-style linear decoder in three stages.

Converted Qwen2.5 models from 7B to 72B using 350–700M additional tokens. The 72B student scored 63.8 vs 63.2 on ARC-Challenge.

**Limit** — MMLU fell from 83.4 to 77.5 at 72B. The token budget excludes teacher pretraining.

**Repository** — Training pipeline and two RWKV-derived replacement layers

[Study](https://arxiv.org/abs/2505.03005) · [recursal/RADLADS-paper](https://github.com/recursal/RADLADS-paper)

<a id="r071"></a>

### R071 · Hybrid distillation by layer selection

2025 · Conversion quality · Early

Estimate which attention layers matter most, then convert the others to recurrent layers.

The learned selection strategy outperformed fixed alternation and heuristics based on specialized diagnostic data in the authors’ conversions.

**Limit** — Requires a pretrained model, a selection run and subsequent distillation.

**Repository** — Training and preprocessing scripts plus a RADLADS reimplementation

[Study](https://arxiv.org/abs/2512.20569) · [fla-org/hybrid-distillation](https://github.com/fla-org/hybrid-distillation)

<a id="r072"></a>

### R072 · LoLCATs

2024 · Conversion tokens · Mixed

Train linear attention to mimic the original attention maps, then correct remaining errors with low-rank adapters.

Used 0.4% of prior conversion methods’ training tokens. Closed 78.1% of the reported MMLU gap for Llama 3.1 405B.

**Limit** — The comparison concerns conversion. The original model’s pretraining cost remains and a quality gap persists.

**Repository** — Transformer conversion recipes for Llama and Mistral families

[Study](https://arxiv.org/abs/2410.10254) · [HazyResearch/lolcats](https://github.com/HazyResearch/lolcats)

<a id="r073"></a>

### R073 · MOHAWK and Phi-Mamba

2024 · Conversion tokens · Mixed

Distill a transformer into a state-space model by matching token interactions, layer outputs and final predictions in stages.

Converted Phi-1.5 using 3B new tokens for Phi-Mamba and 5B for the hybrid model.

**Limit** — Relies on pretrained teacher weights. No general guarantee of teacher-level performance.

**Repository** — Official model and checkpoint loading examples for both variants

[Study](https://arxiv.org/abs/2408.10189) · [goombalab/phi-mamba](https://github.com/goombalab/phi-mamba)

<a id="r074"></a>

### R074 · Eliciting the Recall Capacity of Linear Attention

2026 · Recall at fixed token budget · Audit

Repeat selected sentences or increase the training weight of tokens that depend on distant context.

Both interventions narrowed the recall gap to softmax attention without additional tokens, training steps or architecture changes.

**Limit** — The gain came with a small reduction in general language modeling quality.

[Study](https://arxiv.org/abs/2611.32969)

<a id="r075"></a>

### R075 · Infini-attention

2024 · Recurrent memory · Early

Blend local attention over recent segments with a fixed memory of older segments.

The study tested 1M-token passkey retrieval and 500K book summarization with 1B and 8B models.

**Limit** — Retrieving an isolated key leaves exact recall of many arbitrary facts unresolved.

**Repository** — Community implementation, including a variant with dynamic depth.

[Study](https://arxiv.org/abs/2404.07143) · [dingo-actual/infini-transformer](https://github.com/dingo-actual/infini-transformer)

<a id="r076"></a>

### R076 · KV binding and linear attention

2026 · Ablation study · Audit

Rewrite a class of test-time learning layers as learned linear attention.

The paper gives parallel formulations that preserve performance, helping separate the effects of state updates and sequential optimization.

**Limit** — This equivalence concerns the key-value binding rules studied. Other kinds of online learning need separate tests.

**Repository** — Official pointers to LaCT and ViTTT experiment branches.

[Study](https://arxiv.org/abs/2602.21204) · [nv-tlabs/tttla](https://github.com/nv-tlabs/tttla)

<a id="compression"></a>

## Tokenization & compression

<a id="r007"></a>

### R007 · PatchTrain

2024 · Training compute · Matched

Predict groups of four adjacent tokens for two thirds of pretraining, then switch to individual tokens.

At 2.7B, the six-task average was 53.5 versus 53.1 and perplexity 7.2 versus 7.1 at half the training FLOPs. Phase timings imply 52.3% of baseline time.

**Limit** — Same source tokens. Whole-run time is extrapolated from measured phase throughput. Largest model is 2.7B.

**Repository** — Llama implementation and example two-stage training commands.

[Study](https://arxiv.org/pdf/2407.12665) · [shaochenze/PatchTrain](https://github.com/shaochenze/PatchTrain)

<a id="r014"></a>

### R014 · H-Net reproduction on RTX 5090

2026 · Training time · Audit

Reimplement two-stage byte chunking with the earlier public router and match FLOPs per byte to a BPE model.

At 42M, two-stage validation loss was 1.0905–1.0979 versus 1.1109–1.1156 bits per byte. Training took 73 versus 50 milliseconds per step.

**Limit** — Independent single-GPU study. Scale and router differ from Cartesia’s newer model.

**Repository** — Trainer, seed comparisons, profiling, failed experiments and model tests under lab/spikes.

[bigwolfeman/hnet-research](https://github.com/bigwolfeman/hnet-research)

<a id="r017"></a>

### R017 · SuperBPE

2025 · Inference compute · Matched

Learn subwords first, then let byte-pair encoding merge frequent sequences across spaces.

At 8B, equal training FLOPs and 200K vocabulary, 27% less inference compute than BPE and 4 points higher mean score across 30 tasks.

**Limit** — More raw text fits into a fixed training budget. A pretrained model needs adaptation to a new vocabulary.

**Repository** — Official tokenizer trainer, pretraining configurations and analysis notebooks.

[Study](https://arxiv.org/pdf/2503.13423) · [PythonNut/superbpe](https://github.com/PythonNut/superbpe)

<a id="r077"></a>

### R077 · H-Net

2025 · Inference compute · Matched

Learn byte boundaries hierarchically. Route the compressed sequence through the largest blocks.

Two-stage model and larger token Transformer both averaged 55.5 on seven tests at 0.43 versus 0.69 evaluation GFLOPs per byte. Same-budget Transformer scored 53.3.

**Limit** — FLOPs per byte do not predict byte-by-byte generation latency.

**Repository** — Model, configuration files, pretrained checkpoints and sampling script.

[Study](https://arxiv.org/pdf/2507.07955) · [goombalab/hnet](https://github.com/goombalab/hnet)

<a id="r078"></a>

### R078 · Cartesia H-Net scaling

2026 · Training tokens · Mixed

Use two learned compression stages before the main network, averaging about 7.6 bytes per inner position.

Single-stage scaling fits saved 22% compute at matched validation loss. A two-stage model matched SmolLM3’s six-task average after about 1T versus 11T token equivalents.

**Limit** — The two-stage comparison uses 3.67B versus 3.08B parameters, different data stages and different training schedules. See the RTX 5090 reproduction for timing.

[Study](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)

<a id="r079"></a>

### R079 · Parameter Golf byte H-Net

2026 · Quality at fixed time · Audit

Compare learned chunking of raw bytes and subwords with small models and a fixed training time.

First ten-minute byte run series averaged 1.4116 bits per byte versus 1.3734 best subword. Updated four-hour byte model reached 1.2070 versus 1.2074 for the official baseline.

**Limit** — Non-record submission under 16 MB. Compression benchmark alone gives no instruction-following evidence.

**Repository** — Two experimental submissions, comparisons and training instructions.

[Study log](https://github.com/openai/parameter-golf/blob/main/records/track_non_record_16mb/2026-03-29_HNet_ByteVsSubword_Study/README.md) · [DariusFeher/parameter-golf-byte-hnet](https://github.com/DariusFeher/parameter-golf-byte-hnet)

<a id="r080"></a>

### R080 · Byte Latent Transformer

2024 · Quality at fixed compute · Matched

Spend more compute on unpredictable bytes by putting boundaries where next-byte uncertainty rises.

With matched training FLOPs at 8B, entropy patches averaged 61.1 versus 60.0 for the Llama 3 tokenizer. Cheaper space patches scored 58.0.

**Limit** — The strongest result used a changed entropy threshold during evaluation that increased inference work.

**Repository** — Training and data pipeline, entropy model and example configurations.

[Study](https://arxiv.org/pdf/2412.09871) · [facebookresearch/blt](https://github.com/facebookresearch/blt)

<a id="r081"></a>

### R081 · SpaceByte

2024 · Quality at fixed compute · Matched

Run larger Transformer blocks after selected boundary bytes such as spaces, keeping cheaper layers at byte resolution.

Roughly matched tokenized Transformer modeling quality with training and inference compute held fixed, outperforming other byte baselines in the paper.

**Limit** — Boundary heuristics favor languages with spaces. Comparable compute does not guarantee comparable latency.

**Repository** — Training, sampling, baselines and paper reproduction instructions.

[Study](https://arxiv.org/abs/2404.14408) · [kjslag/spacebyte](https://github.com/kjslag/spacebyte)

<a id="r082"></a>

### R082 · Bolmo

2025 · Adaptation cost · Mixed

Fit a byte encoder and decoder around a pretrained language model, then adapt the whole network.

Byte conversion took less than 1% of a typical pretraining token budget. Bolmo 7B approached the source Olmo 3 7B on evaluations.

**Limit** — This is the additional cost of converting existing weights. The original model still required pretraining.

**Repository** — Training code, data pipeline and checkpoints derived from Olmo, Qwen and Llama.

[Study](https://arxiv.org/abs/2512.15586) · [allenai/bolmo-core](https://github.com/allenai/bolmo-core)

<a id="r083"></a>

### R083 · Proxy compression

2026 · Quality at fixed compute · Matched

Mix raw bytes with compressed versions of code in pretraining. Use raw bytes alone at inference.

At 14B and 100B training symbols, tokenizer-based proxy training scored 30.5 on HumanEval+ versus 24.4 for raw bytes and 29.3 for ordinary tokens.

**Limit** — Tests focus on code. Gains reverse at 0.5B. A fixed symbol count allows different amounts of source text.

**Repository** — Lingua-based pretraining scripts for gzip, neural and tokenizer compression.

[Study](https://arxiv.org/pdf/2602.04289) · [LZhengisme/proxy-compression](https://github.com/LZhengisme/proxy-compression)

<a id="r084"></a>

### R084 · Scratchpad Patching

2026 · Inference compute · Early

Temporarily refresh context inside byte patches when upcoming bytes are hard to predict.

With 16-byte patches, 2.9× lower evaluation FLOPs per byte than raw bytes and 54.2 versus 54.1 average accuracy across eight tasks.

**Limit** — The ordinary tokenizer baseline was stronger at 55.9 and used 4.1× less compute than raw bytes.

[Study](https://arxiv.org/pdf/2605.09630)

<a id="r085"></a>

### R085 · Shorter Sequences, Faster Models

2026 · Training throughput · Early

Use a learned projection to combine token representations before the Transformer, including during generation.

At 537M and 2× compression, WikiText perplexity rose 0.3% relative. Training throughput rose 1.11× at 8K and 1.50× at 64K versus uncompressed.

**Limit** — Quality tested through 537M. The 7B throughput experiment used randomly initialized weights.

[Study](https://arxiv.org/html/2612.02368v1)

<a id="r086"></a>

### R086 · Dynamic multi-byte prediction

2026 · Decoding throughput · Early

Predict variable groups of future bytes in parallel with a mask tied to learned chunk boundaries.

The authors report a better throughput and quality trade-off across generation tasks. The repository includes flat-byte and hierarchical controls for isolating the gain.

**Limit** — Parallel generation can change outputs. Measure quality and bytes per second together.

**Repository** — Pretraining, supervised tuning, evaluation scripts and baseline configurations.

[Study](https://arxiv.org/abs/2608.15454) · [skai-research/lca-multibyte](https://github.com/skai-research/lca-multibyte)

<a id="r087"></a>

### R087 · Multi-token prediction with circuits

2026 · Decoding throughput · Early

Predict correlated future bytes with a small probabilistic circuit and have the base model verify the draft.

Speculative mode accelerates EvaByte and a byte-adapted Llama 3.2 3B compared with independent multi-byte prediction while preserving verifier quality.

**Limit** — Guarantee depends on verification. The baseline uses byte models. Optimized subword serving remains untested.

**Repository** — Circuit heads, checkpoint links, training examples and speculative decoding modes.

[Study](https://proceedings.mlr.press/v306/grivas26a.html) · [april-tools/mtpc](https://github.com/april-tools/mtpc/blob/main/README.md)

<a id="r088"></a>

### R088 · zip2zip

2025 · Decoding throughput · Mixed

Turn recurring spans in each sequence into temporary vocabulary entries with learned embeddings.

Phi-3.5 4B on H100 with 512 input and 256 output tokens decoded at 79.8 versus 54.4 tokens per second.

**Limit** — GSM8K fell from 82% to 15%. Ordinary continued pretraining also hurt accuracy, scoring 40%. Throughput depends on the token unit.

**Repository** — Adaptive tokenizer, models, checkpoint links and evaluation harness support.

[Study](https://arxiv.org/pdf/2506.01084) · [epfl-dlab/zip2zip](https://github.com/epfl-dlab/zip2zip)

<a id="r089"></a>

### R089 · Universal Byte-Level Encoding

2026 · Input tokens · Matched

Route characters between UTF-8 and UTF-16 representations before applying byte-pair encoding.

With 101 training languages and 32K vocabulary, 189 of 204 languages used fewer tokens than byte BPE. A fixed budget fit 53% more Santali text.

**Limit** — English gained only 0.3% text capacity in the same comparison. Script and vocabulary mix drive the benefit.

**Repository** — Tokenizer implementation, multilingual evaluation and reproduction materials.

[Study](https://samsung.github.io/UBE/) · [Samsung/UBE](https://github.com/Samsung/UBE)

<a id="r090"></a>

### R090 · FLEXITOKENS

2025 · Tokenization quality · Early

Remove the fixed compression target so a learned byte boundary predictor adapts to new languages or domains.

Reported up to 10% downstream improvement over subword and other learned tokenizers, with less fragmentation after adaptation.

**Limit** — Reduced fragmentation does not establish a general reduction in training compute or generation steps.

**Repository** — Multilingual training configurations, scripts and experimental results.

[Study](https://aclanthology.org/2026.findings-acl.848/) · [owos/flexitokens](https://github.com/owos/flexitokens)

<a id="r091"></a>

### R091 · Reinforcement learning for token boundaries

2026 · Tokenization quality · Early

Learn discrete segmentation with discounted reinforcement learning to reduce noisy gradient estimates.

At about 100M parameters, learned boundaries outperformed earlier straight-through estimators in the paper’s tokenization experiments.

**Limit** — Small-scale comparison of training methods. Larger-model speed and accuracy remain unestablished.

**Repository** — Research framework with H-Net and dynamic token pooling comparisons.

[Study](https://proceedings.mlr.press/v306/dauncey26a.html) · [SamD770/bitter-lesson-tokenization](https://github.com/SamD770/bitter-lesson-tokenization)

<a id="r092"></a>

### R092 · PathPiece

2024 · Tokenization quality · Audit

Construct the shortest possible segmentation for a fixed vocabulary and test whether it improves downstream results.

Across 64 language models from 350M to 2.4B, minimum token count alone did not reliably predict better downstream quality.

**Limit** — Results concern fixed vocabularies and tokenization choices. Adaptive neural compression may behave differently.

**Repository** — Trained models, vocabularies and token counts. Full Git LFS checkout takes about 115 GB.

[Study](https://aclanthology.org/2024.emnlp-main.40/) · [kensho-technologies/timtc_vocabs_models](https://github.com/kensho-technologies/timtc_vocabs_models)

<a id="r093"></a>

### R093 · PISCO

2025 · Input tokens · Mixed

Distill retrieved documents into a short sequence of embeddings that a trained generator can read.

At 16× document compression, the paper reports 0–3% accuracy loss relative to full documents across retrieval-based question-answering tasks.

**Limit** — Needs an adapted reader. Include compression cost for fresh documents. Current repository uses a different training recipe.

**Repository** — Rewritten PISCO and OSCAR training code with a connector that changes pretraining requirements.

[Study](https://arxiv.org/abs/2501.16075) · [naver/pisco](https://github.com/naver/pisco)

<a id="r094"></a>

### R094 · LLMLingua-2

2024 · End-to-end latency · Mixed

Use a small bidirectional classifier to remove low-value prompt tokens before a larger model reads them.

MeetingBank on a V100 went from 14.9 seconds uncompressed to 7.5 at 3× compression and 5.2 at 5×, including compression.

**Limit** — Lossy selection can discard exact details. Latencies are for the evaluated meeting workload.

**Repository** — Package, checkpoint links and examples for meetings, code and retrieval.

[Study](https://arxiv.org/pdf/2403.12968) · [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)

<a id="depth"></a>

## Depth & weight sharing

<a id="r095"></a>

### R095 · Mixture-of-Recursions

2025 · Decoding throughput · Mixed

Route each token through a shared stack only as often as needed. Keep attention caches for tokens that remain active.

At matched training FLOPs, 0.67B non-embedding parameters averaged 40.97 vs 40.54 for 1.61B dense across six tasks. A separate 360M-scale test reached 2.06× decoding throughput.

**Limit** — The speed test enlarged batches and excluded cache updates. Its fastest variant lost some quality. The 0.67B model consumed more training tokens.

**Repository** — Llama-based routers, pretraining scripts and evaluation instructions.

[Study](https://arxiv.org/abs/2507.10524) · [raymin0223/mixture_of_recursions](https://github.com/raymin0223/mixture_of_recursions)

<a id="r096"></a>

### R096 · Attractor Models

2026 · Training tokens · Early

A small recurrent module repeatedly refines a hidden representation until it stabilizes. Training approximates the gradient at that point.

A 770M model trained on roughly half the tokens of a 1.3B Transformer scored 26.83 vs 25.45 on CORE and 15.42 vs 15.90 on CORE-Extended.

**Limit** — Validation perplexity also trailed slightly. The reported 25–31% compute savings use another looped model as the baseline.

**Repository** — Language-model training scripts, pretrained model links and separate puzzle experiments.

[Study](https://arxiv.org/abs/2605.12466) · [jacobfa/Attractor](https://github.com/jacobfa/Attractor)

<a id="r097"></a>

### R097 · Parcae

2026 · Parameter efficiency · Mixed

Control how strongly each pass mixes in the input, stabilizing repeated use of a shared layer block.

At 1.3B parameters, Parcae gained 2.99 CORE points and 1.18 CORE-Extended points over a Transformer with the same parameter and token budgets.

**Limit** — Repeated passes spend extra computation. Gains diminish as the loop count rises.

**Repository** — Model package, pretrained weights, training code and BeNice! cache-sharing methods.

[Study](https://arxiv.org/abs/2604.12946) · [sandyresearch/parcae](https://github.com/sandyresearch/parcae)

<a id="r098"></a>

### R098 · SMELT

2026 · Training compute · Matched

Repeat the middle half of a sparse expert model twice. Adjust the architecture to hold per-token compute, weights and attention cache roughly constant.

Scaling fits across four sizes up to 54B non-embedding weights estimate 6.8–18% lower training FLOPs at equal loss versus an unlooped model.

**Limit** — The saving comes from a fitted scaling law. Actual training time depends on how quickly the hardware executes repeated layers.

[Study](https://arxiv.org/abs/2609.01343)

<a id="r099"></a>

### R099 · Scaling Laws for Looped Mixture of Experts

2026 · Training tokens · Matched

Combine sparse routing with repeated layers, then tune the number of passes separately at inference.

With equal training FLOPs, 1.3B LoopMoE trained on 3T tokens vs 2.9B MoE on 6T. Four passes scored 31.5 vs 29.8 on BBH.

**Limit** — Four passes cost 1.5× as much at inference. GSM8K scored 41.5 vs 42.9 and the 14-task average fell to 46.7 vs 50.2.

[Study](https://arxiv.org/abs/2609.40316)

<a id="r100"></a>

### R100 · LOOM

2026 · Training compute · Matched

Give each loop its own router, scale residual updates and reintroduce the input so later passes select different experts.

At approximately equal training FLOPs, five loops at 700M reduced perplexity from 18.36 to 16.54. Seven-task zero-shot accuracy rose from 38.84% to 39.53%.

**Limit** — The larger nine-loop gains at 1.7B used extra compute. Better perplexity brought a modest average accuracy gain in the controlled test.

**Repository** — Data packing, distributed pretraining, checkpoint export and seven-task evaluation scripts.

[Study](https://arxiv.org/abs/2610.01153) · [hed-ucas/LOOM](https://github.com/hed-ucas/LOOM)

<a id="r101"></a>

### R101 · Huginn-style MoE · xLLM-Loop

2026 · Weight memory · Matched

Repeat a middle block between separate input and output layers. Let the router choose different experts each pass.

At matched training and inference FLOPs, an 8B model scored 83.62 vs 80.82 on GSM8K and tied the 32B feedforward model at 53.40 on MATH500.

**Limit** — The 32B model led on seven of ten tasks. The 75% saving applies to stored weights. Both models performed similar work per token.

**Repository** — Training recipes, evaluation guides and links to 49 checkpoints across two studies.

[Study](https://arxiv.org/abs/2610.23036) · [ifm-ai/xllm-loop](https://github.com/ifm-ai/xllm-loop)

<a id="r102"></a>

### R102 · MixerLoop

2026 · Inference compute · Early

Repeat the Gated DeltaNet layers that mix information across tokens. Run each dense feedforward network only once.

At 110M parameters, repeating mixers alone saved 45.9% of recurrent projection FLOPs while preserving 41.5% of the CORE improvement from repeating entire blocks.

**Limit** — A component-level saving. Most of the accuracy gain disappeared at 110M, despite stronger results at 15M.

**Repository** — Paper and authors’ model card link to this implementation. Direct repository access was unavailable.

[Study](https://arxiv.org/abs/2608.18230) · [ruhai-lin/MixerLoop](https://github.com/ruhai-lin/MixerLoop)

<a id="r103"></a>

### R103 · CHASE

2026 · Prompt processing · Early

Train a looped Mamba model to tolerate missing state updates when tokens exit early.

At 140M, skipping reduced average passes from 4 to 2.15, scoring 38.82 vs 38.86 for full-compute exit selection. Batch-64 prefill reached 1.73× on RTX 5090.

**Limit** — At batch one, the same threshold delivered 0.96× prefill speed. Perplexity rose from 15.54 to 16.45.

[Study](https://arxiv.org/abs/2607.10110)

<a id="r104"></a>

### R104 · Adaptive-Depth Is a Finishing Stage

2026 · Training time · Matched

Train with four passes for the first 80% of updates. Only then sample different depths for flexible inference.

In the 1B-class study, training took 38.5% less time than varying depth from the start. Final negative log-likelihood rose from 2.50349 to 2.52264.

**Limit** — The larger model had 864.5M parameters and trained on 10.49B tokens. Downstream tests covered only HellaSwag, PIQA and ARC-Easy.

[Study](https://arxiv.org/abs/2610.14252)

<a id="r105"></a>

### R105 · Late Entry · Wake verification

2026 · Decoding throughput · Matched

New tokens start in the last loops. Earlier tokens finish their skipped passes in parallel and verify the proposed output.

Ouro-2.6B on GSM8K reached 5.20× sequential decoding throughput on one H100. Full-depth block decoding already achieved 4.13×. Both block methods scored 86.7%.

**Limit** — Late entry added 26% over full-depth blocks. Requires adapted looped models and a specialized decoder. Results concern greedy decoding.

**Repository** — Wake verification decoder, reproduction instructions and checkpoint links.

[Study](https://arxiv.org/abs/2611.24576) · [Xalp/LateComer](https://github.com/Xalp/LateComer)

<a id="r106"></a>

### R106 · Hybrid Latent Attention for Looped Language Models

2026 · Decode latency · Matched

Keep exact attention keys and values for recent tokens. Store older context in a compressed representation shared across loops.

Ouro-1.4B at 16K context cut single-sequence decoding from 49.3 to 25.1 ms per token on one A100. MATH500 scored 74.1 vs 75.9.

**Limit** — At 1K, single-sequence decoding was 26% slower. Peak throughput reflects larger batches. The model needs training for the new attention layers.

[Study](https://arxiv.org/abs/2610.07940)

<a id="r107"></a>

### R107 · River-LLM

2026 · Decoding throughput · Mixed

Route easier tokens through a lighter, quantized path that still writes attention cache entries needed by later tokens.

On an A40, Ministral 3 8B generated 61.8 vs 34.9 tokens/s on GSM8K, scoring 84.3% vs 84.5% for the original model.

**Limit** — HumanEval fell to 26.2% from 29.3%. Full quantization was faster on GSM8K at 65.0 tokens/s and scored 84.1%.

[Study](https://arxiv.org/abs/2604.18396)

<a id="r108"></a>

### R108 · Do Loops Count as Reasoning Steps?

2026 · Reasoning tokens · Audit

Vary both internal passes and written reasoning length. Count total operations for each question.

Inkling-V with three loops vs one used 173 vs 260 reasoning tokens on average, answering 119 vs 120 of 128 GSM8K questions correctly.

**Limit** — Cheaper one-loop settings matched or beat nine of ten multi-loop configurations. This comparison uses a small math sample.

[Study](https://arxiv.org/abs/2612.25599)

<a id="r109"></a>

### R109 · Depth Without Composition

2026 · Reasoning quality · Audit

Test whether repeatedly applying the same layers helps combine two known facts without writing intermediate steps.

Across 52,827 factual queries, extra loops improved single-fact accuracy in Ouro and Huginn. Combining known facts remained no better than in dense baselines.

**Limit** — The study targets implicit two-hop recall. It leaves open whether explicit intermediate steps or new training methods improve composition.

[Study](https://arxiv.org/abs/2612.17704)

<a id="r110"></a>

### R110 · Mixture-of-Depths

2024 · Decode speed · Matched

Limit the number of tokens each layer processes. Learn which tokens to route while keeping tensor shapes fixed.

The study matched baseline performance at comparable training time and compute, with sampling steps reported over 50% faster in some configurations.

**Limit** — Top-k routing over a training sequence and causal single-token decoding need different treatment. Recheck real serving latency.

**Repository** — Independent PyTorch implementation of the layer and routing idea.

[Study](https://arxiv.org/abs/2404.02258) · [kyegomez/Mixture-of-Depths](https://github.com/kyegomez/Mixture-of-Depths)

<a id="reasoning"></a>

## Reasoning length

<a id="r009"></a>

### R009 · S-GRPO

2025 · Generated tokens · Matched

Tests several stopping points along each solution and gives greater rewards for early correct answers.

DeepSeek-R1-Distill-Qwen-7B averaged 3,556 generated tokens and 76.10% accuracy versus ordinary GRPO at 9,248 and 76.00% across five benchmarks.

**Limit** — Four tests cover math. MATH-500 accuracy fell from 93.6% to 92.4%. This method requires post-training.

[Study](https://papers.neurips.cc/paper_files/paper/2025/file/44f09d1973a88529b40029e6c3693ded-Paper-Conference.pdf)

<a id="r011"></a>

### R011 · Q-Latent

2026 · Latency · Audit

Checks whether learned reasoning vectors vary across questions. When they become constant, inserts them as a prefix in a single pass.

Quantized CODI on Llama-3.2-1B scored 41.56 versus 41.94 for continuous CODI. Replacing the collapsed sequence with a prefix preserved quantized accuracy at 67% of rollout time.

**Limit** — Only six latent slots and backbones up to 3B. Check that the vectors are constant first.

[Study](https://arxiv.org/abs/2612.26220)

<a id="r020"></a>

### R020 · CRISP

2026 · Generated tokens · Mixed

Trains the model on its own predictions under instructions to be concise. A second version varies brevity by difficulty.

CRISP v1 on Qwen3-8B maintained MATH-500 accuracy at 95.7% with 56.9% fewer tokens than the original model.

**Limit** — AIME 2025 accuracy fell from 70.4% to 58.8% with a 28.4% token reduction. Harder problems expose the trade-off.

**Repository** — Training code and links to model variants and prompts.

[Study](https://arxiv.org/pdf/2603.05433) · [HJSang/CRISP_Reasoning_Compression](https://github.com/HJSang/CRISP_Reasoning_Compression)

<a id="r111"></a>

### R111 · Latent-GRPO

2026 · Reasoning length · Mixed

Trains a model to feed mixtures of likely token embeddings into its next reasoning step, using rewards for correct answers.

Qwen2.5-Math-7B averaged 1,649 reasoning positions versus 5,466 with explicit GRPO. Mean pass@1 rose from 37.45% to 41.72% across four tests.

**Limit** — GPQA fell from 38.25% to 36.68%. Latent steps have different costs and the study gives no matching latency measurement.

**Repository** — Training scripts, preprocessing, SGLang evaluation and checkpoint links.

[Study](https://aclanthology.org/2026.emnlp-main.2345.pdf) · [DJC-GO-SOLO/Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO)

<a id="r112"></a>

### R112 · LaTER

2026 · Reasoning length · Matched

Explores candidate solutions in hidden states, then switches to written reasoning to verify and answer.

Qwen3-14B on GPQA improved from 61.1% to 63.1% and used 3,885 positions versus 5,885 with explicit fine-tuning on the same data.

**Limit** — Counts include latent steps. The version without training lost two GPQA points versus standard prompting.

**Repository** — Training, evaluation, dataset and 14B checkpoint links.

[Study](https://arxiv.org/pdf/2605.07315) · [TioeAre/LaTER](https://github.com/TioeAre/LaTER)

<a id="r113"></a>

### R113 · ThoughtFold

2026 · Generated tokens · Early

Removes reasoning segments, checks whether the model still solves the problem, then trains it to prefer shorter successful solutions.

The authors report about 56% lower token usage for DeepSeek-R1-Distill-Qwen-7B after training, using preferences learned from shortened solutions.

**Limit** — Finding removable steps requires extra training runs. The headline reduction does not establish a matching latency improvement.

**Repository** — Preference trainer, search for removable sentences and launch instructions.

[Study](https://proceedings.mlr.press/v306/liu26dp.html) · [ziyanliux/ThoughtFold](https://github.com/ziyanliux/ThoughtFold)

<a id="r114"></a>

### R114 · ReBalance

2026 · Generated tokens · Matched

Adjusts a model’s hidden states as its confidence changes, encouraging more reasoning when needed and less when it repeats itself.

On MATH-500, QwQ-32B used 3,662 tokens versus 4,535 originally. Accuracy rose from 94.8% to 95.2%.

**Limit** — Requires internal model access and calibration for each backbone. The measured savings vary across tasks.

**Repository** — Steering vectors and inference scripts for math and coding benchmarks.

[Study](https://arxiv.org/abs/2603.12372) · [yu-lin-li/ReBalance](https://github.com/yu-lin-li/ReBalance)

<a id="r115"></a>

### R115 · LC-R1

2025 · Generated tokens · Mixed

Uses a separate model during training to identify useful reasoning and rewards the main model for avoiding unnecessary steps.

DeepSeek-R1-Distill-Qwen-1.5B averaged 51.86% fewer tokens across seven tests than its base model, with a 2.14% relative decrease in benchmark scores.

**Limit** — The average combines different metrics, including LiveCodeBench pass@10. At 7B, the average length reduction was 46.32%.

**Repository** — Training scripts for 1.5B and 7B models, with data and model links.

[Study](https://arxiv.org/pdf/2506.14755) · [zxiangx/LC-R1](https://github.com/zxiangx/LC-R1)

<a id="r116"></a>

### R116 · CODI

2025 · Latency · Mixed

Distills the hidden states of a written solution into six continuous reasoning steps using the same model as teacher and student.

GPT-2 on GSM8K with compact training solutions took 49 ms versus 128 ms per problem for explicit reasoning. Accuracy was 43.7% versus 43.8%.

**Limit** — Measured at batch one on an A100. Llama 1B accuracy in the same comparison fell from 53.6% to 47.8%.

**Repository** — Training, testing and latent probe scripts for GPT-2 and Llama 1B.

[Study](https://arxiv.org/pdf/2502.21074) · [zhenyi4/codi](https://github.com/zhenyi4/codi)

<a id="r117"></a>

### R117 · Coconut

2024 · Reasoning length · Mixed

Gradually replaces written reasoning steps with hidden states that become inputs to the next model pass.

On synthetic ProsQA, Coconut reached 97.0% at 14.2 positions versus 77.5% at 49.4 for explicit reasoning.

**Limit** — GSM8K fell from 42.9% to 34.1%. A simpler implicit baseline reached 98.2% on ProsQA in 8.2 positions.

**Repository** — Official training code, data preparation and reproduction instructions.

[Study](https://arxiv.org/pdf/2412.06769) · [facebookresearch/coconut](https://github.com/facebookresearch/coconut)

<a id="r118"></a>

### R118 · SIM-CoT

2025 · Reasoning length · Early

Supervises each hidden reasoning state by training a decoder to reconstruct the corresponding written step. The decoder is removed for inference.

GPT-2 with Coconut and SIM-CoT on GSM8K-Aug reached 44.8% at 12.2 tokens versus 42.7% at 27.6 for explicit fine-tuning.

**Limit** — Larger backbones still trailed explicit fine-tuning on the training domain. The speed estimate comes from token counts.

**Repository** — Coconut and CODI implementations, configurations and model links.

[Study](https://arxiv.org/pdf/2509.20317) · [InternLM/SIM-CoT](https://github.com/InternLM/SIM-CoT)

<a id="r119"></a>

### R119 · CoLaR

2025 · Reasoning length · Mixed

Learns to predict compressed embeddings of several reasoning tokens at once and lets users request a compression factor.

On four arithmetic datasets, Llama-3.2-1B-Instruct with CoLaR-2 averaged 10.0 reasoning positions and 48.8% accuracy versus 21.4 and 53.6% for written reasoning.

**Limit** — At compression factor five, average accuracy dropped further to 41.7%.

**Repository** — Experiment runner, model code and checkpoint links.

[Study](https://arxiv.org/pdf/2505.16552) · [xiaomi-research/colar](https://github.com/xiaomi-research/colar)

<a id="r120"></a>

### R120 · Soft Thinking

2025 · Reasoning length · Mixed

Feeds back a weighted average of likely token embeddings and stops reasoning when uncertainty stays low.

DeepSeek-R1-Distill-Qwen-32B averaged 3,875 positions versus 4,995 with ordinary sampling across four tests. Mean pass@1 rose from 81.32% to 83.03%.

**Limit** — Length counts only correct answers. Follow-up research found lower accuracy with other decoding settings.

**Repository** — Modified SGLang, demonstrations, math and code evaluation scripts.

[Study](https://arxiv.org/pdf/2505.15778) · [UCSB-AI/Soft-Thinking](https://github.com/UCSB-AI/Soft-Thinking)

<a id="r121"></a>

### R121 · LLMs Are Single-Threaded Reasoners

2026 · Accuracy · Audit

Tests whether feeding back a mixture of tokens preserves parallel reasoning paths and experiments with adding noise to the mixture.

On DeepSeek-R1-Distill-Qwen-32B, vanilla Soft Thinking averaged 71.50 across eight tests versus 78.50 for sampled text. The most likely token dominated subsequent choices.

**Limit** — This tests one implementation and decoding setup. Adding randomness improved the results.

**Repository** — Research fork supporting Dirichlet and Gumbel-Softmax noise.

[Study](https://proceedings.iclr.cc/paper_files/paper/2026/file/0895de150660b6c2aef9b0f098cb1dcd-Paper-Conference.pdf) · [WJMacro/Randomized-Soft-Thinking](https://github.com/WJMacro/Randomized-Soft-Thinking)

<a id="r122"></a>

### R122 · When Continuous Latent Reasoning Fails

2026 · Latency · Audit

Compares ways to train continuous reasoning states and checks whether models use them by substituting uninformative pause tokens.

On synthetic four-step arithmetic, supervising every latent yielded 99% accuracy and up to 3.2× speedup over written reasoning. Without supervision, compression performed like pause tokens.

**Limit** — Small controlled study using 124M-parameter GPT-2. Harder six-step problems exposed larger failures in recurrent variants.

[Study](https://arxiv.org/abs/2612.06444)

<a id="transfer"></a>

## Pruning & distillation

<a id="r006"></a>

### R006 · Puzzle

2024 · Throughput · Mixed

Distills alternative versions of each block, selects a combination that fits the target GPU and trains the assembled model to imitate the original.

Nemotron-51B averaged 98.4% of Llama-3.1-70B-Instruct’s benchmark scores. Single-H100 chat throughput rose from 2,645 to 5,478 tokens/s with 128-token inputs and outputs.

**Limit** — Both ran in FP8 with separately optimized batches. MMLU fell from 81.66 to 80.20. Throughput measures aggregate service capacity.

**Repository** — Architecture search demo using precomputed block measurements. Excludes block training and final distillation.

[Study](https://arxiv.org/pdf/2411.19146) · [NVlabs/puzzle](https://github.com/NVlabs/puzzle)

<a id="r016"></a>

### R016 · Qwen3 on-policy distillation

2025 · Post-training compute · Matched

The smaller model writes its own responses. A larger Qwen3 teacher supplies target probabilities for each next token.

From the same 8B checkpoint, distillation beat reinforcement learning on AIME 2024, 74.4% versus 67.6%, using 1,800 versus 17,920 GPU-hours.

**Limit** — Only the additional math and coding training stage is counted. Final 8B and 32B models scored 76.0% and 81.4% on AIME 2024.

**Repository** — Model links, documentation and inference examples. The specific training experiment is described in the report.

[Study](https://arxiv.org/pdf/2505.09388) · [QwenLM/Qwen3](https://github.com/QwenLM/Qwen3)

<a id="r123"></a>

### R123 · Minitron

2024 · Training tokens · Mixed

Prunes attention heads, hidden dimensions and feedforward units, then trains the smaller network to reproduce the larger model’s predictions.

Minitron 8.3B used 94B additional tokens. It scored 63.8 versus 66.6 on MMLU and 51.3 versus 48.5 on GSM8K against its 15.6B Nemotron-4 parent.

**Limit** — The parent used 8T tokens. The authors estimate a 1.8× compute saving for the full three-model family.

**Repository** — Official checkpoint index, model cards and pruning documentation.

[Study](https://arxiv.org/pdf/2407.14679) · [NVlabs/Minitron](https://github.com/NVlabs/Minitron)

<a id="r124"></a>

### R124 · Llama 3.1 Minitron

2024 · Throughput · Mixed

Compares removing entire layers with narrowing every layer, followed by teacher-guided training at the same parameter count.

On one H100, 4.5B depth and width variants averaged 2.7× and 1.8× Llama 3.1 8B throughput. MMLU was 58.7 and 60.5 versus 65.3.

**Limit** — FP8 batches rose from 32 to 64. GSM8K scored 16.8 for depth, 41.2 for width and 48.6 for the parent.

**Repository** — NVIDIA pruning APIs, Minitron examples and links to current tutorials.

[Study](https://arxiv.org/pdf/2408.11796) · [NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/pruning/README.md)

<a id="r125"></a>

### R125 · DeepSeek-R1-Distill-Qwen-14B

2025 · Model size · Mixed

Fine-tunes a smaller Qwen2.5 model on examples curated using DeepSeek-R1.

The 14B student scored 93.9% versus 97.3% on MATH-500 and 69.7% versus 79.8% on AIME 2024 against DeepSeek-R1.

**Limit** — GPQA Diamond fell from 71.5% to 59.1%. The 671B teacher activates 37B parameters per token, so total size overstates the compute ratio.

**Repository** — Official checkpoints, benchmark tables and serving examples.

[Study](https://arxiv.org/pdf/2501.12948) · [deepseek-ai/DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1)

<a id="r126"></a>

### R126 · TRSP

2026 · Prefill latency · Mixed

Learns which layers to remove, then gradually reduces their influence so other layers can take over before pruning.

Removing 25% of OPT-13B cut 2,048-token prompt processing from 386.5 to 286.3 ms on an A100. Average accuracy fell from 61.79% to 60.84%.

**Limit** — At the same pruning ratio, Llama 2 13B fell from 71.76% to 65.11%. Response generation and prompt latency are measured separately.

**Repository** — Layer selection, regularization, pruning and evaluation instructions.

[Study](https://aclanthology.org/2026.acl-long.136.pdf) · [fmk345/TRSP](https://github.com/fmk345/TRSP)

<a id="r127"></a>

### R127 · IrekoGPT

2026 · Model width · Early

Keeps nested model widths in a single checkpoint. Calibrates several widths together and adjusts downstream weights to compensate for removed dimensions.

One checkpoint supports several widths. The authors report better WikiText-2 perplexity than simple principal-component slicing on Llama and Qwen, especially at high compression.

**Limit** — Preliminary perplexity experiments offer no evidence of matched reasoning or chat quality. The complete checkpoint must still be stored.

**Repository** — Calibration code, activation comparisons and perplexity tests at multiple widths.

[Study](https://arxiv.org/abs/2610.00426) · [aimagelab/IrekoGPT](https://github.com/aimagelab/IrekoGPT)

<a id="r128"></a>

### R128 · SliceGPT

2024 · Model size · Mixed

Rotates hidden states to concentrate information in fewer dimensions, then deletes rows and columns to produce smaller dense matrices.

After 30% slicing and recovery training on Alpaca, Llama 2 70B became a 51.6B model scoring 74.3% average accuracy versus 76.6% originally.

**Limit** — Results depend on recovery data. Phi-2 at 25% slicing scored 65.2% versus 72.2% originally.

**Repository** — Slicing implementation, model adapters and evaluation examples.

[Study](https://arxiv.org/pdf/2401.15024) · [microsoft/TransformerCompression](https://github.com/microsoft/TransformerCompression)

<a id="r129"></a>

### R129 · ShortGPT

2024 · Model size · Mixed

Measures how much each layer changes its input and removes layers with the smallest effects.

Removing 10 of 40 Llama 2 13B layers cut parameters by 24.6%. MMLU slipped from 55.00 to 54.69, but the overall average fell from 55.14 to 50.53.

**Limit** — One benchmark can hide failures. BoolQ fell from 82.39 to 62.48 in the same model.

**Repository** — Layer ranking, model pruning, example layer lists and generation tests.

[Study](https://arxiv.org/pdf/2403.03853) · [icip-cas/ShortGPT](https://github.com/icip-cas/ShortGPT)

<a id="r130"></a>

### R130 · GRASPrune

2026 · Model size · Mixed

Learns which feedforward channels and attention groups to keep under a global parameter budget, then exports a smaller dense checkpoint.

Llama 2 7B retained 50% of parameters. Mean zero-shot accuracy fell from 68.96% to 46.54% across five tasks. WikiText-2 perplexity rose from 5.49 to 12.18.

**Limit** — A useful test of aggressive pruning with little calibration data. The remaining quality gap is large.

**Repository** — Pruning and dense checkpoint export for Llama and Qwen models.

[Study](https://arxiv.org/pdf/2604.19398) · [ZiY-Wang/GRASPrune](https://github.com/ZiY-Wang/GRASPrune)

<a id="r131"></a>

### R131 · Sheared LLaMA

2023 · Training tokens · Mixed

Prunes a pretrained network to a chosen smaller shape and adjusts the mix of training data to recover weak areas.

Sheared-LLaMA-2.7B averaged 56.7 versus 64.6 for Llama 2 7B and 55.7 for OpenLLaMA-3B-v2, using 50B additional tokens.

**Limit** — The 7B model already consumed 2T tokens. The paper’s 3% compute comparison uses the independently trained 3B model as baseline.

**Repository** — Structured pruning, continued training, dynamic data loading and model links.

[Study](https://arxiv.org/pdf/2310.06694) · [princeton-nlp/LLM-Shearing](https://github.com/princeton-nlp/LLM-Shearing)

<a id="r132"></a>

### R132 · Small LLMs — Pruning vs. Training from Scratch

2026 · Training tokens · Audit

Compares pruning a pretrained 8B model against training the smaller architecture from scratch, with separate accounting for initial pretraining.

Pruned models won with equal additional tokens. When the initial 200B tokens were counted, scratch training could match or beat coarse structural pruning.

**Limit** — Token matching does not equalize compute. Results depend on pruning granularity and whether the larger checkpoint already exists.

**Repository** — Experiment recipes for TPUs with a linked pruning and training library.

[Study](https://arxiv.org/abs/2606.14150) · [zlab-princeton/pruning-vs-scratch](https://github.com/zlab-princeton/pruning-vs-scratch)

<a id="context"></a>

## Prompt & cache efficiency

<a id="r005"></a>

### R005 · FlashPrefill V2

2026 · Time to first token · Matched

Choose attention blocks dynamically while reading the prompt. Correct the approximate result and leave the generation backend unchanged.

Qwen3-30B-A3B at 128K, batch one, BF16 on four H20s reached first token in 4.17 vs 13.78 seconds. RULER averaged 91.76 vs 92.05.

**Limit** — First-token timings used a synthetic retrieval prompt. At 4K the gain was only 1.02×. Breaking prompts into short chunks also reduced gains.

**Repository** — CUDA operator for Hopper GPUs, Triton selection, SGLang integration, correctness tests and benchmarks.

[Study](https://arxiv.org/abs/2608.19758) · [qhfan/FlashPrefillv2](https://github.com/qhfan/FlashPrefillv2)

<a id="r133"></a>

### R133 · FlexPrefill

2025 · Prompt attention · Matched

Choose which previous tokens to read and how many to retain separately for each attention head and prompt.

On Llama-3.1-8B with 128K context, a 0.95 threshold gave 2.43× attention speed and RULER 79.09 vs 78.13 with full attention.

**Limit** — These are attention timings. The faster 0.80 setting reduced the 128K RULER score to 71.39. The reference code targets batch one.

**Repository** — Sparse attention implementation, Transformers integration and timing script for 4K–128K prompts.

[Study](https://arxiv.org/abs/2502.20766) · [ByteDance-Seed/FlexPrefill](https://github.com/ByteDance-Seed/FlexPrefill)

<a id="r134"></a>

### R134 · FastKV

2025 · Prompt processing · Mixed

All tokens pass through early layers. Later layers process selected tokens, with a separate budget for the attention cache used during generation.

Up to 1.82× prompt processing and 2.87× decoding vs full context. Llama-3.1-8B retaining 10% of cache scored 48.47 vs 50.19 on LongBench.

**Limit** — At 10% retention, RULER averaged 75.6 vs 86.0 despite 99.9 vs 99.0 on simple hidden-needle retrieval. The benchmark choice changes the conclusion.

**Repository** — Authors’ implementation and model setup instructions. Updated for ACL Findings 2026.

[Study](https://arxiv.org/abs/2502.01068) · [dongwonjo/FastKV](https://github.com/dongwonjo/FastKV)

<a id="r135"></a>

### R135 · KVzip

2025 · KV cache memory · Mixed

Reconstruct each document once to rank stored attention keys and values. Remove entries unlikely to matter for future questions.

Tests across multiple model families reported a 3–4× smaller cache and roughly half the FlashAttention decoding latency versus full caching.

**Limit** — Context-specific scoring adds roughly two prompt passes of work. Savings depend on reusing compressed documents across many questions.

**Repository** — Scoring, cache eviction, multi-turn generation, memory profiling and full-cache comparisons.

[Study](https://arxiv.org/abs/2505.23416) · [snu-mllab/KVzip](https://github.com/snu-mllab/KVzip)

<a id="r136"></a>

### R136 · Fast KVzip

2026 · End-to-end latency · Matched

Train small gates to estimate which cache entries can be dropped, avoiding document reconstruction while the model processes each prompt.

On roughly 170K-token SCBench-KV, Qwen2.5-7B-1M kept half the cache and took 16.8 vs 22.5 seconds end to end. Accuracy was 71.6 vs 68.2.

**Limit** — At 30% retention, latency fell to 13.1 seconds and accuracy to 65.4. The reported 5× comparison uses original KVzip, which incurs reconstruction overhead.

**Repository** — Pretrained Qwen and Gemma gates, new gate training and separate prefill and reasoning evaluations.

[Study](https://arxiv.org/abs/2601.17668) · [Janghyun1230/FastKVzip](https://github.com/Janghyun1230/FastKVzip)

<a id="r137"></a>

### R137 · KVzap

2026 · KV cache memory · Matched

A small network scores cache entries during prompt processing and generation. A threshold adapts compression to each input.

Qwen3-8B removed 66% of entries on LongBench, scoring 46.49 vs 46.74. On RULER-16K it removed 72%, scoring 92.78 vs 92.99.

**Limit** — Cache size is the measured benefit. The best setting varied by model and preserving recent tokens was essential for code completion.

**Repository** — KVzap and other cache compression implementations, Transformers integration and an evaluation framework.

[Study](https://arxiv.org/abs/2601.07891) · [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress)

<a id="r138"></a>

### R138 · CacheBlend

2024 · Time to first token · Matched

Reuse previously computed document caches in a new order. Recompute the few entries most affected by preceding documents.

Across four datasets, selective recomputation cut time to first token by 2.2–3.3× versus full recomputation, with reported F1 or ROUGE-L losses up to 0.03.

**Limit** — Applies when retrieved text is already cached. Storage, retrieval latency and cross-document dependencies affect the result. Published at EuroSys 2025.

**Repository** — Serving framework linked by the paper, with cache management, examples, tests and integration documentation.

[Study](https://arxiv.org/abs/2405.16444) · [LMCache/LMCache](https://github.com/LMCache/LMCache)

<a id="r139"></a>

### R139 · KVLink

2025 · Time to first token · Mixed

Cache documents independently, correct their positions when combining them, then use trained linking tokens to restore communication between documents.

Llama-3.1-8B on an A100 cut time to first token 96% for ten cached 500-token documents vs re-encoding. Timing included host-to-GPU transfer.

**Limit** — Requires training and precomputed caches. Five-link HotpotQA accuracy was 73.8% vs 78.2% with the fine-tuned model reading the complete input.

**Repository** — Data preparation, link-token implementation, training configurations and evaluation code.

[Study](https://arxiv.org/abs/2502.16002) · [UCSB-NLP-Chang/KVLink](https://github.com/UCSB-NLP-Chang/KVLink)

<a id="r140"></a>

### R140 · UltraQuant

2026 · Serving throughput · Mixed

Store most attention keys and values at four bits. Retain higher precision near the input and output and use specialized AMD kernels.

Replaying coding agent workloads, 2.71× as many MiniMax-M2.5 requests and 4.38× as many Qwen3-235B requests met the latency target as with BF16 caching.

**Limit** — SWE-bench Lite resolutions fell from 62 to 59 and 28 to 24 per 100 tasks respectively. Meeting a service target differs from individual response speed.

[Study](https://aclanthology.org/2026.emnlp-industry.161/)

<a id="r141"></a>

### R141 · KVDiagnosis

2026 · Quality under compression · Audit

Compare every compressed output against the same input with a full cache. Inspect which correct answers fail and how much evidence remains.

Across 59,800 supported Qwen3-8B runs, 12,520 switched from correct to wrong. Of those failures, 63.2% showed low or partial evidence coverage.

**Limit** — Counts combine eight methods and multiple compression levels. Nominal retention levels do not correspond to equal memory use across methods.

**Repository** — Paired outcome records, diagnostic measurements, implementation audit and Python validation package.

[Study](https://arxiv.org/abs/2608.09412) · [ChosenQC/KVDiagnosis](https://github.com/ChosenQC/KVDiagnosis)

<a id="r142"></a>

### R142 · How Query Visibility Changes KV-Cache Compression Rankings

2026 · Quality under compression · Audit

Evaluate the same document both before and after the compressor sees the question, using matched cache budgets and decoding settings.

When the question was hidden, KeyDiff beat the best of three simple baselines in 31 of 36 comparisons. SnapKV trailed a start-plus-recent-window baseline on average.

**Limit** — Three 7–9B models on RULER and LongBench. Distinguish storing a document for future questions from compressing a prompt with the current question available.

[Study](https://arxiv.org/abs/2607.11942)

<a id="decode"></a>

## Parallel generation

<a id="r010"></a>

### R010 · SpecSearch

2026 · Serving throughput · Audit

Selects decoding strategy, draft length and precision for the hardware, workload and available memory.

RTX 5090 DFlash throughput ranged from 3.50× standard decoding under low concurrency to 0.76× under high concurrency with short outputs.

**Limit** — Full calibration averaged 2.01× standard decoding across four GPU types. Calibration consumes extra resources.

[Study](https://arxiv.org/abs/2611.22296)

<a id="r018"></a>

### R018 · DFlash

2026 · Decode throughput · Matched

A small diffusion drafter proposes a token block in one pass. The original model verifies it.

Against standard decoding on one B200 at eight concurrent requests, Qwen3.5-27B reached 3.9× throughput on HumanEval, 3.8× on MATH500 and 2.5× on MT-Bench.

**Limit** — GPT-OSS-120B achieved only 1.7×, 1.6× and 1.3× under the same test. Output length stays unchanged.

**Repository** — Local and server inference, benchmarking, checkpoint links and Apple MLX support.

[Study](https://arxiv.org/abs/2602.06036) · [z-lab/dflash](https://github.com/z-lab/dflash)

<a id="r143"></a>

### R143 · DFlash 2

2026 · Decode throughput · Early

Scores paths through candidate tokens and mixes neighboring draft positions with convolutions.

Qwen3.8-27B achieved 2.7–3.4× standard decoding throughput in SGLang at batch size one.

**Limit** — Developer report. Public training reconstruction is experimental. The comparator is standard decoding. See DFlash for first-generation measurements.

**Repository** — vLLM training design and disclosure of differences from the unpublished objective. Official inference uses z-lab/dflash.

[Study](https://inco.ai/blog/dflash2/) · [vllm-project/speculators](https://github.com/vllm-project/speculators/blob/main/docs/user_guide/algorithms/dflash2.md)

<a id="r144"></a>

### R144 · DMTP

2026 · Serving throughput · Matched

A built-in multi-token prediction head supplies the first draft token and its hidden state. A parallel drafter supplies the rest.

On Qwen models, serving throughput improved 17.10–23.75% over DFlash. Accepted length rose up to 35.64% over DFlash 2 on long contexts.

**Limit** — Requires compatible native prediction weights. The two percentages have different baselines and measure different quantities.

**Repository** — SGLang fork, launchers, checkpoint links and draft verification details.

[Study](https://arxiv.org/pdf/2611.37561) · [Sylvan820/sglang-dmtp](https://github.com/Sylvan820/sglang-dmtp)

<a id="r145"></a>

### R145 · PARD-2

2026 · Decode throughput · Matched

Trains parallel drafters to maximize consecutive accepted tokens. The model can also operate without target features.

With Llama 3.1 8B on an A100, target-dependent PARD-2 averaged 402.54 tokens/s across three tests versus 78.41 for standard generation and 212.86 for EAGLE-3.

**Limit** — Repository benchmark tuned draft length per task. HumanEval reached 6.94× versus 3.25× on MT-Bench.

**Repository** — Training code, inference, weights and vLLM benchmark by model and task.

[Study](https://arxiv.org/abs/2605.08632) · [AMD-AGI/PARD](https://github.com/AMD-AGI/PARD)

<a id="r146"></a>

### R146 · EAGLE-3

2025 · Decode throughput · Matched

Trains a small drafter to predict tokens from several layers of the main model.

Authors report up to 6.5× standard decoding speed and roughly 1.4× EAGLE-2. At batch 64, SGLang throughput improved 1.38×.

**Limit** — Large batch throughput and single-request speedups differ substantially. Each target needs compatible draft weights.

**Repository** — Training data generation, draft head training, pretrained weights, evaluation and demo.

[Study](https://arxiv.org/abs/2503.01840) · [SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE)

<a id="r147"></a>

### R147 · MagicDec

2024 · Long-context decoding · Matched

Limits the draft model’s key/value cache to reduce memory traffic on long sequences.

Up to 2.51× standard decoding speed on Llama 3.1 8B at moderate to long context lengths, testing batch sizes 32–256.

**Limit** — Benefits depend on memory traffic. Multi-GPU benchmarks should be rerun before extrapolating to short chat.

**Repository** — Checkpoint conversion and PG-19 benchmark scripts for multi-GPU inference.

[Study](https://arxiv.org/abs/2408.11049) · [Infini-AI-Lab/MagicDec](https://github.com/Infini-AI-Lab/MagicDec)

<a id="r148"></a>

### R148 · S²-MoE

2026 · Edge inference speed · Mixed

Chooses speculative branches based on expert transfer costs and encourages reuse of experts already loaded.

About 2× mean speedup over standard decoding, up to 5.3×, across four MoE families, seven workloads, Jetson Orin and RTX 4090.

**Limit** — Routing changes outputs. OLMoE four-task mean was 39.61 versus 39.38, but top-token agreement was 89.89%.

**Repository** — llama.cpp fork with SSD offload, CUDA, hardware-specific branches, baselines and profiling examples.

[Study](https://arxiv.org/abs/2608.15018) · [angerybob/S2-MoE](https://github.com/angerybob/S2-MoE)

<a id="r149"></a>

### R149 · Prompt Lookup Decoding

2023 · Decode throughput · Early

Finds a repeated phrase in the prompt and proposes the continuation for verification. Requires no trained drafter.

Mistral-7B-Instruct on one A100 averaged about 2.4× greedy speed on summarization and context QA, with 100 examples each.

**Limit** — Small developer experiment. Gains depend on text reuse and are weaker on open-ended first turns.

**Repository** — Demonstration notebook, Transformers example and author benchmarks.

[apoorvumang/prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding)

<a id="r150"></a>

### R150 · Lookahead Decoding

2024 · Decode latency · Matched

Predicts multiple positions in parallel, collects candidate phrases and verifies them without a separate draft model.

Authors report 1.5–2.3× decoding speedups over sequential generation across datasets on one GPU.

**Limit** — Extra parallel work needs available GPU compute. Recheck against modern inference kernels.

**Repository** — Minimal examples, sampling support and FlashAttention variant.

[Study](https://arxiv.org/abs/2402.02057) · [hao-ai-lab/LookaheadDecoding](https://github.com/hao-ai-lab/LookaheadDecoding)

<a id="r151"></a>

### R151 · Saguaro and an independent port

2026 · Decode throughput · Audit

Anticipates possible verification outcomes and prepares the next drafts before the current verification finishes.

Original implementation averaged 30% above optimized speculative decoding. An independent Apple M4 Pro port reached 3.50 versus 11.25 tokens/s for ordinary Qwen2.5-3B generation.

**Limit** — Different hardware and implementations. The port verifies serially with low acceptance, illustrating how implementation overhead reverses gains.

**Repository** — Independent implementation comparing ordinary, speculative and overlapped drafting with performance notes.

[Study](https://arxiv.org/abs/2603.03251) · [dmondal123/ssd-experiments](https://github.com/dmondal123/ssd-experiments)

<a id="r152"></a>

### R152 · DSpark on MLX

2026 · Local decode speed · Early

Runs the Bonsai drafter on the Apple GPU and verifies against the hybrid recurrent and attention cache.

Ternary-Bonsai-27B on an M5 Pro reached 40.8 versus 30.0 tokens/s over four workloads with identical greedy outputs in the reported runs.

**Limit** — Single developer, one Mac, 250-token generations. Observed acceptance varied from 19% to 77%.

**Repository** — Apple Silicon inference port, reproducibility protocol and workload measurements.

[iggerask/dspark-mlx](https://github.com/iggerask/dspark-mlx)

<a id="r153"></a>

### R153 · Multi-token prediction

2024 · Sample efficiency · Matched

Several heads predict future tokens from a shared model trunk during training. They can support self-speculation at inference.

Meta’s 13B models solved 12% more HumanEval and 17% more MBPP problems than next-token controls. Four-token variants reached up to 3× inference speed.

**Limit** — Coding results are relative gains. Model size matters, and the linked toy implementation is independent.

**Repository** — Small third-party training example inspired by the paper.

[Study](https://arxiv.org/abs/2404.19737) · [ash-neupane/multi-token-pred](https://github.com/ash-neupane/multi-token-pred)

<a id="r154"></a>

### R154 · Multi-token prediction curriculum

2025 · Training quality · Early

Start with next-token prediction, then progressively add more future targets for small models.

Forward curriculum improved next-token task performance and generation quality in the authors’ small-model experiments while retaining self-speculation.

**Limit** — Reference implementation favors experimentation and uses extra memory. Large-model gains remain uncertain.

**Repository** — ACL training scripts for Llama-family models and a blockwise inference example.

[Study](https://aclanthology.org/2025.acl-long.1243/) · [aynetdia/mtp_curriculum](https://github.com/aynetdia/mtp_curriculum)

<a id="r155"></a>

### R155 · Soft-MTP

2026 · Training quality · Matched

Train future-token heads against the model’s own next-token distribution while suppressing noisy gradients.

At all tested sizes from 167M to 1.2B, authors report lower next-token perplexity, better zero-shot accuracy and faster speculative decoding than conventional multi-token prediction.

**Limit** — Small-scale pretraining study. The change requires access to the training loss and a shared output head.

**Repository** — Training objectives, reference implementation and speculation evaluation.

[Study](https://arxiv.org/abs/2610.38331) · [JaydenTeoh/Soft-MTP](https://github.com/JaydenTeoh/Soft-MTP)

<a id="r156"></a>

### R156 · Fast-dLLM v2

2025 · Decode speed · Mixed

Adapts an autoregressive checkpoint into a block diffusion model with caching across and within blocks.

Approximately 1B fine-tuning tokens for conversion and up to 2.5× standard autoregressive decoding speed on the authors’ evaluations.

**Limit** — Conversion changes model behavior. Include fine-tuning costs and validate task accuracy at each decoding threshold.

**Repository** — Qwen2.5-based v2 code and model links alongside training-free v1 experiments.

[Study](https://arxiv.org/abs/2509.26328) · [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM)

<a id="r157"></a>

### R157 · Discrete Diffusion Forcing

2025 · Decode throughput · Mixed

Predicts future blocks while earlier blocks are partially incomplete, so the model can refine several blocks concurrently.

In the HumanEval integration table, Dream rose from 20.2 to 73.2 tokens/s at score 54.3. Preliminary vLLM achieved 131.7 tokens/s but scored 40.2.

**Limit** — Comparator is a diffusion model. The same repository’s separate main table gives 55.5 for the non-vLLM variant.

**Repository** — Inference examples, adapter links and a preliminary engine quality comparison.

[Study](https://arxiv.org/abs/2508.09192) · [SJTU-DENG-Lab/Discrete-Diffusion-Forcing](https://github.com/SJTU-DENG-Lab/Discrete-Diffusion-Forcing)

<a id="r158"></a>

### R158 · BD3-LMs

2025 · Generation quality · Early

Generates a variable number of blocks sequentially and denoises positions within each block in parallel.

Useful for testing different block lengths against autoregressive and masked diffusion baselines using the same training code.

**Limit** — Likelihood improvements versus other diffusion models alone cannot establish equal task quality or faster decoding than optimized autoregression.

**Repository** — Training and sampling scripts on LM1B and OpenWebText, including baseline architectures.

[Study](https://arxiv.org/abs/2503.09573) · [kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms)

<a id="r159"></a>

### R159 · DiffusionGemma on Jetson

2026 · Warm request latency · Early

Measures fixed-block generation and reuse of cached prompts for a quantized diffusion model on Jetson AGX Thor.

One 8,161-token prompt with 6,182 shared tokens took 5,447 ms cold versus 1,135 and 947 ms warm.

**Limit** — Prefix reuse explains this result. Two warm runs and simple functional checks provide limited evidence for broader quality.

**Repository** — Serving configuration, measurement scripts, benchmark CSV and quality probes.

[patrickbdevaney/diffusiongemma-decode](https://github.com/patrickbdevaney/diffusiongemma-decode)

<a id="r160"></a>

### R160 · Diffusion evaluation audit

2026 · Accuracy sensitivity · Audit

Varies prompt templates and evaluation settings while comparing parallel and single-token diffusion decoding.

The authors found that prompt choice could reverse method rankings. Across their broader evaluation the parallel decoders fell below the single-token quality baseline.

**Limit** — Scope is the tested diffusion decoders. This finding does not apply directly to verified speculative sampling.

[Study](https://arxiv.org/abs/2606.29228)

<a id="r161"></a>

### R161 · SPEED-Bench

2026 · Serving benchmark · Audit

Measures speculative decoding on diverse prompts and context budgets across different levels of concurrent load.

Identifies overly optimistic estimates from synthetic inputs and changes in optimal draft length with batch size.

**Limit** — Accepted draft length alone misses verification and scheduling costs. Collect wall time separately.

**Repository** — NeMo Gym integration with qualitative tasks and throughput splits from 1K to 100K.

[Study](https://arxiv.org/abs/2604.09557) · [NVIDIA-NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym/blob/main/benchmarks/speed-bench/README.md)

<a id="r162"></a>

### R162 · Spec-Bench

2024 · Decoding benchmark · Tool

Tests competing speculative decoders using shared inputs and hardware.

Compare EAGLE, Hydra, Medusa, prompt lookup and token recycling consistently before optimizing a new drafter.

**Limit** — The initial models and kernels are older. Cross-check newer deployments using workload-specific baselines.

**Repository** — Shared evaluation harness, optional retrieval backend and leaderboard.

[Study](https://arxiv.org/abs/2401.07851) · [hemingkx/Spec-Bench](https://github.com/hemingkx/Spec-Bench)

<a id="r163"></a>

### R163 · SpecForge

2026 · Drafter training · Tool

Trains speculative drafters using online or offline target features for deployment in SGLang.

A common training entry point supports EAGLE-3, parallel EAGLE, DFlash, DFlash 2 and DMTP.

**Limit** — Target-model compatibility, feature collection and distributed setup can dominate experimentation cost.

**Repository** — Training recipes, parallelism options, sample configurations and serving integration.

[sgl-project/SpecForge](https://github.com/sgl-project/SpecForge)

<a id="r164"></a>

### R164 · vLLM Speculators

2026 · Drafter training · Tool

Standardizes training, storage and evaluation of draft models for vLLM.

Useful for comparing parallel drafters, alternative selection heads and memory-efficient losses in a shared framework.

**Limit** — Coverage varies by model family and runtime. Recheck each training method against its intended inference engine.

**Repository** — Draft training framework, supported algorithms, export tools and pretrained model dashboard.

[vllm-project/speculators](https://github.com/vllm-project/speculators)

<a id="r165"></a>

### R165 · Speculative sampling baseline

2023 · Decode speed · Matched

Use a lightweight draft model, then verify multiple guesses in parallel with a target model and correct rejected samples.

The original T5-XXL study reported 2–3× acceleration against T5X while preserving the target distribution.

**Limit** — A historical baseline. The benefit varies with acceptance rates and available parallel compute.

**Repository** — Community PyTorch implementation with examples for a target and a smaller drafter.

[Study](https://arxiv.org/abs/2211.17192) · [romsto/Speculative-Decoding](https://github.com/romsto/Speculative-Decoding)

<a id="sparsity"></a>

## Precision & sparsity

<a id="r166"></a>

### R166 · Sparser, Faster, Lighter

2026 · Activation sparsity · Matched

Use L1 regularization to suppress feedforward activations and a sparse packing format named TwELL to skip work.

Their 2B model processed tokens 20.5% faster at inference and trained 21.9% more efficiently with a larger microbatch. The matched runs showed little quality change.

**Limit** — A near-empty activation vector still requires projections, routing and memory operations. Check full-step throughput at each sparsity.

**Repository** — Reference sparse training code and custom CUDA kernels for H100.

[Study](https://arxiv.org/abs/2603.23198) · [SakanaAI/sparser-faster-llms](https://github.com/SakanaAI/sparser-faster-llms)

<a id="r167"></a>

### R167 · Spectra 1.1 and TriRun

2025 · Decode speed · Mixed

Train ternary models and pack the weights for CPU execution or a GPU kernel derived from Marlin.

Reported up to 5× end-to-end inference speed versus floating-point baselines. The study also tests increasing training data to 1.2T tokens.

**Limit** — Compare against an optimized 4-bit model too. Kernel-only speedups and whole-model speedups differ.

**Repository** — Ternary matrix kernel for GPU inference.

[Study](https://arxiv.org/abs/2506.23025) · [NolanoOrg/TriRun](https://github.com/NolanoOrg/TriRun)

<a id="r168"></a>

### R168 · BitNet b1.58 2B4T

2025 · Weight memory · Mixed

Train a model with weights restricted to three values and serve it with a specialized runtime.

The 2B model trained on 4T tokens was competitive on a range of tests with similarly sized full-precision models.

**Limit** — Compare stored bytes and energy. Mature full-precision libraries may be faster for some devices and batches.

**Repository** — Official inference framework and pointers to native ternary weights.

[Study](https://arxiv.org/abs/2504.12285) · [microsoft/BitNet](https://github.com/microsoft/BitNet)

<a id="r169"></a>

### R169 · TTF ternary training

2026 · Training memory · Early

Maintain packed ternary weights throughout training. A low-rank accumulator triggers discrete weight updates.

Repository reports roughly one byte of optimizer state per weight, with a 15M model comparison and larger fit-in-memory demonstrations.

**Limit** — Self-reported. Fitting a training step on a small GPU does not establish practical convergence or competitive quality.

**Repository** — In-repository paper, training and conversion scripts, experiment logs.

[oguzeldereli/ttf-ternary](https://github.com/oguzeldereli/ttf-ternary)

<a id="r170"></a>

### R170 · Turbo Sparse

2024 · Decode speed · Mixed

Replace dense gating with a sparsity-inducing activation and retrain Mistral or Mixtral with a selected data mix.

Authors report 2–5× decoding speedups in tested configurations and 4.3B active parameters per step for sparsified Mixtral.

**Limit** — Results depend on sparse runtime and hardware. Include the data and recovery training costs.

**Repository** — Related heterogeneous runtime with model links. Check model and platform support.

[Study](https://arxiv.org/abs/2406.05955) · [Tiiny-AI/PowerInfer](https://github.com/Tiiny-AI/PowerInfer)

<a id="r171"></a>

### R171 · CATS

2024 · Decode speed · Matched

Set small intermediate activations to zero using context-dependent thresholds and run sparse kernels.

At 50% sparsity, quality often stayed within 1–2% of the original. Authors measured about 15% lower generation latency on Llama and Mistral 7B.

**Limit** — Useful calibration for how little wall time 50% activation sparsity can save.

**Repository** — Official implementation and evaluation instructions.

[Study](https://arxiv.org/abs/2404.08763) · [ScalingIntelligence/CATS](https://github.com/ScalingIntelligence/CATS)

<a id="r172"></a>

### R172 · TEAL

2024 · Decode speed · Matched

Apply magnitude thresholds to hidden states across the model without retraining.

At 40% and 50% sparsity, the paper reports up to 1.53× and 1.8× decoding speeds across Llama and Mistral experiments.

**Limit** — Small batch results. Quality varies with sparsity and task.

**Repository** — Reference kernels, calibration and evaluation code.

[Study](https://arxiv.org/abs/2408.14690) · [FasterDecoding/TEAL](https://github.com/FasterDecoding/TEAL)

<a id="r173"></a>

### R173 · Structured activation sparsity

2025 · Kernel speed · Matched

Skip two values per group of four using GPU sparse instructions and squared ReLU.

Up to 1.3× faster forward and backward passes for the feedforward network with unchanged accuracy in the reported experiments.

**Limit** — This measures the feedforward block. Speed depends on supported GPU instructions.

[Study](https://arxiv.org/abs/2503.16672)

<a id="r174"></a>

### R174 · Structured FFN

2024 · Kernel speed · Matched

Train feedforward layers with low-rank structure and reallocate some of the freed budget to width.

Reported a 2.6× feedforward speedup at 32% of the feedforward parameters. Training experiments went up to 1.3B.

**Limit** — The feedforward speedup is local to the block. The structure affects expressivity and optimization.

**Repository** — Official structured layers and self-guided training code.

[Study](https://arxiv.org/abs/2407.09835) · [CLAIRE-Labo/StructuredFFN](https://github.com/CLAIRE-Labo/StructuredFFN)

<a id="r175"></a>

### R175 · GaLore

2024 · Training memory · Matched

Project gradients into a low-rank subspace and keep optimizer state there while retaining full-sized weights.

The 8-bit variant reduced total training memory by up to 63.3% versus BF16 in reported experiments.

**Limit** — This is an optimizer. Projection overhead and convergence must be timed separately.

**Repository** — Official optimizers and pretraining examples.

[Study](https://arxiv.org/abs/2403.03507) · [jiaweizzhao/GaLore](https://github.com/jiaweizzhao/GaLore)

<a id="lab"></a>

## Reproduction & tools

<a id="r012"></a>

### R012 · Marin’s 80 MoE experiments

2026 · Time to target · Audit

Screen one architecture or training change at a time with a scaling-based loss estimate and observed throughput.

16 passed the stated criteria and 32 failed. Issue 4999 combined several changes for 1.21–1.52× estimated effective wall-clock speed across four scales.

**Limit** — The remaining trials include pending and mixed outcomes. Time to a given loss is inferred from small runs.

**Repository** — Living research log with linked issues, measurements, failed trials and combined tests.

[marin-community/marin](https://github.com/marin-community/marin/blob/main/docs/reports/agent-moe-experiments.md) · [Combined recipe · #4999](https://github.com/marin-community/marin/issues/4999) · [Local mixing · #8377](https://github.com/marin-community/marin/issues/8377) · [Key offset · #5160](https://github.com/marin-community/marin/issues/5160)

<a id="r176"></a>

### R176 · NanoGPT speedrun

2026 · Time to target · Tool

Use an agreed target of 3.28 validation cross-entropy on FineWeb and race to reach it on eight H100s.

A rich archive of small, measurable interventions, change histories and training logs with a fixed hardware target.

**Limit** — Competition runs optimize one metric at small scale. Recheck on downstream tasks and a second model size.

**Repository** — Single-file trainers, records and experimental branches.

[KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

<a id="r177"></a>

### R177 · Parameter Golf

2026 · Size-constrained loss · Tool

Fix the artifact budget at 16MB and the clock at ten minutes on eight H100s. Compare FineWeb bits per byte.

Useful for finding weight sharing, tokenization and training tricks in individual submissions.

**Limit** — Read the submission rules and separate test-time adaptation from a fixed model. Compression alone leaves reasoning open.

**Repository** — Challenge code, record submissions, compliance results and training scripts.

[openai/parameter-golf](https://github.com/openai/parameter-golf)

<a id="r178"></a>

### R178 · Aurora and token superposition

2026 · Training loss · Early

Ablate the optimizer and the grouped training objective in a one-H200 nanoGPT experiment.

Plain validation loss went from 3.29139 to 3.28196 after optimizer and learning-rate changes, then to 3.27681 with superposition.

**Limit** — Community experiment. The comparison uses a local baseline and the loss deltas are small.

**Repository** — Training code and separate ablation results for the two changes.

[harrrshall/nanogpt-aurora-tst](https://github.com/harrrshall/nanogpt-aurora-tst)

<a id="r179"></a>

### R179 · Autoresearch

2026 · Experiment tooling · Tool

Run small single-GPU experiments with a fixed time budget while changing training code.

The project uses five-minute runs and validation bits per byte. Useful for screening small architecture changes.

**Limit** — Repeatedly tuning on a single validation split risks overfitting. Reserve a separate test set.

**Repository** — Training harness and a procedure for running experiments.

[karpathy/autoresearch](https://github.com/karpathy/autoresearch)

<a id="r180"></a>

### R180 · nanoLM

2024 · Experiment tooling · Tool

Predict the loss of larger pretraining runs by fitting scale trends from smaller runs.

Use small proxies to rank candidate architectures before paying for large training runs.

**Limit** — Verify predictions on a held-out size. Scaling to downstream task quality is a separate problem.

**Repository** — Training benchmark and scaling experiments.

[Study](https://arxiv.org/abs/2304.06875) · [cofe-ai/nanoLM](https://github.com/cofe-ai/nanoLM)

<a id="r181"></a>

### R181 · EPFL llm-baselines

2026 · Experiment tooling · Tool

Provide a compact common training loop for testing language model changes.

Useful for holding data loading, optimizer, batch size and evaluation settings fixed while changing a layer.

**Limit** — Check the exact default parameters and validation pipeline before comparing runs.

**Repository** — Research training codebase with evaluation helpers.

[epfml/llm-baselines](https://github.com/epfml/llm-baselines)

<a id="r182"></a>

### R182 · FlashAttention

2026 · Kernel speed · Tool

Tile exact attention to reduce data movement between GPU memory and on-chip storage.

A strong dense baseline for comparing linear or sparse attention. Implementations cover multiple GPU generations.

**Limit** — Version, dtype, mask and device change the baseline substantially. Use the fastest supported dense path.

**Repository** — Official kernels and benchmarks, including newer implementations.

[Study](https://arxiv.org/abs/2205.14135) · [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)

<a id="r183"></a>

### R183 · FLAMIA Blackwell

2026 · Kernel speed · Tool

Benchmark packed-document attention on Blackwell, including low-precision execution options.

Includes 18 packed-document workloads, warm-up and timed repetitions, plus scripts comparing against the fastest baseline.

**Limit** — Use matching numerical precision and separate causal masking. These are attention microbenchmarks.

**Repository** — Kernel code and packed sequence timing tools.

[yandex-research/flamia-blackwell-attention](https://github.com/yandex-research/flamia-blackwell-attention)

<a id="r184"></a>

### R184 · KTransformers

2026 · Resident weights · Tool

Divide model computation and weight storage between CPU and GPU to run large sparse models.

Useful for measuring whether a small active expert count helps when all expert weights cannot fit on device.

**Limit** — DRAM bandwidth, CPU instruction support, NUMA placement and interconnect can dominate.

**Repository** — Heterogeneous expert inference and fine-tuning framework.

[kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers)

<a id="r185"></a>

### R185 · ik_llama.cpp

2026 · Decode speed · Tool

Compare low-bit weight layouts and fused CPU or GPU operators in a llama.cpp fork.

Useful independent runtime for testing local quantized models and examining hardware-specific implementations.

**Limit** — Check that the exact architecture, file format and quantization have supported kernels.

**Repository** — Community C++ inference engine and benchmark utilities.

[ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)

<a id="r186"></a>

### R186 · OLMES

2026 · Quality evaluation · Tool

Fix multiple-choice scoring, task formatting and evaluation details across candidate models.

Useful when comparing with Ai2 model results. Reconstruct the intended task suite and prompt configuration.

**Limit** — Different task versions, few-shot examples and answer scoring can change rankings.

**Repository** — Ai2 evaluation framework and example task suites.

[allenai/olmes](https://github.com/allenai/olmes)

<a id="r187"></a>

### R187 · LM Evaluation Harness

2026 · Quality evaluation · Tool

Use shared evaluation tasks for local weights and serving engines.

A common way to check if a faster architecture preserved accuracy across different capabilities.

**Limit** — Save task versions, prompts, answer extraction and sampling settings with results.

**Repository** — Open model evaluation infrastructure.

[EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

<a id="r188"></a>

### R188 · HELM

2026 · Quality evaluation · Tool

Compare models on standardized scenarios using multiple quality and behavior metrics.

A second evaluation framework for broader comparisons, including instruction following and knowledge.

**Limit** — Align scenario settings and token budgets when comparing with published scores.

**Repository** — Stanford evaluation runner, reports and datasets.

[stanford-crfm/helm](https://github.com/stanford-crfm/helm)

<a id="r189"></a>

### R189 · MLPerf Inference

2026 · Serving evaluation · Tool

Benchmark serving under defined workload and quality rules across hardware.

Provides reference workload definitions and load generation for distinguishing throughput from latency.

**Limit** — A benchmark submission may use a highly optimized stack unavailable on your deployment hardware.

**Repository** — Inference benchmark implementations and load generator.

[mlcommons/inference](https://github.com/mlcommons/inference)

<a id="r190"></a>

### R190 · MoE on a laptop GPU

2026 · Experiment tooling · Early

Implement routing, load balancing, capacity controls and expert placement in a compact educational setting.

A 12 GB RTX 5070 Ti laptop run used 13.8M active and 63M total parameters on 49.2M training tokens.

**Limit** — A toy experiment. The placement model is analytical and does not reproduce a hardware deployment.

**Repository** — Small independent reproduction with raw results and a dashboard.

[GP-creator/MOE_reproduced](https://github.com/GP-creator/MOE_reproduced)

<a id="r191"></a>

### R191 · Efficient architectures index

2025 · Literature index · Tool

Trace the literature by architectural family, including attention, state space models and alternatives.

Use the survey to follow citations beyond the experiments selected here.

**Limit** — Secondary reading list. Check the original experiment before using a numerical claim.

**Repository** — Companion bibliography and architecture taxonomy.

[Study](https://arxiv.org/abs/2508.09834) · [weigao266/Awesome-Efficient-Arch](https://github.com/weigao266/Awesome-Efficient-Arch)

<a id="r192"></a>

### R192 · Efficient MoE index

2026 · Literature index · Tool

Browse expert routing, deployment and efficiency research by subject.

Use this bibliography to locate papers on a specific sparse training or serving bottleneck.

**Limit** — Secondary source. The papers use different datasets and cost measures.

**Repository** — Bilingual collection of MoE research and resources.

[pprp/Awesome-Efficient-MoE](https://github.com/pprp/Awesome-Efficient-MoE)

<a id="r193"></a>

### R193 · Looped Transformers index

2026 · Literature index · Tool

Track shared blocks, depth recurrence, exits and adaptive compute in language models.

Useful for locating implementations and follow-up work on the cost of extra iterations.

**Limit** — Check whether reported parameters count recurrent passes or distinct stored weights.

**Repository** — Project and paper links grouped by recurrent model family.

[HJSang/awesome-looped-transformers](https://github.com/HJSang/awesome-looped-transformers)

<a id="r194"></a>

### R194 · Tiny recursive models index

2026 · Literature index · Tool

Compare the task protocols for tiny recursive and hierarchical models.

Use the protocol notes to distinguish results on puzzles from results on general language modeling.

**Limit** — A specialized puzzle score cannot establish the capabilities of a general LLM.

**Repository** — Annotated model and benchmark directory.

[kuoyang1999/awesome-tiny-recursive-models](https://github.com/kuoyang1999/awesome-tiny-recursive-models)

<a id="r195"></a>

### R195 · Tokenizer research index

2026 · Literature index · Tool

Trace tokenizer design, vocabulary construction, segmentation and byte-level approaches.

Use this to find new ways to shorten input text or address uneven token counts across languages.

**Limit** — Check performance per byte and word, particularly across languages.

**Repository** — Bibliography with tokenizer algorithms and library links.

[ahmeterdempmk/awesome-llm-tokenization](https://github.com/ahmeterdempmk/awesome-llm-tokenization)

<a id="r196"></a>

### R196 · KV cache research index

2026 · Literature index · Tool

Organize optimizations by which cached tokens or cache elements are stored, compressed or evicted.

Use the survey to distinguish permanent eviction from dynamic selection with recoverable history.

**Limit** — Benchmark retrieval and generation workloads separately, including prompt preprocessing time.

**Repository** — Survey, benchmark links and taxonomy of cache methods.

[Study](https://arxiv.org/abs/2412.19442) · [TreeAI-Lab/Awesome-KV-Cache-Management](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management)

<a id="r197"></a>

### R197 · Low-bit model research index

2026 · Literature index · Tool

Search for lower-precision weight formats and methods for training with quantization.

Compare post-training conversion with training low-bit weights from initialization.

**Limit** — Require a supported kernel on your exact device before counting throughput gains.

**Repository** — Paper collection covering multiple forms of quantization.

[pprp/awesome-llm-quantization](https://github.com/pprp/awesome-llm-quantization)

<a id="r198"></a>

### R198 · Post-training and reasoning index

2026 · Literature index · Tool

Follow research on teaching a trained model new behaviors and reasoning strategies.

Find studies that change the reward, use demonstrations or distill a stronger model.

**Limit** — Look for the same starting checkpoint and equivalent teacher supervision.

**Repository** — Survey and links to training methods, evaluations and code.

[mbzuai-oryx/Awesome-LLM-Post-training](https://github.com/mbzuai-oryx/Awesome-LLM-Post-training)

<a id="r199"></a>

### R199 · Latent representations index

2026 · Literature index · Tool

Explore the theory and practice of latent representations across models.

Useful starting point for finding work on internal representations beyond token-level substitution.

**Limit** — The scope also includes work with no measured LLM efficiency impact.

**Repository** — Broad latent-space bibliography and survey.

[xlyu0106/Awesome-Latent-Space](https://github.com/xlyu0106/Awesome-Latent-Space)

<a id="r200"></a>

### R200 · LLM compression index

2026 · Literature index · Tool

Follow cross-references between pruning, distillation, text compression, low-rank components and serving systems.

Useful for finding baselines that combine architecture and deployment changes.

**Limit** — The categories span many different compute budgets and evaluation tasks.

**Repository** — Directory of reference papers and surveys by technique.

[horseee/Awesome-Efficient-LLM](https://github.com/horseee/Awesome-Efficient-LLM)
