# MiniMax Sparse Attention, explained

Can a Transformer attend to far fewer tokens without losing access to the one that matters?

This repository teaches the paper **[MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392)** (Lai et al., 2026) from start to finish. You do not need to watch the presentation to follow it. It assumes you know the basics of Transformers: attention, the KV cache, and backpropagation.

- **[Interactive visualizer](https://ahussein9817.github.io/minimax-sparse-attention/)**
- **[Slides](https://ahussein9817.github.io/minimax-sparse-attention/presentation.html)**
- **[Recorded presentation](https://ahussein9817.github.io/minimax-sparse-attention/recording.mp4)** (15 min)

*Final project for DS 6340 Generative AI Models, Vanderbilt University. An educational explanation; not affiliated with MiniMax.*

## Contents

1. [The problem](#1-the-problem)
2. [Background: dense attention and GQA](#2-background-dense-attention-and-gqa)
3. [Limitations of existing sparse attention](#3-limitations-of-existing-sparse-attention)
4. [MiniMax's contribution](#4-minimaxs-contribution)
5. [The Index Branch](#5-the-index-branch)
6. [The Main Branch](#6-the-main-branch)
7. [How the indexer is trained](#7-how-the-indexer-is-trained)
8. [Algorithm 1](#8-algorithm-1)
9. [Experimental results](#9-experimental-results)
10. [Critique and limitations](#10-critique-and-limitations)
11. [Practical applications](#11-practical-applications)
12. [Interactive walkthrough](#12-interactive-walkthrough)
13. [References](#13-references)
14. [Recorded presentation](#14-recorded-presentation)

## 1. The problem

Imagine a model has read a million-token company handbook. Near the start, one sentence says:

> The server password is MANGO-42.

At the very end, a user asks: *What's the server password?*

Only a handful of those million tokens matter for this question. Standard attention scores the query against all of them anyway, and it does so again for every token it generates. At long context lengths, this becomes one of the main costs of running the model.

## 2. Background: dense attention and GQA

In **dense causal attention**, every query is scored against every earlier key. The paper counts the cost as

```math
F_{\text{GQA}} = 2\,H_q\,d_h\,N^2
```

where $N$ is the context length, $H_q$ the number of query heads and $d_h$ the head dimension. Double $N$ and the work roughly quadruples.

A **FLOP** is one floating-point operation: a single multiply or add. One query-key score with 128 dimensions is about 256 FLOPs.

**Grouped-query attention (GQA)** lets several query heads share one K/V head. The model studied here has 64 query heads and 4 KV heads, so each KV head serves 16 query heads. This makes the KV cache much smaller, but **it does not reduce the number of positions attended to**. Every query head still looks at all $N$ keys. That is the cost MSA goes after.

## 3. Limitations of existing sparse attention

The simplest fix is **sliding-window attention**: only attend to the most recent tokens. It is cheap, but it selects by *position*. The password is at the start of the handbook, so it never enters the softmax. (The paper compares against a FLOP-matched sink + sliding-window baseline in Appendix B.6.)

The alternative is to select by *content*. Several methods do this:

| Method | How it finds the keys | The catch | What MSA does instead |
|---|---|---|---|
| **NSA** (Native Sparse Attention) | Three parallel paths: compressed summaries, selected blocks, a sliding window, mixed by a gate | Three paths to compute and train | One sparse path |
| **DSA** (DeepSeek Sparse Attention) | A learned indexer scores every past token; attention runs on the top tokens | One selection shared by all heads; selected tokens are scattered in memory | Selects contiguous blocks, separately per GQA group |
| **MoBA** (Mixture of Block Attention) | Averages the keys in each block and picks the best-matching blocks | An average can bury the one token that matters | Scores tokens first, then takes each block's **max** |

This comparison follows the authors' discussion (§6). The paper does not benchmark MSA head-to-head against these three.

## 4. MiniMax's contribution

MSA splits the attention layer into two branches:

- The **Index Branch** decides *where to look*.
- The **Main Branch** does *ordinary attention*, on only those tokens.

In one line: **a learned indexer like DSA, block selection like MoBA, a block is judged by its best token, and each GQA group picks its own blocks.** Only the attention sublayer changes.

![Figure 1 from the paper: the Index Branch and Main Branch](assets/paper-figure-1-architecture.png)

*Figure 1 from [Lai et al. (2026)](https://arxiv.org/abs/2606.13392). © 2026 MiniMax.*

## 5. The Index Branch

Four steps, for query position $i$ and GQA group $r$.

**Step 1: cut the context into blocks** of consecutive tokens. The paper uses 128 tokens per block, so a 1M-token context has 8,192 blocks.

**Step 2: score every token.** The Index Branch has its own small projections: one index query per GQA group, and one set of index keys shared by all groups.

```math
S^{idx,(r)}_{i,j} = \frac{Q^{idx,(r)}_i \, {K^{idx}_j}^{\top}}{\sqrt{d_{idx}}}
```

**Step 3: block max pooling.** Each block gets the score of its best token.

```math
M^{idx,(r)}_{i,b} = \max_{j \in \mathcal{B}_b,\; j \le i} S^{idx,(r)}_{i,j}
```

Why max and not mean? Suppose k = 3 (two free picks plus the current block) and these are the scores:

| Block | Token scores | Mean | Max |
|---|---|---|---|
| "server password is **MANGO-42**" | .10, .30, .10, **.90** | .35 (ranked 3rd, **missed**) | **.90** (ranked 1st) |
| "Report bugs to Priya" | .50, .45, .40, .45 | .45 (selected) | .50 |
| "VPN is always required" | .55, .50, .45, .50 | .50 (selected) | .55 (selected) |

Averaging lets three unimportant neighbors hide the answer. The max does not. *(Scores are illustrative.)*

**Step 4: top-k.** Keep the $k$ best blocks ($k = 16$ in the paper). The local block, the one containing the query, is always included and takes one of the $k$ slots.

```math
\mathcal{I}^{(r)}_i = \operatorname{TopK}_b\!\left(M^{idx,(r)}_{i,b},\, k\right)
```

## 6. The Main Branch

The Main Branch fetches the real keys and values for the selected blocks and runs the attention you already know:

```math
O^{(h)}_i = \operatorname{softmax}\!\left(\frac{Q^{(h)}_i \, K^{(r)}[\mathcal{I}^{(r)}_i]^{\top}}{\sqrt{d_h}}\right) V^{(r)}[\mathcal{I}^{(r)}_i]
```

With 16 blocks of 128 tokens, each query attends to **2,048 tokens**, whether the context is 128K or 1M.

![Selected blocks being fetched from the KV cache](assets/visualizer-architecture.png)

On the handbook example, dense GQA and MSA compare like this:

![Dense GQA next to GQA with MSA, down to the attention output](assets/visualizer-msa-vs-gqa.png)

The weight on MANGO-42 is higher with MSA because fewer tokens compete in the softmax, **and only because its block was selected**. If the indexer misses the block, the weight is zero. These are illustrative numbers and not evidence that MSA is more accurate.

## 7. How the indexer is trained

### The problem: top-k has no useful gradient

A model normally learns by backpropagating the language-modeling loss. But the index scores affect the output only through *which blocks get picked*, and that is a step function: a block is either in (1) or out (0). Nudge its score and nothing changes, so the derivative is 0. At the cutoff it jumps, so the derivative does not exist. **The LM loss cannot tell the indexer how to improve.**

![Top-k drawn as a step function](assets/visualizer-training.png)

### The solution: a KL alignment loss

The Main Branch already computes how much attention each selected token actually received. So we ask the indexer to predict that:

1. Turn the index scores on the selected tokens into a probability distribution.
2. Take the Main Branch's attention probabilities over the same tokens, averaged over the query heads in the group. This is the target.
3. Minimize the KL divergence between the two.

For example, if the indexer says two blocks matter 50/50 and the Main Branch gave them 80/20, the KL gradient pushes the indexer toward 80/20. No step function is on this path, so it is differentiable.

### Stop-gradient

Two things are detached. The **target** is detached, so the KL loss cannot change the Main Branch. The **input to the indexer** is detached, so the KL loss cannot change the backbone. It updates only the index projections. The total objective is

```math
\mathcal{L} = \mathcal{L}_{LM} + \lambda \sum_{\text{layers}} \mathcal{L}_{KL}
```

The LM loss trains the model to predict the next token. The KL loss trains the indexer to predict the Main Branch.

### Indexer warmup

> **Note:** I had a slide on indexer warmup, but I cut it from the final recorded presentation in the interest of time. It's included here because it's part of how the method works.

![Slide on indexer warmup: the Main Branch attends to all blocks while the indexer learns](assets/slides-indexer-warmup.png)

At the start of training the indexer is random, so its top-k would pick close to random blocks. For the first 40B tokens:

- the Main Branch runs **full dense attention**,
- the Index Branch computes scores, but **its selections are not used**,
- the KL loss trains the indexer against the dense attention distribution.

| | Warmup | Sparse training | Inference |
|---|---|---|---|
| Index Branch computes scores | Yes | Yes | Yes |
| Top-k decides what is attended | No | Yes | Yes |
| Main Branch attention | Dense | Selected blocks | Selected blocks |
| KL loss updates the indexer | Yes | Yes | No |

## 8. Algorithm 1

This is the paper's own pseudocode for one MSA layer during training, reproduced unmodified.

![Algorithm 1 from the MiniMax Sparse Attention paper](assets/paper-algorithm-1.png)

*Algorithm 1 from [Lai et al. (2026)](https://arxiv.org/pdf/2606.13392), p. 6. © 2026 MiniMax.*

**Inputs:** hidden states $X$, the block size, and the number of blocks $k$ to select.
**Outputs:** the attention output, and this layer's KL loss.

| Line | What it does | Explained in |
|---|---|---|
| 1 | Computes the usual GQA queries, keys and values | [§2](#2-background-dense-attention-and-gqa) |
| 2 | Computes index queries and keys, from a **detached** copy of $X$ | [§7, stop-gradient](#stop-gradient) |
| 3 | Scores tokens and max-pools them into one score per block | [§5, steps 2–3](#5-the-index-branch) |
| 4 | Picks the top-k blocks, always including the local one | [§5, step 4](#5-the-index-branch) |
| 5 | Runs softmax attention over the selected blocks only | [§6](#6-the-main-branch) |
| 6 | Applies the output projection | Same as standard attention |
| 7 | Computes the KL loss between the indexer and the detached Main Branch attention | [§7](#7-how-the-indexer-is-trained) |
| 8 | Returns the output and the KL loss, which is added to the LM loss | [§7](#7-how-the-indexer-is-trained) |

## 9. Experimental results

The main experiments use a 109B-parameter MoE (6B active), with 64 query heads, 4 KV heads, head dimension 128, block size 128 and k = 16. **MSA-PT** is trained with MSA from scratch (after warmup). **MSA-CPT** is converted from a dense GQA checkpoint and trained further.

### Is it faster?

![Figure 4 from the paper: FLOPs, prefill latency and decoding latency](assets/paper-figure-4-speedups.png)

*Figure 4 from [Lai et al. (2026)](https://arxiv.org/abs/2606.13392). © 2026 MiniMax.*

Compared with dense GQA at 1M tokens:

- **28.4×** fewer per-token attention FLOPs (theoretical)
- **14.2×** faster attention in prefill (measured, H800)
- **7.6×** faster attention in decoding (measured, H800)

These are **attention-layer** numbers, not end-to-end model speedups. They rely on custom kernels, and the gain shrinks as the context gets shorter.

### Does quality hold up?

![Figure 2 from the paper: LM loss and gradient norm during training](assets/paper-figure-2-training.png)

*Figure 2 from [Lai et al. (2026)](https://arxiv.org/abs/2606.13392). © 2026 MiniMax.*

Selected results from Table 2:

| Benchmark | Full attention | MSA-PT | MSA-CPT |
|---|---:|---:|---:|
| MMLU | 67.0 | **67.2** | 66.8 |
| BBH | **67.7** | 66.6 | 66.1 |
| HumanEval | 61.0 | **64.0** | 57.9 |
| MMMU | **46.8** | 45.9 | 44.5 |
| RULER-32K | 75.0 | **77.5** | 75.7 |

After long-context extension (Table 3):

| Benchmark | Full attention | MSA-CPT |
|---|---:|---:|
| HELMET-128K | **46.53** | 45.93 |
| RULER-128K | 72.00 | **72.12** |

MSA is broadly competitive with full attention. It does not win everywhere, and some subcategories drop more than the averages suggest (HELMET-128K Rerank/RAG: 34.60 → 32.50).

## 10. Critique and limitations

The evidence is from the paper. The framing in this section is mine.

**Speed and quality are not shown at the same length.** The speedups are headlined at 1M tokens, but the quality evaluations go up to 128K. At 128K, 16 blocks is 1.6% of the context. At 1M, it is 0.2%, a much harder selection problem. "14× faster *and* just as good" has not been demonstrated.

**Short benchmarks barely test sparsity.** If an MMLU prompt is 500 tokens, that is 4 blocks. MSA is allowed 16, so it selects all of them and is doing dense attention. Matching dense on that benchmark says nothing about whether the indexer chooses well.

**The indexer is still quadratic.** From Eq. 12:

```math
F_{\text{MSA}} = \underbrace{H_{kv}\, d_{idx}\, N^2}_{\text{Index Branch}} + \underbrace{4\, H_q\, d_h\, N\, k B_k}_{\text{Main Branch}}
```

To choose 2,048 tokens, the indexer still scores all $N$. Plugging in the paper's configuration:

| Context | Indexer's share of MSA attention FLOPs | FLOPs reduction vs. GQA |
|---:|---:|---:|
| 32K | 20% | 6.4× |
| 128K | 50% | 16.0× |
| 512K | 80% | 25.6× |
| 1M | 89% | 28.4× |

This is my calculation, assuming $d_{idx} = 128$. The paper does not state $d_{idx}$ for this model, but 128 reproduces its 28.4×. Under this assumption the reduction can never exceed about 32×, however long the context gets.

**It does not shrink the KV cache.** Any block might be selected by a later query, so every token still has to be stored.

**The training recipe is delicate.** Unselected blocks get no KL signal after warmup, training can destabilize without the stop-gradient, and the method needs a dense warmup phase first.

**What I would want to see next:** quality at 1M tokens, end-to-end latency, and how often the indexer's top-16 contains the blocks that dense attention would have relied on.

*Since this paper, MiniMax has released [MSA2](https://arxiv.org/abs/2612.07395) (December 2026), which changes the backbone, block size and indexer and reports a smaller KV cache.*

## 11. Practical applications

My assessment of where this method does and does not make sense:

- **Good fit: coding agents on large repositories.** The context is huge, but a given edit depends on a few files.
- **Good fit: question answering over long documents** such as contracts, manuals or filings, where the evidence is concentrated in a few passages.
- **Good fit: long-running agents** that accumulate hundreds of thousands of tokens of tool output and pay the attention cost on every generated token.
- **Use with care: tasks that need everything at once**, such as summarizing a whole book or counting every occurrence of something. If the relevant information is spread over more than k blocks, a top-k budget will drop some of it.
- **Poor fit: short chat.** Under 2,048 tokens every block is selected, so you get dense attention plus the cost of running an indexer.

## 12. Interactive walkthrough

**[Open the visualizer](https://ahussein9817.github.io/minimax-sparse-attention/)**, or download this repository and double-click `index.html`. There is nothing to install.

| Tab | What to do | What you should take away |
|---|---|---|
| 1. How MSA works | Press **Next**, or **Play all** | How blocks are scored, selected and fetched |
| 2. Find the password | On step 4, guess before you press Reveal | Why block scores use max and not mean |
| 3. MSA vs. GQA | On "Try it", change k and the pooling. Can you make MSA miss the password? | Selection saves work, and a bad selection loses the answer |
| 4. How it's trained | Drag the score on step 3. Take gradient steps on step 5 | Why top-k blocks the gradient, and how the KL loss gets around it |
| 5. Training vs. inference | Click the three modes | What warmup is, and what is switched off at inference |

All scores in the visualizer are illustrative, at a toy scale (6 blocks of 4 tokens). It is a teaching tool, not the trained model or a reproduction of the paper's results.

## 13. References

- Lai, X. et al. (2026). [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392). arXiv:2606.13392. *The paper explained here, and the source of all figures, Algorithm 1 and reported results.*
- MiniMax-AI. (2026). [MSA: official kernels](https://github.com/MiniMax-AI/MSA). *The authors' code, for readers who want to see the sparse attention kernels.*
- Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *The source of scaled dot-product attention, which the Main Branch still computes.*
- Ainslie, J. et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). *Explains the backbone MSA is built on.*
- Dao, T. et al. (2022). [FlashAttention](https://arxiv.org/abs/2205.14135). *Useful for understanding why FLOPs and wall-clock time are different questions on a GPU.*
- Beltagy, I., Peters, M., Cohan, A. (2020). [Longformer](https://arxiv.org/abs/2004.05150). *Background on sliding-window attention.*
- Yuan, J. et al. (2025). [Native Sparse Attention](https://arxiv.org/abs/2502.11089). *The NSA paper, for the three-branch alternative.*
- DeepSeek-AI. (2025). [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556). *Describes DSA, the closest prior learned-indexer design.*
- Lu, E. et al. (2025). [MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189). *The mean-pooled block selection that max pooling is contrasted with.*
- MiniMax. (2026). [MiniMax Sparse Attention 2](https://arxiv.org/abs/2612.07395). *The successor, for where this line of work went next.*
- Deep Optimus. (2026). [MiniMax M3 Sparse Attention Explained](https://www.youtube.com/watch?v=5c2O1NAI7ZQ). *A video explanation that inspired the step-by-step format; the graphics in this repository are original.*

## 14. Recorded presentation

**[Watch the presentation](https://ahussein9817.github.io/minimax-sparse-attention/recording.mp4)**. The slides are also [available here](https://ahussein9817.github.io/minimax-sparse-attention/presentation.html), or locally at `presentation.html`.

---

Figures 1, 2 and 4 and Algorithm 1 are from Lai et al. (2026), © 2026 MiniMax, included with attribution for educational explanation.
