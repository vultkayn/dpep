# Agentic append-prefills on 8×A100: a refined protocol

Scope: what your protocol should claim, what the 2024–2026 literature already shows, and which runs on one 8×A100-80GB node test each claim. Numbers marked "first-principles" come from a roofline estimate (55% of A100 BF16 peak, 75% of memory bandwidth, my assumptions), not from measurement.

## Changes to your protocol

1. **Restate the chunk-size claim as a joint infeasibility.** As written ("significant overhead on the decode batch no matter the chunk size"), it is false for very small chunks: a 64-token chunk adds little to one iteration but needs dozens of iterations, so the time to first token explodes. The defensible claim is that no chunk size meets a decode-slowdown bound and a time-to-first-token bound at once, because chunking only spreads a fixed amount of attention work, of order (uncached × cached tokens), over the iterations.
2. **Reconcile with the strongest contrary measurement.** One ICML 2026 paper measured under 25% decode interference from append-prefills at 64k context. It averaged time per output token over whole requests, used a dense 8B model and ran on H100s. Your experiment has to report per-iteration slowdown and the tail of gaps between tokens, and reproduce their averaged number on a comparable model, or reviewers will cite it against you.
3. **Turn items 2–5 into a factorial design.** "Sarathi in SGLang", "SGLang default", "SGLang delayer" and "ATOM delayer" differ in two factors at once: batching (mixed or separate) and alignment policy. Cross batching ∈ {separate, mixed} with alignment ∈ {none, SGLang, ATOM-style, work-aware} so that each difference can be attributed. Also sweep each delayer's main parameter: a delayer at a bad setting is a straw man.
4. **Add a causal misalignment test and a control with no barrier.** Serving runs only show that misalignment correlates with degradation. A run that injects identical prefills into the replicas at controlled offsets shows that it causes it. Independent engines on the same GPUs (no cross-replica barrier) give the reference.
5. **Refocus disaggregation hypothesis 1.** Crossflow already shows, on a public coding-agent trace, that prefill-versus-decode demand varies widely (minute-scale peak-to-mean up to 4.7×, within-day max/min median 24.5×). "Disaggregation needs careful tuning" is therefore established. What is not measured is the prefill queue's variance itself, the feedback of a closed-loop agent (Crossflow replays original timestamps, open loop) and the cost of the round trip of context between pools.
6. **Refocus disaggregation hypothesis 2.** Three 2026 papers (PPD, Crossflow, ConServe) already argue that processing later-turn prefills on decode nodes complements disaggregation, on dense or small models with no data-parallel attention. Prorsa shows the opposite pressure on mixture-of-experts models with data-parallel attention: colocated prefill leaves 4–60% of GPU time idle at the expert barrier. Your contribution is the intersection: whether alignment makes local append-prefill viable on decode pools with data-parallel attention.
7. **Point out that token alignment is not work alignment.** Both delayers count slots or pending tokens. The cost of a chunk of c tokens with K cached tokens grows like c·(α + δK), so two replicas holding "aligned" chunks of equal size can differ several-fold in time when their cached lengths differ. A work-aware rule is the natural next condition, and it is where your online-algorithm models (ski rental, dynamic acknowledgement) enter as policies.
8. **Use one arc for the paper:** the cost of an agentic append-prefill depends on its cached context (E1); replica lockstep amplifies it (E2, E3); work-aware alignment recovers most of it (E3, E4); which makes local append-prefill on decode pools competitive with, or complementary to, disaggregation (E5, E6).

## What prior work shows

### Chunked prefill with cached context

The long-cached-context regime is untested in Sarathi-Serve, not refuted by it. Sarathi-Serve sets a single token budget per deployment by profiling iteration time against a time-between-tokens target, leaves budgets that change at runtime to future work, filters out requests longer than 8k or 16k total tokens, evaluates no prefix caching, and argues that re-reading earlier chunks' keys and values costs little because attention is a small share of runtime [Agrawal 2024](https://doi.org/10.48550/arXiv.2403.02310). Its strict target is five times the decode iteration time of one request, and its capacity metric is the largest arrival rate that meets the 99th-percentile time-between-tokens target with median scheduling delay under 2 s. Use the same definitions when you profile its budget, so the comparison is faithful.

The direct counter-evidence comes from PPD, which measured how much an append-prefill slows co-running decodes: about 2% in average time per output token at batch 200 with one prefill, about 21% with four concurrent prefills, and under 25% for appends at 64k context, against 3–4× for full prefills at 32k (Llama-3.1-8B on H100 with vLLM) [Li 2026](https://doi.org/10.48550/arXiv.2603.13358). Three differences can reconcile it with your hypothesis: an average over a whole request dilutes the few iterations that carry a chunk; an 8B dense model has far less attention work per token pair than a 229B model with 48 query heads in 62 layers; and an H100 has roughly three times the A100's dense compute. A closed-loop agent study on 32k–64k contexts reports a 45% decode-throughput drop in mixed iterations, but no table or figure in that paper supports the number [Lian 2026](https://doi.org/10.48550/arXiv.2606.20577), so it should not carry your argument. Work on dividing one GPU between prefill and decode documents the interference in general, without the cached-context dimension [Shi 2025](https://doi.org/10.48550/arXiv.2507.06608) (not read in full).

### Lockstep across attention replicas

The barrier and its cost are documented. With data-parallel attention and expert parallelism, every layer's expert exchange waits for all replicas. AMD's description of ATOM explains three costs when one replica prefills while others decode: padding collectives to the largest replica, losing fixed-shape CUDA graphs, and dummy prefills ([ATOM blog](https://rocm.blogs.amd.com/software-tools-optimization/atom-optimiztion/README.html)). Its delayer holds a prefill until all replicas are ready or a bound forces release. In the current documentation the bounds are a pending-token fill target (default 0.9 of the budget), a cap of 200 scheduler ticks, a cost gate, stall ticks and cache-usage watermarks ([ATOM variables](https://rocm.docs.amd.com/projects/atom/en/latest/environment_variables.html)). An older version of the same page gave a 0.7 default, so pin the version you port. The first SGLang version admits a prefill only when every replica has an open slot, with an override after several passes ([SGLang pull request 14201](https://github.com/sgl-project/sglang/pull/14201)). A 2026 AMD example uses later flags `--enable-prefill-delayer --prefill-delayer-max-delay-ms`, so read the code of your version.

On the measured cost, Prorsa reports 3.76–59.98% GPU idle under colocation with data-parallel attention and expert parallelism. Its colocated baseline uses chunked prefill and describes no alignment, and its objective is reinforcement-learning rollout time, not latency targets; disaggregation with role switching gives 1.11–4.05× rollout speedups on agentic tasks [Lou 2026](https://doi.org/10.48550/arXiv.2610.16592). Staggered Batch Scheduling balances prefill work across data-parallel units so they reach the barrier together, but inside a disaggregated prefill pool, and it does not study decode stalls [Tian 2025](https://doi.org/10.48550/arXiv.2512.16134). Two other directions remove or rebalance the barrier rather than align around it: asynchronous expert execution during prefill [Qin 2026](https://doi.org/10.48550/arXiv.2609.33252) (not read in full), and decode-side balancing of key-value size against batch size across instances [Chen 2026](https://doi.org/10.48550/arXiv.2605.21100) (not read in full); routing of finished prefills to barrier-coupled decode workers is a third [Bu 2026](https://doi.org/10.48550/arXiv.2605.06113) (not read in full). Expert-level rebalancing [Fu 2026](https://doi.org/10.48550/arXiv.2611.33542) (not read in full) is orthogonal and outside your scope. No paper found compares alignment policies for colocated append-prefills, or weights alignment by attention work.

### Disaggregation under multi-turn agents

The case that pure disaggregation fits agents poorly is made, on hardware and models unlike yours. Crossflow measures the variability quoted above, finds that sizing each pool at its 95th percentile strands 10.8–17.5% of capacity, and lets decode nodes take bounded local prefill through revocable leases. Over static disaggregation it gains 16.2–17.4% in geometric-mean throughput and lowers mean time to first token at every load point (GB300, GPT-OSS-120B and GLM-5.2, SGLang). It replays traces with their original timestamps and reports only the median of its queue signal [Xu 2026](https://doi.org/10.48550/arXiv.2609.27085). PPD routes later turns to decode nodes from an offline table and cuts later-turn time to first token by 48–73%, at a cost of 7–12% in time per output token in its prefill-heavy setting (4×H100) [Li 2026](https://doi.org/10.48550/arXiv.2603.13358). ConServe pins each conversation to one decoder after a single transfer and runs all later turns there. Full disaggregation's geometric-mean time to the final answer is 18.78× the single-request baseline, against 2.53× for ConServe, but the served model is Qwen3-0.6B on A40s [Ding 2026](https://doi.org/10.48550/arXiv.2606.01839). None of the three analyzes decode pools with data-parallel attention. The goodput definition you should reuse comes from DistServe [Zhong 2024](https://doi.org/10.48550/arXiv.2401.09670) (not read in full), and the disaggregated baselines descend from Splitwise [Patel 2023](https://doi.org/10.48550/arXiv.2311.18677) (not read in full) and Mooncake [Qin 2024](https://doi.org/10.48550/arXiv.2407.00079) (not read in full).

### Agentic traces and simulators

Public data support your regime. TraceLab covers about 4,300 coding-agent sessions with about 350,000 model calls and 430,000 tool calls, averaging 8.8 model calls per task [Zhu 2026](https://doi.org/10.48550/arXiv.2606.30560) (not read in full). On SWE-bench Pro, accumulated contexts average 69k–80k tokens [Yuan 2026](https://doi.org/10.48550/arXiv.2605.26297) (not read in full). For runs that do not fit one node, AgentServeSim models tool gaps and cross-turn cache residency [Rajib 2026](https://doi.org/10.48550/arXiv.2606.09613) (not read in full), and Vidur, from the Sarathi-Serve group, profiles A100s but models independent requests [Agrawal 2024](https://doi.org/10.48550/arXiv.2405.05465) (not read in full).

### Where your work is new

| Closest work             | What it shows                                                               | Gap your runs fill                                                   |
| ------------------------ | --------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| Sarathi-Serve            | Constant profiled budget, short prompts, no prefix cache                    | Budget versus cached length; joint infeasibility bound               |
| PPD                      | Append interference small in averaged time per output token, dense 8B, H100 | Per-iteration and tail cost; wide-attention mixture-of-experts; A100 |
| Prorsa                   | Large idle at the expert barrier under colocation; throughput objective     | Same barrier under latency targets, with alignment policies          |
| ATOM and SGLang delayers | Engineering heuristics, no published comparison                             | Factorial comparison; token versus work alignment                    |
| Crossflow                | Demand-ratio variability; open-loop replay; median queue                    | Queue variance under closed loop; round-trip cost                    |
| PPD, Crossflow, ConServe | Local later-turn prefill complements disaggregation                         | Decode pools with data-parallel attention and expert parallelism     |

## Refined hypotheses


| Variable                                  | Definition                                                                                                                               | domain                         |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| $P$                                       | uncached tokens of prefill                                                                                                               | $P \le 4000$                   |
| $K$                                       | cached tokens of prefill                                                                                                                 | $[0; 64000]$                   |
| $c$                                       | chunk size                                                                                                                               | $\{64, 256, 512, 2048, 4096\}$ |
| $B$                                       | decode batch size                                                                                                                        |                                |
| $K_d$                                     | decode contexts                                                                                                                          |                                |
| $T_{dec}$                                 | decode-only iteration time                                                                                                               |                                |
| $\Delta(c,K)$, $\Delta_j$                 | time a chunk adds to its iteration                                                                                                       |                                |
| $\epsilon$. Absolute version is $S_{gap}$ | tolerated relative slowdown of a decode iteration ($\approx$ a relative time-between-tokens)                                             |                                |
| $S$, sometimes $S_{first}$                | TTFT SLO target                                                                                                                          |                                |
| $d$                                       | number of data-parallel attention replicas                                                                                               | $\{1, 2, 4, 8\}$               |
| $f$                                       | fraction of iterations that carry at least one chunk                                                                                     |                                |
| $\rho$                                    | total chunk occupancy (chunks per iteration summed over replicas)                                                                        |                                |
| $\tau_r(t)$                               | the compute time of replica r in iteration $t$ (before the barrier sync)                                                                 |                                |
| $λ$                                       | Poisson arrival parameter                                                                                                                |                                |
| $\Gamma$                                  | goodput, i.e. largest $\lambda$ such that<br>95% of turns meet $T_{first} ≤ S_{first}(P)$ and the turn's 99th-percentile gap ≤ $S_{gap}$ |                                |
|                                           |                                                                                                                                          |                                |

**H1, joint infeasibility.** With $n = \lceil P/c\rceil$ chunks, the time to first token is $n\cdot T_{dec} + \sum_j \Delta_j$. If every $\Delta_j \le \epsilon\cdot T_{dec}$, then $n \ge (\sum_j \Delta_j)/(\epsilon\cdot T_{dec})$, so

  time to first token $≥ W·(1 + \epsilon)/\epsilon$, where $W = \sum_j \Delta_j \ge \delta\cdot P\cdot(K + P/2) + \eta\,n\,K + \gamma\,P$

Here $\delta$ is attention compute per (query, key) token pair, $\eta$ the time to read one cached token's keys and values, and $\gamma$ the part of projection and expert work that the decode iteration's idle compute does not hide. The first term does not depend on c, the second grows as c shrinks. *H1* states that $W(1 + \epsilon)/\epsilon > S$ for agentic (P, K) at $\epsilon \le 0.25$, so the feasible set of chunk sizes is empty. First-principles values for MiniMax-M2.5 on one replica of (d, t, e) = (2, 4, 8) with P = 4,000: at K = 64k the attention work is about 0.59 s, which gives a minimum time to first token of 7.1 s at ε = 0.1 and 3.2 s at ε = 0.25 (4.0 s and 1.8 s at K = 32k). For Qwen3-235B the same quantities are about twice as large.

**H1b, context-blind budget.** Notation: τ* the token budget profiled at K = 0 by Sarathi-Serve's procedure (largest token count whose iteration meets the gap target). H1b: at K ≥ 32k, iterations that carry a chunk of size τ* exceed the gap target.

**H2, lockstep amplification.** Notation: $d$ replicas; $\tau_r(t)$ the compute time of replica r in iteration $t$; all replicas take $\max_r \tau_r(t)$. Let $\rho$ be the total chunk occupancy (chunks per iteration summed over replicas). If each replica carries a chunk independently with probability $\rho/d$, the share of iterations that carry at least one chunk is $f_{un} = 1 − (1 − \rho/d)^d$; with perfect alignment it is $f_{al} = \rho/d$. At $\rho = 0.6$ the ratio $f_{un}/f_{al}$ is 1.7, 3.2 and 6.2 for d = 2, 4 and 8. **H2**: at equal load per GPU, misalignment harm grows with d, and independent engines show none.

**H3, alignment.** Notation: $w_r = \sum\text{over chunks on replica}\ r\ \text{of}\ c·(\alpha + \delta\cdot K)$ the work a replica brings to an aligned iteration; imbalance $I = \max_r w_r / \text{mean}_r\,w_r$. *H3*: delayers lower $f$ at a cost in time to first token, but because they count slots or tokens, their residual $I$ grows with the spread of K across replicas; a work-aware rule lies on a better front of (time to first token, gap between tokens).

**H4, prefill-pool variance under closed loop.** Notation: Q_P(t) the prefill pool's queue length; CV its coefficient of variation; D(w) = Var N(w) / E N(w), the index of dispersion of prefill tokens arriving in windows of length w. H4: under disaggregation, CV and D(w) are higher under closed-loop agentic replay than under open-loop timestamp replay and than under a single-turn Poisson control with the same token distributions; and each later turn adds recomputed tokens (the previous output, absent from the prefill node) or transferred bytes that colocation does not pay.

**H5, colocation competitiveness.** Notation: Γ goodput per GPU (definition below). H5a: colocated serving with data-parallel attention and its best alignment policy reaches at least 90% of Γ for disaggregation at its offline-best static ratio, and exceeds disaggregation whose ratio is one step off. H5b: local append-prefill on a decode pool with data-parallel attention raises Γ over pure disaggregation only when it is aligned.

## Shared setup

### Models

| Role                        | Model                                                 | Why                                                                                                                                                                                            | Precision on A100                         |
| --------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| Small (30B–70B)             | Qwen3-30B-A3B-Instruct-2507<br>and<br>Qwen3.5-35B-A3B | Full grouped-query attention in every layer; 128 experts (divisible by 2, 4, 8); 4 key-value heads; PPD validated on Qwen3-30B-A3B, so E1 can be checked against it; fits without quantization | BF16                                      |
| Large, headline (100B–300B) | MiniMax-M2.5 (229B total, about 10B active)           | Built for agents; full attention in all 62 layers, 48 query heads, 8 key-value heads, 256 experts                                                                                              | 4-bit weight-only experts, BF16 attention |
| Large, contrast (E1 only)   | Qwen3-235B-A22B-2507                                  | About twice MiniMax's attention work per token pair; separates attention width from model size                                                                                                 | 4-bit experts                             |
| Unquantized check           | GLM-4.5-Air (106B)                                    | Rules out 4-bit kernels as the cause of an effect                                                                                                                                              | BF16                                      |

Check the small model's configuration file before use (layer count, heads, native context of 256k for the 2507 and Coder releases).

### Deployments

Notation: (d, t, e) = (data-parallel attention replicas, tensor-parallel degree of attention, expert-parallel degree).

| Name             | Model | Layout (d, t, e) = (DPA, TPA, EP)                                                                                                                         | Used in         |
| ---------------- | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| S-1              | small | one engine, t = e = 4, no replicas                                                                                                                        | E1              |
| S-D2, S-D4, S-D8 | small | (2, 4, 8), (4, 2, 8), (8, 1, 8).                                                                                                                          | E1b, E2, E3     |
| S-IND            | small | Four independent engines (1, 2, 2), no barrier between them.<br>Note that the number of activated experts vary, since MoE layer is now the replicated one | E2, E3 control  |
| S-PD             | small | engines with t = 2: 1P3D, 2P2D, 3P1D; also P = two engines, D = (4, 1, 4)                                                                                 | E4, E5          |
| L-1              | large | (1, 8, 8)                                                                                                                                                 | E1              |
| L-D2, L-D4       | large | (2, 4, 8), (4, 2, 8)                                                                                                                                      | E1b, E2, E3, E5 |
| L-IND            | large | two independent engines (1, 4, 4)                                                                                                                         | E3 control      |
| L-PD             | large | P = (1, 4, 4), D = (2, 2, 4): 1:1 only                                                                                                                    | E4, E5          |

On one node the large model allows only a 1:1 split between pools, which is why ratio sweeps use the small model.

### Workload

Use real agent trajectories, not random token identifiers. Random tokens give unrealistic prefix structure and unrealistic expert routing.

- **Source.** Use [TraceLab dataset ](https://github.com/uw-syfi/TraceLab) to as a source dataset. Draw from their trajectories, context lengths, input lengths, decode length and tool durations. For each experiment, log the seed used, version of the dataset, and number of requests drawn.
- **Replay.** Sessions (new trajectories) arrive as a Poisson process of rate λ (open loop at the session level). Within a session, turn j + 1 is issued when turn j's last token arrives plus its recorded tool latency (closed loop). State this choice in the paper: it is the main methodological difference from Crossflow.
- **Regime.** Keep steps with uncached length ≤ 4,000 and cached length in 32k–64k, or start each session from a pre-warmed 32k prefix (repository context plus system prompt) so it reaches the regime within a few turns. Report the full distribution as well.
- **Cache residency.** Concurrent sessions × context exceed key-value memory, so prefixes get evicted during tool gaps. Log the cached tokens actually hit per turn, report the hit rate per condition, and repeat key runs with host-memory caching or a cap on concurrent sessions.

### Metrics

Notation: for turn $j$ of session $s$, t_issue its issue time, $t_1 \ldots t_n$ the arrival times of its $n$ output tokens.

- Time to first token: $T_{first} = t_1 − t_{issue}$.
- Time per output token: $T_{tok} = (t_n − t_1)/(n − 1)$.
- Gaps between tokens: $G_i = t_{i+1} − t_i$, reported at the 50th, 99th and 99.9th percentiles, and per-turn maximum.
- Turn latency: $T_{turn} = t_n − t_{issue}$; session model time: the sum of $T_{turn}$ over a session's turns (tool time excluded).
- Goodput $\Gamma$: the largest $\lambda$ at which at least 95% of turns meet $T_{first} ≤ S_{first}(P)$ and the turn's 99th-percentile gap ≤ $S_{gap}$, divided by the number of GPUs. Defaults (my picks): $S_{gap}$ = 5 × decode-only iteration time (Sarathi-Serve's strict target) and $S_{first}(P) = 1 s + 0.5 ms \times P$. Report $\Gamma$ at two other target pairs to show the ranking holds.
- Mechanism: per-iteration, per-replica compute time $\tau_r(t)$; share of iterations carrying at least one chunk $f$; histogram of how many replicas carry a chunk; imbalance $I(t) = \max_r \tau_r / \text{mean}_r \tau_r$; share of collective bytes that are padding; share of iterations replayed from CUDA graphs.

### Measurement and statistics

Warm up 3 minutes, then measure 10 minutes at steady state. Replay the same session order (fixed seed) in every condition, so comparisons are paired, and give 95% intervals by paired bootstrap over sessions. Repeat three times at the loads near each knee. Find $\Gamma$ by bisection on λ. ~~Log per-replica iteration timestamps from the scheduler (expect a small patch to SGLang), with sampled Nsight or PyTorch profiler traces for the decomposition of barrier time.~~

## Experiments

### E1: chunk cost against cached length

- **Tests:** H1, H1b. Similar to `interference-validation`. **Purpose:** establish the context-dependent cost, fit the cost model that every later experiment and simulation uses, and anchor against PPD.
- **Notation:** 

| Variable      | Definition                              | Deployment S-1                  | Deployment L-1<br>                |
| ------------- | --------------------------------------- | ------------------------------- | --------------------------------- |
| $P$           | uncached tokens of the injected prefill | $\{500, 1000, 2000, 4000\}$     | $\{1000, 4000\}$                  |
| $K$           | cached tokens of the injected prefill   | $\{0, 8k, 16k, 32k, 48k, 64k\}$ | $\{0, 16k, 32k, 64k\}$            |
| $c$           | chunk size                              | $\{64, 256, 512, 2048, 4096\}$  | $\{64, 256, 512, 2048, 4096\}$    |
| $B$           | decode batch size                       | $\{8, 32, 64\}$                 | $\{8, 32\}$                       |
| $K_d$         | decode contexts                         | $\{16k, 48k\}$                  | $\{16k, 48k\}$                    |
| $T_{dec}$     | decode-only iteration time              | -                               |                                   |
| $\Delta(c,K)$ | added time per iteration                | -                               |                                   |
| models        | models to use                           | Qwen3-30B-A3B-Instruct-2507     | MiniMax-M2.5<br>(Qwen3-235B-A22B) |

- **Procedure:** keep B decoding requests running at context K_d; inject one prefill whose first K tokens are cached (warmed by an earlier request); record every iteration's duration and composition. Run under both mixed and separate batching. For this experiment, use pure synthetic contexts, so we are certain of their length. Set `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1`  Qwen3-235B-A22B is only used on a few run to compare with minimax. It does not do full sweep.
- **Controls:** a chunk at K = 0 isolates the fixed cost of a mixed iteration (lost CUDA graphs, launch overhead) from the part that grows with context; a phantom decode request of context K isolates the reading of cached keys and values.
- **Outputs:** the surface Δ(c, K); fitted $\delta,\eta,\gamma$; measured against predicted minimum time to first token at ε ∈ {0.1, 0.25, 0.5}; Sarathi-Serve's budget τ* profiled at K = 0 and its violation rate at K ∈ {32k, 64k}; average time per output token over whole requests, to compare with PPD's under-25% at 64k.
- **First-principles prediction (MiniMax-M2.5, K = 64k, decode iteration about 34 ms):** a 512-token chunk adds about 83 ms (3.5× the iteration); a 64-token chunk adds about 13 ms (1.4×) but needs 63 iterations, about 2.9 s to first token.
- **Falsified if:** the measured minimum time to first token at ε = 0.1 is under 1 s for K ≥ 32k on the large models.
- **E1b, propagation:** repeat a reduced grid on S-D2, S-D4, S-D8 and L-D2, L-D4 with the prefill injected into one replica only. Measure the other replicas' iteration times, and split barrier time into waiting for compute, padding and lost CUDA graphs. This bridges to H2.
- **Implementation tips**: Follow `interference-validation` procedure on caching contexts, kernels JIT outputs to avoid repeating the most expensive work. 
### E2: controlled misalignment

- **Tests:** H2, causally. **Purpose:** show that misalignment, not load, degrades decoding.

| Variable | Definition                                |
| -------- | ----------------------------------------- |
| $d$      | DPA replicas                              |
| $M$      | iterations between injections per replica |
| $o_r$    | offset of replica $r$                     |

- **Procedure:** every replica runs the same decode batch and receives one append-prefill (P = 2,000, K = 48k) every M iterations, either aligned ($o_r = 0$) or staggered ($o_r = r\cdot M/d$). Total work is identical in both arms.
- **Control** S-IND and L-IND as no-barrier references.
- **Sweeps:** d ∈ {2, 4, 8} on the small model, {2, 4} on the large; M ∈ {8, 32, 128}; c ∈ {64, 512, 4096}; 
- **Measure:** decode throughput, distribution of tpot, distribution of ttft, distribution of tbt, the distribution of gaps, $f$ and $I(t)$.
- **Prediction:** the staggered arm carries chunks in about d times more iterations and loses throughput in proportion; independent engines show no difference between arms; the aligned arm is within 5% of independent engines, at equal parallelism.
- **Falsified if:** throughput differs by less than 10% between arms at d = 4.

### E3: alignment policies under agentic load

- **Tests:** H2, H3. **Purpose:** your items 2–5, as a factorial.
- **Factors:** batching ∈ {separate (SGLang default, prefill first), mixed (`--enable-mixed-chunk`, Sarathi-like)} × alignment ∈ {none, SGLang delayer, ATOM-style delayer ported, work-aware (E4)}.
- **Layouts:** small S-D2, S-D4, S-D8; large L-D2, L-D4.
- **Loads:** four values of λ from 0.6 to 1.2 times the knee of the unaligned condition, found in a short pilot.
- **Parameter sweeps (small model, then the best setting on the large):** c ∈ {64, 512, 4096}; SGLang delay bound ∈ {200, 1,000, 5,000 ms} or the matching pass count; ATOM fill target ∈ {0.3, 0.6, 0.9} with tick caps ∈ {20, 200, 400}. ATOM counts scheduler ticks, whose duration in SGLang changes with load, so also report each policy's realized delay in milliseconds. ATOM's policy sweeps `interval` and `adaptive`.
- **Measure:** all metrics. Plot the front of 90th-percentile T_first against 99th-percentile gap for each policy, $\Gamma$ for each layout, and $f$, $I(t)$ and padding share. **Important:** Log (arrival times, assigned gpu index, index of the trajectory in TraceLab, index of the turn in the trajectory, P, K per prefill, decode length), such as the trace can be replayed at will later, either with offline algorithm, in a simulator or in a future run.
- **Prediction:** the gap between unaligned and aligned grows with d as H2's ratio does (1.7, 3.2, 6.2 at d = 2, 4, 8 for ρ = 0.6); delayers lower the 99th-percentile gap and raise T_first; with token-based alignment, the residual imbalance grows with the spread of K across replicas.
 - **implementation** 5 minutes runs after 3min warmup. Source TraceLab. Use 3 seeds per load. For every (seed, load) pairs, ensure the same requests are alive in at end of warmup across the runs. Use fake expert routing (perfect balance across experts).

### E4: prefill-pool variance

- **Tests:** H4. **Purpose:** measure the variance of the prefill queue, which Crossflow does not report, and the round-trip cost.
- **Configurations:** S-PD at 1P3D, 2P2D, 3P1D, and with a decode pool of $(d,t,e) = (4, 1, 4)$;
- **Replay modes:** closed-loop agentic; open-loop with original timestamps (Crossflow's method); single-turn Poisson control with the same marginal distributions of P, K and output length.
> Perhaps consider same number of requests (in time-period T) with identical profile (same ctxt length, prefills, decode length ...). Same relative order of the requests.
- **Loads:** 4 values of λ.
- **Measure:** $Q_P(t)$ sampled every 100 ms (mean, CV, ratio of 99th to 50th percentile, autocorrelation); D(w) at w ∈ {1, 10, 60 s}; per window, the prefill share of GPUs that would match demand, r*(w), and the fraction of windows where a static ratio misses it by more than 25%; per turn, tokens recomputed on the prefill node and bytes transferred. First-principles transfer size: a 64k MiniMax-M2.5 context is about 16 GB, about 65 ms at 250 GB/s over NVLink and about 0.65 s at 25 GB/s (one 200 Gb/s link).
- **Falsified if:** closed-loop CV is within 10% of the Poisson control.

### E5: colocated, disaggregated and hybrid

- **Tests:** H5a, H5b. **Purpose:** your second disaggregation claim, against the baselines reviewers will ask for.
- **Systems:** (A) colocated, best configuration from E3; (B) disaggregation at its offline-best static ratio; (C) later-turn prefill local on a decode pool with data-parallel attention, unaligned (PPD-like); (D) the same with alignment; (E) per-conversation pinning (ConServe-like), small model only.
- **Models:** all systems on the small model. Skip large for now.
- **Loads:** four values of λ, plus a shift run where λ or the session mix changes partway through, to test robustness to demand drift.
- **Measure:** Γ, attainment against load, Q_P CV, session model time.
- **Falsified if:** (A) falls below 90% of (B) at every load, or (D) does not beat (C) in 99th-percentile gap at similar T_first.


## Map, budget and schedule

| Experiment | Hypothesis | Purpose                                        | Models                     | Node-hours                          |
| ---------- | ---------- | ---------------------------------------------- | -------------------------- | ----------------------------------- |
| E1, E1b    | H1, H1b    | Context-dependent cost; cost model; PPD anchor | small, MiniMax, Qwen3-235B | about 5 per model                   |
| E2         | H2         | Causal effect of misalignment                  | small, MiniMax             | a few                               |
| E3         | H2, H3     | Your items 2–5 as a factorial                  | small, MiniMax             | about 47 per model if fully crossed |
| E4         | H4         | Prefill-queue variance; round-trip cost        | small                      | about 18                            |
| E5         | H5a, H5b   | Colocated against disaggregated and hybrid     | small, MiniMax             | about 16                            |


The crossed totals come to about 140 node-hours, about 1,100 GPU-hours, before pilots and reruns. Cut E3 by running parameter sweeps on the small model only.

### Schedule
1. E2, small model only. Skip control S-IND for now.
2. E1, small model only, S-D4 but only one replica is active.
3. E3, small model only, S-D4 only. We will use ATOM's port in SGLang rather than ATOM itself. 
4. E4
5. E5, small model only

## Threats to validity

- **One node.** NVLink makes transfers between pools cheap, which favors disaggregation, so your colocation results are conservative. The 1:1-only split for the large model handicaps disaggregation; that is why the small model and E7 sweep ratios.
- **A100 specifics.** No 8-bit floating-point compute, 4-bit weight-only kernels move the decode roofline knee, and without DeepEP the expert exchange probably runs as padded all-gather and reduce-scatter, which inflates misalignment cost relative to Hopper deployments. Report the decomposition (compute wait, padding, CUDA graphs) so readers can transfer the result.
- **Tuning fairness.** Report each delayer at its best swept setting, and disaggregation at its best ratio.
- **Replay mode, tool latency and cache eviction.** Each changes the arrival process; report them and vary them in at least one run.
- **Versions.** Pin SGLang, the ATOM version you port and the checkpoints, and publish the patches.

## Checks before running

- Whether `--enable-mixed-chunk` is accepted together with `--enable-dp-attention` in your SGLang version; if not, the mixed arm of E3 needs a patch.
- Which delayer your SGLang version has (environment variable `SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE` from pull request 14201, or the later `--enable-prefill-delayer` flags) and its exact release rule.
- Which expert-exchange backend runs on A100, and whether it pads to the largest replica.
- Whether SGLang's disaggregated decode servers keep a prefix cache across turns, and whether a later turn recomputes the previous output on the prefill node.
- Whether the Mooncake transfer engine uses NVLink on A100 in your build, or loops back through the network card.
- Whether mixed and prefill iterations replay CUDA graphs or run eagerly.
