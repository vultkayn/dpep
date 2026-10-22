# P2 calibration (A100-SXM4 × 4, NVLink), 2026-10-22

The cost fit of PLAN §6.5 on P2's controlled cells, again on the dev box with the wave law of a chunk batch's
attention (decision E). The fit the pod ran (pairs law) is in `results/a100/fit/`; this one is
`qwen3_30b_a100_4w.yaml`, with the pairs law and its hold-outs kept in the report.

```
PY=<venv with numpy, scipy, matplotlib, pyyaml>; TR=<thunderagent-replay at p2-analysis: main + p2-logt + wave-attention>
PYTHONPATH=$TR:. $PY analysis/p2_calibration/refit.py results/a100 <work dir>   # reduce the cell traces again, fit
PYTHONPATH=$TR:. $PY analysis/p2_calibration/plots.py results/a100 <work dir>   # the PNGs below
```

Every P2 chunk iteration replayed the prefill CUDA graph, MAX_LEN, L's 4088-token chunks too. Its ragged
kernel's grid is FlashInfer's padded batch size, an upper bound of the tiles, so `fit.attention_geometry` now
takes the smallest tile that no grid falls below (16 tokens: 128 packed rows over the GQA group of 8).

| Plot | What it shows |
|---|---|
| `moe_staircase.png` | The scan's law (width 2048, RMS 2.4 %) and the cells' MoE phase at the rows the gather holds: 6-15 % above the law (router and top-k), −41 % at G = 8. |
| `decode_law.png` | Cell D: A_w = 3.43 + 0.0367 N + 5.67e-5 ΣKV ms, every median within ±0.8 %. |
| `chunk_law.png` | The chunk rank's worker cost by both laws. At H = 32K and 128K the wave law is within ~5 %, the pairs law within ±25 %. At H = 0 with 8 decodes at 16K beside the chunk, both under-predict by 30-40 %: the decodes' unsplit walks hold the paged kernel ~55 ms, which the waves do not see. |
| `transfer_law.png` | Transfers against G: concave, so 1.55 + 2.53e-3 G ms under-predicts G = 576-2048 (every Sarathi chunk iteration) by 35-55 % and over-predicts G = 16384 by 35 %. PF2's NCCL laws put a 3.4 ms floor where the engine measures 1.3. |
| `iteration_parts.png` | Shares of each configuration's GPU time. At H = 128K the chunk rank's own work is ≥ 90 % (H1); at H = 0 the MoE and transfers take 45-70 %, mostly padding. |
| `holdouts.png` | Wave law against GPU time: D-skew +1 %, S −4 %, I-split −4 %, I-split-large H = 128K −6 %, H = 0 −42 % (padding, below). Pairs law: +1, −15, −26, +15, −23 %. I-256, not fitted: −24, −14, −5 % at H = 0, 32K, 128K. |
| `coupling.png` | (a) 1.8 ms; (b) an idle rank 3.6 ms (8.1 in I-alone); (c) +23 ms at H = 0, −7.5 ms at H > 0; (d) MAX_LEN padding: the MoE and transfers beyond the laws at Σ, +16 ms at C = 504 (G = 2048, Σ = 536) to +100 ms at C = 4088. The laws charged at G instead of Σ reproduce it within a few ms. |
| `interference_vs_chunk.png` | Every rank's iteration against rank 0's chunk: 23.5 ms decode-only; C = 248 / 504 gives 50 / 73 ms at H = 0, 92 / 153 at 32K, 255 / 480 at 128K. |

The pairs law's better hold-out at I-split-large H = 0 is luck: L's decode tail (the H = 0 paged kernel) inflated
its gamma, which offset the padding the simulator does not charge. Proposed simulator changes, not made: the MoE
and transfer laws at the gathered rows when the prefill graph replays (MAX_LEN), and the decodes' walks in the
wave model when they outlast the chunk's.
