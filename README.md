# GigaAM-v4 on the Apple Neural Engine: fixing dropped words

Ready-made CoreML builds of GigaAM-v4 lose words and full stops when they run on the Neural Engine (ANE) of an M1 Mac. This repository contains a small script that patches the encoder graph of the `ilsvls/gigaam-v4-adaptive-coreml` build so that it runs correctly on the ANE. The weights are not changed.

Russian version: [README.ru.md](README.ru.md). Patched model: https://huggingface.co/Andrewzhukowskii/gigaam-v4-ane-fix. Streaming mode is not part of this package (work in progress).

## The problem

Measured on an M1 (macOS 15), the unmodified build on the ANE disagrees with GigaAM-v3 text on 15.8 % of words, mostly dropped words (807 dropped words, 355 full stops where v3 has 707). The same model on the GPU disagrees on 8.9 %. Filler words ("vot", "nu", "da", ...) are hit hardest.

## Two causes

Found by exposing intermediate tensors of the graph as outputs and comparing ANE against GPU on identical inputs. The outputs of all 19 blocks matched the GPU (cosine >= 0.9993); the error appeared after them.

1. **Tail of the graph, all window sizes (main cause).** Three `bypass + c * x` additions have multipliers c = 1.03e-5, 1.54e-5 and 2.32e-5, which are fp16 subnormals (below 6.1e-5). The ANE compiler produces a wrong result when it fuses this chain. The terms are smaller than the fp16 step of the value they are added to, so they do not matter numerically.
2. **30 s window only (sequence length T = 768 = channel count).** In the 8 conformer conv modules, the depthwise convolution between two transposes of a square [1,768,768] tensor was corrupted for part of the frames.

What is established: the error disappears when the chain is broken or the ops are rewritten. What is not established: what exactly happens inside the ANE compiler. Both mechanisms are hypotheses consistent with the measurements.

## What the script changes

- Removes the three bypass terms with a multiplier below a threshold (default 6.2e-5) in every function (`short`, `main`, `medium`, `long`).
- Rewrites the 8 depthwise convolutions (kernel 5) per function with the same weights as pad + 5 slices x per-channel weight + adds + bias in the [1,T,C] layout, without transposes.

## Results

Measured on 141 recordings (85 minutes). Only the ANE (or GPU where stated) computed the model. Disagreement = (substitutions + deletions + insertions) / words of the GigaAM-v3 text. The reference is **GigaAM-v3 text on the same recordings, not a manual transcript**.

| | Word disagreement vs v3 | Deleted words | Fillers kept | Full stops |
|---|---|---|---|---|
| ANE, before the fix | 15.8 % | 807 | 80 % | 355 |
| GPU (MLX) | 8.9 % | 248 | 97 % | 634 |
| **ANE, after the fix** | **8.6 %** | **211** | **98 %** | **689** |
| GPU, fixed graph via CoreML | 8.6 % | 211 | 98 % | 700 |

(v3 text has 707 full stops.) Graph fix alone, without the decoder bias below: 8.95 % disagreement, 96 % fillers kept. A CoreML-GPU run of the same build in the same pipeline gave 8.92 %; the text of the fixed ANE graph differs from it by 0.31 %. The fixed graph itself also runs correctly on GPU (CoreML `CPU_AND_GPU`, same decoder settings): 8.6 % vs v3, and its text differs from the fixed graph on ANE by 0.24 % of words (99 of 141 recordings identical). On this M1 the ANE is 2-4x faster for the encoder (14 / 23 / 54 / 96 ms vs 37 / 68 / 125 / 185 ms) and uses far less memory (174 MB vs 1044 MB peak).

### Speed and memory (ANE, after the fix)

| Window | 5 s | 10 s | 20 s | 30 s |
|---|---|---|---|---|
| Encoder time | 14 ms | 23 ms | 54 ms | 96 ms |

Before the fix: 17 / 26 / 55 / 100 ms. All 85 minutes of audio took 20 s in the encoder. Process memory peaked at 174 MB. Execution plan: 1609 of 1609 ops on the ANE. The first load of each window size after clearing the ANE cache takes 24-30 s.

## How to reproduce

```
pip install coremltools numpy
# 1. download the original build (only the encoder is needed)
huggingface-cli download ilsvls/gigaam-v4-adaptive-coreml --include "encoder-shared/*" "*.json" "*.md" LICENSE --local-dir gigaam-v4-adaptive-coreml
# 2. patch the graph
python fix_graph.py --src gigaam-v4-adaptive-coreml/encoder-shared/stage-00.mlpackage --dst fixed.mlpackage
# optional: also compile (slow, macOS only)
python fix_graph.py --src ... --dst fixed.mlpackage --compile
```

The script prints what was removed and how many convolutions were rewritten. Expected: 3 bypass terms and 8 convolutions in each of the 4 functions. Edits are made on the protobuf MIL program; no model is loaded or run by the script, weights are copied byte for byte.

## Decoder blank bias (separate, not chip-related)

The greedy RNN-T decoder can subtract a constant from the blank logit (bias 1.0 in our runs). This is independent of the chip and of the graph fix. What it gives: disagreement 8.6 % instead of 8.95 %, fillers kept 98 % instead of 96 %. What it costs: more spurious words (insertions 62 vs 45 against v3). The value was tuned on 15 recordings; on the other 126 it gives 8.81 % vs 9.09 % without it (fillers 98.0 % vs 95.9 %). The 8.6 % total includes the 15 tuning recordings. If insertions matter more than fillers, use the patched graph without bias. Bias alone on the unpatched ANE graph: 9.4 %, with many more insertions.

## Caveats

- Accuracy was measured as disagreement with GigaAM-v3 text on the same recordings, not against a manual transcript.
- One machine (M1, macOS 15), one speaker, 141 recordings, 85 minutes. Other chips (M2-M5) were not measured.
- Weights are unchanged.
- The cause inside the ANE compiler is not established; only that the error disappears after the edit. The removal of the bypass terms is not strictly an identity: the text of the fixed graph (ANE, no decoder bias) differs from the original graph on CoreML-GPU by 0.31 %.
- Losing the first word or short replies is also observed in v4 without the ANE (issue #108 in `salute-developers/GigaAM`). That is a different problem and this fix does not address it.
- The 54 recordings longer than 30 s were cut into pieces at silences; the contribution of the joins was not measured separately.
- A second build (`smkrv/gigaam-v4-e2e-rnnt-coreml`) run as is on the ANE showed the same symptom (15.5 %, 782 deletions); it was not patched or analysed.
- The long drawn-out "eh" is not written by v4 on any chip.
- Streaming mode: work in progress, not included.

## Related work

- `vladkens/wavo` implements GigaAM-v4 on the ANE with a hand-written graph and found another source of ANE mismatch: the stock CoreML `silu` is off by up to about 0.01 on the ANE, which they replace with a tanh form. That is their finding, in their own graph implementation; we did not test it here.
- `salute-developers/GigaAM` issue #108: v4 skipping first words and short replies without the ANE.
- A README of another conversion (`lkazarin/gigaam-v4-coreml`) mentions that the graph of this build drops words and full stops on the M1 ANE; no patch was published there.

## License

MIT, as the upstream GigaAM-v4 and the `ilsvls` build. The original notice is kept in [LICENSE](LICENSE) (Copyright (c) 2026 Giga). This is an independent derivative: only the graph is edited, weights are as in the source build.
