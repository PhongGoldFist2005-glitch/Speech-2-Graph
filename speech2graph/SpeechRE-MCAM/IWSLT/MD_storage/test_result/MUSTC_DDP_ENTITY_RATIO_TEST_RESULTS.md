# MuST-C DDP and entity alignment test results

Tested December 2, 2026 on `indra` in the `speechre` Conda environment with PyTorch 2.4.1+cu121 and CUDA 12.1. The subset launcher used physical GPUs 2 and 3, both NVIDIA GeForce RTX 3090s. The environment script is in the parent directory of `speech2graph`. GPU device access was available in the host terminal. [Subset launcher](../../run_pretrain_mustc_subset.sh), [subset config](../../config/lna_ed_adapt_mustc_subset.yaml)

## Two-GPU subset epoch

**Passed.** Both ranks got through the padded final group and the launcher exited with status 0. Fairseq reported the end of epoch 1 and 177 completed optimizer updates across 189 planned groups. Dynamic FP16 loss scaling skipped 12 groups after gradient overflow. The log contains no NCCL collective mismatch or watchdog timeout. [End-of-epoch log](../../logs/mustc_subset.train.log#L1039)

| Metric | Result |
| --- | ---: |
| Accumulation groups per rank | 189 |
| Completed optimizer updates | 177 |
| Fairseq epoch elapsed time, including data-loader startup | 1,190.1 s |
| Logged training throughput | 0.21 updates/s |
| Logged token throughput | 595.6 tokens/s |
| Mean training loss | 994.402 |

The training command loaded the dev manifest successfully. The fork gates evaluation on an update interval or an in-loop stopping condition, so this run ended at the epoch limit with only training metrics. I verified the full-dataset YAML and launcher against their pre-test SHA-256 checksums. [Validation scheduling](../../../fairseq/fairseq_cli/train.py#L416)

## Reproducing the subset run

From the `speech2graph` directory, activate the project's environment and run the isolated launcher. The launch below uses the subset checkpoint and TensorBoard directory and writes the subset log. It runs one epoch, with checkpoint saving disabled. Replace the GPU indices if the available pair is different.

```bash
source ../env.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate speechre
CUDA_VISIBLE_DEVICES=2,3 TORCH_NCCL_DESYNC_DEBUG=1 TORCH_NCCL_TRACE_BUFFER_SIZE=20000 \
  PYTHONDONTWRITEBYTECODE=1 bash SpeechRE-MCAM/IWSLT/run_pretrain_mustc_subset.sh \
  common.log_interval=20 common.log_format=simple
```

The subset training manifest has 20,289 rows and 238 audio files. The 400,000-frame source cutoff excludes 284 rows. With a 470,000-frame mini-batch budget, the manifest yields 6,017 global mini-batches. Rank 0 has 3,009 real batches. Rank 1 has 3,008 real batches plus a dummy slot at the end. Each rank has 189 accumulation groups with `update_freq=16`, so the last group consists of exactly one slot. The separate two-rank regression also covers the mixed group in the original full run, where rank 1 has real micro-batches before the dummy. [Training manifest](../../Data/train_subset_mustc.tsv), [sharding](../../../fairseq/fairseq/data/iterators.py#L549), [original incident](../bug/MUSTC_DDP_COLLECTIVE_MISMATCH.md)

### Direct two-GPU regression

I exercised the patched repository methods for the task step, trainer step, and statistics reduction with a small differentiable model across two real NCCL ranks. Each case compared the reduced loss and denominator to the sum over real micro-batches, and compared the normalized gradients to a single reference computation. The GPU test passed all four cases.

| Case | Global sample count | Global logged loss |
| --- | ---: | ---: |
| Both ranks had earlier real slots, then rank 1 had the final dummy slot | 7 | 56 |
| A rank had only a dummy slot, with tensor sample sizes and fast statistics reduction | 3 | 24 |
| A rank had only a dummy slot, with gathered logging | 3 | 24 |
| Unequal real batch sizes and finite zero/negative losses | 4 | −24 |

[Task backward](../../../fairseq/fairseq/tasks/fairseq_task.py#L475), [trainer accounting](../../../fairseq/fairseq/trainer.py#L682)

Preflight found that the subset validation TSV started with a data row. Fairseq uses the first line as column names. I restored the header from the full validation manifest and verified that all 93 existing rows had seven columns and pointed to one of the two available WAV files. [Subset validation manifest](../../Data/dev_subset_mustc.tsv)

## Entity selection and window correctness

I ran all three existing unit tests with `python -m unittest discover -s tests -p test_entity_ratio.py -v` from the `IWSLT` directory under `speechre` and all passed. The focused CPU and GPU probes then called the real `get_entity_mask`, `Alignment_forward`, and `Contra_loss_C` methods with synthetic tensors. The five speech lengths were 17, 9, 6, 11, and 5 in a 20-frame tensor. Text lengths were 8, 4, 3, 5, and 8 in a 9-position tensor. Both used right padding. I replaced the shared semantic layers with an identity and the prompt compressor with a zero prompt so the probe could compare the vectors immediately after mixup. [Existing tests](../../tests/test_entity_ratio.py), [entity selection](../../fairseq_modules/models/wav2triplet_s2t.py#L675), [alignment](../../../fairseq/fairseq/models/transformer.py#L613)

| Check | Result |
| --- | --- |
| `entity_ratio=0.3`, with 6, 2, 1, 0, and 4 eligible tokens | Selected 2, 1, 1, 0, and 1. BOS, EOS, PAD, and entity/blank marker IDs stayed excluded. Repeated calls to `get_entity_mask` on the same eval-mode batch produced the same mask. |
| Boundary ratios | Ratio 0 selected only the interior of an explicit marker pair. Ratio 1 selected every eligible token. |
| Five variable-length and padded examples | All 28 valid text positions attended exactly to their reference speech windows. Outside-window probability was zero. On the entity branch, all five selected slots received the reference speech vectors and the other text slots stayed unchanged. |
| Contrastive loss and backward | Loss and speech gradients were finite. Padded speech frames received zero gradient in this fixture. |

For each utterance, I independently calculated the window for text index `j` using `alpha = valid_speech_frames / valid_text_positions` and `W = max(2 * alpha, 2)`. The endpoints are the truncated values of `j * alpha ± W`, clipped to the valid speech interval and used as a half-open slice. The reference takes a float64 softmax of the text-to-speech dot products in that slice and uses the probabilities to average the corresponding speech vectors. The implementation writes this speech-derived vector into the selected **text** slot of the mixed stream. For example, with eight speech frames and four text positions, text position 1 uses speech frames `[0:6]`. This verifies the index, weighting, and replacement mechanics. The fixture has no word timestamps for measuring linguistic alignment accuracy. [Model wiring](../../fairseq_modules/models/wav2triplet_s2t.py#L543), [window and mixup](../../../fairseq/fairseq/models/transformer.py#L618)

| Device and dtype | Maximum absolute vector error vs. float64 reference |
| --- | ---: |
| CPU FP32 | 3.72 × 10⁻⁸ |
| RTX 3090 FP32 | 1.97 × 10⁻⁸ |
| RTX 3090 FP16 | 1.22 × 10⁻⁴ |

### When the configured mask is bypassed

`Alignment_forward` has a 30% batch-level branch that substitutes a new Bernoulli mask with a fixed 0.30 probability per position. It runs in training and evaluation and can select BOS, EOS, marker, and padded positions because it does not apply the eligibility mask. In 300 seeded GPU eval calls on the same example batch, the override ran 88 times, produced selections on padding in all 88, and yielded 89 distinct applied masks overall. The entity-selector itself picked five locations every time. The applied mask averaged 7.53 locations per call. [Override branch](../../../fairseq/fairseq/models/transformer.py#L647)

Padded text queries have no valid window and their softmax still produces a distribution that can include padded speech. The contrastive objective excludes padded text queries. This becomes visible in the mixed representation when the random override selects a padded text slot. If `entity_ratio` should control every replacement, use the entity mask for mixup directly. If the separate augmentation branch is intentional, limit it to training and intersect its random picks with the eligible token positions. These tests left the alignment implementation as supplied. [Score masking](../../../fairseq/fairseq/models/transformer.py#L632), [contrastive loss](../../fairseq_modules/models/wav2triplet_s2t.py#L644)

## Focused latency benchmark

Shapes are batch size × padded speech frames × padded text positions × feature width. Each row used 10 warm-up calls and 30 timed calls, with one Intel Xeon Gold 6342 CPU thread and device synchronization on GPU. Random inputs used a fixed seed, and the entity branch was forced for comparable timings. I timed mask selection separately from the alignment forward, which used the real contrastive objective with the same identity shared layer and zero prompt as the correctness probe. These are timings for the tested methods and include Python loop and synchronization overhead. They measure forward execution only.

| Device and dtype | Shape | Mask median | Alignment median | Alignment p95 |
| --- | --- | ---: | ---: | ---: |
| CPU FP32 | 2 × 64 × 16 × 128 | 0.108 ms | 0.890 ms | 0.906 ms |
| CPU FP32 | 8 × 192 × 48 × 1024 | 0.163 ms | 10.073 ms | 10.684 ms |
| RTX 3090 FP16 | 2 × 64 × 16 × 128 | 0.288 ms | 1.889 ms | 1.979 ms |
| RTX 3090 FP16 | 8 × 192 × 48 × 1024 | 0.299 ms | 11.078 ms | 11.357 ms |
