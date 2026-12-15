# MuST-C ASR pretraining metrics

This guide explains the `train_inner` line at [update 8,500](../../logs/10990.train.log#L2427) from December 3, 2026. The run was in epoch 5 at iteration 1,220 of 1,825. Most training statistics summarize the interval since update 8,400. Fairseq prints the inner statistics every 100 completed updates and resets those meters after printing. The iteration number within an epoch counts groups of mini-batches, including groups whose optimizer step was skipped after an FP16 overflow.

[run_pretrain_mustc.sh](../../run_pretrain_mustc.sh#L25) launches Fairseq with [lna_ed_adapt_mustc.yaml](../../config/lna_ed_adapt_mustc.yaml), which uses `train_mustc` and `dev_mustc`. This run used two GPUs, memory-efficient FP16 and up to 16 mini-batches of gradient accumulation per GPU per optimizer update. The `batch_size: 16` setting is the per-GPU mini-batch ceiling. Actual mini-batch sizes depend on audio lengths and the input budget. [Run configuration](../../logs/10990.train.log#L5) · [Training loop](../../../fairseq/fairseq_cli/train.py#L274)

## Relation scores and training objective

| Metric | Value | Meaning in this run |
| --- | ---: | --- |
| `rel_precision` | 0 | Measures how often a relation type extracted from the text-conditioned decoder's token predictions also appears in the reference for that utterance. |
| `rel_recall` | 0 | Measures how often a reference relation type appears among the extracted predictions for that utterance. |
| `rel_f1` | 0 | Harmonic mean of relation precision and recall within each mini-batch, then reduced for logging. |
| `loss` | 271.844 | Composite objective used for backpropagation. The criterion sums it over the logging interval and divides by the number of utterances because `sentence_avg: True`. |
| `nll_loss` | 8.950 | Composite value made from two unsmoothed decoder negative log-likelihood sums plus the same auxiliary terms as `loss`. The logger divides by the number of target tokens and by `ln(2)`. |
| `ppl` | 494.72 | `2 ** nll_loss`, calculated from the full-precision meter average before display rounding. It tracks the composite objective on an exponential scale. Its value includes auxiliary losses and cannot be read as ordinary transcript perplexity. |

The relation parser looks for `<triplet>`, `<subj>` and `<obj>` markers and uses placeholder entity IDs when matching relation types. The reducer sums mini-batch scores and divides by the sentence count. I checked all 202,888 training targets and 1,037 development targets in the local MuST-C manifests and found zero targets with those markers. With plain transcripts, the three relation scores are expected to be zero and give no information about transcription accuracy. [Criterion and relation scoring](../../../fairseq/fairseq/criterions/label_smoothed_cross_entropy.py#L358) · [Training manifest](../../Data/train_mustc.tsv) · [Development manifest](../../Data/dev_mustc.tsv)

The objective combines label-smoothed cross-entropy from the text-conditioned and speech-conditioned decoder branches, connectionist temporal classification (CTC) and alignment loss, KL-based knowledge distillation, and contrastive loss. Label smoothing is `0.2`, and the decoder loss skips the first target position. The token denominator used for logging comes from the collated target lengths before that skip. The mixed text/speech branch is computed, but its standalone cross-entropy is omitted from the final objective. Its logits still contribute via distillation. The combination of different denominators and label smoothing explains why `271.844` and `8.950` are on different scales. [Objective calculation](../../../fairseq/fairseq/criterions/label_smoothed_cross_entropy.py#L183) · [Model loss components](../../fairseq_modules/models/wav2triplet_s2t.py#L779) · [Target token count](../../../fairseq/fairseq/data/audio/speech_to_text_dataset.py#L444)

## Batch size, throughput and optimization

| Metric | Value | Meaning in this run |
| --- | ---: | --- |
| `wps` | 711.9 | Target tokens logged per wall-clock second across both GPUs. The historical name means “words per second,” but the counter uses tokenized transcript lengths. |
| `ups` | 0.24 | Completed optimizer updates per wall-clock second, about one every 4.2 seconds at this rate. |
| `wpb` | 2,933.4 | Average number of target tokens per completed optimizer update, summed across GPUs and accumulated mini-batches. |
| `bsz` | 111 | Average number of utterances per completed optimizer update across both GPUs, including gradient accumulation. |
| `num_updates` | 8,500 | Number of completed optimizer updates out of the configured 32,000. An FP16 overflow can skip the update and leave this counter unchanged. |
| `lr` | 0.0001 | Latest learning rate. The scheduler warms up over the first 4,800 updates, holds at `1e-4` for another 4,800, and starts exponential decay at 9,600 toward `1e-6` at update 32,000. Update 8,500 is in the hold phase. |
| `gnorm` | 38.384 | Average global L2 norm of the unscaled gradients before clipping over the logged updates. |
| `clip` | 100 | Percentage of logged updates whose pre-clipping norm exceeded `clip_norm: 10.0`. Every logged update in this interval crossed that threshold. The trainer rescales those gradients to limit their norm. |
| `loss_scale` | 1 | Latest dynamic FP16 loss multiplier. The scaler uses it during backpropagation and accounts for it before the optimizer applies gradients. The preceding log shows that an overflow caused a skipped step and a reduction to `1.0`. |

The same update count underlies the throughput metrics. `711.9 / 2933.4 ≈ 0.243` updates per second, which the log rounds to `0.24`. Continuous clipping across this interval is worth tracking alongside overflow messages and the loss trend. Clipping limits large finite gradients, while the FP16 scaler handles overflow by skipping a step and reducing the multiplier. [Token and batch counters](../../../fairseq/fairseq/tasks/fairseq_task.py#L552) · [Trainer logging](../../../fairseq/fairseq/trainer.py#L1282) · [FP16 gradient handling](../../../fairseq/fairseq/optim/fp16_optimizer.py#L411) · [Learning-rate schedule](../../../fairseq/fairseq/optim/lr_scheduler/tri_stage_lr_scheduler.py#L85) · [Overflow log](../../logs/10990.train.log#L2400)

## Time and GPU memory

| Metric | Value | Meaning in this run |
| --- | ---: | --- |
| `train_wall` | 388 | Seconds accumulated inside the timed training steps in this interval, about 6 minutes 28 seconds. It includes time spent inside a step even if an overflow skips its update. |
| `gb_free` | 18.8 | The latest CUDA memory estimate for the logging GPU in GiB. The trainer subtracts PyTorch's peak allocated tensor memory during the iteration from that GPU's total memory. CUDA reservations and other allocations can make actual device-wide free memory differ. |
| `wall` | 39,631 | Elapsed seconds on the trainer's wall-clock timer, about 11 hours and 31 seconds. This timer also counts time outside the timed training steps. |

Between updates 8,400 and 8,500, `wall` rose from 39,218 to 39,631, a difference of 413 seconds. The `train_wall` timer accounted for 388 of those seconds. [Adjacent log lines](../../logs/10990.train.log#L2414) · [CUDA memory and training timer](../../../fairseq/fairseq/trainer.py#L877) · [Wall-clock reporting](../../../fairseq/fairseq_cli/train.py#L446)

## What this says about ASR quality

From update 8,400 to 8,500, training `loss` fell from 281.871 to 271.844, `nll_loss` from 8.982 to 8.950, and `ppl` from 505.77 to 494.72. The windows contain different batches. To measure actual recognition quality, decode `dev_mustc` from audio and compute word error rate (WER) against the reference transcripts. WER is `(substitutions + deletions + insertions) / reference words`. The supplied line contains no WER measurement. [Training log](../../logs/10990.train.log#L2414)

The resolved config sets `validate_interval_updates: 0`. This fork's training loop uses that setting for periodic validation and calls validation at stopping time. Its checkpoint save call is gated by improved triplet F1 or stopping, so the configured `save_interval_updates: 1000` alone does not trigger saves in this run. [Resolved config](../../logs/10990.train.log#L5) · [Validation and save control flow](../../../fairseq/fairseq_cli/train.py#L374)
