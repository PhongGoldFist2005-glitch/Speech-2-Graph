# Proposed fix for MuST-C DDP dummy batches

## Code changes

1. **Run backward for every planned training slot.** In `FairseqTask.train_step`, keep the dummy loss connected to the model’s graph by multiplying it by zero, then call `optimizer.backward(loss)` unconditionally. A dummy batch should contribute zero local gradient and still run the reducer hooks that synchronize previously accumulated gradients. Finite zero or negative real losses should also run backward. The existing `no_sync()` boundary and shard padding already align slot counts across ranks. [Task backward](../../../fairseq/fairseq/tasks/fairseq_task.py#L448), [DDP accumulation](../../../fairseq/fairseq/trainer.py#L652)
2. **Count only real slots toward the update denominator and metrics.** In `Trainer.train_step`, include each real mini-batch’s logging output and sample size as it is processed. Remove the post-loop sample-size reset and the group-wide `ignore=is_dummy_batch`. For a rank whose whole local group is dummy, keep one zero-valued logging record with the same keys, value types, shapes, and device placement as a real logging record. This keeps the reduced statistics buffers compatible even when a rank has no real samples. The usual global real sample count should drive gradient normalization. [Per-slot accumulation and group accounting](../../../fairseq/fairseq/trainer.py#L674), [gradient normalization](../../../fairseq/fairseq/trainer.py#L749), [stat packing](../../../fairseq/fairseq/distributed/utils.py#L633)
3. **Keep non-finite-loss handling consistent across ranks.** The criterion already logs non-finite losses. If the patch adds an early exit for these values, make the decision collectively on the data-parallel group at the same point on every rank before any rank can leave the backward schedule. Keep the existing FP16 gradient overflow path for overflows detected after backward. [Criterion loss diagnostics](../../../fairseq/fairseq/criterions/label_smoothed_cross_entropy.py#L203), [gradient overflow path](../../../fairseq/fairseq/trainer.py#L815)

## Verification plan

- Run a two-rank DDP regression with an odd number of global mini-batches and an accumulation group containing earlier real slots on both ranks. Give rank 1 the final dummy slot. Confirm both ranks run backward and reach the statistics reduction in the same order. Compare the final normalized gradient, sample denominator, and logged loss with a reference using all and only real samples. Also cover a dummy-only local group and unequal real mini-batch sizes.
- Run the patched training entry point through the end of one epoch on two GPUs using the subset manifests. In the launcher’s `hydra_train.py` invocation, use a fresh output directory, enable `TORCH_DISTRIBUTED_DEBUG=DETAIL`, and pass these overrides. The CPU manifest check gives 6,017 global train mini-batches at 470,000 frames, which forces padding on rank 1. Confirm the actual sampler count and final-slot flags before judging the run.

  ```text
  distributed_training.distributed_world_size=2
  dataset.train_subset=train_subset_mustc
  dataset.valid_subset=dev_subset_mustc
  dataset.max_tokens=470000
  optimization.max_epoch=1
  checkpoint.no_save=true
  ```

  Confirm both ranks finish the final optimizer group and validation. Check that each rank reports the same number of optimizer groups and that the final update includes rank 1’s earlier real samples in its denominator. [Launcher](../../run_pretrain_mustc.sh#L27), [subset training manifest](../../Data/train_subset_mustc.tsv), [subset validation manifest](../../Data/dev_subset_mustc.tsv)

The isolated CPU DDP test verified that removing the loss gate restores synchronization and preserves accumulated gradients. The trainer accounting change and full two-GPU run remain to be verified when the patch is implemented. [Bug report and reproduction](../bug/MUSTC_DDP_COLLECTIVE_MISMATCH.md#verification)
