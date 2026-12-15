# MuST-C final checkpoint interrupted by an NCCL timeout

The run in `10990.train.log` reached 32,000 updates at 17:19:59 on December 4, 2026. Final validation finished at 17:27:31, and rank 0 then started saving `checkpoint_18_32000.pt`. At 17:37:31 rank 1 reported a one-element NCCL `ALLREDUCE` timeout after 600,069 ms. PyTorch terminated rank 0 immediately afterward. [Validation start](../../logs/10990.train.log#L6405) · [Validation result](../../logs/10990.train.log#L6446) · [Checkpoint and timeout](../../logs/10990.train.log#L6469)

With the run's `pytorch_ddp` setup, rank 0 writes the checkpoint. Rank 1 can return from training and reach Fairseq's shutdown barrier while rank 0 is still saving. The timing and the one-element collective match that path. The log does not record separate timings for moving the checkpoint state to CPU, serialization, or filesystem writes, so the source of the slow save is undetermined. [Checkpoint rank handling](../../../fairseq/fairseq/checkpoint_utils.py#L46) · [Shutdown barrier](../../../fairseq/fairseq/distributed/utils.py#L342)

The partial checkpoint was 1,655,652,352 bytes. A CPU load in the `speechre` environment with PyTorch `2.4.1+cu121` failed with `PytorchStreamReader failed reading zip archive: failed finding central directory`. The existing file cannot be loaded through Fairseq. [Checkpoint directory](../../Save/lna_ed_adapt_mustc/ckpts/)

The checkout computes a periodic-save condition but the actual save call is gated on improved triplet F1 or stopping. This left the run without an earlier saved checkpoint in its checkpoint directory. [Periodic-save condition](../../../fairseq/fairseq_cli/train.py#L405) · [Save call](../../../fairseq/fairseq_cli/train.py#L440)
