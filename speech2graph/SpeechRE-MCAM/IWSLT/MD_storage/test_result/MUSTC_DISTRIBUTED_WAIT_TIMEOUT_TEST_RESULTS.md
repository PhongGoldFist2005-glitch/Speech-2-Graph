# MuST-C two-rank timeout test

Tested in the `speechre` Conda environment with PyTorch `2.4.1+cu121`. The test loaded the timeout from the MuST-C YAML and merged it with Fairseq’s distributed schema. It then used Fairseq’s distributed initializer and checked the timeout passed to both `torch.distributed.init_process_group` and `torch.distributed.new_group` on both ranks. [MuST-C config](../../config/lna_ed_adapt_mustc.yaml#L23) · [Fairseq initialization](../../../fairseq/fairseq/distributed/utils.py#L242)

The test synchronized the ranks before each measurement, delayed rank 0 to simulate a checkpoint write, and measured how long rank 1 waited at the same Fairseq group barrier used at shutdown. [Shutdown barrier](../../../fairseq/fairseq/distributed/utils.py#L342)

| Backend | Configured timeout | Rank 0 delay | Rank 1 result |
| --- | ---: | ---: | --- |
| NCCL, two RTX 3090s (GPUs 0 and 1) | 4 s | 2 s | Passed after 2.003 s |
| NCCL, two RTX 3090s (GPUs 0 and 1) | 1,800 s | 12 s | Passed after 12.012 s |
| NCCL, two RTX 3090s (GPUs 0 and 1) | 1,800 s | 90 s | Passed after 90.112 s |
| Gloo, CPU | 1 s | 2 s | Timed out as expected after 1.080 s |
| Gloo, CPU | 4 s | 2 s | Passed after 2.001 s |
| Gloo, CPU | 1,800 s | 0 s | Passed in under 1 ms |

Both ranks passed the assertions that the configured duration reached the default process group and the separate Fairseq group. The 90-second follow-up finished with exit code 0. It verified the expected wait with a simulated save delay below the previous 10-minute timeout. Full MuST-C training, checkpoint I/O, and waits past the previous timeout were outside this test.
