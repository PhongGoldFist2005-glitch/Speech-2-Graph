# MuST-C distributed wait timeout

Set `distributed_training.distributed_timeout_seconds: 1800` in `config/lna_ed_adapt_mustc.yaml`. The timeout is now 30 minutes for a pending collective, including the final wait while rank 0 saves a checkpoint. [MuST-C config](../../config/lna_ed_adapt_mustc.yaml#L23)

Fairseq accepts the setting as an optional positive integer. When set, it passes the duration to PyTorch's initial process group and to the separate group Fairseq uses for DDP and the final barrier. Configurations that omit the field keep the PyTorch backend's default. [Config schema](../../../fairseq/fairseq/dataclass/configs.py#L216) · [Process-group initialization](../../../fairseq/fairseq/distributed/utils.py#L249)
