# Guide: Replacing MuST-C with a Custom English Speech-to-Text Dataset for Pre-training

This guide details all the places and files you need to modify to replace MuST-C with any custom English audio + transcript dataset (such as LibriSpeech, Common Voice, or your own proprietary data) for the ASR/S2T pre-training stage.

---

## 1. Summary of Places to Change

| # | Step / Component | File / Location | What to Change |
|---|---|---|---|
| **1** | **Dataset Manifests (TSV)** | `IWSLT/Data/` | Create `train_<dataset>.tsv` and `dev_<dataset>.tsv` |
| **2** | **Data Configuration** | `IWSLT/Data/config.yaml` | Ensure audio and vocabulary settings match BART |
| **3** | **Pre-training Hydra Config** | `IWSLT/config/lna_ed_adapt_<dataset>.yaml` | Set `train_subset`, `valid_subset`, and batch memory limits |
| **4** | **Execution Script** | `IWSLT/run_asr_pretrain.sh` | Update `--config-name` to use your new config |
| **5** | **Downstream Connection** | `IWSLT/config/speechre_tacred_part_part.yaml` | Update `load_pretrained_asr_from` to the new checkpoint |

---

## 2. Step-by-Step Instructions

### Step 1: Prepare the TSV Manifest Files

Fairseq S2T tasks require tab-separated (`.tsv`) manifest files placed inside `$DATA_ROOT` (`IWSLT/Data/`).

Create two files:
- `IWSLT/Data/train_<dataset>.tsv`
- `IWSLT/Data/dev_<dataset>.tsv`

#### Required TSV Format (Header + Tab-separated columns):
```tsv
id	audio	duration_ms	n_frames	tgt_text	speaker	tgt_lang
utt-0001	/path/to/audio/utt-0001.wav	5420	86720	the quick brown fox jumps over the lazy dog	spk01	en
utt-0002	/path/to/audio/utt-0002.wav	3200	51200	speech recognition pretraining on custom data	spk02	en
```

#### Column Descriptions:
- **`id`**: Unique utterance identifier.
- **`audio`**: Path to the 16 kHz `.wav` file (either absolute path or relative to `$DATA_ROOT`). If reading from a combined file or slice, use `/path/to/file.wav:start_frame:n_frames`.
- **`duration_ms`**: Duration in milliseconds ($duration\_in\_seconds \times 1000$).
- **`n_frames`**: Number of audio frames at 16 kHz ($duration\_in\_seconds \times 16000$).
- **`tgt_text`**: The normalized English transcript (ground truth).
- **`speaker`**: Speaker ID (can be `0` or any string if not applicable).
- **`tgt_lang`**: Target language code: `en`.

> [!TIP]
> Ensure all audio files are **16 kHz, single channel (mono) WAV**. You can convert audio files easily using `ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav`.

---

### Step 2: Check `IWSLT/Data/config.yaml`

Fairseq S2T reads `config.yaml` located in `$DATA_ROOT` (`IWSLT/Data/config.yaml`). Ensure it has:

```yaml
input_channels: 1
input_feat_per_channel: 1
prepend_tgt_lang_tag: false
sampling_alpha: 1.0
use_audio_input: true
vocab_filename: bartre/dict.txt
```

*(This ensures the model decodes into the same token space used by the BART decoder).*

---

### Step 3: Create the Training Config

Create a new config file for your dataset:
`IWSLT/config/lna_ed_adapt_custom.yaml`

Copy from `lna_ed_adapt_conll04.yaml` and adjust the dataset fields:

```yaml
# @package _global_

common:
  seed: 2
  user_dir: ${env:IWSLT_ROOT}/fairseq_modules/
  tensorboard_logdir: ${env:SAVE_DIR}/lna_ed_adapt_custom/tb_logs/
  fp16: True
  memory_efficient_fp16: True

task:
  _name: speech_to_text_iwslt21
  data: ${env:DATA_ROOT}
  max_source_positions: 400_000   # 25s @ 16kHz
  max_target_positions: 1024
  normalize: True
  da_p_augm: 0.8
  da_tempo: 0.85,1.3
  da_pitch: -300,300
  da_echo_delay: 20,200
  da_echo_decay: 0.05,0.2
  sample_ratios: 1

distributed_training:
  find_unused_parameters: True

dataset:
  # Replace subset names with the prefix of your TSV files (without .tsv)
  train_subset: train_custom
  valid_subset: dev_custom
  num_workers: 4
  max_tokens: 400_000             # Optimized to avoid GPU OOM on 24GB VRAM
  batch_size: 8
  required_batch_size_multiple: 1
  max_tokens_valid: 500_000
  skip_invalid_size_inputs_valid_test: True

criterion:
  _name: label_smoothed_cross_entropy
  label_smoothing: 0.2
  ignore_prefix_size: 1

checkpoint:
  save_dir: ${env:SAVE_DIR}/lna_ed_adapt_custom/ckpts/
  save_interval_updates: 500
  keep_interval_updates: 10
  keep_best_checkpoints: 5

optimization:
  lr: [1e-04]
  max_update: 25000
  update_freq: [8]                # Gradient accumulation to compensate for smaller batch
  sentence_avg: True
  clip_norm: 20.0

optimizer:
  _name: adam
  adam_betas: (0.9,0.98)
  adam_eps: 1e-08

lr_scheduler:
  _name: tri_stage
  phase_ratio: [0.15, 0.15, 0.7]
  init_lr_scale: 0.01
  final_lr_scale: 0.01

model:
  _name: wav2vec_seq2seq_iwslt21
  freeze_layers: encoder.feat_extr,encoder.ffn,decoder.embedding,decoder.self_attn,decoder.ffn
  w2v_path: ${env:WAV2VEC_ROOT}/wav2vec_vox_960h_pl.pt
  load_pretrained_decoder_from: ${env:MBART_ROOT}/model.pt
  autoregressive: True
  feature_grad_mult: 0.0
  apply_mask: True
  mask_prob: 0.2
  mask_channel_prob: 0.1
  mask_channel_length: 64
  dropout: 0.0
  attention_dropout: 0.1
  activation_dropout: 0.0
  final_dropout: 0.1
  layerdrop: 0.0
  adapter_dim: 4096
  adapter_dropout: 0.1
  len_adaptor_kernel_sizes: 3,3,3
  len_adaptor_channels: 1024
  decoder_embed_dim: 1024
  decoder_output_dim: 1024
  decoder_ffn_embed_dim: 4096
  decoder_layers: 12
  decoder_attention_heads: 16
  decoder_learned_pos: True
  decoder_normalize_before: True
  decoder_dropout: 0.0
  decoder_attention_dropout: 0.0

hydra:
  run:
    dir: ${env:SAVE_DIR}/lna_ed_adapt_custom/hydra_outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}
  sweep:
    dir: ${env:SAVE_DIR}/lna_ed_adapt_custom/hydra_multirun/${now:%Y-%m-%d}/${now:%H-%M-%S}
    subdir: ${hydra.job.num}
```

---

### Step 4: Run the Custom Pre-training

Update `run_asr_pretrain.sh`:
```bash
python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
    --config-dir $IWSLT_ROOT/config/ \
    --config-name lna_ed_adapt_custom.yaml \
    | tee $IWSLT_ROOT/logs/asr_pretrain_custom.log 2>&1
```

Run training:
```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT
bash run_asr_pretrain.sh
```

---

### Step 5. Initialize SpeechRE from an ASR checkpoint

`model.load_pretrained_asr_from` takes the path to a compatible Fairseq ASR pretraining checkpoint file such as `checkpoint_best.pt`. During model construction, SpeechRE builds the wav2vec encoder and the BART text encoder and decoder using `w2v_path` and `load_pretrained_decoder_from`. It then loads the checkpoint on CPU and copies weights from its top-level `model` state dict with `strict=False`. This transfers matching parameters across the model. The ASR run's optimizer, learning rate schedule, and training progress are outside this weight transfer. The default YAML value, `null`, skips the transfer. [SpeechRE config](../../config/speechre_tacred_part_part.yaml#L76) · [Model loader](../../fairseq_modules/models/wav2triplet_s2t.py#L211)

The full MuST-C pretraining run uses the same `wav2vec_seq2seq_speechre` architecture and has a checkpoint at `IWSLT/Save/lna_ed_adapt_mustc/ckpts/checkpoint_best.pt` in this checkout. For a custom run, use the checkpoint file under its `checkpoint.save_dir`, for example `$SAVE_DIR/lna_ed_adapt_custom/ckpts/checkpoint_best.pt`. Prefer a checkpoint produced with the same model architecture, BART vocabulary, and layer dimensions. `strict=False` allows missing and extra parameter names, while incompatible tensor shapes for matching names can still raise an error. [MuST-C pretraining config](../../config/lna_ed_adapt_mustc.yaml) · [MuST-C launcher](../../run_pretrain_mustc.sh)

#### Set the path in YAML

In the existing `model:` block of `config/speechre_tacred_part_part.yaml`, replace `load_pretrained_asr_from: null` with the following line. `run_train.sh` exports `SAVE_DIR` as `<IWSLT_ROOT>/Save`. You can also use an absolute file path as the YAML value. [SpeechRE launcher](../../run_train.sh)

```yaml
  load_pretrained_asr_from: ${env:SAVE_DIR}/lna_ed_adapt_mustc/ckpts/checkpoint_best.pt
```

From `IWSLT`, run `bash run_train.sh`.

#### Override the path for one run

Use the same environment variables and GPU setup as `run_train.sh`. Pass the override directly to Hydra with your checkpoint path. The example uses a new SpeechRE output directory to start a fresh run.

```bash
ASR_CKPT="$SAVE_DIR/lna_ed_adapt_mustc/ckpts/checkpoint_best.pt"
test -f "$ASR_CKPT" && test -r "$ASR_CKPT" && \
  python "$FAIRSEQ_ROOT/fairseq_cli/hydra_train.py" \
    --config-dir "$IWSLT_ROOT/config" \
    --config-name speechre_tacred_part_part.yaml \
    "distributed_training.distributed_world_size=$NGPU" \
    "model.load_pretrained_asr_from=$ASR_CKPT" \
    "checkpoint.save_dir=$SAVE_DIR/speechre_from_mustc/ckpts"
```

Fairseq checks for `checkpoint_last.pt` in the SpeechRE output directory after building the model. If it finds one, resuming can overwrite the ASR initialization. Use a SpeechRE checkpoint directory without a `checkpoint_last.pt` when you want to start fine-tuning from the ASR weights. [Fairseq training order](../../../fairseq/fairseq_cli/train.py#L88) · [Fairseq checkpoint restore](../../../fairseq/fairseq/checkpoint_utils.py#L149)
