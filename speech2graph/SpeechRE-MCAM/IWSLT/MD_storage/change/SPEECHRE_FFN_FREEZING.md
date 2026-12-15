# FFN freezing for SpeechRE fine-tuning

`run_train.sh` loads `speechre_tacred_part_part.yaml`, which selects the `wav2vec_seq2seq_speechre` model. The YAML already enabled all three FFN flags. OmegaConf raised `ConfigKeyError` because the model's `Wav2Vec2Seq2SeqModConfig` dataclass lacked the two text FFN fields.

## Where the code changed

| Location in `fairseq_modules/models/wav2triplet_s2t.py` | Change |
| --- | --- |
| `Wav2Vec2Seq2SeqModConfig`, lines 143 and 147 | Added `freeze_text_encoder_ffn` and `freeze_text_decoder_ffn`, each defaulting to `False`. |
| `build_model`, line 262 | Applies the FFN flags after checkpoint loading and the existing freeze and unfreeze calls. The scopes are `encoder.w2v_model.encoder`, `encoder.text_encoder`, and `decoder`. The startup log reports the selected flags and parameter totals. |
| `freeze_ffn_layers`, line 832 | Reuses the FFN selector for all three components. It disables gradients for the weights and biases of `fc1` and `fc2` and logs the number of parameter tensors frozen per component. |
| `freeze_blocks`, line 845 | Returns immediately when `freeze_layers` is empty. This avoids trying to look up an empty name in the legacy selector map. |

## Training configuration

The settings are in [`config/speechre_tacred_part_part.yaml`](../../config/speechre_tacred_part_part.yaml) at line 80.

```yaml
model:
  freeze_text_encoder: False
  freeze_text_decoder: False
  freeze_speech_encoder_ffn: True
  freeze_text_encoder_ffn: True
  freeze_text_decoder_ffn: True
```

These flags freeze the feed-forward projections in wav2vec and BART, including the shared text encoder layers used by the speech path. Attention and layer-normalization parameters remain eligible for training under these flags. Setting a whole-text-component freeze flag to `True` freezes that entire component.

From the `IWSLT` directory, launch training with `bash run_train.sh`. The startup log should show an `FFN parameter tensors (fc1/fc2)` entry for each of the three components.

Verification covered the OmegaConf merge for the three switches and the model's freeze logic with lightweight stand-ins. Full training remains unverified.

The three-component freeze follows the setup described in [MCAM, page 6](https://aclanthology.org/2024.emnlp-main.668.pdf#page=6), which cites [Li et al. (2021)](https://aclanthology.org/2021.acl-long.68/).
