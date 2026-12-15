# Common Voice fine-tuning

The SpeechRE fine-tuning config includes `train_common-voice` and `dev_common-voice` alongside the existing CoNLL04 and Re-TACRED splits.

## `config/speechre_tacred_part_part.yaml`

```diff
-dataset:  # train_re-tacred_new   train_conll04_map_new, train_conll04_map_new3  train_raw_new  train_conll04_ASR3
-  train_subset: train_conll04_map_new, train_re-tacred_new, train_common-voice
-  valid_subset: dev_conll04_map_new, dev_re-tacred_top10, dev_common-voice    # test_conll04_map_new    #dev_conll04_map_new test_re-tacred_new
+dataset:
+  train_subset: train_conll04_map_new,train_re-tacred_new,train_common-voice
+  valid_subset: dev_conll04_map_new,dev_re-tacred_top10,dev_common-voice
```

Fairseq splits each list on commas and uses each item directly as a TSV basename. Previously, it could look for a file named ` train_common-voice.tsv` with a leading space. The corrected lists load all three training splits and all three validation splits in the original order. The edit also removed stale inline comments about other splits. [Training config](../../config/speechre_tacred_part_part.yaml#L28)

## `Data/train_common-voice.tsv` and `Data/dev_common-voice.tsv`

Inserted `audio/` into the `audio` column's path on every data row. These are the actual values from the first data row of each manifest.

| Manifest | Before | After |
| --- | --- | --- |
| `train_common-voice.tsv` | `SpeechRE-MCAM/IWSLT/Data/common-voice/train/common_voice_en_31266266.wav:0:115200` | `SpeechRE-MCAM/IWSLT/Data/common-voice/audio/train/common_voice_en_31266266.wav:0:115200` |
| `dev_common-voice.tsv` | `SpeechRE-MCAM/IWSLT/Data/common-voice/dev/common_voice_en_22095723.wav:0:69888` | `SpeechRE-MCAM/IWSLT/Data/common-voice/audio/dev/common_voice_en_22095723.wav:0:69888` |

The corrected paths point to the directories that hold the WAVs. The edit applies to 14,542 training rows and 2,494 validation rows and affects only the directory prefix in each row's `audio` field. [Training manifest](../../Data/train_common-voice.tsv) · [Validation manifest](../../Data/dev_common-voice.tsv)

## `run_train.sh`

```diff
 #! /bin/bash
+set -o pipefail
+
 source /sdd/Dubaoset/src/Phong/Graph/env.sh      # để có ROOT, cache, CUDA...
```

The launcher pipes Fairseq output to `tee`. Bash normally uses the last command's status for the pipeline, so a successful `tee` could hide a failed training process. With `pipefail`, the launcher returns a nonzero status if Fairseq fails. [Launcher](../../run_train.sh#L2)

## Verification and launch

The Common Voice manifests reference 14,542 training clips and 2,494 validation clips. Every referenced WAV exists with one channel at 16 kHz, and its frame count matches the manifest. The two-GPU run loaded both splits and reached 50 optimizer updates. [Training log](../../logs/finetune_speechre_task.train.log)

Run from the `speechre` environment.

```bash
cd /sdd/Dubaoset/src/Phong/Graph
source env.sh
conda activate speechre
bash speech2graph/SpeechRE-MCAM/IWSLT/run_train.sh
```
