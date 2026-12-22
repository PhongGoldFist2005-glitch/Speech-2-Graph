# SpeechRE  

TTS for Text-to-Speech;

IWSLT for SpeechRE, and the model is placed in fairseq_modules;

fairseq is a modified version in source code;

**Notice:**
> We implement our model in `Speech_RE/IWSLT/fairseq_modules/models/wav2triplet_s2t.py`

> Our loss function is implemented in `Speech_RE/fairseq/fairseq/criterions/label_smoothed_cross_entropy.py`

> Our cross-modal entity alignment method is implemented in `Speech_RE/fairseq/fairseq/transformer.py (Alignment_forward function)`

> Our configuration file is `Speech_RE/IWSLT/config/speechre_tacred_part_part.yaml`

> The training script for our model is placed in `Speech_RE/IWSLT/run_train.sh`

## Prepare IWSLT for training

| Hugging Face repository | Archive | Extract to |
| --- | --- | --- |
| [Speech2Graph dataset](https://huggingface.co/datasets/PhongGoldFish/Speech2Graph) | `data.zip` | `IWSLT/Data/` |
| [IWSLT models](https://huggingface.co/PhongGoldFish/iwslt-models) | `pre-trained_models.zip` | `IWSLT/Pre-trained_models/` |

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and `bsdtar`. The model repository is private. Request access from the repository owner and run `hf auth login` with a token that has read access.

Run these commands from the `SpeechRE-MCAM` directory. Allow about 200 GB of free space for the two archives and their extracted contents.

```bash
hf download PhongGoldFish/Speech2Graph data.zip --repo-type dataset --local-dir IWSLT/downloads
hf download PhongGoldFish/iwslt-models pre-trained_models.zip --local-dir IWSLT/downloads

bsdtar -xf IWSLT/downloads/data.zip -C IWSLT --strip-components 8
bsdtar -xf IWSLT/downloads/pre-trained_models.zip -C IWSLT --strip-components 8
```

The strip option removes the original server path stored in the archives, leaving `Data/` and `Pre-trained_models/` directly under `IWSLT/`.

The default CoNLL04 configuration also requires an ASR checkpoint at `IWSLT/Save/lna_ed_adapt_mustc_ver_3/ckpts/checkpoint.best_loss_0.00.pt`. Use the checkpoint from your MuST-C pretraining run or extract that file from `trained_model.zip` in the same model repository. The following commands download the archive and extract only that checkpoint.

```bash
hf download PhongGoldFish/iwslt-models trained_model.zip --local-dir IWSLT/downloads
archive_prefix=sdd/Dubaoset/src/Phong/Graph/speech2graph/SpeechRE-MCAM/IWSLT
asr_checkpoint=Save/lna_ed_adapt_mustc_ver_3/ckpts/checkpoint.best_loss_0.00.pt
bsdtar -xf IWSLT/downloads/trained_model.zip -C IWSLT --strip-components 8 \
  "$archive_prefix/$asr_checkpoint"
```

Before running `bash IWSLT/run_train.sh`, update its `source` and `Prefix` paths for your checkout. Check that the `audio` paths in the training and validation TSVs resolve to the extracted audio on your machine.

## Dataset
**Configuration information of the dataset synthesized by TTS:**

conll04.tgz：https://drive.google.com/file/d/1Q5k3eM6WknfjA2DWo19CyTwZngYVXRUL/view?usp=sharing

re-tacred(dev&test_part).tgz：https://drive.google.com/file/d/1qctG-n_W51zp-hiPDS-XEl7jh_bI1l_-/view?usp=sharing

re-tacred(train_part).tgz：https://drive.google.com/file/d/1ainRqlx4h9_HDFtOq8xasN-OLJDNSbwD/view?usp=sharing

<!-- 以conll04为例，数据集目录格式如下： -->
For example, the data of CoNLL04 is organized as:

```
├── conll04
│   ├── audio
│   │   ├── train
│   │   │   ├── train-0.wav
│   │   │   ├── train-1.wav
│   │   │   ├── train-2.wav
│   │   │   ├── ...
│   │   ├── dev
│   │   │   ├── dev-0.wav
│   │   │   ├── ...
│   │   ├── test
│   │   │   ├── test-0.wav
│   │   │   ├── ...
│   ├── train_conll04.tsv
│   ├── dev_conll04.tsv
│   ├── test_conll04.tsv
```

<!-- tsv文件格式如下： -->
The format of tsv files:

| id      | audio                                                      | duration_ms | n_frames | tgt_text                                                     | speaker | tgt_lang |
| ------- | ---------------------------------------------------------- | ----------- | -------- | ------------------------------------------------------------ | ------- | -------- |
| train-0 | /path/to/datasets/conll04/audio/train/train-0.wav:0:239828 | 14989       | 239828   | <triplet> Radio Reloj Network <subj> Havana <obj> OrgBased_In | 0       | en       |
| train-1 | /path/to/datasets/conll04/audio/train/train-1.wav:0:64099  | 4006        | 64099    | <triplet> Bruno Pusterla <subj> Italian Agricultural Confederation <obj> Work_For | 0       | en       |
| ...     |                                                            |             |          |                                                              |         |          |



**Notice:** The real dataset we constructed will be released soon.
