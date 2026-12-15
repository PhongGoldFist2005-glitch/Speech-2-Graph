# SpeechRE-MCAM: Full Pipeline Training & Execution Guide

This document provides a comprehensive, end-to-end guide for setting up, pre-training, fine-tuning, and evaluating the **SpeechRE-MCAM** framework on a single 24GB GPU (e.g., NVIDIA GeForce RTX 4090).

---

## Table of Contents
1. [Pipeline Architecture & Training Stages](#1-pipeline-architecture--training-stages)
2. [Freezing Strategy (Li et al., 2021)](#2-freezing-strategy-li-et-al-2021)
3. [GPU Setup & OOM Prevention](#3-gpu-setup--oom-prevention)
4. [Dataset Preparation](#4-dataset-preparation)
5. [Stage 1: Speech-to-Text (ASR) Pre-training](#5-stage-1-speech-to-text-asr-pre-training)
6. [Stage 2: SpeechRE Fine-Tuning](#6-stage-2-speechre-fine-tuning)
7. [Stage 3: Inference & Evaluation](#7-stage-3-inference--evaluation)

---

## 1. Pipeline Architecture & Training Stages

The SpeechRE-MCAM framework operates in two distinct stages:

```
[ Raw Audio (.wav 16kHz) ]
           │
           ▼
┌─────────────────────────────────┐
│     Stage 1: ASR Pre-training   │  Model: wav2vec_seq2seq_iwslt21
│  (Aligns speech with text space)│  Task:  speech_to_text_iwslt21
└─────────────────────────────────┘
           │
           │ Saves: checkpoint_best.pt
           ▼
┌─────────────────────────────────┐
│   Stage 2: SpeechRE Fine-Tuning │  Model: wav2vec_seq2seq_speechre
│  (Multi-Cross-Attention + GRL)  │  Loads: load_pretrained_asr_from
└─────────────────────────────────┘
           │
           ▼
[ Output Relation Triplets: "<triplet> Subject <subj> Object <obj> Relation" ]
```

---

## 2. Freezing Strategy (Li et al., 2021)

To retain the generative capabilities of pre-trained BART and the acoustic representations of Wav2Vec 2.0 while preventing catastrophic forgetting:

### A. Feed-Forward Networks (FFN)
Following Li et al. (2021), all FFN layers (`fc1`, `fc2`) in the speech encoder, text encoder, and text decoder are **frozen throughout both pre-training and fine-tuning**:
- In Fairseq config: `encoder.ffn` matches `encoder.*\.fc[1-2]\..*` (speech encoder + text encoder).
- `decoder.ffn` matches `decoder.*\.fc[1-2]\..*` (text decoder).

### B. Freezing the Entire Text Decoder in Pre-training
In the 2-step pre-training setup (`lna_ed_adapt_2step_1.yaml`):
- **Entire Decoder Frozen**: `decoder.embedding`, `decoder.self_attn`, `decoder.layer_norm`, `decoder.encoder_attn`, `decoder.ffn`.
- **Only Adaptors Train**: Only the **Length Adaptor** (`len_adaptor`) and **Adapter** (`adapter`) learn to project audio frames into the frozen text space.
- In Step 2 (`lna_ed_adapt_2step_2.yaml` or `lna_ed_adapt_conll04.yaml`), the decoder cross-attention (`encoder_attn`) and layer norms are unfrozen.

---

## 3. GPU Setup & OOM Prevention

### A. Explicit GPU Device
Fairseq defaults to GPU 0 if available. To specify your GPU:
```bash
export CUDA_VISIBLE_DEVICES=0
```

### B. Eliminating Out-of-Memory (OOM) Errors
If you see the warning:
```
attempting to recover from OOM in forward/backward pass
```
Fairseq caught a CUDA OOM exception and **skipped/discarded that training batch**. 

On a 24GB VRAM GPU (RTX 4090), you must reduce per-batch tokens and increase gradient accumulation in your YAML config:

```yaml
dataset:
  max_tokens: 400000          # Reduced from 1600_000 (limits max audio samples per batch)
  batch_size: 8               # Reduced from 32
  max_tokens_valid: 500000    # Reduced from 2000_000

optimization:
  update_freq: [8]            # Increased from [2] to maintain mathematical batch size
                              # effective_batch = batch_size * update_freq
```

---

## 4. Dataset Preparation

### Manifest Format (`IWSLT/Data/*.tsv`)
Both pre-training and fine-tuning rely on TSV manifests located in `$DATA_ROOT` (`IWSLT/Data/`).

Header:
```tsv
id	audio	duration_ms	n_frames	tgt_text	speaker	tgt_lang
```
- **`audio`**: Path to 16 kHz mono WAV file (e.g., `audio/train/sample-0.wav:0:160000` or absolute path).
- **`duration_ms`**: Duration in milliseconds ($seconds \times 1000$).
- **`n_frames`**: Audio samples at 16 kHz ($seconds \times 16000$).
- **`tgt_text`**:
  - **For Pre-training (ASR)**: The plain English transcript.
  - **For Fine-tuning (SpeechRE)**: The relation triplet format, e.g.:
    `<triplet> Radio Reloj Network <subj> Havana <obj> Base`
- **`speaker`**: Speaker identifier (or `0`).
- **`tgt_lang`**: Target language code (`en`).

---

## 5. Stage 1: Speech-to-Text (ASR) Pre-training

This stage trains the `wav2vec_seq2seq_iwslt21` model on audio with standard transcripts.

### Option A: CoNLL04 ASR Pre-training
Config: [`IWSLT/config/lna_ed_adapt_conll04.yaml`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/config/lna_ed_adapt_conll04.yaml)
- `train_subset`: `train_conll04`
- `valid_subset`: `dev_conll04`

### Option B: 2-Step Frozen Decoder Pre-training (Li et al.)
Step 1: [`IWSLT/config/lna_ed_adapt_2step_1.yaml`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/config/lna_ed_adapt_2step_1.yaml) (Entire decoder frozen)  
Step 2: [`IWSLT/config/lna_ed_adapt_2step_2.yaml`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/config/lna_ed_adapt_2step_2.yaml) (Decoder cross-attention unfrozen)

### Execution Script: `run_asr_pretrain.sh`
```bash
#! /bin/bash
export CUDA_VISIBLE_DEVICES=0

export Prefix=/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM
export IWSLT_ROOT=$Prefix/IWSLT
export FAIRSEQ_ROOT=$Prefix/fairseq
export WAV2VEC_ROOT=$IWSLT_ROOT/Pre-trained_models/Wav2Vec
export MBART_ROOT=$IWSLT_ROOT/Pre-trained_models/BART-large
export DATA_ROOT=$IWSLT_ROOT/Data
export SAVE_DIR=$IWSLT_ROOT/Save
export HYDRA_FULL_ERROR=1

export CUDA_HOME=/usr/local/cuda-12.1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

mkdir -p $IWSLT_ROOT/logs
mkdir -p $SAVE_DIR/lna_ed_adapt_conll04

python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
    --config-dir $IWSLT_ROOT/config/ \
    --config-name lna_ed_adapt_conll04.yaml \
    | tee $IWSLT_ROOT/logs/asr_pretrain.log 2>&1
```

Run command:
```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT
bash run_asr_pretrain.sh
```
Output:
`$SAVE_DIR/lna_ed_adapt_conll04/ckpts/checkpoint_best.pt`

---

## 6. Stage 2: SpeechRE Fine-Tuning

Once Stage 1 produces `checkpoint_best.pt`, fine-tune the full SpeechRE model.

### Step 6.1: Update `config/speechre_tacred_part_part.yaml`
1. Point `load_pretrained_asr_from` to the Stage 1 checkpoint:
```yaml
model:
  _name: wav2vec_seq2seq_speechre
  w2v_path: ${env:WAV2VEC_ROOT}/libri960_big.pt
  load_pretrained_decoder_from: ${env:BART_ROOT}
  load_pretrained_asr_from: ${env:SAVE_DIR}/lna_ed_adapt_conll04/ckpts/checkpoint_best.pt
```

2. Verify batch settings to avoid OOM:
```yaml
dataset:
  train_subset: train_conll04_map_new3
  valid_subset: test_conll04_map_new3
  max_tokens: 400000
  batch_size: 8
  max_tokens_valid: 500000

optimization:
  update_freq: [8]
```

### Step 6.2: Run Fine-Tuning
Execute `run_train.sh`:
```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT
bash run_train.sh
```
Output:
`$SAVE_DIR/speechre_conll04_part_part_6/ckpts/checkpoint_best.pt`

---

## 7. Stage 3: Inference & Evaluation

### Step 7.1: Generate Triplets from Test Audio
```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT

CUDA_VISIBLE_DEVICES=0 fairseq-generate $DATA_ROOT \
    --path $SAVE_DIR/speechre_conll04_part_part_6/ckpts/checkpoint_best.pt \
    --results-path $SAVE_DIR/speechre_conll04_part_part_6/results/ \
    --user-dir $IWSLT_ROOT/fairseq_modules \
    --task speech_to_text_iwslt21 \
    --gen-subset test_conll04_map_new3 \
    --max-source-positions 960000 --max-tokens 960000 \
    --skip-invalid-size-inputs-valid-test \
    --prefix-size 1 \
    --beam 5
```

### Step 7.2: Compute Relation Extraction F1 Score
```bash
python scripts/compute_re.py
```
This extracts the relation triplets and reports Precision, Recall, and Micro/Macro F1 metrics against the ground truth.

 ### 1. Do you run just one or both?

  If you choose the 2-Step Setup, you MUST run BOTH, in order:
  1. First run Step 1 (lna_ed_adapt_2step_1.yaml).
  2. Then run Step 2 (lna_ed_adapt_2step_2.yaml).

  Notice line 43 in lna_ed_adapt_2step_2.yaml:43:

    checkpoint:
      finetune_from_model: ${env:SAVE_DIR}/lna_ed_adapt_2step_1/ckpts/checkpoint_best.pt

  Step 2 explicitly loads the checkpoint produced by Step 1. It cannot run without Step 1.

  (Alternatively, if you do not want the 2-step setup, you can run the single-step config lna_ed_adapt_conll04.yaml, which trains everything
  in one single session).
  ──────
  ### 2. Why are there two steps? What is the difference?

  When you connect a pre-trained Wav2Vec audio encoder to a pre-trained BART text decoder, they speak different "languages" (Wav2Vec outputs
  continuous audio vectors, while BART expects linguistic tokens).

  Between them sits a Length Adaptor (3-layer CNN) and an Adapter layer. At the start, these adaptor weights are randomly initialized.
    Audio ──► [Wav2Vec 2.0] ──► [Length Adaptor + Adapter] ──► [BART Text Decoder] ──► Text
                                 (Randomly initialized)

  If you immediately train the BART decoder with random adaptor weights, random gradients will corrupt BART's pre-trained language knowledge
  (catastrophic forgetting). The two steps prevent this:
  ──────
  ### Comparison: Step 1 vs. Step 2

   Feature            │ Step 1 (2step_1.yaml)                                       │ Step 2 (2step_2.yaml)
  ────────────────────┼─────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────
   Purpose            │ Adaptor Warmup: Align audio features into BART's text space │ Joint Fine-Tuning: Optimize speech recognition
   Duration           │ Short (~4 epochs / 5,676 updates)                           │ Long (~16 epochs / 22,704 updates)
   Learning Rate      │ Higher (5e-4) to learn new adaptors quickly                 │ Lower (1e-4) for careful fine-tuning
   Text Decoder       │ 100% FROZEN (embeddings, self-attn, cross-attn, norms, FFN) │ Partially UNFROZEN (cross-attn & layer-norms train)
   Speech Encoder     │ FROZEN (all 24 Transformer layers)                          │ Partially UNFROZEN (self-attention & layer-norms train)
   Trained Parameters │ ONLY the Length Adaptor & Adapter                           │ Length Adaptor + Adapter + Attention layers
  ──────
  ### Summary Workflow for the 2-Step Pre-training:
    cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT

    # Step 1: Train ONLY the adaptors (entire decoder and wav2vec frozen)
    python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
        --config-dir config/ \
        --config-name lna_ed_adapt_2step_1.yaml
    
    # Step 2: Unfreeze cross-attention and fine-tune jointly
    python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
        --config-dir config/ \
        --config-name lna_ed_adapt_2step_2.yaml

  The final checkpoint produced by Step 2 ($SAVE_DIR/lna_ed_adapt_2step_2/ckpts/checkpoint_best.pt) is then used as load_pretrained_asr_from
  for Stage 2 (SpeechRE).