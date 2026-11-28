#!/bin/bash
# Pre-training script for SpeechRE-MCAM using MuST-C ASR
set -e

export Prefix=/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM
export IWSLT_ROOT=$Prefix/IWSLT
export FAIRSEQ_ROOT=$Prefix/fairseq
export WAV2VEC_ROOT=$IWSLT_ROOT/Pre-trained_models/Wav2Vec
export WAV2VEC_BASE=$IWSLT_ROOT/Pre-trained_models/Wav2Vec-base
export BART_ROOT=$IWSLT_ROOT/Pre-trained_models/BART-large
export BART_BASE=$IWSLT_ROOT/Pre-trained_models/BART-base
export REBEL_ROOT=$IWSLT_ROOT/Pre-trained_models/REBEL-large
export DATA_ROOT=$IWSLT_ROOT/Data
export SAVE_DIR=$IWSLT_ROOT/Save
export HYDRA_FULL_ERROR=1

export CUDA_HOME=/usr/local/cuda-12.1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

mkdir -p $IWSLT_ROOT/logs
mkdir -p $SAVE_DIR/lna_ed_adapt_mustc/ckpts

echo "Starting ASR Pretraining with MuST-C dataset..."
python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
    --config-dir $IWSLT_ROOT/config/ \
    --config-name lna_ed_adapt_mustc.yaml \
    | tee $IWSLT_ROOT/logs/pretrain_mustc.log 2>&1
