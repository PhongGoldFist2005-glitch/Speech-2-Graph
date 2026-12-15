#! /bin/bash
set -o pipefail

source /sdd/Dubaoset/src/Phong/Graph/env.sh      # để có ROOT, cache, CUDA...

export Prefix=/sdd/Dubaoset/src/Phong/Graph/speech2graph/SpeechRE-MCAM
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

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,2}   # đổi theo GPU muốn dùng
NGPU=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

mkdir -p $IWSLT_ROOT/logs
# Task 30% không áp dụng cho finetune
python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
    --config-dir $IWSLT_ROOT/config/ \
    --config-name speechre_tacred_part_part.yaml \
    distributed_training.distributed_world_size=$NGPU \
    2>&1 | tee $IWSLT_ROOT/logs/finetune_speechre_task_ver_3.train.log
