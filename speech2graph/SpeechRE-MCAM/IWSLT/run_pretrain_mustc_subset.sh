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

export CUDA_HOME=/usr/local/cuda-12.1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}   # đổi theo GPU muốn dùng
NGPU=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

mkdir -p $IWSLT_ROOT/logs
mkdir -p $SAVE_DIR/lna_ed_adapt_mustc_subset/ckpts


echo "Starting ASR pretraining with the MuST-C subset..."
python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
    --config-dir $IWSLT_ROOT/config/ \
    --config-name lna_ed_adapt_mustc_subset.yaml \
    distributed_training.distributed_world_size="$NGPU" "$@" \
    2>&1 | tee $IWSLT_ROOT/logs/mustc_subset.train.log
