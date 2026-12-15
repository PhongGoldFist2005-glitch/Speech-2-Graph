#!/usr/bin/env bash
export ROOT="/sdd/Dubaoset/src/Phong/Graph"

export CONDA_PKGS_DIRS="$ROOT/.cache/conda_pkgs"   # cache gói conda
export CONDA_ENVS_PATH="$ROOT/.cache/envs"         # env mặc định cũng nằm ở đây
export PIP_CACHE_DIR="$ROOT/.cache/pip"            # cache pip
export UV_CACHE_DIR="$ROOT/.cache/uv"              # cache uv
export XDG_CACHE_HOME="$ROOT/.cache/xdg"           # cache chung các tool
export HF_HOME="$ROOT/.cache/hf"                   # HuggingFace
export TORCH_HOME="$ROOT/.cache/torch"             # PyTorch
export TRANSFORMERS_CACHE="$HF_HOME"
export TMPDIR="$ROOT/.cache/tmp"                   # file tạm (tránh đầy /tmp)
mkdir -p "$TMPDIR"