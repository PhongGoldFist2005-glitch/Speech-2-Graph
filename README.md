# SpeechRE-MCAM: Hướng dẫn cài môi trường (bản cuối)

Môi trường `speechre`: Python 3.8, PyTorch 2.4.1 + CUDA 12.1, fairseq của repo SpeechRE-MCAM.
Toàn bộ cache và env nằm trong `.cache` của thư mục project, **không ghi vào `~/.cache` hay `~/.conda`**.

Đường dẫn dùng trong tài liệu (đổi `ROOT` nếu đặt chỗ khác):

```
ROOT = /sdd/Dubaoset/src/Phong/Graph
├── env.sh
├── speechre.yml
├── requirements_pip.txt
├── third_party/WavAugment/          # cài từ GitHub (Bước 7)
├── speech2graph/SpeechRE-MCAM/      # code project
│   ├── fairseq/                     # fairseq bản của repo (Bước 8)
│   └── IWSLT/run_train.sh
└── .cache/
    ├── conda_pkgs/  pip/  uv/  hf/  torch/  xdg/  tmp/
    └── envs/speechre/               # conda env
```

---

## Bước 1. Tạo thư mục cache

```bash
cd /sdd/Dubaoset/src/Phong/Graph
mkdir -p .cache/{conda_pkgs,pip,hf,torch,xdg,uv,envs,tmp} third_party
```

## Bước 2. Tạo `env.sh`

```bash
#!/usr/bin/env bash
export ROOT="/sdd/Dubaoset/src/Phong/Graph"

export CONDA_PKGS_DIRS="$ROOT/.cache/conda_pkgs"
export CONDA_ENVS_PATH="$ROOT/.cache/envs"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"
export HF_HOME="$ROOT/.cache/hf"
export TORCH_HOME="$ROOT/.cache/torch"
export TRANSFORMERS_CACHE="$HF_HOME"
export TMPDIR="$ROOT/.cache/tmp"
mkdir -p "$TMPDIR"

# CUDA hệ thống (server có /usr/local/cuda-12.3). Chỉ cần khi build extension.
export CUDA_HOME=/usr/local/cuda-12.3
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
```

**Mỗi lần mở terminal mới phải chạy:**

```bash
source /sdd/Dubaoset/src/Phong/Graph/env.sh
conda activate speechre
```

Nếu quên `source env.sh`, conda/pip sẽ ghi cache vào `~/.cache`. Kiểm tra: `echo $CONDA_PKGS_DIRS` phải in ra `.../Graph/.cache/conda_pkgs`.

## Bước 3. Sửa `speechre.yml` trước khi tạo env

File yml gốc là bản build **Linux x86_64**. Sửa trước khi dùng:

1. **Xóa dòng `prefix:`** ở cuối file.
2. **Thêm index PyTorch** vào đầu mục `pip:`:
   ```yaml
   - pip:
       - --extra-index-url https://download.pytorch.org/whl/cu121
   ```
3. **Xóa các dòng `nvidia-*-cu12`** trong `pip:` (torch tự kéo về).
4. **Xóa `cudatoolkit=10.2.89`** (xung đột với torch cu121).
5. **Xóa `augment==0.2`** khỏi `pip:` (đây không phải thư viện cần dùng, xem Bước 7).
6. Bỏ ghim các version lạ: `tqdm==4.70.1`, `psutil==7.2.2`, `certifi==2026...`, `tzdata==2026...`.

## Bước 4. Tạo conda env

```bash
cd /sdd/Dubaoset/src/Phong/Graph
source env.sh
conda env create -f speechre.yml -p $ROOT/.cache/envs/speechre
conda activate speechre
```

Nếu solver chậm, thêm `--solver=libmamba` (cần `conda install -n base conda-libmamba-solver`).

**Nếu báo `CondaEnvException: Pip failed`**: phần conda đã xong, env đã được tạo, chỉ phần pip lỗi. Không tạo lại, làm tiếp Bước 5 và 6.

## Bước 5. Cài PyTorch (từ index PyTorch)

```bash
pip install torch==2.4.1+cu121 torchaudio==2.4.1+cu121 torchvision==0.19.1+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121
```

## Bước 6. Cài các package pip còn lại

Tạo `requirements_pip.txt`:

```text
# --- giữ đúng version (tương thích fairseq cũ / Python 3.8) ---
numpy==1.20.2
pandas==1.2.3
omegaconf==2.0.6
hydra-core==1.0.7
antlr4-python3-runtime==4.8
fairscale==0.3.4
cython==0.29.36
tensorboardx==1.8
bleach==6.1.0
colorama==0.4.6
networkx==3.1
transformers==4.4.2
tokenizers==0.10.3
kagglehub==0.2.9

# --- để pip tự chọn version ---
psutil
jiwer
matplotlib
seaborn
sentencepiece
sacremoses
sacrebleu
soundfile
editdistance
num2words
nltk
joblib
regex
gdown
kaggle
beautifulsoup4
ninja
portalocker
pyyaml
sympy
tabulate
tqdm
click
```

```bash
pip install -r requirements_pip.txt
```

Ghi chú:

- Nhiều package trong danh sách đã có từ phần conda của yml, pip sẽ bỏ qua nếu đã đủ. Liệt kê ở đây để cài được cả khi phần conda không đầy đủ.
- Đừng nâng `pip` (đang là 20.3.3): pip mới từ chối metadata của `omegaconf==2.0.6`.
- Không trộn `conda install` và `pip install` cho cùng một package Python.
- `deepspeed` cố ý không có trong danh sách, xem Bước 10.

## Bước 7. Cài WavAugment (import là `augment`)

Code dùng `from augment import EffectChain`, thuộc thư viện **WavAugment** của Facebook, **không có trên PyPI**. Đừng cài bằng `pip install augment` hay `augment==0.2` từ PyPI: bản đó là thư viện Python 2 khác và gây lỗi `AttributeError: 'function' object has no attribute 'func_code'`.

Gỡ bản sai nếu có:

```bash
pip uninstall -y augment
rm -f $CONDA_PREFIX/lib/python3.8/site-packages/augment.py
```

Cách A: tải zip, không cần git (tránh lỗi `git rev-parse HEAD`):

```bash
pip install https://github.com/facebookresearch/WavAugment/archive/refs/heads/main.zip
```

(báo 404 thì đổi `main` thành `master`)

Cách B: clone thủ công rồi cài từ thư mục local:

```bash
cd $ROOT/third_party
git clone https://github.com/facebookresearch/WavAugment.git
cd WavAugment
pip install --no-build-isolation --no-deps .
```

Nếu git báo `dubious ownership` hoặc exit code 128: `git config --global --add safe.directory '*'`.

Cách C: server không ra được GitHub: tải zip ở máy khác, `scp` lên `third_party/`, `unzip`, rồi `pip install --no-build-isolation --no-deps .` trong thư mục đã giải nén.

Kiểm tra:

```bash
cd /tmp
python -c "import augment; print(augment.__file__)"
python -c "from augment import EffectChain; print('ok')"
```

In `ok` là đúng. Nếu vẫn lỗi `func_code` nghĩa là còn file `augment.py` cũ, quay lại bước gỡ bản sai.

## Bước 8. Cài fairseq của repo

Project dùng fairseq **đi kèm trong repo**, không phải bản PyPI. Thiếu sẽ báo `No module named 'fairseq'`.

```bash
cd $ROOT/speech2graph/SpeechRE-MCAM
ls fairseq                                   # nếu rỗng: git submodule update --init --recursive

cd fairseq
pip install --no-build-isolation -e .
python setup.py build_ext --inplace
```

Kiểm tra:

```bash
cd /tmp
python -c "import fairseq; print(fairseq.__version__, fairseq.__file__)"
```

`__file__` phải trỏ vào `.../SpeechRE-MCAM/fairseq/fairseq/__init__.py`. Không chạy `pip install fairseq` từ PyPI.

## Bước 9. CUDA / `nvcc` (chỉ khi cần build extension)

Chạy train/inference bình thường **không cần** `nvcc` (torch pip tự mang CUDA runtime 12.1). Cần driver: `nvidia-smi` hiển thị CUDA Version >= 12.1.

Server có `/usr/local/cuda-12.3`, đã cấu hình trong `env.sh` (Bước 2). Nếu bị lỗi mismatch 12.3 vs 12.1: `export DS_SKIP_CUDA_CHECK=1`.

Muốn khớp tuyệt đối với torch, cài nvcc 12.1 vào env rồi đổi phần CUDA trong `env.sh`:

```bash
conda install -c "nvidia/label/cuda-12.1.0" cuda-nvcc cuda-cudart-dev -y
```

```bash
export CUDA_HOME="$ROOT/.cache/envs/speechre"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$LD_LIBRARY_PATH"
```

## Bước 10. DeepSpeed (tùy chọn)

Dùng để train model lớn đa GPU. Kiểm tra project có dùng không:

```bash
grep -rn "deepspeed" --include="*.py" --include="*.sh" --include="*.yaml" --include="*.json" $ROOT/speech2graph | head
```

Không có kết quả thì bỏ qua. Nếu cần (đã có `nvcc` ở Bước 9):

```bash
DS_BUILD_OPS=0 pip install deepspeed
```

Bản `0.3.14` trong yml gốc rất cũ, có thể không tương thích torch 2.4.1; thử `deepspeed==0.14.*`.

## Bước 11. Kiểm tra toàn bộ

```bash
source $ROOT/env.sh
conda activate speechre

which python && python -V       # .../Graph/.cache/envs/speechre/bin/python, 3.8.x
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# mong đợi: 2.4.1+cu121 12.1 True

python -c "import fairseq, transformers, jiwer, kagglehub, matplotlib, seaborn, psutil, soundfile, editdistance, sentencepiece, sacrebleu, omegaconf, hydra; print('ok')"
python -c "from augment import EffectChain; print('augment ok')"

du -sh $ROOT/.cache/*
```

## Bước 12. Chạy train

### Tải dữ liệu và mô hình từ Hugging Face

| Repo Hugging Face | File cần tải | Thư mục sau khi giải nén |
| --- | --- | --- |
| [Speech2Graph Dataset](https://huggingface.co/datasets/PhongGoldFish/Speech2Graph) | `data.zip` | `IWSLT/Data/` |
| [IWSLT Models](https://huggingface.co/PhongGoldFish/iwslt-models) | `pre-trained_models.zip` | `IWSLT/Pre-trained_models/` |

Dùng [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) và `bsdtar`. Repo model là riêng tư. Xin quyền truy cập từ chủ repo, rồi chạy `hf auth login` với token có quyền đọc. Hai file ZIP và dữ liệu đã giải nén cần khoảng 200 GB dung lượng trống.

Sau khi nạp `env.sh` ở Bước 2, tải và giải nén bằng các lệnh dưới đây.

```bash
iwslt_dir="$ROOT/speech2graph/SpeechRE-MCAM/IWSLT"
hf download PhongGoldFish/Speech2Graph data.zip --repo-type dataset --local-dir "$iwslt_dir/downloads"
hf download PhongGoldFish/iwslt-models pre-trained_models.zip --local-dir "$iwslt_dir/downloads"

bsdtar -xf "$iwslt_dir/downloads/data.zip" -C "$iwslt_dir" --strip-components 8
bsdtar -xf "$iwslt_dir/downloads/pre-trained_models.zip" -C "$iwslt_dir" --strip-components 8
```

`--strip-components 8` bỏ tiền tố đường dẫn của máy tạo ZIP để hai thư mục được đặt trực tiếp trong `IWSLT/`.

Cấu hình CoNLL04 mặc định còn cần checkpoint ASR ở `IWSLT/Save/lna_ed_adapt_mustc_ver_3/ckpts/checkpoint.best_loss_0.00.pt`. Bạn có thể dùng checkpoint từ lượt pretrain MuST-C hoặc tải `trained_model.zip` từ cùng repo model và chỉ giải nén checkpoint cần dùng.

```bash
hf download PhongGoldFish/iwslt-models trained_model.zip --local-dir "$iwslt_dir/downloads"
archive_prefix=sdd/Dubaoset/src/Phong/Graph/speech2graph/SpeechRE-MCAM/IWSLT
asr_checkpoint=Save/lna_ed_adapt_mustc_ver_3/ckpts/checkpoint.best_loss_0.00.pt
bsdtar -xf "$iwslt_dir/downloads/trained_model.zip" -C "$iwslt_dir" --strip-components 8 \
  "$archive_prefix/$asr_checkpoint"
```

Nếu dùng checkout ở đường dẫn khác, cập nhật đường dẫn `source` và biến `Prefix` trong `IWSLT/run_train.sh`. Kiểm tra cột `audio` trong hai file TSV train/validation để các đường dẫn trỏ đến audio đã giải nén.

### Khởi động train

Script ghi log bằng `tee` vào `logs/`, thư mục phải tồn tại trước:

```bash
cd $ROOT/speech2graph/SpeechRE-MCAM/IWSLT
mkdir -p logs
bash run_train.sh
```

---

## Lỗi thường gặp


| Lỗi                                                                                             | Nguyên nhân / Cách xử lý                                                                  |
| ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| `No matching distribution found for torch==2.4.1+cu121`                                          | Thiếu`--extra-index-url https://download.pytorch.org/whl/cu121`. Xem Bước 3 và 5.          |
| `CondaEnvException: Pip failed`                                                                  | Phần conda đã xong. Làm tiếp Bước 5, 6 thủ công.                                      |
| `PackagesNotFoundError` / `ResolvePackageNotFound`                                               | yml ghim bản build Linux x86_64. Chạy đúng OS hoặc bỏ phần build.                       |
| `libcudart.so.10.2` not found                                                                    | Dư`cudatoolkit=10.2`: `conda remove cudatoolkit`.                                             |
| `torch.cuda.is_available()` là `False`                                                          | Driver quá cũ (cần CUDA >= 12.1) hoặc cài nhầm torch CPU.                                |
| Cache vẫn ghi vào`~/.cache`                                                                    | Quên`source env.sh`.                                                                          |
| `No module named 'fairseq'`                                                                      | Chưa cài fairseq của repo. Xem Bước 8.                                                    |
| `tee: .../logs/xxx.train.log: No such file or directory`                                         | Chưa có thư mục`logs`. `mkdir -p logs` (Bước 12).                                        |
| `No module named 'psutil'` (hoặc `jiwer`, `kagglehub`, `matplotlib`, `seaborn`, `transformers`) | Chưa cài đủ phần pip.`pip install -r requirements_pip.txt` (Bước 6).                    |
| `AttributeError: ... 'func_code'` khi `from augment import EffectChain`                          | Cài nhầm`augment` từ PyPI. Làm lại Bước 7 (WavAugment).                                 |
| `git rev-parse HEAD` exit status 128 khi cài từ GitHub                                         | Dùng cài từ file zip (Bước 7, cách A) hoặc`safe.directory`.                             |
| `deepspeed` lỗi build                                                                           | Chưa có`nvcc` (Bước 9) hoặc bỏ deepspeed.                                                |
| `AttributeError`/`TypeError` trong fairseq khi chạy                                             | fairseq cũ viết cho torch 1.x, có thể lệch với torch 2.4.1. Gửi traceback để xử lý. |
| Lỗi liên quan`torchaudio` / `sox_effects` khi dùng augment                                    | WavAugment dùng sox effects; cần`sox` (có trong yml) và torchaudio khớp torch.            |

## Ghi chú

- Khi kiểm tra bằng script quét import, các tên `asr`, `audio`, `filtering_utils`, `fairseq_modules`, `speech_to_text` là **module nội bộ của repo**, không phải package pip, bỏ qua.
- Env + cache nặng vài GB, kiểm tra `df -h /sdd`.
- Nên thêm `.cache/` và `third_party/` vào `.gitignore` nếu dùng git.
- Conda vẫn có thể ghi file rất nhỏ `~/.conda/environments.txt`. Muốn tránh: `export CONDARC="$ROOT/.condarc"`.
- Dọn cache: `conda clean -a -y` và `pip cache purge`.
