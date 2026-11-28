# SpeechRE-MCAM: kham pha repo va huong dan huan luyen

Tai lieu nay tom tat repo tai `/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM`, muc dich cua cac nhanh thu muc quan trong va cach chay huan luyen theo code/config hien co.

## 1. Muc dich cua repo

SpeechRE-MCAM la pipeline **Speech Relation Extraction (SpeechRE)**: nhan audio tieng noi va sinh chuoi quan he theo format triplet, vi du:

```text
<triplet> Radio Reloj Network <subj> Havana <obj> OrgBased_In
```

Mo hinh duoc xay tren:

- encoder audio Wav2Vec 2.0;
- decoder tu mo hinh BART/mBART;
- length adaptor de rut gon chuoi dac trung audio;
- cross-modal entity alignment trong encoder;
- label-smoothed cross entropy lam loss;
- Fairseq fork da duoc sua de ho tro task/model SpeechRE.

README goc chi ro cac diem sua chinh:

- model: `IWSLT/fairseq_modules/models/wav2triplet_s2t.py`;
- CE loss (Cho tác vụ nhận diện entity - action): `fairseq/fairseq/criterions/label_smoothed_cross_entropy.py`;
- CTC loss (Cho tác vụ encode đặc trưng âm thanh): `/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/fairseq/fairseq/criterions/ctc.py`
- KL loss (Ép cho lớp học đặc trưng âm thanh đưa ra đặc trưng đủ tốt để lớp decoder có thể giải mã với phân bố các token đầu ra càng gần với phân bố đầu ra với đặc trưng text nhất có thể): `/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/fairseq_modules/models/wav2triplet_s2t.py`
- CL loss: (Cho tác vụ biểu diễn speech feature -> text space tương ứng)
- alignment: ham `Alignment_forward` trong `fairseq/fairseq/transformer.py`;
- config mau: `IWSLT/config/speechre_tacred_part_part.yaml`;
- script mau: `IWSLT/run_train.sh`.


## 2. Cay thu muc va vai tro

```text
SpeechRE-MCAM/
├── IWSLT/
│   ├── config/                 Config train/fine-tune SpeechRE va IWSLT
│   ├── config_conll/           Config cac bien the tren CoNLL04
│   ├── config_tacred/          Config cac bien the tren TACRED
│   ├── config_re-tacred/       Config cac bien the tren RE-TACRED
│   ├── Data/                   TSV, vocabulary, tokenizer va cac file dataset Fairseq
│   │   ├── bartbase/            Vocabulary/tokenizer BART cho bien the base (bart là mô hình được học theo kiểu self-sup, và đây là các tokenizer của nó)
│   │   └── bartre/              Vocabulary/tokenizer BART cho relation extraction (là tokenizer phục vụ trực tiếp cho task relation extraction)
│   ├── fairseq_modules/        Code plugin duoc nap qua common.user_dir
│   │   ├── data/                Dataset/augmentation audio tuy bien
│   │   ├── models/              Model Wav2Vec-to-sequence SpeechRE
│   │   └── tasks/               Task speech_to_text_iwslt21 tuy bien
│   ├── Pre-trained_models/      Noi dat checkpoint pretrained
│   │   └── BART-large/          Thu muc BART; ban checkout hien tai chua day du
│   ├── scripts/                Tien xu ly, tokenizer, prepare Wav2Vec, score va segmentation
│   │   ├── filtering/           Loc/chuan hoa TSV
│   │   └── segmentation/        Tach audio, lay prediction va cham diem segmentation
│   ├── environment.yml          Conda environment goc (Python 3.8.6, PyTorch 1.8.1)
│   ├── run_train.sh             Script train mau, dang dung path may tac gia
│   ├── run_train_test.sh        Script train test tren mot GPU, cung dung path may tac gia
│   ├── speechre.sh              Script generate/evaluate bang checkpoint
│   ├── input.py, output.py      Tien ich xu ly input/output
│   ├── Test_1.py                Script test/thu nghiem
│   └── README.md                Huong dan IWSLT goc va cac thi nghiem
├── fairseq/                    Fairseq fork da sua, la engine train chinh
│   ├── fairseq/                 Python package core
│   │   ├── criterions/          Loss functions, trong do co label smoothing
│   │   ├── data/                Dataset/audio loader va iterator
│   │   ├── models/              Cac model Fairseq/Wav2Vec/BART
│   │   ├── tasks/               Task registry
│   │   ├── modules/             Layer/module dung chung
│   │   ├── distributed/         Ho tro multi-GPU/distributed training
│   │   └── transformer.py       Transformer va logic alignment tuy bien
│   ├── fairseq_cli/             Entry point `hydra_train.py`, `train.py`, generate...
│   ├── fairseq/config/           Default Hydra config
│   ├── examples/                Vi du task/model cua Fairseq
│   ├── tests/                   Test Fairseq
│   └── setup.py                 Cai package Fairseq editable
├── TTS/                        Ma/du lieu Mozilla TTS dung de tao audio dataset tong hop
│   └── Mozilla/
│       ├── data/CONLL04/         Du lieu/phu tro CoNLL04 cho TTS
│       └── TTS/                  Source va dependency cua Mozilla TTS
├── apex/                       NVIDIA Apex vendored, phuc vu FP16/fused CUDA kernels
├── wav2triplet_s2t.py          Ban copy/model bien the o root; code train thuc te thuong nap tu IWSLT/fairseq_modules
├── audio_utils.py              Tien ich xu ly audio
├── test.py                     Script thu nghiem/xu ly dataset
├── test_tmp.py                 Script thu nghiem tam, co nhieu absolute path cu
├── test_tmp_wav.py             Script thu nghiem audio
├── train_raw_new_11.tsv        TSV trung gian
└── README.md                   Mo ta dataset SpeechRE va link tai dataset TTS
```

`fairseq/` va `apex/` la cac dependency duoc copy vao repo, khong nen xem nhu dataset. Cac thu muc con rat lon trong `apex/` chu yeu la CUDA extension, fused optimizer, AMP va test cua NVIDIA Apex.

## 3. Du lieu va checkpoint

### Dataset

README root cung cap cac goi:

- `conll04.tgz`;
- `re-tacred(train_part).tgz`;
- `re-tacred(dev&test_part).tgz`.

Dataset Fairseq can co dang:

```text
DATA_ROOT/
├── train_conll04.tsv
├── dev_conll04.tsv
├── test_conll04.tsv
├── train_re-tacred_top10.tsv
├── dev_re-tacred_top10.tsv
├── test_re-tacred_top10.tsv
└── audio/
    ├── train/*.wav
    ├── dev/*.wav
    └── test/*.wav
```

Moi dong TSV chua `id`, `audio`, `duration_ms`, `n_frames`, `tgt_text`, `speaker`, `tgt_lang`. Truong `audio` phai tro toi file WAV 16 kHz va co the kem offset/end frame theo format Fairseq.

Trong checkout hien tai, `IWSLT/Data/` co TSV va vocabulary nhung **khong co thu muc audio**. `IWSLT/Pre-trained_models/` cung chi co mot phan `BART-large` (co `vocab.bpe` va `NOTE`), khong co day du Wav2Vec/BART checkpoint. Do do repo chua the train ngay chi voi cac file dang co.

### Pretrained model can co

- Wav2Vec 2.0: `wav2vec_vox_960h_pl.pt`, dat trong `$WAV2VEC_ROOT`.
- BART/mBART decoder: dat trong `$BART_ROOT` theo format ma model Fairseq mong doi.
- Mot so ban model hien tai con load them checkpoint ASR bang absolute path:
  `/mnt/chongqinggeminiceph1fs/geminicephfs/pr-training-mt/liangzhang/SpeechRE/IWSLT/Save/load_model/checkpoint_ASR_8.pt`.
  Path nay khong ton tai trong workspace hien tai. Can cung cap checkpoint tuong ung hoac sua code de dung bien moi truong/duong dan tuong doi.

## 4. Cai dat moi truong

Moi truong goc duoc mo ta trong `IWSLT/environment.yml`:

```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM
conda env create -f IWSLT/environment.yml
conda activate speechre
```

Neu ten environment da ton tai, dung `conda env update -f IWSLT/environment.yml` thay cho lenh tao moi.

Cai Fairseq fork trong repo:

```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/fairseq
pip install --editable .
```

Apex la tuy chon can thiet cho mot so duong di FP16/fused CUDA. Ban vendored da co san tai `apex/`, nhung viec build phu thuoc CUDA/PyTorch. Neu can build:

```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/apex
pip install -v --no-cache-dir --global-option="--cpp_ext" --global-option="--cuda_ext" .
```

Moi truong goc rat cu: Python 3.8.6, PyTorch 1.8.1, torchaudio 0.8.1, CUDA toolkit 10.2. Neu dung stack moi hon, co the phat sinh loi tuong thich voi Fairseq fork nay.

## 5. Chuan bi bien moi truong

Dat cac bien truoc khi train. Vi du dung thu muc trong workspace:

```bash
export REPO=/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM
export IWSLT_ROOT=$REPO/IWSLT
export FAIRSEQ_ROOT=$REPO/fairseq
export DATA_ROOT=$IWSLT_ROOT/Data
export SAVE_DIR=$REPO/Save
export WAV2VEC_ROOT=$IWSLT_ROOT/Pre-trained_models/Wav2Vec
export BART_ROOT=$IWSLT_ROOT/Pre-trained_models/BART-large
export HYDRA_FULL_ERROR=1
export PYTHONPATH=$FAIRSEQ_ROOT:$REPO:$PYTHONPATH
mkdir -p "$SAVE_DIR" "$WAV2VEC_ROOT"
```

Kiem tra nhanh truoc khi chay:

```bash
test -f "$WAV2VEC_ROOT/wav2vec_vox_960h_pl.pt" || echo "Thieu Wav2Vec checkpoint"
test -f "$DATA_ROOT/train_conll04.tsv" || echo "Thieu train_conll04.tsv"
test -d "$DATA_ROOT/audio" || echo "Thieu DATA_ROOT/audio"
python -c "import torch, fairseq; print(torch.__version__, fairseq.__file__)"
```

## 6. Chay huan luyen

### CoNLL04

Config phu hop la `IWSLT/config/speechre_conll_part_part.yaml`, dung:

```bash
cd "$REPO"
CUDA_VISIBLE_DEVICES=0 python "$FAIRSEQ_ROOT/fairseq_cli/hydra_train.py" \
  --config-dir "$IWSLT_ROOT/config" \
  --config-name speechre_conll_part_part.yaml
```

Config nay su dung:

- train: `train_conll04`;
- validation: `dev_conll04`;
- batch size: 8;
- `max_tokens: 480000`;
- learning rate: `1e-4`;
- `max_update: 22704`;
- FP16 va label smoothing `0.2`;
- checkpoint: `$SAVE_DIR/speechre_conll_part_part/ckpts/`.

Neu muon dung cac bien the, chon config tu `IWSLT/config_conll/`, vi du `speechre_conll_part_part_map.yaml` hoac `speechre_conll_part_part_loss1.yaml`.

### RE-TACRED

Config mau top-10 la `IWSLT/config_re-tacred/re-tacred_top10_part_part.yaml`:

```bash
cd "$REPO"
CUDA_VISIBLE_DEVICES=0 python "$FAIRSEQ_ROOT/fairseq_cli/hydra_train.py" \
  --config-dir "$IWSLT_ROOT/config_re-tacred" \
  --config-name re-tacred_top10_part_part.yaml
```

Config nay su dung `train_re-tacred_top10` va `dev_re-tacred_top10`, `update_freq: [16]`, va luu checkpoint vao `$SAVE_DIR/re-tacred_top10_part_part/ckpts/`.

Co the chon cac config `*_20.yaml`, `*_40.yaml`, `*_60.yaml`, `*_80.yaml`; cac file nay tro toi subset du lieu tuong ung va thuong dung cung entrypoint.

### Dung script mau cua repo

`IWSLT/run_train.sh` goi:

```bash
/opt/conda/bin/python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
  --config-dir $IWSLT_ROOT/config/ \
  --config-name speechre_tacred_part_part.yaml
```

Tuy nhien script dang co `export Prefix= ...` va `run_train_test.sh` dang tro den may cu. Can sua cac bien path truoc khi dung, hoac dung lenh explicit o tren.

## 7. Resume, generate va theo doi

Fairseq tu dong resume neu `checkpoint.save_dir` da co checkpoint. Co the xem log TensorBoard tai thu muc `tb_logs/` duoc khai bao trong config:

```bash
tensorboard --logdir "$SAVE_DIR"
```

Generate sau khi train, vi du CoNLL04:

```bash
fairseq-generate "$DATA_ROOT" \
  --path "$SAVE_DIR/speechre_conll_part_part/ckpts/checkpoint_best.pt" \
  --results-path "$SAVE_DIR/speechre_conll_part_part/results" \
  --user-dir "$IWSLT_ROOT/fairseq_modules" \
  --task speech_to_text_iwslt21 \
  --gen-subset test_conll04 \
  --max-source-positions 960000 --max-tokens 960000 \
  --skip-invalid-size-inputs-valid-test --prefix-size 1 \
  --beam 5
```

`IWSLT/scripts/compute_re.py`, `format_generation_output.py` va `score_generation.py` dung de format va tinh metric relation extraction sau buoc generate.

## 8. Loi/blocker can luu y tren workspace hien tai

1. Chua co audio trong `IWSLT/Data/`, trong khi TSV tro toi audio. Can giai nen dataset vao `DATA_ROOT` va sua duong dan audio trong TSV neu can.
2. Chua co Wav2Vec checkpoint day du; `IWSLT/Pre-trained_models/` hien chi co mot phan BART.
3. `wav2triplet_s2t.py` o root va ban trong `IWSLT/fairseq_modules/models/` cung load `checkpoint_ASR_8.pt` bang absolute path may tac gia. Day la blocker quan trong truoc khi model khoi tao.
4. `fairseq/fairseq/data/audio/speech_to_text_dataset.py` cung con mot bien `Prefix` tro den filesystem cu. Kiem tra va sua neu loader khong resolve duoc audio path.
5. Config bat `fp16: True`; can GPU/CUDA va stack PyTorch tuong thich. Khi debug CPU, co the tam tat FP16 trong mot ban sao config, nhung khong phai cau hinh benchmark goc.
6. Khong nen chay cac script `test.py`, `test_tmp.py`, `test_tmp_wav.py` nhu entrypoint train; chung la script thu nghiem va chua nhieu absolute path cu.

## 9. Trinh tu khuyen nghi de chay thanh cong

1. Tao environment theo `IWSLT/environment.yml` va cai editable `fairseq`.
2. Tai/giai nen Wav2Vec, BART va dataset; xac nhan audio 16 kHz.
3. Bo sung checkpoint ASR ma `wav2triplet_s2t.py` dang load, hoac sua model de nhan path qua config/environment.
4. Tao/cap nhat cac bien `IWSLT_ROOT`, `FAIRSEQ_ROOT`, `DATA_ROOT`, `WAV2VEC_ROOT`, `BART_ROOT`, `SAVE_DIR`.
5. Chay truoc config CoNLL04 voi mot GPU de kiem tra data/model registration.
6. Khi smoke test thanh cong, dieu chinh `CUDA_VISIBLE_DEVICES`, `update_freq` va `dataset.num_workers` theo so GPU/CPU thuc te.
7. Kiem tra checkpoint va metric, sau do generate test set va chay script tinh relation extraction.
