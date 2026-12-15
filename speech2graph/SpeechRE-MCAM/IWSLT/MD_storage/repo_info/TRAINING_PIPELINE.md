# SpeechRE-MCAM Training Pipeline & Workflow Guide

Tài liệu này giải thích chi tiết file [`run_train.sh`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/run_train.sh), các file liên quan cần chạy để huấn luyện mô hình, và toàn bộ pipeline End-to-End Speech Relation Extraction (SpeechRE).

---
WAV2VEC: https://github.com/XMUDeepLIT/SpeechRE-MCAM/blob/main/fairseq/examples/wav2vec/README.md
BART:https://aclanthology.org/2020.acl-main.703.pdf (Confirmed)
## 1. Phân tích `run_train.sh`

File [`run_train.sh`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/run_train.sh) là script khởi chạy huấn luyện chính:

```bash
#! /bin/bash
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

python $FAIRSEQ_ROOT/fairseq_cli/hydra_train.py \
    --config-dir $IWSLT_ROOT/config/ \
    --config-name speechre_tacred_part_part.yaml \
    | tee $IWSLT_ROOT/logs/10990.train.log 2>&1
```

### Các biến môi trường chính:
- `Prefix`: Thư mục gốc dự án (`SpeechRE-MCAM`).
- `IWSLT_ROOT`: Thư mục chứa code tác vụ IWSLT, config, modules và dữ liệu.
- `FAIRSEQ_ROOT`: Bản Fairseq tùy biến (fork) dùng làm core engine.
- `WAV2VEC_ROOT`: Chứa checkpoint pre-trained Wav2Vec 2.0 (ví dụ `libri960_big.pt` hoặc `wav2vec_vox_960h_pl.pt`).
- `BART_ROOT`: Chứa checkpoint pre-trained BART decoder (`BART-large` gồm `model.pt`, `dict.txt`, `encoder.json`, `vocab.bpe`).
- `DATA_ROOT`: Chứa các manifest TSV (`*.tsv`), file config dữ liệu (`config.yaml`), và thư mục audio.
- `SAVE_DIR`: Thư mục lưu checkpoint mô hình và TensorBoard logs.

---

## 2. Danh sách các file cần chạy / tham gia vào quá trình huấn luyện

Để train hoàn chỉnh mô hình SpeechRE, hệ thống sử dụng các nhóm file sau:

### A. File khởi chạy chính (Execution Entrypoint)
1. [`IWSLT/run_train.sh`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/run_train.sh): Script wrapper thiết lập biến môi trường và gọi Fairseq Hydra CLI.
2. [`fairseq/fairseq_cli/hydra_train.py`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/fairseq/fairseq_cli/hydra_train.py): Script Python thực thi huấn luyện của Fairseq thông qua cấu hình Hydra.

### B. File cấu hình huấn luyện (Configuration)
- [`IWSLT/config/speechre_tacred_part_part.yaml`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/config/speechre_tacred_part_part.yaml): Config chính được gọi trong `run_train.sh`:
  - Định nghĩa kiến trúc model: `wav2vec_seq2seq_speechre`
  - Định nghĩa task: `speech_to_text_iwslt21`
  - Chỉ định tập dữ liệu: `train_subset: train_conll04_map_new3`, `valid_subset: test_conll04_map_new3`
  - Optimizer: `adam`, LR: `1e-4`, Scheduler: `tri_stage`
  - Criterion: `label_smoothed_cross_entropy` (smoothing: 0.2)
  - Vị trí lưu checkpoint: `${env:SAVE_DIR}/speechre_conll04_part_part_6/ckpts/`
*(Ngoài ra còn có các thư mục cấu hình khác: `config_conll/`, `config_re-tacred/`, `config_tacred/`)*.

### C. Plugin Modules tùy biến (Được nạp động qua `--user-dir`)
Được đặt tại `IWSLT/fairseq_modules/` và được load vào Fairseq khi chạy:
1. [`fairseq_modules/models/wav2triplet_s2t.py`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/fairseq_modules/models/wav2triplet_s2t.py):
   - Đăng ký model `@register_model("wav2vec_seq2seq_speechre")`.
   - Ghép Wav2Vec 2.0 Encoder với BART Decoder.
   - Định nghĩa Length Adaptor (1D CNNs) để nén độ dài chuỗi âm thanh.
   - Tích hợp module Cross-Attention Semantic Alignment (`Rel_compressor`), GRL (Gradient Reversal Layer) và bổ sung các token quan hệ đặc biệt (`<triplet>`, `<subj>`, `<obj>`, `<entity>`, `</entity>`, `<blank>`).
2. [`fairseq_modules/tasks/speech_to_text.py`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/fairseq_modules/tasks/speech_to_text.py):
   - Đăng ký task `@register_task("speech_to_text_iwslt21")`.
   - Quản lý nạp từ điển, khởi tạo dataset, tiền xử lý và sinh batch.
3. [`fairseq_modules/data/`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/fairseq_modules/data/):
   - Quản lý augment âm thanh (pitch, tempo, echo).

### D. Tiền xử lý dữ liệu (Chạy trước khi train nếu dữ liệu thay đổi)
1. [`IWSLT/Data/config_audio_path.py`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/Data/config_audio_path.py): Quét thư mục audio thực tế và cập nhật đường dẫn audio vào các file TSV.
2. [`IWSLT/scripts/prepare_wav2vec.py`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/scripts/prepare_wav2vec.py): Chuẩn bị state_dict của Wav2Vec nếu tải checkpoint thô từ Fairseq hub.

### E. Đánh giá & Suy luận sau khi train (Inference / Evaluation)
1. [`IWSLT/speechre.sh`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/speechre.sh): Chạy lệnh `fairseq-generate` với checkpoint đã train (`checkpoint_best.pt`).
2. [`IWSLT/scripts/compute_re.py`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/scripts/compute_re.py): Bóc tách các triplet từ output sinh ra và tính toán Precision, Recall, F1 Score.
3. [`IWSLT/scripts/format_generation_output.py`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/scripts/format_generation_output.py): Chuẩn hóa text output từ generation log.

---

## 3. Kiến trúc Pipeline Huấn luyện (Training Pipeline)

Pipeline của SpeechRE-MCAM biến đổi trực tiếp từ tín hiệu âm thanh thô thành đồ thị quan hệ dạng text (End-to-End Speech to Relation Triplets):

```
                                  [ Raw Audio (.wav 16kHz) ]
                                               │
                                               ▼
                              ┌─────────────────────────────────┐
                              │     Wav2Vec 2.0 Encoder         │ (Trích xuất đặc trưng âm thanh)
                              └─────────────────────────────────┘
                                               │
                                               ▼
                              ┌─────────────────────────────────┐
                              │      Length Adaptor (CNNs)      │ (Giảm chiều dài chuỗi T -> T/N)
                              └─────────────────────────────────┘
                                               │
                                               ▼
                              ┌─────────────────────────────────┐
                              │    MCAM (Multi-Cross-Attention) │ <─── [ Text Alignment / BART Encoder ]
                              │   Entity & Semantic Alignment   │
                              └─────────────────────────────────┘
                                               │
                                               ▼
                              ┌─────────────────────────────────┐
                              │         BART Decoder            │ (Tự hồi quy sinh tokens)
                              └─────────────────────────────────┘
                                               │
                                               ▼
                              [ Output Relation Triplets String ]
                 Ví dụ: "<triplet> Radio Reloj Network <subj> Havana <obj> Base"
```

### Các bước trong quá trình huấn luyện:

1. **Audio Data Loading & Collation**:
   - Fairseq đọc file TSV (ví dụ: [`train_conll04_map_new3.tsv`](file:///mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/Data/train_conll04_map_new3.tsv)).
   - Load file `.wav` 16 kHz theo offset / n_frames.
   - Áp dụng Data Augmentation (nếu bật: thay đổi tempo, pitch, echo trong config).

2. **Acoustic Encoding & Length Adaptation**:
   - Sóng âm được đưa qua các layer 1D-CNN và Transformer Encoder của Wav2Vec 2.0.
   - `len_adaptor` (3 lớp 1D-CNN với kernel size 3, 3, 3) nén chuỗi thời gian của audio để khớp với không gian chiều dài của token văn bản.

3. **Cross-Modal Semantic Alignment (MCAM)**:
   - Module `Rel_compressor` căn chỉnh không gian biểu diễn giữa text encoder của BART và speech encoder của Wav2Vec.
   - Sử dụng các loss hỗ trợ: CE Loss (nhận diện entity), CTC loss, KL divergence và Gradient Reversal Layer (GRL) giúp encoder học biểu diễn ngữ nghĩa không phụ thuộc vào modality (audio hay text).

4. **Autoregressive Decoding (BART)**:
   - Decoder nhận biểu diễn từ encoder và sinh từng token văn bản.
   - Từ điển của decoder được mở rộng thêm các special tokens quan hệ: `<triplet>`, `<subj>`, `<obj>`, `<entity>`, `</entity>`, `<blank>`.

5. **Optimization & Checkpointing**:
   - Loss function: `label_smoothed_cross_entropy`.
   - Cập nhật gradient với `update_freq` và mixed precision `fp16: True`.
   - Checkpoint được lưu định kỳ theo `save_interval_updates: 50` vào `$SAVE_DIR/speechre_conll04_part_part_6/ckpts/`.

---

## 4. Hướng dẫn các bước chạy Huấn luyện (Step-by-step Run)

### Bước 1: Kích hoạt môi trường Conda
```bash
conda activate speechre
```

### Bước 2: Cài đặt Fairseq (editable mode) nếu chưa cài
```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/fairseq
pip install --editable .
```

### Bước 3: Kiểm tra Checkpoints & Data
Trước khi chạy `run_train.sh`, đảm bảo các file sau đã sẵn sàng:
- **Wav2Vec**: `/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/Pre-trained_models/Wav2Vec/libri960_big.pt`
- **BART**: `/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/Pre-trained_models/BART-large/model.pt`
- **Audio & TSV**: File TSV trong `IWSLT/Data/` trỏ đúng đến file audio `.wav`.

### Bước 4: Chạy huấn luyện
```bash
cd /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT
bash run_train.sh
```

### Bước 5: Theo dõi quá trình huấn luyện
- Log console được lưu tại: `IWSLT/logs/10990.train.log`.
- TensorBoard:
```bash
tensorboard --logdir /mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/Save/speechre_conll04_part_part_6/tb_logs/
```

### Bước 6: Đánh giá mô hình sau khi train
Sử dụng script suy luận:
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

# Tính F1 / Precision / Recall cho quan hệ
python scripts/compute_re.py
```
