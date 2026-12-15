# TASK: Thêm tham số config `entity_ratio` để dùng chung 1 model cho ASR và SpeechRE

## 1. Mục tiêu

Giữ nguyên file/model hiện có (`Wav2Vec2Seq2SeqModModelRE`, đăng ký `wav2vec_seq2seq_speechre`). **Chỉ thêm 1 tham số config `entity_ratio`**:

| `entity_ratio` | Task | Cách lấy entity mask |
|---|---|---|
| `0` (mặc định) | SpeechRE | Như cũ: `get_entity_pos` dựa vào `<entity>` (50268) / `</entity>` (50269) trong `src_text` |
| `> 0` (ví dụ `0.3`) | ASR pretrain | Chọn ngẫu nhiên `entity_ratio` số token hợp lệ của mỗi câu, mỗi token là 1 entity |

Không thêm cờ `task_type`, không tạo file/model/task mới.

## 2. Bối cảnh

- fairseq, task `speech_to_text_iwslt21`, user_dir `${IWSLT_ROOT}/fairseq_modules/`.
- Quy trình: pretrain ASR (MuST-C) -> finetune SpeechRE (CoNLL04) qua `model.load_pretrained_asr_from`.
- ASR (MuST-C) không có `src_text`, không có entity token:
```
id  audio  duration_ms  n_frames  tgt_text  speaker  tgt_lang
ted_767_0 ... I'm going to talk today about energy and climate.  spk.767  en
```
- SpeechRE (CoNLL04) có `src_text` chứa marker:
```
... <entity> John Wilkes Booth </entity> , who assassinated <entity> President Lincoln </entity> , was an actor .
```

## 3. Thay đổi cụ thể (file chứa `Wav2Vec2Seq2SeqModModelRE`)

### 3.1 Config dataclass `Wav2Vec2Seq2SeqModConfig`

```python
entity_ratio: float = field(
    default=0.0,
    metadata={"help": "0: lấy entity mask từ <entity></entity> (speechre). "
                      ">0: random chọn tỉ lệ này số token làm entity (asr)"}
)
```

### 3.2 `__init__`

```python
def __init__(self, encoder, decoder, asr_checkpoint=None, entity_ratio=0.0):
    super().__init__(encoder, decoder)
    assert 0.0 <= entity_ratio <= 1.0, entity_ratio
    self.entity_ratio = entity_ratio
    if asr_checkpoint:
        ...  # giữ nguyên
```

### 3.3 `build_model`

```python
model = Wav2Vec2Seq2SeqModModelRE(
    encoder, decoder, cfg.load_pretrained_asr_from,
    entity_ratio=cfg.entity_ratio,
)
```

### 3.4 Hàm mới (cạnh `get_entity_pos`)

```python
NON_ENTITY_IDS = [0, 1, 2, 50268, 50269, 50270]   # module level

def get_random_entity_mask(self, src_text, ratio):
    non_ent = torch.tensor(NON_ENTITY_IDS, device=src_text.device)
    valid = ~torch.isin(src_text, non_ent)                    # [B, L]
    n_valid = valid.sum(-1)                                   # [B]
    k = (n_valid.float() * ratio).round().long().clamp(min=1)
    k = torch.minimum(k, n_valid.clamp(min=1))
    if self.training:
        score = torch.rand(src_text.shape, device=src_text.device)
    else:   # eval deterministic để valid loss ổn định
        g = torch.Generator(device=src_text.device)
        g.manual_seed(0)
        score = torch.rand(src_text.shape, device=src_text.device, generator=g)
    score = score.masked_fill(~valid, 2.0)
    rank = score.argsort(-1).argsort(-1)
    return (rank < k.unsqueeze(-1)) & valid

def get_entity_mask(self, src_text):
    if self.entity_ratio > 0:
        return self.get_random_entity_mask(src_text, self.entity_ratio)
    return self.get_entity_pos(src_text, start_id=50268, end_id=50269)
```

### 3.5 Thay chỗ gọi

- `forward`: `entity_mask = self.get_entity_mask(src_text)`
- `valid_step_RE`: `entity_mask_M = self.get_entity_mask(src_text)`

Không sửa chỗ nào khác.

## 4. Phần agent phải kiểm tra và xử lý: `src_text` cho MuST-C

`BART_forward` cần `net_input['src_text']` và `src_text_lengths`. MuST-C không có cột `src_text`.

Agent đọc task/dataset `speech_to_text_iwslt21` (trong `fairseq_modules/`) và:

1. Nếu thiếu cột `src_text` thì không được crash khi load TSV.
2. Khi TSV không có `src_text`, fallback `src_text = BART-tokenize(tgt_text)`: cùng format SpeechRE (có `<s>` đầu, `</s>` cuối, pad=1), dùng `bart.task.source_dictionary` đã add special token.
3. Chỉ sửa tối thiểu, không đổi hành vi khi TSV có `src_text`. Tự phát hiện theo việc TSV có/không có cột `src_text`, không thêm config thứ hai.
4. Token id `src_text` phải `< vocab size` (`BART_forward` có check range).

## 5. Config YAML

ASR (MuST-C):
```yaml
model:
  _name: wav2vec_seq2seq_speechre
  entity_ratio: 0.3
```

SpeechRE (finetune): không cần thêm gì (mặc định 0), hoặc ghi rõ cho dễ đọc:
```yaml
model:
  entity_ratio: 0
  load_pretrained_asr_from: ${env:SAVE_DIR}/lna_ed_adapt_mustc/ckpts/checkpoint_best.pt
```

## 6. Ràng buộc

- `entity_ratio: 0` phải cho kết quả **y hệt code cũ** (bit-exact).
- Không sửa loss (`Contra_loss`, `KD_loss`, `Contra_loss_C`), CTC, `Alignment_forward`, `Remove_entity_mask`.
- Không đổi tên tham số/config key hiện có. Diff nhỏ nhất có thể, không xoá comment sẵn có.
- Không hardcode đường dẫn.

## 7. Lưu ý đã biết

- `valid_step_RE` tính P/R triplet/entity/relation, chỉ có ý nghĩa với SpeechRE. Với ASR, `best_checkpoint_metric` nên là loss (hoặc WER), không dùng metric RE. Không sửa nếu không cần.
- Mask random là mask bool theo vị trí; token kề nhau tạo thành span liền, không phân biệt từng entity riêng. Chấp nhận được.
- `load_state_dict(strict=False)` sẵn có nuốt mismatch key im lặng; khi test hãy in `missing_keys/unexpected_keys` (chỉ để kiểm tra, không commit print).

## 8. Kiểm thử (acceptance)

1. `entity_ratio=0`: `get_entity_mask(src_text)` bằng đúng `get_entity_pos(...)` trên 1 batch CoNLL04.
2. `entity_ratio=0.3`, batch độ dài khác nhau + pad:
   - Số token chọn mỗi câu = `max(1, round(0.3 * n_valid))`.
   - Không chọn token thuộc `NON_ENTITY_IDS`.
   - `eval()`: 2 lần gọi ra cùng mask. `train()`: 2 lần ra mask khác nhau.
3. `forward` trên 1 batch MuST-C với `entity_ratio=0.3`: không lỗi, trả đủ `(de_out, CTC_input, Loss, Loss1, Loss_align)`, loss hữu hạn.
4. Chạy 20-50 update config ASR: không NaN/OOM.
5. Lưu checkpoint ASR, load vào config SpeechRE (`load_pretrained_asr_from`, `entity_ratio: 0`), chạy 1 lượt validate.

## 9. Báo cáo cuối

Liệt kê: file đã sửa, diff tóm tắt, cách xử lý mục 4 (fallback `src_text` ở đâu), kết quả mục 8.
