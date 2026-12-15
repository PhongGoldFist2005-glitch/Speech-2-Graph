export IWSLT_ROOT="$PWD"
export DATA_ROOT="$IWSLT_ROOT/Data"
export SAVE_DIR="$IWSLT_ROOT/Save"
export BART_ROOT="$IWSLT_ROOT/Pre-trained_models/BART-large"
export WAV2VEC_ROOT="$IWSLT_ROOT/Pre-trained_models/Wav2Vec"
export PYTHONPATH="$IWSLT_ROOT/../fairseq${PYTHONPATH:+:$PYTHONPATH}"

checkpoint="$SAVE_DIR/speechre_conll04_part_part_6_ver_2/ckpts/checkpoint_best.pt"
subset=test_re-tacred_new

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" python - "$DATA_ROOT" \
  --task speech_to_text_iwslt21 --user-dir "$IWSLT_ROOT/fairseq_modules" \
  --path "$checkpoint" --valid-subset "$subset" \
  --model-overrides '{"max_source_positions": 1200000}' \
  --distributed-world-size 1 --num-workers 4 \
  --batch-size 8 --max-tokens 1200000 --required-batch-size-multiple 1 \
  --log-format simple <<'PY'
from pathlib import Path
from types import SimpleNamespace

from fairseq import checkpoint_utils
from fairseq.data.audio.speech_to_text_dataset import BartBPETextEncoder
from fairseq.logging import metrics
from fairseq.tasks import FairseqTask
from fairseq_cli import validate


def load_model_and_tokenizer(*args, **kwargs):
    models, saved_cfg, task = checkpoint_utils.load_model_ensemble_and_task(
        *args, **kwargs
    )
    bart = models[0].bart
    decoder_dir = Path(saved_cfg.model.load_pretrained_decoder_from)
    task.decoder_tokenizer = BartBPETextEncoder(
        encoder_json=str(decoder_dir / "encoder.json"),
        vocab_bpe=str(decoder_dir / "vocab.bpe"),
        max_positions=min(bart.max_positions),
        special_tokens=bart.special_tokens,
    )
    task.tgt_dict = bart.task.source_dictionary
    bart.eval()
    return models, saved_cfg, task


original_reduce_metrics = FairseqTask.reduce_metrics


def reduce_with_triplet_scores(self, logs, criterion):
    original_reduce_metrics(self, logs, criterion)
    precision = sum(log["triplet_p"] for log in logs) / sum(
        log["triplet_total_p"] for log in logs
    )
    recall = sum(log["triplet_r"] for log in logs) / sum(
        log["triplet_total_r"] for log in logs
    )
    f1 = 2 * precision * recall / (precision + recall + 1e-5)
    metrics.log_scalar("triplet_precision", precision, round=6)
    metrics.log_scalar("triplet_recall", recall, round=6)
    metrics.log_scalar("triplet_f1", f1, round=6)


validate.checkpoint_utils = SimpleNamespace(
    load_model_ensemble_and_task=load_model_and_tokenizer
)
FairseqTask.reduce_metrics = reduce_with_triplet_scores
validate.cli_main()
PY