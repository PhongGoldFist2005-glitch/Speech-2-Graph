IWSLT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
export IWSLT_ROOT
export DATA_ROOT="$IWSLT_ROOT/Data"
export SAVE_DIR="$IWSLT_ROOT/Save"
export BART_ROOT="$IWSLT_ROOT/Pre-trained_models/BART-large"
export WAV2VEC_ROOT="$IWSLT_ROOT/Pre-trained_models/Wav2Vec"
export PYTHONPATH="$IWSLT_ROOT/../fairseq${PYTHONPATH:+:$PYTHONPATH}"

checkpoint="$SAVE_DIR/speechre_conll04/ckpts/checkpoint_best.pt"
subset=test_conll04_map_new
result_path="$IWSLT_ROOT/tests/result/$subset.log"

RESULT_PATH="$result_path" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}" \
  python - "$DATA_ROOT" \
  --task speech_to_text_iwslt21 --user-dir "$IWSLT_ROOT/fairseq_modules" \
  --path "$checkpoint" --valid-subset "$subset" \
  --model-overrides '{"max_source_positions": 1200000}' \
  --distributed-world-size 1 --num-workers 4 \
  --batch-size 8 --max-tokens 1200000 --required-batch-size-multiple 1 \
  --log-format simple <<'PY'
import os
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
scores = {}


def reduce_with_extraction_scores(self, logs, criterion):
    original_reduce_metrics(self, logs, criterion)
    for category in ("entity", "relation", "triplet"):
        # The model adds 1e-5 to each batch total to avoid division by zero.
        predicted = sum(round(log[f"{category}_total_p"]) for log in logs)
        expected = sum(round(log[f"{category}_total_r"]) for log in logs)
        matched_predictions = sum(log[f"{category}_p"] for log in logs)
        matched_targets = sum(log[f"{category}_r"] for log in logs)
        precision = matched_predictions / predicted if predicted else 0.0
        recall = matched_targets / expected if expected else 0.0
        score_sum = precision + recall
        f1 = 2 * precision * recall / score_sum if score_sum else 0.0

        scores[category] = (precision, recall, f1)
        for metric, value in zip(("precision", "recall", "f1"), scores[category]):
            metrics.log_scalar(f"{category}_{metric}", value, round=6)


validate.checkpoint_utils = SimpleNamespace(
    load_model_ensemble_and_task=load_model_and_tokenizer
)
FairseqTask.reduce_metrics = reduce_with_extraction_scores
validate.cli_main()

result_path = Path(os.environ["RESULT_PATH"])
result_path.parent.mkdir(parents=True, exist_ok=True)
lines = [f"{'Category':<10} {'Precision':>10} {'Recall':>10} {'F1':>10}"]
for category, (precision, recall, f1) in scores.items():
    lines.append(f"{category:<10} {precision:10.6f} {recall:10.6f} {f1:10.6f}")
result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Saved evaluation results to {result_path}")
PY
