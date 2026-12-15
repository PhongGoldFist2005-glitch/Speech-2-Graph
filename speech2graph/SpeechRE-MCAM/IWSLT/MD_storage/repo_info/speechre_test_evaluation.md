# Evaluating a trained SpeechRE checkpoint on a test set

The repository’s **full-triplet precision, recall, and F1** come from [`Wav2Vec2Seq2SeqModModelRE.valid_step_RE()`](../../fairseq_modules/models/wav2triplet_s2t.py#L415) and the **Triplet** section of [`fairseq_cli/train.py::validate()`](../../../fairseq/fairseq_cli/train.py#L547). The model generates a prediction for each utterance and returns match counts. The training loop sums those counts, prints `P`, `R`, and `F1`, and passes the triplet F1 into checkpoint selection. During ordinary training, the loop evaluates the configured development splits and pools their counts into one triplet score. [Validation and checkpoint selection](../../../fairseq/fairseq_cli/train.py#L425)

## Which metrics to read

| Training log section or field | What it measures |
| --- | --- |
| **Triplet** `P`, `R`, `F1` | Exact matches of the full `(head, relation type, tail)` tuple. The scorer deduplicates triplets within each utterance and pools counts across the evaluation set. |
| **Relation** `P`, `R`, `F1` | Matches of distinct relation labels within each utterance, independently of their head and tail. |
| **Entity** `P`, `R`, `F1` | Matches of distinct head and tail strings combined within each utterance. |
| `rel_precision`, `rel_recall`, `rel_f1` | Separate criterion statistics computed from argmax decoder logits. The criterion sums the batch scores and divides by Fairseq’s `sample_size`. |

For the primary SpeechRE result, report the **Triplet** values. The model uses its internal beam size of 5, supplies the first target token as the generation prefix, and scores the top hypothesis. Precision divides matched triplets by predicted triplets, and recall divides matched triplets by reference triplets. The implementation adds `1e-5` to each batch denominator and to the F1 denominator. Values are fractions, so multiply by 100 to report percentages. [Beam setup](../../fairseq_modules/models/wav2triplet_s2t.py#L329) · [Triplet extraction](../../fairseq_modules/models/wav2triplet_s2t.py#L346) · [Match counts](../../fairseq_modules/models/wav2triplet_s2t.py#L442) · [Criterion](../../../fairseq/fairseq/criterions/label_smoothed_cross_entropy.py#L388)

## Evaluate a saved checkpoint

Use the bundled Fairseq checkout and a labeled manifest. Pass the TSV filename stem as `--valid-subset` even for a test set. This example uses the existing `speechre_conll04_part_part_6` checkpoint and the CoNLL04 split `Data/test_conll04_map_new.tsv`. For a different experiment, set `checkpoint` and `subset` to the corresponding checkpoint and held-out manifest. Keep the same relation-label mapping and transcript preprocessing used for the experiment. [Example experiment configuration](../../config/speechre_tacred_part_part.yaml#L28) · [Dataset loader](../../../fairseq/fairseq/tasks/speech_to_text.py#L87)

The bundled [`fairseq_cli/validate.py`](../../../fairseq/fairseq_cli/validate.py#L81) calls the shared [`FairseqTask.valid_step()`](../../../fairseq/fairseq/tasks/fairseq_task.py#L486), which supplies the generated-triplet counts. The standalone CLI has two gaps for this checkout. It loads the manifest before initializing `task.decoder_tokenizer`, and its default reducer reports the criterion’s `rel_*` fields while leaving the triplet counts out of the final summary. The command below initializes the same BART tokenizer used by training and adds `triplet_precision`, `triplet_recall`, and `triplet_f1` to the final validation line. It uses one GPU and leaves repository source files and checkpoints untouched. [Training tokenizer setup](../../../fairseq/fairseq_cli/train.py#L90) · [Standalone reduction](../../../fairseq/fairseq_cli/validate.py#L113)

Run from `SpeechRE-MCAM/IWSLT` with the SpeechRE Python environment active. Set `CUDA_VISIBLE_DEVICES` to select the GPU. The example uses FP32 and raises the task’s source-length limit to 960,000 samples because the example manifest contains an utterance with 702,554 frames, above the training config’s 320,000-frame limit. This lets the validator score those longer utterances instead of filtering them by the training limit.

```bash
export IWSLT_ROOT="$PWD"
export DATA_ROOT="$IWSLT_ROOT/Data"
export SAVE_DIR="$IWSLT_ROOT/Save"
export BART_ROOT="$IWSLT_ROOT/Pre-trained_models/BART-large"
export WAV2VEC_ROOT="$IWSLT_ROOT/Pre-trained_models/Wav2Vec"
export PYTHONPATH="$IWSLT_ROOT/../fairseq${PYTHONPATH:+:$PYTHONPATH}"

checkpoint="$SAVE_DIR/speechre_conll04_part_part_6/ckpts/checkpoint_best.pt"
subset=test_conll04_map_new
max_source_positions=960000
max_tokens=1000000

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python - "$DATA_ROOT" \
  --task speech_to_text_iwslt21 --user-dir "$IWSLT_ROOT/fairseq_modules" \
  --path "$checkpoint" --valid-subset "$subset" \
  --model-overrides "{\"max_source_positions\": $max_source_positions}" \
  --distributed-world-size 1 --num-workers 0 \
  --batch-size 8 --max-tokens "$max_tokens" --required-batch-size-multiple 1 \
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
```

### Full `test_re-tacred_new` evaluation

Replace the three settings above the command with these values to include all 5,805 manifest rows.

```bash
subset=test_re-tacred_new
max_source_positions=1200000
max_tokens=1200000
```

Sample `#2011` has 1,130,544 source frames and 98 target tokens. The source length exceeds the CoNLL04 example’s 960,000-frame limit, while the target length fits the 1,024-token limit. Fairseq applies the position limit before batching and then requires each sample to fit within `--max-tokens`. Both source-side settings must therefore cover this sample. With the settings above, it runs in a batch by itself. `--skip-invalid-size-inputs-valid-test` with the original limits would omit that row and yield scores over 5,804 examples. [Size filtering](../../../fairseq/fairseq/tasks/fairseq_task.py#L272) · [Batching limit](../../../fairseq/fairseq/data/data_utils_fast.pyx#L30)

### Manifest and checkpoint details

- All 288 audio paths in the CoNLL04 example resolve in this checkout. `test_re-tacred_top10` lacks `src_text`, so the loader supplies empty transcripts. [Manifest fields and transcript fallback](../../../fairseq/fairseq/data/audio/speech_to_text_dataset.py#L550)
- [`test.sh`](../../test.sh#L8) evaluates Common Voice through [`Data/test_common-voice.tsv`](../../Data/test_common-voice.tsv). The active manifest points to `Data/common-voice/audio/test/` for all 2,494 utterances. If regenerating the manifest from the transcript copy, use that directory in the `audio` column and preserve each `:start:frames` suffix. [Audio path resolver](../../../fairseq/fairseq/data/audio/speech_to_text_dataset.py#L257)
- If the saved checkpoint contains paths from another installation, add local values for the paths it uses to the same `--model-overrides` dictionary. Examples include `load_pretrained_decoder_from`, `w2v_path`, and `load_pretrained_asr_from`. The model rebuilds its components before restoring the checkpoint state. [Checkpoint loading](../../../fairseq/fairseq/checkpoint_utils.py#L357) · [Model construction](../../fairseq_modules/models/wav2triplet_s2t.py#L211)

## Other entry points in the repository

| File | What it does |
| --- | --- |
| [`speechre.sh`](../../speechre.sh#L1), [`input.py`](../../input.py#L4), and [`output.py`](../../output.py#L33) | Interactive inference. The input script writes a one-utterance manifest with a placeholder target, `fairseq-generate` uses SacreBLEU, and the output script prints decoded triplets. |
| [`run_train_test.sh`](../../run_train_test.sh#L18) | Launches Hydra training, including development-set validation through the training loop. |
| [`scripts/compute_re.py`](../../scripts/compute_re.py#L102) | Computes demonstration scores from tensors defined in the script. |
| [`scripts/score_generation.py`](../../scripts/score_generation.py#L44) | Computes corpus BLEU for speech translation output in XML. |

The evaluation path, metric formulas, and example manifest were checked against this checkout. The command is a source-based recipe. No full checkpoint evaluation was run, so this report contains no measured test scores.
