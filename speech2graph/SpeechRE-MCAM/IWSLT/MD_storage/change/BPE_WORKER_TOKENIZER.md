# BPE-only tokenizer for DataLoader workers

## Why this change

The previous training setup assigned the full `model.bart` hub interface to
`task.decoder_tokenizer`. `SpeechToTextDataset` retained that object as its
`pre_tokenizer`, so DataLoader workers had to pickle a BART interface containing
the inference-prepared model. Fairseq's `make_generation_fast_()` replaces the
model's `train` method with a nested function, which is not pickleable.

The dataset only needs BART's text encoding behavior. It does not need the BART
neural network to turn label text into token IDs.

## Changes made

1. Added `BartBPETextEncoder` in
   `fairseq/fairseq/data/audio/speech_to_text_dataset.py`. It stores only the
   BPE asset paths, maximum sequence length, and BART special-token names. Its
   GPT-2 BPE object is created lazily on first encode. Its `__getstate__`
   intentionally drops that runtime object, so each spawned worker creates its
   own CPU BPE instance instead of pickling it.
2. The dataset passes its existing target dictionary to the BPE-only encoder.
   Encoding retains the current BART behavior: per-word GPT-2 BPE with the
   same leading-space convention, special-token passthrough, sequence
   truncation, and `<s>` / `</s>` wrapping before dictionary lookup.
3. `fairseq_cli/train.py` now assigns this lightweight encoder spec to the
   task, rather than assigning `model.bart`. The model's source dictionary is
   still used, including the special symbols added by the model setup.
4. Removed the unused `transformers.BartTokenizer` instance previously
   constructed inside every dataset object.
5. Training startup compares BPE-only IDs against the currently loaded
   `model.bart.encode()` for five representative strings. Each case is logged
   as `[BPE parity]`; a mismatch raises an error before training proceeds.
6. Each worker logs `[BPE worker] initialized` with its process ID the first
   time it creates its local BPE instance.

## Validation performed

- Compiled both modified Python modules with the project's Python environment.
- Ran five local parity cases against the existing Fairseq BART encode
  algorithm using the checked-in BART BPE assets and dictionary. All produced
  identical token IDs:

| Input case | Result | Token IDs |
| --- | --- | --- |
| `Hello world.` | match | `[0, 31414, 232, 4, 2]` |
| `I'm going to talk today about energy and climate.` | match | `[0, 100, 437, 164, 7, 1067, 452, 59, 1007, 8, 2147, 4, 2]` |
| `<triplet> <subj> Barack Obama <obj> United States` | match | `[0, 50264, 50265, 4282, 1284, 50266, 315, 532, 2]` |
| `<entity> climate change </entity> <blank>` | match | `[0, 50267, 2147, 464, 50268, 50269, 2]` |
| `Energy, climate, and AI: don't wait!` | match | `[0, 30189, 6, 2147, 6, 8, 4687, 35, 218, 75, 2067, 328, 2]` |

- Pickle round-trip test passed: the BPE instance was absent after unpickling
  and was recreated lazily; its output still matched the reference.
- The complete multi-GPU training job was not launched as part of this code
  change. On the next run, startup logs provide an integration parity check
  against the actual loaded BART interface before dataset workers start.

## What to check in the next training log

Look for five lines similar to:

```text
[BPE parity] case=1 match=True text='Hello world.' token_ids=[0, 31414, 232, 4, 2]
```

All five cases should report `match=True`. If any case reports a mismatch, the
run stops immediately rather than training on potentially mis-encoded labels.
After parity passes, look for `[BPE worker] initialized` entries with worker
process IDs. Keep `dataset.num_workers` at the desired value; each worker gets
its own BPE instance. This change does not recreate BART in workers and does
not change GPU/model training code.