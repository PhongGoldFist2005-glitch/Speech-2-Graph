# Mozilla TTS in SpeechRE-MCAM

`TTS/Mozilla` contains Mozilla's text-to-speech toolkit and CoNLL04 data preparation files. SpeechRE-MCAM uses TTS to turn text examples into synthetic speech for CoNLL04 and Re-TACRED. During dataset preparation, each waveform is paired with the example's relation annotations. The SpeechRE model then learns to predict relation triplets from speech. [Project README](../../../README.md#dataset) · [SpeechRE training config](../../config/speechre_tacred_part_part.yaml#L28)

## How the synthesis script uses a model

1. It loads a pretrained TTS checkpoint and config by model name, or takes local files through `--model_path` and `--config_path`. The CLI has no default TTS model. [Model selection](../../../TTS/Mozilla/TTS/TTS/bin/synthesize.py#L150)
2. It reads the JSON array passed through `--text_file`. The current loop expects each record to have four fields and takes the first field's value as the token list. The bundled `conll04_test.json` has `tokens`, `entities`, `relations`, and `orig_id` in that order. [Synthesis loop](../../../TTS/Mozilla/TTS/TTS/bin/synthesize.py#L187)
3. It runs the TTS model and writes one WAV per record to `--out_path`. Filenames follow `<input-stem>-<zero-based-index>.wav`. A neural vocoder can turn the spectrogram into a waveform. The synthesizer uses Griffin–Lim when a vocoder checkpoint is omitted. [WAV output](../../../TTS/Mozilla/TTS/TTS/bin/synthesize.py#L220) · [Vocoder handling](../../../TTS/Mozilla/TTS/TTS/utils/synthesizer.py#L112)

## Which TTS model does it use?

The English LJSpeech registry lists these pretrained models. The model manager expects the full identifier, including the `tts_models/` prefix. [Model registry](../../../TTS/Mozilla/TTS/TTS/.models.json#L2) · [Model manager](../../../TTS/Mozilla/TTS/TTS/utils/manage.py#L68)


| Model         | Value for`--model_name`                   |
| ------------- | ----------------------------------------- |
| Glow-TTS      | `tts_models/en/ljspeech/glow-tts`         |
| Tacotron2-DCA | `tts_models/en/ljspeech/tacotron2-DCA`    |
| Speedy Speech | `tts_models/en/ljspeech/speedy-speech-wn` |

The local `TTS/Mozilla` folder has model source code and a download registry. No model checkpoints were found in that folder. The project README links to the synthesized datasets and leaves the exact checkpoint and vocoder used for the released audio unspecified. [Project README](../../../README.md#dataset)

## How CoNLL04 audio reaches Fairseq

`prepare_text.py` builds relation targets using the `<triplet>`, `<subj>`, and `<obj>` markers. `prerare4fairseq.py` reads the linearized annotations and the corresponding 16 kHz WAVs, then writes train, dev, and test TSV manifests with audio paths, frame counts, and relation targets. The manifest script expects files ending in `_16k.wav` and uses a hard-coded dataset path. The synthesis script produces plain `.wav` filenames, so the two scripts require an intermediate step to make the audio match the manifest's sample rate, filenames, and paths. [Relation target preparation](../../../TTS/Mozilla/data/CONLL04/prepare_text.py#L4) · [Fairseq manifest preparation](../../../TTS/Mozilla/data/CONLL04/prerare4fairseq.py#L7)

this data: /sdd/Dubaoset/src/Phong/Graph/speech2graph/SpeechRE-MCAM/IWSLT/Data/conll04 and /sdd/Dubaoset/src/Phong/Graph/speech2graph/SpeechRE-MCAM/IWSLT/Data/re-tacred_train are synthesized by TTS, and not the real human dataset. (We currently call it's mixed dataset)

The authors use:

Conll04 mixed (TTS): train, dev. (already have)

Conll04 mixed(real-voice): test. (Just have the version TTS)

Conll04: real voice (Doesn't have yet)

Re-tarced: (TTS): train, dev (already have)

Re-tarced: (real-voice): test (Doesn't have yet)

Mustc: en-zn version: (But we have en-ar version)

Because we missing benchmark dataset and also real version train conll04, we can't compare our model

after training.

another speechre dataset which use real-human voices:

https://huggingface.co/datasets/DMU-ITREC/CommonVoice-SpeechRE-text/viewer/default/train

https://huggingface.co/datasets/DMU-ITREC/CommonVoice-SpeechRE-audio/tree/main

https://ieeexplore.ieee.org/document/11425834

=> Two solutions:

+ Ask the author the real human dataset
+ Check if the new paper compare the result with SpeechRE-MCAM, so that we can use their dataset to compare our result => ask for paper first, and of course pre-processing data -> we have this and we benchmark the result

Preprocessing data -> put in here training and benchmark
