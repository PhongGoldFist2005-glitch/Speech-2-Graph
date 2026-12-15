# How `dev_conll04_map_new.tsv` is built

The manifest has **231 development examples**, `dev-0` through `dev-230`. Each row pairs a slice of a WAV with an entity-marked transcript and a gold relation target. The text and annotations come from `conll04_dev.json`. The WAV supplies the audio lengths. The older seven-column manifest, `Data/dev_conll04.tsv`, provides a baseline for checking the transformations. [Mapped manifest](../../Data/dev_conll04_map_new.tsv) · [Original annotations](../../../TTS/Mozilla/data/CONLL04/conll04_dev.json) · [Baseline manifest](../../Data/dev_conll04.tsv)

## From transcript to manifest

Each JSON record contains `tokens` in transcript order, `entities` with a type and a zero-based, half-open token span `[start, end)`, `relations` whose `head` and `tail` index the entity list, and an `orig_id` from the source corpus. The IDs in the manifest come from the JSON array positions. For example, array position 0 becomes `dev-0` even though its source corpus ID is 5178. For a new transcript corpus, first tokenize the transcript, then label entity spans and directed relations between them. These annotations provide the gold labels for the TSV. [Original annotations](../../../TTS/Mozilla/data/CONLL04/conll04_dev.json) · [JSON conversion](../../../TTS/Mozilla/data/CONLL04/step1.py)

1. Join the transcript tokens for speech synthesis. The bundled Mozilla TTS script consumes the token list, removes a final semicolon and the first `-LCB-` token when present, and writes files such as `conll04_dev-0.wav`. To prepare new audio in the same layout, resample to 16 kHz mono PCM and name the files `dev-0.wav`, `dev-1.wav`, and so on, keeping their JSON order. The released audio's exact TTS checkpoint and vocoder are unspecified. The local WAVs can be reused to reproduce this manifest. [Synthesis script](../../../TTS/Mozilla/TTS/TTS/bin/synthesize.py#L220) · [TTS notes](MOZILLA_TTS.md)
2. Resolve each relation's entity indices to token spans and join those spans with spaces. Sort relations by the head's starting token, preserving original relation order for ties. Start a `<triplet>` group whenever the head text changes. Append one `<subj> tail <obj> relation` clause per edge, shortening the labels using the mapping below. [Span lookup](../../../TTS/Mozilla/data/CONLL04/step1.py) · [Target construction](../../../TTS/Mozilla/data/CONLL04/prepare_text.py)
3. Build `src_text` from the original token list. Add `<entity>` before token `start` and `</entity>` after token `end - 1` for **every** annotated mention. Then join the tokens and tags with spaces. Preserve case, punctuation, and tokenization. The source spans come directly from the JSON annotations. [Entity-marker insertion](../../../test.py#L291)
4. Read the full WAV length and calculate the original duration. Count the run of exactly zero PCM samples at the end, then shorten the requested audio by that run minus ten samples. Store the shortened frame count in both `audio` and `n_frames`. The manifest controls which samples the loader reads. [Baseline exporter](../../../TTS/Mozilla/data/CONLL04/prerare4fairseq.py) · [Trimming logic](../../../test.py#L238)

The historical `test.py` uses external absolute paths and reads an intermediate `dev_conll04_map.tsv`. It copies text from that input and contains a fallback for target endpoints that fail to match the annotations. In the current file, rebuilding the targets directly from the JSON plus the label map gives exact matches on all 231 rows. Mapping the labels in the local seven-column baseline also gives exact matches on all 231 rows. [Historical script](../../../test.py#L138) · [Target fallback](../../../test.py#L255) · [Baseline manifest](../../Data/dev_conll04.tsv)

## All eight columns

| Position | Column | Origin and meaning |
| ---: | --- | --- |
| 1 | `id` | `dev-{index}` from the zero-based JSON array position. Matches the WAV stem and the baseline ID. |
| 2 | `audio` | `SpeechRE-MCAM/IWSLT/Data/conll04/audio/dev/{id}.wav:0:{n_frames}`. With the Fairseq waveform loader, the suffix is `start_sample:sample_count`. The start is 0 in all 231 rows. |
| 3 | `duration_ms` | Full WAV duration, truncated to an integer with `full_frames * 1000 // sample_rate`. It matches the baseline in all 231 rows. For the duration of the actual slice, use `n_frames * 1000 // sample_rate`. |
| 4 | `n_frames` | Number of PCM sample frames requested after trimming trailing zeros. It equals the last value in `audio` and is shorter than the full WAV in all 231 rows. The local WAVs are 16 kHz mono 16-bit PCM. |
| 5 | `tgt_text` | Gold directed relations serialized from JSON entity indices and relation types. Contains entity text, the three target delimiters, and a short relation label per edge. |
| 6 | `speaker` | The baseline exporter assigns the constant string `0`. This column carries a placeholder speaker ID for every row. |
| 7 | `tgt_lang` | The baseline exporter assigns the constant string `en` for English. Fairseq can use this field to prepend a language token when configured. |
| 8 | `src_text` | The transcript tokens with generic entity boundaries inserted from the JSON span annotations. Removing the marker tokens recovers the space-joined original transcript for all 231 rows. |

Fairseq reads `n_frames` for sample sizing and ordering and uses the `audio` suffix for the waveform read. The dataset constructor omits `duration_ms`. In this file the slice removes 7,238–7,249 samples, or about 452–453 ms, from every WAV. For `dev-0` the WAV has 84,160 frames, including 7,255 trailing zero samples. The slice keeps `84160 - 7255 + 10 = 76915` frames. The stored duration is 5,260 ms and the slice is about 4,807 ms. For a new manifest, choose whether the duration field should describe the whole WAV or the slice. Use the whole-WAV convention to reproduce this file. [Fairseq waveform read](../../../fairseq/fairseq/data/audio/speech_to_text_dataset.py#L223) · [Manifest loading](../../../fairseq/fairseq/data/audio/speech_to_text_dataset.py#L552) · [Sample sizing](../../../fairseq/fairseq/data/audio/speech_to_text_dataset.py#L517)

## All tags in the TSV

| Tag | Column | Occurrences | Meaning |
| --- | --- | ---: | --- |
| `<entity>` | `src_text` | 893 | Opens an annotated mention. |
| `</entity>` | `src_text` | 893 | Closes the mention after its last token. |
| `<triplet>` | `tgt_text` | 294 | Starts a head group. The following text is the head, or relation subject. |
| `<subj>` | `tgt_text` | 343 | Starts the **tail text** for the current head. Repeating it adds another relation for that head. |
| `<obj>` | `tgt_text` | 343 | Starts the **relation label** for the current head and tail. The next delimiter or end of field ends the label. |

The source span markers cover people (`Peop`, 283), locations (`Loc`, 322), organizations (`Org`, 170), and other mentions (`Other`, 118). The JSON retains those type names. The TSV uses the same boundary pair for all four types. Of the 893 marked mentions, 328 are outside the relation endpoint lists for their respective rows. For example, `dev-1` marks the dates and Kevin O'Brien as well as the two locations in its only relation. 55 rows contain multiple edges, and 45 contain multiple head groups. The TSV's literal tag inventory is the five tags in the table. Model vocabulary and decoder processing also use tokens such as `<blank>`, `<s>`, `</s>`, and `<pad>`. [Original annotations](../../../TTS/Mozilla/data/CONLL04/conll04_dev.json) · [Triplet parser and model tokens](../../fairseq_modules/models/wav2triplet_s2t.py#L307) · [Entity masking](../../fairseq_modules/models/wav2triplet_s2t.py#L691)

### Relation labels after `<obj>`

| Original label | TSV label | Head → tail in this split | Meaning | Edges |
| --- | --- | --- | --- | ---: |
| `Live_In` | `Live` | `Peop` → `Loc` | Person lives in a place | 91 |
| `OrgBased_In` | `Base` | `Org` → `Loc` | Organization is based in a place | 76 |
| `Work_For` | `Work` | `Peop` → `Org` | Person works for an organization | 69 |
| `Located_In` | `Locate` | `Loc` → `Loc` | Place is located in another place | 65 |
| `Kill` | `Kill` | `Peop` → `Peop` | Person kills another person | 42 |
| **Total** | | | | **343** |

## Worked examples

The plain tokenized transcript for `dev-0` is `John Wilkes Booth , who assassinated President Lincoln , was an actor .` Entity 0 covers `[0, 3)` and entity 1 covers `[6, 8)`. The gold relation is `Kill` from entity 0 to entity 1. [Source JSON](../../../TTS/Mozilla/data/CONLL04/conll04_dev.json)

```text
src_text = <entity> John Wilkes Booth </entity> , who assassinated <entity> President Lincoln </entity> , was an actor .
tgt_text = <triplet> John Wilkes Booth <subj> President Lincoln <obj> Kill
```

In `dev-4`, Marie Magdefrau Ferraro has two `Live` edges, to Bethany and to Conn. Bethany then starts a new head group for its `Locate` edge to Conn. [Mapped manifest](../../Data/dev_conll04_map_new.tsv#L6)

```text
<triplet> Marie Magdefrau Ferraro <subj> Bethany <obj> Live <subj> Conn. <obj> Live <triplet> Bethany <subj> Conn. <obj> Locate
```

## Reproduce the manifest locally

Run this Python 3 example from `SpeechRE-MCAM/IWSLT`. It uses the original annotation JSON and the existing WAVs, and writes a comparison TSV in `/tmp`. For another dataset, supply the same four JSON fields and a matching WAV per record, then adapt the split name, label map, and audio path prefix. Use tabs between columns and keep each transcript on one line. Fairseq reads this TSV with CSV quoting disabled. [TSV reader](../../../fairseq/fairseq/data/audio/speech_to_text_dataset.py#L649)

```python
import csv
import json
import wave
from pathlib import Path

annotation_path = Path("../TTS/Mozilla/data/CONLL04/conll04_dev.json")
audio_dir = Path("Data/conll04/audio/dev")
output_path = Path("/tmp/dev_conll04_map_new.rebuilt.tsv")
relation_labels = {
    "Live_In": "Live",
    "OrgBased_In": "Base",
    "Work_For": "Work",
    "Located_In": "Locate",
    "Kill": "Kill",
}
columns = [
    "id", "audio", "duration_ms", "n_frames", "tgt_text",
    "speaker", "tgt_lang", "src_text",
]

def render_text(record):
    tokens = record["tokens"]
    entities = record["entities"]
    marked_tokens = [[token] for token in tokens]
    for entity in entities:
        start, end = entity["start"], entity["end"]
        if not 0 <= start < end <= len(tokens):
            raise ValueError(f"Invalid entity span: {entity}")
        marked_tokens[start].insert(0, "<entity>")
        marked_tokens[end - 1].append("</entity>")

    def surface(entity_index):
        entity = entities[entity_index]
        return " ".join(tokens[entity["start"]:entity["end"]])

    target = []
    previous_head = None
    relations = sorted(
        record["relations"], key=lambda relation: entities[relation["head"]]["start"]
    )
    for relation in relations:
        head = surface(relation["head"])
        tail = surface(relation["tail"])
        if head != previous_head:
            target.extend(("<triplet>", head))
        target.extend(("<subj>", tail, "<obj>", relation_labels[relation["type"]]))
        previous_head = head
    source = " ".join(token for group in marked_tokens for token in group)
    return source, " ".join(target)

def read_audio_lengths(path):
    with wave.open(str(path), "rb") as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        if (rate, channels, width) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono 16-bit PCM: {path}")
        full_frames = wav.getnframes()
        pcm = wav.readframes(full_frames)
    trailing = 0
    for end in range(len(pcm), 0, -2):
        if pcm[end - 2:end] != b"\x00\x00":
            break
        trailing += 1
    kept_frames = full_frames - max(0, trailing - 10)
    return full_frames * 1000 // rate, kept_frames

records = json.loads(annotation_path.read_text(encoding="utf-8"))
with output_path.open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(
        file, delimiter="\t", lineterminator="\n", quotechar=None, quoting=csv.QUOTE_NONE
    )
    writer.writerow(columns)
    for index, record in enumerate(records):
        utterance_id = f"dev-{index}"
        wav_path = audio_dir / f"{utterance_id}.wav"
        duration_ms, n_frames = read_audio_lengths(wav_path)
        source, target = render_text(record)
        audio = f"SpeechRE-MCAM/IWSLT/{wav_path.as_posix()}:0:{n_frames}"
        writer.writerow((utterance_id, audio, duration_ms, n_frames, target, "0", "en", source))

reference = Path("Data/dev_conll04_map_new.tsv")
assert output_path.read_bytes() == reference.read_bytes()
print(f"Rebuilt {len(records)} rows and matched {reference} byte for byte.")
```
