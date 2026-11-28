#!/usr/bin/env python3
"""
MuST-C Dataset Preprocessing Script for SpeechRE-MCAM / Fairseq S2T
===================================================================
Converts raw MuST-C dataset (audio WAVs + segment YAML + transcripts) into
trainable TSV manifest format required by SpeechRE-MCAM & Fairseq S2T.

TSV Columns:
  id: Unique utterance ID (e.g. ted_1_0)
  audio: Audio path with slice info (e.g. SpeechRE-MCAM/IWSLT/Data/mustc/train/wav/ted_1.wav:98720:273120)
  duration_ms: Duration in milliseconds
  n_frames: Number of frames at sample rate (16kHz)
  tgt_text: Normalized transcript (English for ASR, target translation for ST)
  speaker: Speaker ID (e.g. spk.1)
  tgt_lang: Target language code ('en' for ASR, 'ar'/'de'/etc. for ST)
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

YAML_REGEX = re.compile(
    r"duration:\s*([\d\.]+).*?offset:\s*([\d\.]+).*?speaker_id:\s*([^,\}]+).*?wav:\s*([^,\}\s]+)"
)


def find_split_dir(data_root: Path, split: str, lang: str) -> Optional[Tuple[Path, Path, Path]]:
    """Locates (split_dir, wav_dir, txt_dir) for a given split and language."""
    candidates = [
        data_root / split,
        data_root / f"en-{lang}" / "data" / split,
        data_root / f"en-{lang}" / split,
    ]
    for c in candidates:
        wav_dir = c / "wav"
        txt_dir = c / "txt"
        if wav_dir.is_dir() and txt_dir.is_dir():
            return c, wav_dir, txt_dir
    return None


def find_transcript_file(txt_dir: Path, split: str, lang: str) -> Optional[Path]:
    """Finds transcript file in txt_dir for the specified language."""
    candidates = [
        txt_dir / f"{split}.{lang}",
        txt_dir / f"{split}_{lang}.txt",
        txt_dir / f"{split}.{lang}.txt",
        txt_dir / f"{split}_{lang}",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def find_yaml_file(txt_dir: Path, split: str) -> Optional[Path]:
    """Finds {split}.yaml or {split}.yml."""
    for c in [txt_dir / f"{split}.yaml", txt_dir / f"{split}.yml"]:
        if c.is_file():
            return c
    return None


def parse_segments_fast(yaml_path: Path) -> List[Dict[str, str]]:
    """Fast line-by-line regex parsing of MuST-C YAML segment files."""
    segments = []
    with open(yaml_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str.startswith("-"):
                continue
            m = YAML_REGEX.search(line_str)
            if m:
                duration, offset, speaker_id, wav = m.groups()
                segments.append({
                    "duration": float(duration),
                    "offset": float(offset),
                    "speaker_id": speaker_id.strip(),
                    "wav": wav.strip(),
                })
            else:
                kv = {}
                clean = line_str.lstrip("- {").rstrip("}")
                for part in clean.split(","):
                    if ":" in part:
                        k, v = part.split(":", 1)
                        kv[k.strip()] = v.strip().strip("'\"")
                if "duration" in kv and "offset" in kv and "wav" in kv:
                    segments.append({
                        "duration": float(kv["duration"]),
                        "offset": float(kv["offset"]),
                        "speaker_id": kv.get("speaker_id", "0"),
                        "wav": kv["wav"],
                    })
    return segments


def load_transcripts(txt_path: Path) -> List[str]:
    """Loads plain text transcripts line by line."""
    with open(txt_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f]


def format_audio_path(
    wav_path: Path,
    offset_frames: int,
    n_frames: int,
    path_format: str,
    host_repo_root: Optional[str] = None,
) -> str:
    """Formats the audio field for TSV manifest."""
    resolved_wav = wav_path.resolve()
    resolved_str = str(resolved_wav)

    if path_format == "repo_rel":
        if "SpeechRE-MCAM" in resolved_str:
            idx = resolved_str.index("SpeechRE-MCAM")
            rel_path = resolved_str[idx:]
        else:
            rel_path = str(wav_path)
        return f"{rel_path}:{offset_frames}:{n_frames}"

    elif path_format == "abs":
        if host_repo_root and "SpeechRE-MCAM" in resolved_str:
            idx = resolved_str.index("SpeechRE-MCAM")
            subpath = resolved_str[idx:]
            abs_path = os.path.join(host_repo_root.rstrip("/"), subpath)
            return f"{abs_path}:{offset_frames}:{n_frames}"
        return f"{resolved_str}:{offset_frames}:{n_frames}"

    elif path_format == "data_rel":
        if "Data/" in resolved_str:
            idx = resolved_str.index("Data/") + 5
            return f"{resolved_str[idx:]}:{offset_frames}:{n_frames}"
        return f"{wav_path.name}:{offset_frames}:{n_frames}"

    else:
        return f"{resolved_str}:{offset_frames}:{n_frames}"


def process_split(
    split: str,
    split_info: Tuple[Path, Path, Path],
    task: str,
    src_lang: str,
    tgt_lang: str,
    sample_rate: int,
    path_format: str,
    host_repo_root: Optional[str],
    min_duration_ms: int,
    max_duration_ms: int,
    check_wav_exists: bool,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Process a single split and returns manifest rows + statistics."""
    split_dir, wav_dir, txt_dir = split_info

    yaml_file = find_yaml_file(txt_dir, split)
    if not yaml_file:
        raise FileNotFoundError(f"Segment YAML file not found in {txt_dir} for split '{split}'")

    trans_lang = src_lang if task == "asr" else tgt_lang
    trans_file = find_transcript_file(txt_dir, split, trans_lang)
    if not trans_file:
        raise FileNotFoundError(
            f"Transcript file for lang '{trans_lang}' not found in {txt_dir} for split '{split}'"
        )

    print(f"[{split}] Reading segments: {yaml_file.name}")
    segments = parse_segments_fast(yaml_file)
    print(f"[{split}] Reading transcripts: {trans_file.name}")
    transcripts = load_transcripts(trans_file)

    if len(segments) != len(transcripts):
        raise ValueError(
            f"[{split}] Mismatch count: {len(segments)} segments vs {len(transcripts)} transcripts in {trans_file}"
        )

    rows = []
    stats = {
        "total": len(segments),
        "kept": 0,
        "empty_text": 0,
        "short_duration": 0,
        "long_duration": 0,
        "missing_wav": 0,
    }

    wav_cache: Dict[str, bool] = {}

    for i, (seg, text) in enumerate(zip(segments, transcripts)):
        text_clean = " ".join(text.split())
        if not text_clean:
            stats["empty_text"] += 1
            continue

        dur_sec = seg["duration"]
        off_sec = seg["offset"]
        dur_ms = int(round(dur_sec * 1000.0))

        if dur_ms < min_duration_ms:
            stats["short_duration"] += 1
            continue
        if max_duration_ms > 0 and dur_ms > max_duration_ms:
            stats["long_duration"] += 1
            continue

        wav_name = seg["wav"]
        wav_path = wav_dir / wav_name

        if check_wav_exists:
            if wav_name not in wav_cache:
                wav_cache[wav_name] = wav_path.is_file()
            if not wav_cache[wav_name]:
                stats["missing_wav"] += 1
                continue

        offset_frames = int(round(off_sec * sample_rate))
        n_frames = int(round(dur_sec * sample_rate))

        audio_str = format_audio_path(
            wav_path=wav_path,
            offset_frames=offset_frames,
            n_frames=n_frames,
            path_format=path_format,
            host_repo_root=host_repo_root,
        )

        stem = Path(wav_name).stem
        utt_id = f"{stem}_{i}"
        speaker = seg.get("speaker_id") or "0"
        target_lang = "en" if task == "asr" else tgt_lang

        rows.append({
            "id": utt_id,
            "audio": audio_str,
            "duration_ms": str(dur_ms),
            "n_frames": str(n_frames),
            "tgt_text": text_clean,
            "speaker": speaker,
            "tgt_lang": target_lang,
        })
        stats["kept"] += 1

    return rows, stats


def write_tsv(rows: List[Dict[str, str]], output_path: Path):
    """Writes rows to TSV manifest file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "audio", "duration_ms", "n_frames", "tgt_text", "speaker", "tgt_lang"]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
            escapechar="\\"
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess MuST-C into trainable TSV format for SpeechRE-MCAM / Fairseq S2T"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/Data/mustc",
        help="Root directory containing MuST-C dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/mnt/data2tb/phong/speech2graph/SpeechRE-MCAM/IWSLT/Data",
        help="Output directory where TSV manifests will be saved (default: IWSLT/Data)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="asr",
        choices=["asr", "st"],
        help="Task type: 'asr' (English transcripts) or 'st' (target translations)",
    )
    parser.add_argument(
        "--tgt-lang",
        type=str,
        default="ar",
        help="Target language code (e.g. 'ar', 'de', 'es'). Default: 'ar'",
    )
    parser.add_argument(
        "--src-lang",
        type=str,
        default="en",
        help="Source language code (default: 'en')",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev", "tst-COMMON", "tst-HE"],
        help="List of splits to process (default: train dev tst-COMMON tst-HE)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Audio sample rate in Hz (default: 16000)",
    )
    parser.add_argument(
        "--audio-format",
        type=str,
        default="repo_rel",
        choices=["repo_rel", "abs", "data_rel"],
        help="Path format for audio field: 'repo_rel' (SpeechRE-MCAM/...), 'abs' (full path), 'data_rel' (relative to Data)",
    )
    parser.add_argument(
        "--host-repo-root",
        type=str,
        default="/mnt/data2tb/phong/speech2graph",
        help="Host base path to prepend when generating absolute paths (default: /mnt/data2tb/phong/speech2graph)",
    )
    parser.add_argument(
        "--output-naming",
        type=str,
        default="speechre",
        choices=["speechre", "fairseq"],
        help="'speechre' outputs train_mustc.tsv, dev_mustc.tsv; 'fairseq' outputs train_asr.tsv, etc.",
    )
    parser.add_argument(
        "--min-duration-ms",
        type=int,
        default=100,
        help="Minimum duration in ms (default: 100)",
    )
    parser.add_argument(
        "--max-duration-ms",
        type=int,
        default=30000,
        help="Maximum duration in ms to avoid GPU OOM (default: 30000 = 30s, set 0 to disable)",
    )
    parser.add_argument(
        "--skip-wav-check",
        action="store_true",
        help="Skip verifying that WAV files exist on disk (faster)",
    )

    args = parser.parse_args()

    # Automatically resolve mirror paths if running in sandboxed environment
    data_root_path = Path(args.data_root)
    if not data_root_path.exists():
        mirror_candidate = Path("/home/phong/snap/antigravity-cli/common/mnt-data2tb/speech2graph") / (
            data_root_path.relative_to("/mnt/data2tb/phong/speech2graph")
            if str(data_root_path).startswith("/mnt/data2tb/phong/speech2graph")
            else ""
        )
        if mirror_candidate.exists():
            print(f"[Notice] Remapping {data_root_path} -> mirror path {mirror_candidate}")
            data_root_path = mirror_candidate

    output_dir_path = Path(args.output_dir)
    if not output_dir_path.exists():
        mirror_out = Path("/home/phong/snap/antigravity-cli/common/mnt-data2tb/speech2graph") / (
            output_dir_path.relative_to("/mnt/data2tb/phong/speech2graph")
            if str(output_dir_path).startswith("/mnt/data2tb/phong/speech2graph")
            else ""
        )
        if mirror_out.exists():
            print(f"[Notice] Remapping output {output_dir_path} -> mirror path {mirror_out}")
            output_dir_path = mirror_out

    print("=" * 65)
    print(" MuST-C Dataset Preprocessing for SpeechRE-MCAM")
    print("=" * 65)
    print(f" Data root:       {data_root_path}")
    print(f" Output dir:      {output_dir_path}")
    print(f" Task:            {args.task.upper()} ({args.src_lang} -> {args.tgt_lang if args.task == 'st' else args.src_lang})")
    print(f" Audio format:    {args.audio_format}")
    print(f" Sample rate:     {args.sample_rate} Hz")
    print(f" Output naming:   {args.output_naming}")
    print(f" Duration limits: [{args.min_duration_ms} ms, {args.max_duration_ms} ms]")
    print("-" * 65)

    check_wav = not args.skip_wav_check

    for split in args.splits:
        split_info = find_split_dir(data_root_path, split, args.tgt_lang)
        if not split_info:
            print(f"[Warning] Split '{split}' directory not found in {data_root_path}. Skipping.")
            continue

        try:
            rows, stats = process_split(
                split=split,
                split_info=split_info,
                task=args.task,
                src_lang=args.src_lang,
                tgt_lang=args.tgt_lang,
                sample_rate=args.sample_rate,
                path_format=args.audio_format,
                host_repo_root=args.host_repo_root,
                min_duration_ms=args.min_duration_ms,
                max_duration_ms=args.max_duration_ms,
                check_wav_exists=check_wav,
            )
        except Exception as e:
            print(f"[Error] Failed to process split '{split}': {e}")
            continue

        if args.output_naming == "speechre":
            tsv_filename = f"{split}_mustc.tsv"
        else:
            tsv_filename = f"{split}_{args.task}.tsv"

        out_file = output_dir_path / tsv_filename
        write_tsv(rows, out_file)

        hours = sum(int(r["duration_ms"]) for r in rows) / (1000.0 * 3600.0)
        print(f"[{split}] -> Saved to {out_file.name}")
        print(f"       Entries: {stats['kept']:,} / {stats['total']:,} kept ({hours:.2f} hours)")
        if stats["empty_text"] > 0:
            print(f"       Filtered empty text: {stats['empty_text']}")
        if stats["short_duration"] > 0:
            print(f"       Filtered short (<{args.min_duration_ms}ms): {stats['short_duration']}")
        if stats["long_duration"] > 0:
            print(f"       Filtered long (>{args.max_duration_ms}ms): {stats['long_duration']}")
        if stats["missing_wav"] > 0:
            print(f"       Missing wav files: {stats['missing_wav']}")
        print()

    print("=" * 65)
    print("Preprocessing completed successfully!")
    print("=" * 65)


if __name__ == "__main__":
    main()
