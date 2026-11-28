#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd

ROOT_MARKER = "SpeechRE-MCAM"


def strip_suffix(s: str, suffix: str) -> str:
    """Tương thích Python < 3.9 (thay cho str.removesuffix)."""
    return s[: -len(suffix)] if suffix and s.endswith(suffix) else s


def rel_from_marker(abs_path: Path, marker: str) -> str:
    parts = abs_path.parts
    if marker not in parts:
        raise ValueError(f"Không tìm thấy '{marker}' trong {abs_path}")
    return "/".join(parts[parts.index(marker):])


def build_index(audio_dir: Path) -> dict:
    """Map 'train-21' -> đường dẫn tuyệt đối (chấp nhận cả train-21.wav và train-21_16k.wav)."""
    index = {}
    for p in audio_dir.rglob("*.wav"):
        full = p.resolve()
        index[p.stem] = full
        index.setdefault(strip_suffix(p.stem, "_16k"), full)
    return index


def fix_audio_field(audio_field: str, utt_id: str, index: dict, marker: str):
    parts = audio_field.split(":")
    suffix = ":" + ":".join(parts[1:]) if len(parts) > 1 else ""
    old_path = parts[0]

    key = utt_id if utt_id in index else strip_suffix(Path(old_path).stem, "_16k")
    if key not in index:
        return None
    return rel_from_marker(index[key], marker) + suffix


def main():
    ap = argparse.ArgumentParser(description="Sửa path audio trong file TSV")
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--output", default=None,
                    help="File output (mặc định: ghi đè file gốc, có tạo .bak)")
    ap.add_argument("--marker", default=ROOT_MARKER)
    args = ap.parse_args()

    audio_dir, tsv_path = Path(args.audio_dir), Path(args.tsv)
    index = build_index(audio_dir)
    print(f"Tìm thấy {len(index)} key audio trong {audio_dir}")

    df = pd.read_csv(tsv_path, sep="\t", dtype=str, keep_default_na=False, quoting=3)

    missing, new_paths = [], []
    for _, row in df.iterrows():
        new = fix_audio_field(row["audio"], row["id"], index, args.marker)
        if new is None:
            missing.append(row["id"])
            new_paths.append(row["audio"])
        else:
            new_paths.append(new)
    df["audio"] = new_paths

    out_path = Path(args.output) if args.output else tsv_path
    if out_path == tsv_path:
        tsv_path.with_suffix(tsv_path.suffix + ".bak").write_bytes(tsv_path.read_bytes())
    df.to_csv(out_path, sep="\t", index=False, quoting=3)

    print(f"Đã ghi: {out_path} ({len(df)} dòng)")
    if missing:
        print(f"[CẢNH BÁO] {len(missing)} id không tìm thấy file wav: {missing[:10]} ...")


if __name__ == "__main__":
    main()