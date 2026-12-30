#!/usr/bin/env python3
"""Transcribe an audio file locally with TinyASR; see README.md for setup."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent / "tinyasr"


def load_library(path):
    lib = ct.CDLL(str(path.resolve()))
    pointer, size, string = ct.c_void_p, ct.c_size_t, ct.c_char_p
    signatures = {
        "load_file": ([string, string, string, size], pointer),
        "free": ([pointer], None),
        "file_new": ([pointer, string, ct.c_uint32, string, size], pointer),
        "file_push": ([pointer, ct.POINTER(ct.c_float), size], None),
        "file_next": ([pointer], string),
        "file_finish": ([pointer], None),
        "file_free": ([pointer], None),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(lib, "tinyasr_" + name)
        function.argtypes, function.restype = arguments, result
    return lib


def transcribe(audio, library, model, vad, language):
    lib = load_library(library)
    error = ct.create_string_buffer(1024)
    models = lib.tinyasr_load_file(os.fsencode(model), os.fsencode(vad), error, len(error))
    if not models:
        raise RuntimeError(error.value.decode("utf-8", errors="replace"))
    recording = None
    words = []

    def drain():
        while True:
            result = lib.tinyasr_file_next(recording)
            if result is None:
                break
            words.extend(json.loads(result))

    try:
        recording = lib.tinyasr_file_new(models, language.encode(), 0, error, len(error))
        if not recording:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        # Decode to disk first, keeping RAM bounded and checking FFmpeg's exit code.
        with tempfile.TemporaryFile() as pcm:
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio),
                 "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
                stdout=pcm, stderr=subprocess.PIPE,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
            pcm.seek(0)
            while data := pcm.read(16000 * 4):
                samples = (ct.c_float * (len(data) // 4)).from_buffer_copy(data)
                if sys.byteorder != "little":
                    raise RuntimeError("This script requires a little-endian system.")
                lib.tinyasr_file_push(recording, samples, len(samples))
                drain()
        lib.tinyasr_file_finish(recording)
        drain()
    finally:
        if recording:
            lib.tinyasr_file_free(recording)
        lib.tinyasr_free(models)

    text = ""
    for word in words:
        if text and not word.get("join", False):
            text += " "
        text += word["text"]
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Path to an audio file")
    parser.add_argument("--language", default="fa", help="Spoken language (default: fa)")
    suffix = "dll" if sys.platform == "win32" else "dylib" if sys.platform == "darwin" else "so"
    name = "tinyasr" if sys.platform == "win32" else "libtinyasr"
    parser.add_argument("--library", type=Path, default=ROOT / "target/release" / f"{name}.{suffix}")
    parser.add_argument("--model", type=Path, default=ROOT / "models/en-fa.tzf")
    parser.add_argument("--vad", type=Path, default=ROOT / "models/silero_vad.onnx")
    args = parser.parse_args()
    output = args.audio.with_suffix(".txt")
    if output.resolve() == args.audio.resolve():
        parser.error("Input and output paths must differ.")
    for path in (args.audio, args.library, args.model, args.vad):
        if not path.is_file():
            parser.error(f"File not found: {path}. See README.md for setup.")
    try:
        text = transcribe(args.audio, args.library, args.model, args.vad, args.language)
        output.write_text(text + ("\n" if text else ""), encoding="utf-8")
    except (OSError, RuntimeError, AttributeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
