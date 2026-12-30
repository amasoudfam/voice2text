# Speech to Text with TinyASR

`transcribe.py` processes an audio file locally and saves the UTF-8 transcript alongside the input, using the same filename with a `.txt` extension. Existing output files are overwritten. The default language is Persian.

## One-Time Setup (Linux / macOS)

You need Python 3.9 or later, Git, a recent Rust/Cargo toolchain supporting edition 2024, and FFmpeg. No Python packages are required. `ffmpeg` must be available on your PATH.

From the project directory, fetch the source without downloading all models and build the shared library:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/dkaraush/tinyasr.git tinyasr
cd tinyasr
git sparse-checkout init --cone
git sparse-checkout set src include
cargo rustc --release --features c-api --lib --crate-type cdylib
mkdir -p models
curl -fL https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/en-fa.tzf.gz -o models/en-fa.tzf.gz
gzip -d models/en-fa.tzf.gz
curl -fL https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/silero_vad.onnx.gz -o models/silero_vad.onnx.gz
gzip -d models/silero_vad.onnx.gz
cd ..
```

Official source and models: [TinyASR](https://github.com/dkaraush/tinyasr), [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR). Python calls the library through its [official C API](https://github.com/dkaraush/tinyasr/blob/main/include/tinyasr.h). Once setup and model downloads are complete, transcription works offline.

## Usage

```bash
python3 transcribe.py "path/to/voice.ogg"
```

This example writes `path/to/voice.txt`. Audio formats readable by FFmpeg, including WAV, MP3, and OGG, are supported.

The default model supports Persian and English. For English audio:

```bash
python3 transcribe.py "voice.mp3" --language en
```

To use another model or installation location, specify the paths explicitly. The selected language must be supported by the model:

```bash
python3 transcribe.py "voice.wav" --language fa --library /path/to/libtinyasr.so --model /path/to/en-fa.tzf --vad /path/to/silero_vad.onnx
```

On macOS, the library extension is `.dylib`. Run `python3 transcribe.py --help` to see all options.
