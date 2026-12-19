# Multilingual Call-Center ASR & Speaker Diarization Pipeline

An end-to-end Automatic Speech Recognition (ASR) and speaker-role diarization pipeline built for noisy, code-mixed (Telugu / Tinglish / English) banking call recordings. It combines **Pyannote** speaker diarization and speaker-embedding verification with **Groq-hosted Whisper (`whisper-large-v3`)** transcription, alongside a local **Faster-Whisper + NLLB-200** preprocessing diagnostic suite.

---

## Key Features

- **Speaker Diarization & Role Attribution (`transcribe_dataset.py`)**
  - Segments multi-speaker audio using `pyannote/speaker-diarization-community-1` (`MIN_SPEAKERS=1`, `MAX_SPEAKERS=2`).
  - Matches anonymous diarization speaker clusters against a reference voiceprint (`agent_reference.wav`) using `pyannote/wespeaker-voxceleb-resnet34-LM` embeddings to label **Agent** vs. **Customer** turns.
- **Rate-Limited Concurrent Transcription**
  - Transcribes speech segments via Groq's `whisper-large-v3` API using a `ThreadPoolExecutor` (`MAX_WORKERS=6`) with built-in request/audio-second rate limiting (`SAFE_REQUESTS_PER_MINUTE=18`, `SAFE_AUDIO_SECONDS_PER_HOUR=7000`) and retry logic.
  - Applies conservative silence checks, normalization safety caps, and segment `avg_logprob` / `no_speech_prob` filtering.
  - Includes a `TEST_MODE` (`TEST_FILE_COUNT=10`) guard to prevent accidental quota burn before full runs.
- **Local ASR & Audio Preprocessing Diagnostics (`diagnose_asr.py`)**
  - Benchmarks **raw vs. preprocessed** audio locally with `faster-whisper` (`large-v3`, `int8`).
  - Evaluates `ffmpeg` high-pass filtering (`80 Hz`) + loudness normalization (`loudnorm`), optional stationary noise reduction (`noisereduce`), and Silero VAD (`silero-vad`).
  - Optionally computes WER/CER via `jiwer` against a reference CSV and tests non-Telugu translation with `facebook/nllb-200-distilled-600M`.
- **Reference Clip Extractor (`extract_agent_reference.py`)**
  - Extracts a 16 kHz mono 16-bit PCM speaker reference WAV from an existing audio segment for role matching.

---

## Repository Structure

```text
.
├── transcribe_dataset.py       # Main diarization + speaker-role + Groq Whisper pipeline
├── diagnose_asr.py             # Local raw vs. preprocessed ASR & WER/CER benchmark
├── extract_agent_reference.py  # Utility to extract 16 kHz mono agent_reference.wav
├── requirements.txt            # Python dependencies
├── .env.example                # Template for required API keys
├── agent_reference.wav         # Sample 16 kHz mono agent voiceprint
└── .gitignore
```

> **Note:** Large audio archives (`*.zip`), extracted chunks (`data/`), and generated transcripts (`outputs/`) are excluded from GitHub due to file-size limits and data privacy.

---

## Quick Start (Git Clone or Download ZIP)

Anyone can run this project by either cloning the repository or clicking **Code → Download ZIP** on GitHub and extracting it locally.

### 1. Prerequisites
- **Python 3.10+**
- **FFmpeg & FFprobe** installed and available on your system `PATH` (required by `diagnose_asr.py` and audio tooling).
- A **Groq API key** (`GROQ_API_KEY`) for `whisper-large-v3` inference.
- A **Hugging Face token** (`HF_TOKEN`) with access accepted for the gated Pyannote models:
  - `pyannote/speaker-diarization-community-1`
  - `pyannote/wespeaker-voxceleb-resnet34-LM`

### 2. Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your keys:

```bash
# Windows (PowerShell):
Copy-Item .env.example .env
# macOS / Linux:
# cp .env.example .env
```

Edit `.env`:
```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
```

### 4. Add Your Audio Data

Place your audio dataset in either:
- `processed_data.zip` in the project root (automatically extracted to `data/chunks/`), **or**
- Audio files (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.webm`, etc.) directly inside `data/chunks/`.

If you want to generate a new speaker reference clip from `data/chunks/processed_data/` (`segment_000001`), run:

```bash
python extract_agent_reference.py
```

### 5. Run the Pipeline

```bash
python transcribe_dataset.py
```

By default, `TEST_MODE = True` processes the first 10 files (`TEST_FILE_COUNT = 10`) and writes results to `outputs/final_transcriptions.csv`. Set `TEST_MODE = False` in `transcribe_dataset.py` when ready to process the full dataset.

### 6. Run Local ASR Diagnostics (Optional)

```bash
python diagnose_asr.py --input data/chunks/processed_data --limit 10
```

Optional flags:
- `--references path/to/refs.csv` — CSV with `file,reference` columns to compute WER and CER
- `--language te` — Force Telugu decoding instead of language autodetect
- `--translate-non-telugu` — Translate non-Telugu segments locally with `facebook/nllb-200-distilled-600M`
