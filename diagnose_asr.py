from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


MODEL_NAME = "large-v3"
TARGET_SAMPLE_RATE = 16000
MAX_NO_SPEECH_PROBABILITY = 0.85
MIN_AVG_LOGPROB = -1.2
BANKING_PROMPT = (
    "Telugu banking conversation. Tinglish and English banking terms: "
    "account, savings account, current account, loan, EMI, OTP, PIN, "
    "IFSC, UPI, debit card, credit card, balance, transaction, branch, "
    "customer, agent."
)
TEMPERATURE_LADDER = [0.0, 0.2, 0.4]
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
NLLB_LANGUAGE_CODES = {
    "hi": "hin_Deva",
    "ta": "tam_Taml",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "mr": "mar_Deva",
    "ur": "urd_Arab",
    "en": "eng_Latn",
}


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def probe_audio(path: Path) -> dict:
    result = run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(path),
    ])
    data = json.loads(result.stdout)
    stream = next(
        stream for stream in data["streams"] if stream.get("codec_type") == "audio"
    )
    sample_rate = int(stream.get("sample_rate", 0) or 0)
    channels = int(stream.get("channels", 0) or 0)
    bitrate = stream.get("bit_rate") or data.get("format", {}).get("bit_rate")
    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "bitrate": int(bitrate) if bitrate else "",
        "codec": stream.get("codec_name", ""),
        "duration": float(stream.get("duration") or data.get("format", {}).get("duration") or 0),
        "telephony_like": sample_rate < TARGET_SAMPLE_RATE or stream.get("codec_name") in {
            "amr_nb", "amr_wb", "gsm", "g722", "mulaw", "alaw",
        },
    }


def preprocess_with_ffmpeg(source: Path, destination: Path) -> None:
    run([
        "ffmpeg", "-y", "-v", "error", "-i", str(source),
        "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE),
        "-af", "highpass=f=80,loudnorm=I=-16:LRA=11:TP=-1.5",
        "-c:a", "pcm_s16le", str(destination),
    ])


def optional_denoise(path: Path, destination: Path) -> Path:
    try:
        import noisereduce as nr
        import soundfile as sf
        import numpy as np
    except ImportError:
        return path

    audio, sample_rate = sf.read(path, dtype="float32")
    reduced = nr.reduce_noise(y=audio, sr=sample_rate, stationary=True, prop_decrease=0.5)
    reduced = np.clip(reduced, -1.0, 1.0)
    sf.write(destination, reduced, sample_rate, subtype="PCM_16")
    return destination


def optional_vad(path: Path, work_dir: Path) -> Path:
    try:
        from silero_vad import collect_chunks, get_speech_timestamps, load_silero_vad, read_audio
        import soundfile as sf
    except ImportError:
        return path

    model = load_silero_vad()
    audio = read_audio(str(path), sampling_rate=TARGET_SAMPLE_RATE)
    timestamps = get_speech_timestamps(
        audio, model, sampling_rate=TARGET_SAMPLE_RATE, return_seconds=False
    )
    if not timestamps:
        return path
    speech = collect_chunks(timestamps, audio)
    output = work_dir / f"{path.stem}_speech.wav"
    sf.write(str(output), speech.numpy(), TARGET_SAMPLE_RATE, subtype="PCM_16")
    return output


def transcribe(model, path: Path, language: str | None) -> tuple[str, list[dict], str]:
    best_segments = []
    best_text = ""
    detected_language = ""
    for temperature in TEMPERATURE_LADDER:
        segments, info = model.transcribe(
            str(path),
            language=language,
            task="transcribe",
            initial_prompt=BANKING_PROMPT,
            condition_on_previous_text=False,
            vad_filter=True,
            beam_size=5,
            temperature=temperature,
            word_timestamps=False,
        )
        current = []
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            if segment.no_speech_prob >= MAX_NO_SPEECH_PROBABILITY:
                continue
            if segment.avg_logprob < MIN_AVG_LOGPROB:
                continue
            current.append({
                "start": float(segment.start),
                "end": float(segment.end),
                "text": text,
                "avg_logprob": float(segment.avg_logprob),
                "no_speech_prob": float(segment.no_speech_prob),
            })
        text = " ".join(segment["text"] for segment in current)
        best_segments = current
        best_text = text
        detected_language = getattr(info, "language", "") or ""
        if current and not looks_suspicious(current):
            break
    return best_text, best_segments, detected_language


def looks_suspicious(segments: list[dict]) -> bool:
    if not segments:
        return True
    if all(segment["no_speech_prob"] >= 0.85 for segment in segments):
        return True
    texts = [segment["text"].lower() for segment in segments]
    return len(texts) >= 3 and len(set(texts)) == 1


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, 1):
        next_row = [i]
        for j, hyp_token in enumerate(hypothesis, 1):
            next_row.append(min(
                next_row[-1] + 1,
                row[j] + 1,
                row[j - 1] + (ref_token != hyp_token),
            ))
        row = next_row
    return row[-1]


def error_rate(reference: str, hypothesis: str, character_level: bool) -> float:
    ref = list(reference.replace(" ", "")) if character_level else reference.split()
    hyp = list(hypothesis.replace(" ", "")) if character_level else hypothesis.split()
    return edit_distance(ref, hyp) / max(len(ref), 1)


def load_references(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["file"]: row["reference"] for row in csv.DictReader(handle)}


def load_local_telugu_translator():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL)
    return tokenizer, model


def translate_to_telugu(text: str, language: str, translator) -> str:
    if not text or language == "te" or translator is None:
        return text
    source_code = NLLB_LANGUAGE_CODES.get(language)
    if not source_code:
        return text
    tokenizer, model = translator
    tokenizer.src_lang = source_code
    encoded = tokenizer(text, return_tensors="pt")
    generated = model.generate(
        **encoded,
        forced_bos_token_id=tokenizer.lang_code_to_id["tel_Telu"],
        max_new_tokens=512,
    )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Local raw vs preprocessed ASR diagnostic")
    parser.add_argument("--input", type=Path, default=Path("data/chunks/processed_data"))
    parser.add_argument("--references", type=Path, help="CSV with file,reference columns")
    parser.add_argument("--output", type=Path, default=Path("outputs/asr_diagnostic_comparison.csv"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--language", choices=["te"], help="Explicit Telugu experiment; default is autodetect")
    parser.add_argument(
        "--translate-non-telugu",
        action="store_true",
        help="Use the local NLLB model to translate detected non-Telugu text",
    )
    args = parser.parse_args()

    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise RuntimeError("ffprobe and ffmpeg must be available on PATH.")

    files = sorted(path for path in args.input.rglob("*") if path.is_file())[:args.limit]
    if not files:
        raise RuntimeError(f"No audio files found under {args.input}")

    from faster_whisper import WhisperModel
    model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    references = load_references(args.references) if args.references else {}
    translator = load_local_telugu_translator() if args.translate_non_telugu else None
    rows = []

    with tempfile.TemporaryDirectory(prefix="asr_diagnostic_") as temporary:
        work_dir = Path(temporary)
        for source in files:
            info = probe_audio(source)
            prepared = work_dir / f"{source.stem}_prepared.wav"
            preprocess_with_ffmpeg(source, prepared)
            prepared = optional_denoise(prepared, work_dir / f"{source.stem}_denoised.wav")
            prepared = optional_vad(prepared, work_dir)

            raw_text, raw_segments, raw_language = transcribe(model, source, args.language)
            processed_text, processed_segments, processed_language = transcribe(model, prepared, args.language)
            reference = references.get(source.name, "")
            raw_wer = error_rate(reference, raw_text, False) if reference else ""
            processed_wer = error_rate(reference, processed_text, False) if reference else ""
            raw_cer = error_rate(reference, raw_text, True) if reference else ""
            processed_cer = error_rate(reference, processed_text, True) if reference else ""

            for variant, language, text, segments, wer, cer in [
                ("raw", raw_language, raw_text, raw_segments, raw_wer, raw_cer),
                ("preprocessed", processed_language, processed_text, processed_segments, processed_wer, processed_cer),
            ]:
                translated_text = translate_to_telugu(text, language, translator)
                if not segments:
                    segments = [{
                        "start": "", "end": "", "text": text,
                        "avg_logprob": "", "no_speech_prob": "",
                    }]
                for index, segment in enumerate(segments, 1):
                    rows.append({
                        "file": source.name,
                        "variant": variant,
                        "segment_index": index,
                        "start": segment["start"],
                        "end": segment["end"],
                        "segment_text": segment["text"],
                        "avg_logprob": segment["avg_logprob"],
                        "no_speech_prob": segment["no_speech_prob"],
                        "language": language,
                        "sample_rate": info["sample_rate"],
                        "channels": info["channels"],
                        "bitrate": info["bitrate"],
                        "codec": info["codec"],
                        "telephony_like": info["telephony_like"],
                        "full_transcription": text,
                        "telugu_translation": translated_text,
                        "wer": wer,
                        "cer": cer,
                    })
            print(f"{source.name}: {info['sample_rate']}Hz/{info['codec']} raw_vs_processed complete")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
