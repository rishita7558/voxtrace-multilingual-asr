from __future__ import annotations

import csv
import io
import os
import re
import time
import zipfile
import threading
import wave
import unicodedata
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from dotenv import load_dotenv
from groq import Groq
from pyannote.audio import Inference, Model, Pipeline
from pyannote.core import Segment
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

ZIP_FILE = PROJECT_DIR / "processed_data.zip"

AUDIO_DIR = PROJECT_DIR / "data" / "chunks"

OUTPUT_DIR = PROJECT_DIR / "outputs"

CSV_FILE = OUTPUT_DIR / "final_transcriptions.csv"


# ------------------------------------------------------------
# Whisper
# ------------------------------------------------------------

WHISPER_MODEL = "whisper-large-v3"

# Let Whisper detect the language for each pre-recorded chunk.
WHISPER_LANGUAGE = None
MIN_SEGMENT_AVG_LOGPROB = -1.2
NON_TELUGU_POLICY = "preserve_source_text"


# ------------------------------------------------------------
# Diarization
# ------------------------------------------------------------

DIARIZATION_MODEL = (
    "pyannote/speaker-diarization-community-1"
)

SPEAKER_EMBEDDING_MODEL = (
    "pyannote/wespeaker-voxceleb-resnet34-LM"
)

MIN_SPEAKERS = 1
MAX_SPEAKERS = 2


# ------------------------------------------------------------
# Speaker-role assignment
# ------------------------------------------------------------

# Diarization labels are anonymous. This recording is used to identify
# which anonymous speaker is the AGENT on each audio file.
# Set this manually to the known agent recording you want to use.
AGENT_REFERENCE_AUDIO = PROJECT_DIR / "agent_reference.wav"

# Keep the quota-protecting test gate enabled until the output is verified.
TEST_MODE = True
TEST_FILE_COUNT = 10
DRY_RUN = False


# ------------------------------------------------------------
# Groq rate limiting
# ------------------------------------------------------------

# Current Groq documentation lists the base Developer-plan
# limit for whisper-large-v3 as:
#
#   20 RPM
#   2,000 RPD
#   7,200 audio seconds/hour
#
# We intentionally stay below those values.

SAFE_REQUESTS_PER_MINUTE = 18

SAFE_AUDIO_SECONDS_PER_HOUR = 7000


# ------------------------------------------------------------
# Parallelism
# ------------------------------------------------------------

# This controls concurrent workers.
#
# The rate limiter still prevents us from exceeding Groq's
# request/audio limits.

MAX_WORKERS = 6


# ------------------------------------------------------------
# Retry configuration
# ------------------------------------------------------------

MAX_RETRIES = 6

# Conservative thresholds used only to identify clearly silent WAV chunks.
# Speech is never removed based on these values.
SILENCE_RMS_THRESHOLD = 0.0015
SILENCE_PEAK_THRESHOLD = 0.003
MAX_SAFE_NORMALIZATION_GAIN = 4.0
MAX_NO_SPEECH_PROBABILITY = 0.85
HIGH_PASS_CUTOFF_HZ = 80.0
MIN_VALID_SEGMENTS_FOR_RETRY = 1


# ------------------------------------------------------------
# Audio extensions
# ------------------------------------------------------------

AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".webm",
    ".mp4",
    ".mpeg",
    ".mpga"
}


# ============================================================
# PROCESS ENVIRONMENT
# ============================================================

load_dotenv(PROJECT_DIR / ".env")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
HF_TOKEN = os.environ.get("HF_TOKEN")


if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set in the process environment."
    )

if not HF_TOKEN:
    raise RuntimeError(
        "HF_TOKEN is not set in the process environment."
    )


# ============================================================
# CREATE DIRECTORIES
# ============================================================

AUDIO_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXTRACT ZIP
# ============================================================

def extract_dataset():

    # If audio already exists, don't extract again.

    existing_audio = list(
        AUDIO_DIR.rglob("*")
    )

    existing_audio = [
        p for p in existing_audio
        if p.is_file()
        and p.suffix.lower()
        in AUDIO_EXTENSIONS
    ]

    if existing_audio:

        print(
            f"Found {len(existing_audio)} existing "
            f"audio files."
        )

        return


    if not ZIP_FILE.exists():

        raise FileNotFoundError(
            f"Cannot find {ZIP_FILE}"
        )


    print()
    print("Extracting processed_data.zip...")

    with zipfile.ZipFile(
        ZIP_FILE,
        "r"
    ) as zip_ref:

        zip_ref.extractall(
            AUDIO_DIR
        )

    print("Extraction complete.")


# ============================================================
# FIND AUDIO FILES
# ============================================================

def find_audio_files():

    files = sorted(

        p for p in AUDIO_DIR.rglob("*")

        if (
            p.is_file()
            and p.suffix.lower()
            in AUDIO_EXTENSIONS
        )
    )

    if not files:

        raise RuntimeError(
            "No audio files found."
        )

    return files


# ============================================================
# RATE LIMITER
# ============================================================

class GroqRateLimiter:

    def __init__(
        self,
        requests_per_minute,
        audio_seconds_per_hour
    ):

        self.requests_per_minute = (
            requests_per_minute
        )

        self.audio_seconds_per_hour = (
            audio_seconds_per_hour
        )

        self.request_times = deque()

        self.audio_times = deque()

        self.lock = threading.Lock()


    def wait(
        self,
        audio_seconds
    ):

        while True:

            with self.lock:

                now = time.monotonic()


                # --------------------------------------------
                # Remove requests older than 60 seconds
                # --------------------------------------------

                while (
                    self.request_times
                    and
                    now - self.request_times[0]
                    >= 60
                ):

                    self.request_times.popleft()


                # --------------------------------------------
                # Remove audio usage older than 1 hour
                # --------------------------------------------

                while (
                    self.audio_times
                    and
                    now - self.audio_times[0][0]
                    >= 3600
                ):

                    self.audio_times.popleft()


                # --------------------------------------------
                # Current audio usage
                # --------------------------------------------

                current_audio = sum(
                    duration
                    for _, duration
                    in self.audio_times
                )


                request_ok = (
                    len(self.request_times)
                    < self.requests_per_minute
                )


                audio_ok = (
                    current_audio
                    + audio_seconds
                    <= self.audio_seconds_per_hour
                )


                if request_ok and audio_ok:

                    self.request_times.append(
                        now
                    )

                    self.audio_times.append(
                        (
                            now,
                            audio_seconds
                        )
                    )

                    return


                # --------------------------------------------
                # Calculate sleep time
                # --------------------------------------------

                sleep_times = []


                if not request_ok:

                    sleep_times.append(
                        60
                        - (
                            now
                            - self.request_times[0]
                        )
                    )


                if not audio_ok:

                    oldest_audio_time = (
                        self.audio_times[0][0]
                    )

                    sleep_times.append(
                        3600
                        - (
                            now
                            - oldest_audio_time
                        )
                    )


                sleep_for = max(
                    min(sleep_times),
                    0.1
                )


            time.sleep(sleep_for)


rate_limiter = GroqRateLimiter(
    requests_per_minute=
        SAFE_REQUESTS_PER_MINUTE,

    audio_seconds_per_hour=
        SAFE_AUDIO_SECONDS_PER_HOUR
)


# ============================================================
# GROQ CLIENT
# ============================================================

groq_client = Groq(
    api_key=GROQ_API_KEY
)


# ============================================================
# PYANNOTE STATE
# ============================================================

diarization_pipeline = None
speaker_embedding_pipeline = None
agent_reference_embedding = None


def load_audio_for_pyannote(audio_file):
    """Load PCM WAV audio in memory to avoid the torchcodec decoder."""

    audio_file = Path(audio_file)

    if audio_file.suffix.lower() != ".wav":
        return str(audio_file)

    with wave.open(str(audio_file), "rb") as audio:
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        sample_rate = audio.getframerate()
        frame_count = audio.getnframes()
        raw_audio = audio.readframes(frame_count)

    if sample_width == 1:
        samples = torch.tensor(
            list(raw_audio),
            dtype=torch.float32
        ).reshape(-1, channels)
        samples = (samples - 128.0) / 128.0
    elif sample_width == 2:
        samples = torch.frombuffer(
            bytearray(raw_audio),
            dtype=torch.int16
        ).clone().float().reshape(-1, channels)
        samples /= 32768.0
    elif sample_width == 4:
        samples = torch.frombuffer(
            bytearray(raw_audio),
            dtype=torch.int32
        ).clone().float().reshape(-1, channels)
        samples /= 2147483648.0
    else:
        raise ValueError(
            f"Unsupported WAV sample width: {sample_width} bytes"
        )

    return {
        "waveform": samples.transpose(0, 1).contiguous(),
        "sample_rate": sample_rate,
        "uri": str(audio_file)
    }


def load_models():
    """Load gated Hugging Face models only when processing is requested."""

    global diarization_pipeline
    global speaker_embedding_pipeline
    global agent_reference_embedding

    if not AGENT_REFERENCE_AUDIO.exists():
        raise FileNotFoundError(
            "Known agent reference recording was not found: "
            f"{AGENT_REFERENCE_AUDIO}. Update AGENT_REFERENCE_AUDIO "
            "near the top of transcribe_dataset.py."
        )

    print()
    print("Loading speaker diarization model...")

    try:
        diarization_pipeline = Pipeline.from_pretrained(
            DIARIZATION_MODEL,
            token=HF_TOKEN
        )
    except Exception as error:
        raise RuntimeError(
            "Could not load the gated Hugging Face model "
            f"'{DIARIZATION_MODEL}'. Open its Hugging Face page, "
            "accept the model conditions, and ensure HF_TOKEN belongs "
            "to an account with access. Then retry. Original error: "
            f"{error}"
        ) from error

    if torch.cuda.is_available():
        print("CUDA detected.")
        diarization_pipeline.to(torch.device("cuda"))
    else:
        print("CUDA not detected.")
        print("Diarization will run on CPU.")

    print("Loading speaker embedding model...")

    try:
        speaker_embedding_model = Model.from_pretrained(
            SPEAKER_EMBEDDING_MODEL,
            token=HF_TOKEN
        )
        speaker_embedding_pipeline = Inference(
            speaker_embedding_model,
            window="whole"
        )
    except Exception as error:
        raise RuntimeError(
            "Could not load the speaker embedding model "
            f"'{SPEAKER_EMBEDDING_MODEL}'. Check Hugging Face access "
            "for this model and HF_TOKEN. Original error: "
            f"{error}"
        ) from error

    if torch.cuda.is_available():
        speaker_embedding_pipeline.to(torch.device("cuda"))

    agent_reference_embedding = speaker_embedding_pipeline(
        load_audio_for_pyannote(AGENT_REFERENCE_AUDIO)
    )


# ============================================================
# THREAD LOCK
# ============================================================

csv_lock = threading.Lock()


# ============================================================
# AUDIO DURATION
# ============================================================

def get_audio_duration(audio_file):

    """
    We don't require an audio library here.
    Since your teammate created approximately 30-sec chunks,
    use 30 seconds as the rate-limit reservation.

    For a more accurate value, the function tries to use
    torchaudio.
    """

    try:

        import torchaudio

        info = torchaudio.info(
            str(audio_file)
        )

        duration = (
            info.num_frames
            / info.sample_rate
        )

        return float(duration)

    except Exception:

        return 30.0


# ============================================================
# DIARIZATION
# ============================================================

def diarize_audio(
    audio_file
):

    """
    Returns:

        [
            {
                "start": ...,
                "end": ...,
                "speaker": "SPEAKER_00"
            },
            ...
        ]
    """

    output = diarization_pipeline(
        load_audio_for_pyannote(audio_file),
        min_speakers=MIN_SPEAKERS,
        max_speakers=MAX_SPEAKERS
    )


    # Community-1 provides exclusive diarization,
    # which is particularly useful for reconciling
    # speaker turns with ASR timestamps.

    if hasattr(
        output,
        "exclusive_speaker_diarization"
    ):

        diarization = (
            output.exclusive_speaker_diarization
        )

    else:

        diarization = (
            output.speaker_diarization
        )


    turns = []


    for track in diarization.itertracks(
        yield_label=True
    ):

        if len(track) == 3:
            turn, _, speaker = track
        else:
            turn, speaker = track

        turns.append({

            "start":
                float(turn.start),

            "end":
                float(turn.end),

            "speaker":
                str(speaker)

        })


    return turns


# ============================================================
# WHISPER TRANSCRIPTION
# ============================================================

def prepare_audio_for_groq(audio_file, enhanced=True):
    """Return an uploadable WAV buffer, or None for clearly silent WAV audio."""

    audio_file = Path(audio_file)

    if audio_file.suffix.lower() != ".wav":
        return open(audio_file, "rb")

    with wave.open(str(audio_file), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frame_count = source.getnframes()
        raw_audio = source.readframes(frame_count)

    if sample_width != 2 or not raw_audio:
        return open(audio_file, "rb")

    samples = torch.frombuffer(
        bytearray(raw_audio),
        dtype=torch.int16
    ).clone().float().reshape(-1, channels)
    mono = samples.mean(dim=1) / 32768.0
    mono = mono - torch.mean(mono)
    rms = float(torch.sqrt(torch.mean(mono * mono)))
    peak = float(torch.max(torch.abs(mono)))

    if peak < SILENCE_PEAK_THRESHOLD or rms < SILENCE_RMS_THRESHOLD:
        return None

    samples = mono.unsqueeze(1) * 32768.0

    if sample_rate != 16000:
        source_samples = samples[:, 0]
        output_count = round(
            source_samples.numel() * 16000 / sample_rate
        )
        source_positions = torch.linspace(
            0,
            source_samples.numel() - 1,
            output_count
        )
        left = source_positions.floor().long()
        right = torch.clamp(left + 1, max=source_samples.numel() - 1)
        fraction = source_positions - left
        resampled = source_samples[left] * (1 - fraction)
        resampled += source_samples[right] * fraction
        samples = resampled.unsqueeze(1)
        sample_rate = 16000

    if enhanced and samples.shape[0] > 1:
        signal = samples[:, 0] / 32768.0
        dt = 1.0 / sample_rate
        rc = 1.0 / (2.0 * 3.141592653589793 * HIGH_PASS_CUTOFF_HZ)
        alpha = rc / (rc + dt)
        filtered = torch.empty_like(signal)
        filtered[0] = signal[0]
        filtered[1:] = alpha * (
            filtered[:-1] + signal[1:] - signal[:-1]
        )
        samples = filtered.unsqueeze(1) * 32768.0

    normalized_peak = float(torch.max(torch.abs(samples)))
    if normalized_peak > 0:
        gain = min(
            MAX_SAFE_NORMALIZATION_GAIN,
            0.95 * 32767 / normalized_peak
        )
        if gain > 1.0:
            samples = samples * gain

    pcm = torch.clamp(samples, -32768, 32767).short().numpy().tobytes()
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)
    output.seek(0)
    output.name = audio_file.name
    return output


def conservative_text_correction(text):
    """Normalize formatting only; never replace or add spoken words."""

    return " ".join(
        unicodedata.normalize("NFC", text).split()
    )


def extract_valid_whisper_segments(response, duration):
    """Keep only non-empty, finite, timestamped speech segments."""

    valid_segments = []

    if isinstance(response, dict):
        response_segments = response.get("segments", [])
    else:
        response_segments = getattr(response, "segments", [])

    for segment in response_segments or []:
        if isinstance(segment, dict):
            start = segment.get("start")
            end = segment.get("end")
            text = segment.get("text", "")
        else:
            start = getattr(segment, "start", None)
            end = getattr(segment, "end", None)
            text = getattr(segment, "text", "")
        no_speech_probability = (
            segment.get("no_speech_prob")
            if isinstance(segment, dict)
            else getattr(segment, "no_speech_prob", None)
        )
        average_log_probability = (
            segment.get("avg_logprob")
            if isinstance(segment, dict)
            else getattr(segment, "avg_logprob", None)
        )

        if (
            no_speech_probability is not None
            and float(no_speech_probability) >= MAX_NO_SPEECH_PROBABILITY
        ):
            continue

        if (
            average_log_probability is not None
            and float(average_log_probability) < MIN_SEGMENT_AVG_LOGPROB
        ):
            continue

        try:
            start = float(start)
            end = float(end)
        except (TypeError, ValueError):
            continue

        text = conservative_text_correction(str(text))
        if not text or not (0 <= start < end):
            continue

        valid_segments.append({
            "start": start,
            "end": min(end, duration),
            "text": text,
            "avg_logprob": (
                float(average_log_probability)
                if average_log_probability is not None
                else None
            ),
            "no_speech_prob": (
                float(no_speech_probability)
                if no_speech_probability is not None
                else None
            )
        })

    return [
        segment for segment in valid_segments
        if segment["end"] > segment["start"]
    ]


def is_suspicious_transcription(segments):
    """Detect obvious repetition without judging valid Telugu/Tinglish text."""

    if len(segments) < MIN_VALID_SEGMENTS_FOR_RETRY:
        return True

    texts = [segment["text"] for segment in segments]
    normalized = [re.sub(r"\s+", " ", text).strip().lower() for text in texts]

    if normalized and len(set(normalized)) == 1 and len(normalized) >= 3:
        return True

    for text in normalized:
        words = text.split()
        if len(words) >= 6 and len(set(words)) == 1:
            return True

    return False

def transcribe_audio(
    audio_file
):

    duration = get_audio_duration(
        audio_file
    )


    rate_limiter.wait(
        duration
    )


    detected_language = None

    for attempt in range(
        MAX_RETRIES
    ):

        audio_upload = None
        try:
            audio_upload = prepare_audio_for_groq(
                audio_file,
                enhanced=(attempt == 0)
            )
            if audio_upload is None:
                return []

            request_language = (
                detected_language
                if detected_language
                else WHISPER_LANGUAGE
            )

            request_options = {
                "file": audio_upload,
                "model": WHISPER_MODEL,
                "response_format": "verbose_json",
                "timestamp_granularities": ["segment"],
                "temperature": 0.0
            }
            if request_language:
                request_options["language"] = request_language

            response = (
                groq_client
                .audio
                .transcriptions
                .create(
                    **request_options
                )
            )

            detected_language = getattr(response, "language", None)
            if isinstance(response, dict):
                detected_language = response.get("language")

            if detected_language:
                detected_language = str(detected_language).lower()

            # No approved Telugu translation engine is part of this pipeline.
            # Preserve non-Telugu source text rather than fabricate a translation.
            if detected_language and detected_language != "te":
                print(
                    f"\nDetected language '{detected_language}' for "
                    f"{audio_file.name}; preserving source transcription."
                )

            segments = extract_valid_whisper_segments(response, duration)
            if segments and not is_suspicious_transcription(segments):
                return segments

            if attempt + 1 < MAX_RETRIES:
                print(
                    f"\nSuspicious empty Whisper response for "
                    f"{audio_file.name}; retrying..."
                )
                time.sleep(min(2 ** attempt, 60))
                continue

            return []


        except Exception as e:

            error_text = str(e)

            print(
                f"\nGroq error for "
                f"{audio_file.name}: "
                f"{error_text}"
            )


            # Exponential backoff.
            #
            # Groq returns HTTP 429 when a rate
            # limit is exceeded.

            wait_time = min(
                2 ** attempt,
                60
            )

            print(
                f"Retrying in "
                f"{wait_time}s..."
            )

            time.sleep(
                wait_time
            )
        finally:
            if audio_upload is not None:
                audio_upload.close()


    raise RuntimeError(
        f"Whisper failed after "
        f"{MAX_RETRIES} retries: "
        f"{audio_file.name}"
    )


# ============================================================
# TIMESTAMP OVERLAP
# ============================================================

def calculate_overlap(
    start1,
    end1,
    start2,
    end2
):

    return max(
        0.0,

        min(
            end1,
            end2
        )
        -
        max(
            start1,
            start2
        )
    )


# ============================================================
# ASSIGN SPEAKER ROLE
# ============================================================

def create_role_mapping(
    diarization,
    audio_file
):

    """
    Converts:

        SPEAKER_00
        SPEAKER_01

    into:

        AGENT
        CUSTOMER

    by comparing each diarized speaker with the known agent voice.
    """

    speaker_turns = {}


    for turn in diarization:

        speaker = turn["speaker"]

        speaker_turns.setdefault(speaker, []).append(turn)


    speakers = list(speaker_turns)


    if not speakers:

        return {}


    speaker_scores = {}

    reference_embedding = torch.as_tensor(
        agent_reference_embedding
    ).flatten()

    audio_input = load_audio_for_pyannote(audio_file)

    for speaker, turns in speaker_turns.items():
        embeddings = []

        for turn in turns:
            if turn["end"] <= turn["start"]:
                continue

            embedding = speaker_embedding_pipeline.crop(
                audio_input,
                Segment(turn["start"], turn["end"])
            )
            embeddings.append(torch.as_tensor(embedding).flatten())

        if embeddings:
            speaker_embedding = torch.stack(embeddings).mean(dim=0)
            speaker_scores[speaker] = torch.nn.functional.cosine_similarity(
                speaker_embedding.unsqueeze(0),
                reference_embedding.unsqueeze(0)
            ).item()

    if not speaker_scores:
        return {speaker: "UNKNOWN" for speaker in speakers}

    agent_speaker = max(
        speaker_scores,
        key=speaker_scores.get
    )

    role_mapping = {
        speaker: (
            "AGENT" if speaker == agent_speaker
            else "CUSTOMER"
        )
        for speaker in speakers
    }


    # If diarization detects unexpected
    # additional speakers.

    if len(speakers) > MAX_SPEAKERS:
        ranked_speakers = sorted(
            speakers,
            key=lambda speaker: speaker_scores.get(speaker, float("-inf")),
            reverse=True
        )
        for speaker in ranked_speakers[2:]:
            role_mapping[speaker] = "OTHER"


    return role_mapping


# ============================================================
# ALIGN WHISPER SEGMENTS WITH SPEAKERS
# ============================================================

def align_transcription(
    whisper_segments,
    diarization,
    audio_file
):

    role_mapping = create_role_mapping(
        diarization,
        audio_file
    )


    dialogue = []


    for segment in whisper_segments:

        start = segment["start"]

        end = segment["end"]

        text = segment["text"].strip()


        if not text:

            continue


        # --------------------------------------------
        # Find speaker with maximum overlap
        # --------------------------------------------

        speaker_overlap = {}


        for turn in diarization:

            overlap = calculate_overlap(

                start,
                end,

                turn["start"],
                turn["end"]

            )


            if overlap > 0:

                speaker = turn["speaker"]

                speaker_overlap[speaker] = (
                    speaker_overlap.get(
                        speaker,
                        0.0
                    )
                    + overlap
                )


        if speaker_overlap:

            best_speaker = max(
                speaker_overlap,

                key=speaker_overlap.get
            )


            role = role_mapping.get(
                best_speaker,
                "UNKNOWN"
            )

        else:

            role = "UNKNOWN"


        # --------------------------------------------
        # Merge consecutive segments from
        # the same speaker.
        # --------------------------------------------

        if (
            dialogue
            and
            dialogue[-1]["speaker"]
            == role
        ):

            dialogue[-1]["text"] += (
                " " + text
            )

            dialogue[-1]["end"] = end

        else:

            dialogue.append({

                "speaker":
                    role,

                "text":
                    text,

                "start":
                    start,

                "end":
                    end

            })


    return dialogue


# ============================================================
# FORMAT FINAL TRANSCRIPTION
# ============================================================

def format_transcription(
    dialogue
):

    lines = []


    for turn in dialogue:

        speaker = turn["speaker"]

        text = turn["text"].strip()


        if not text:

            continue


        lines.append(
            f"[{speaker}] {text}"
        )


    return "\n".join(
        lines
    )


# ============================================================
# CSV CHECKPOINTING
# ============================================================

def load_completed_file_numbers():

    completed = set()


    if not CSV_FILE.exists():

        return completed


    try:

        with open(
            CSV_FILE,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            reader = csv.DictReader(f)


            for row in reader:

                try:

                    completed.add(
                        int(
                            row["file_no"]
                        )
                    )

                except (
                    ValueError,
                    KeyError,
                    TypeError
                ):

                    continue


    except Exception:

        pass


    return completed


# ============================================================
# INITIALIZE CSV
# ============================================================

def initialize_csv():

    if CSV_FILE.exists():

        return


    with open(
        CSV_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "file_no",
            "transcription"
        ])


# ============================================================
# APPEND ONE RESULT
# ============================================================

def append_result(
    file_no,
    transcription
):

    with csv_lock:

        with open(
            CSV_FILE,
            "a",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                file_no,
                transcription
            ])


# ============================================================
# PROCESS ONE AUDIO FILE
# ============================================================

def process_file(
    file_no,
    audio_file
):

    try:

        # --------------------------------------------
        # 1. Whisper; silent chunks stop here.
        # --------------------------------------------

        whisper_segments = (
            transcribe_audio(
                audio_file
            )
        )

        if not whisper_segments:
            append_result(file_no, "")
            return {
                "file_no": file_no,
                "status": "success"
            }


        # --------------------------------------------
        # 2. Diarization
        # --------------------------------------------

        diarization = diarize_audio(
            audio_file
        )


        # --------------------------------------------
        # 3. Timestamp alignment
        # --------------------------------------------

        dialogue = align_transcription(

            whisper_segments,

            diarization,

            audio_file

        )


        # --------------------------------------------
        # 4. Final text
        # --------------------------------------------

        transcription = (
            format_transcription(
                dialogue
            )
        )


        if not transcription:
            transcription = ""


        # --------------------------------------------
        # 5. Immediately checkpoint
        # --------------------------------------------

        append_result(
            file_no,
            transcription
        )


        return {

            "file_no":
                file_no,

            "status":
                "success"

        }


    except Exception as e:

        print()
        print(
            f"FAILED: "
            f"{file_no} - "
            f"{audio_file.name}"
        )

        print(
            str(e)
        )


        return {

            "file_no":
                file_no,

            "status":
                "failed",

            "error":
                str(e)

        }


# ============================================================
# SORT FINAL CSV
# ============================================================

def sort_final_csv():

    if not CSV_FILE.exists():

        return


    with open(
        CSV_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(
            csv.DictReader(f)
        )


    rows.sort(
        key=lambda row:
            int(row["file_no"])
    )


    with open(
        CSV_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=[
                "file_no",
                "transcription"
            ]

        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("VOCAB AI — TELUGU ASR + SPEAKER DIARIZATION")
    print("=" * 60)


    # --------------------------------------------
    # Extract
    # --------------------------------------------

    extract_dataset()


    # --------------------------------------------
    # Find audio
    # --------------------------------------------

    audio_files = find_audio_files()

    if DRY_RUN:
        print()
        print(
            "DRY_RUN enabled; no diarization, API calls, "
            "or CSV rows will be created."
        )
        for audio_file in audio_files[:TEST_FILE_COUNT]:
            print(audio_file)
        return

    load_models()


    print()
    print(
        f"Total audio files: "
        f"{len(audio_files)}"
    )


    # --------------------------------------------
    # Initialize CSV
    # --------------------------------------------

    initialize_csv()


    # --------------------------------------------
    # Resume capability
    # --------------------------------------------

    completed = (
        load_completed_file_numbers()
    )


    pending = [

        (
            file_no,
            audio_file
        )

        for file_no, audio_file
        in enumerate(
            audio_files,
            start=1
        )

        if file_no not in completed

    ]

    if TEST_MODE:
        pending = [
            item for item in pending
            if item[0] <= TEST_FILE_COUNT
        ]
        print(
            f"TEST_MODE enabled: processing at most the first "
            f"{TEST_FILE_COUNT} files."
        )


    print(
        f"Already completed: "
        f"{len(completed)}"
    )

    print(
        f"Remaining: "
        f"{len(pending)}"
    )


    if not pending:

        print()
        print(
            "Everything is already "
            "transcribed."
        )

        return


    # --------------------------------------------
    # Process concurrently
    # --------------------------------------------

    results = []


    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {

            executor.submit(
                process_file,
                file_no,
                audio_file
            ):
            file_no

            for file_no, audio_file
            in pending

        }


        with tqdm(
            total=len(futures),
            desc="Processing audio"
        ) as progress:

            for future in as_completed(
                futures
            ):

                result = (
                    future.result()
                )

                results.append(
                    result
                )

                progress.update(1)


    # --------------------------------------------
    # Sort CSV
    # --------------------------------------------

    sort_final_csv()


    successful = sum(

        r["status"] == "success"

        for r in results

    )


    failed = sum(

        r["status"] == "failed"

        for r in results

    )


    # --------------------------------------------
    # Summary
    # --------------------------------------------

    print()
    print("=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)

    print(
        f"Successful this run : "
        f"{successful}"
    )

    print(
        f"Failed this run     : "
        f"{failed}"
    )

    print()
    print(
        "Final CSV:"
    )

    print(
        CSV_FILE
    )

    print()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()