from pathlib import Path
from array import array
import wave


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "data" / "chunks" / "processed_data"
OUTPUT_PATH = PROJECT_DIR / "agent_reference.wav"

START = 15.0
END = 28.0
TARGET_SAMPLE_RATE = 16_000


def find_input_file():
    matches = sorted(
        path
        for path in INPUT_DIR.rglob("*")
        if path.is_file() and path.stem == "segment_000001"
    )

    if not matches:
        raise FileNotFoundError(
            f"segment_000001 was not found under {INPUT_DIR}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            "Multiple segment_000001 files were found: "
            + ", ".join(str(path) for path in matches)
        )

    return matches[0]


def main():
    input_path = find_input_file()
    with wave.open(str(input_path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frame_count = source.getnframes()
        raw_audio = source.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(
            "The input WAV must use 16-bit PCM audio."
        )

    start_frame = int(round(START * sample_rate))
    end_frame = int(round(END * sample_rate))

    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError("The extraction interval is invalid.")

    if end_frame > frame_count:
        raise ValueError(
            f"The input is shorter than the requested end time of {END:.1f}s."
        )

    samples = array("h")
    samples.frombytes(raw_audio)
    extracted = samples[start_frame * channels:end_frame * channels]

    if channels > 1:
        extracted = array(
            "h",
            (
                sum(extracted[index:index + channels]) // channels
                for index in range(0, len(extracted), channels)
            )
        )

    if sample_rate != TARGET_SAMPLE_RATE:
        source_length = len(extracted)
        output_length = round(
            source_length * TARGET_SAMPLE_RATE / sample_rate
        )
        resampled = array("h")

        for output_index in range(output_length):
            source_position = (
                output_index * (source_length - 1)
                / max(output_length - 1, 1)
            )
            left_index = int(source_position)
            right_index = min(left_index + 1, source_length - 1)
            fraction = source_position - left_index
            value = round(
                extracted[left_index]
                + (extracted[right_index] - extracted[left_index]) * fraction
            )
            resampled.append(max(-32768, min(32767, value)))

        extracted = resampled
        sample_rate = TARGET_SAMPLE_RATE

    with wave.open(str(OUTPUT_PATH), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(extracted.tobytes())

    output_duration = len(extracted) / sample_rate

    print(f"input file found: {input_path}")
    print(f"extracted start/end time: {START:.1f}s–{END:.1f}s")
    print(f"output path: {OUTPUT_PATH}")
    print(f"output duration: {output_duration:.3f}s")


if __name__ == "__main__":
    main()
