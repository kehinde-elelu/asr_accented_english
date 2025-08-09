import os
from pydub import AudioSegment
import math
import logging
import glob


def split_audio(audio_path, segment_length_ms, output_dir, ind_):
    """Splits an audio file into smaller segments of specified length.

    Args:
        audio_path (str): Path to the input audio file.
        segment_length_ms (int): Length of each segment in milliseconds.
        output_dir (str): Directory to save the output segments.
        ind_ (int): Index for file naming.
    """
    audio = AudioSegment.from_file(f"{audio_path}")
    total_length_ms = len(audio)
    num_segments = math.ceil(total_length_ms / segment_length_ms)
    file_name_ = audio_path.split("/")[-1].split(".")[0]
    for i in range(num_segments):
        start_ms = i * segment_length_ms
        end_ms = min((i + 1) * segment_length_ms, total_length_ms)
        segment = audio[start_ms:end_ms]
        output_path = f"{output_dir}/{file_name_}_{ind_}_{i+1}.wav"
        segment.export(output_path, format="wav")


def setup_logging():
    """Configure logging for the script."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

def get_wav_files(base_path):
    """Return a list of .wav files in the audio_full directory."""
    audio_dir = os.path.join(base_path, "datasets", "audio_full")
    return glob.glob(os.path.join(audio_dir, "*.wav"))
