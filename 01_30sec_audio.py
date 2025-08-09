import os
import logging
import argparse
from utils_audio import split_audio, setup_logging, get_wav_files


def main(args):
    """Main function to split audio files into segments."""
    setup_logging()
    
    base_path = args.basepath

    output_dir = os.path.join(base_path, "datasets", "audio_short")
    os.makedirs(output_dir, exist_ok=True)

    wav_files = get_wav_files(base_path)
    if not wav_files:
        logging.warning("No .wav files found in the audio_full directory.")
        return
    logging.info(f"Found {len(wav_files)} .wav files to process.")

    segment_duration = 30000  # milliseconds (30 seconds)
    for ind, audio_path in enumerate(wav_files):
        try:
            split_audio(audio_path, segment_duration, output_dir, ind)
            num_segments = len(os.listdir(output_dir))
            logging.info(
                f"Processed '{os.path.basename(audio_path)}': split into {num_segments} segments of {segment_duration / 1000} seconds each."
            )
        except Exception as e:
            logging.error(f"Error processing '{audio_path}': {e}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Split .wav files into segments.")
    parser.add_argument(
        "--basepath",
        type=str,
        required=True,
        help="Base path to the asr_accented_english_speech directory."
    )
    args = parser.parse_args()

    main(args)

