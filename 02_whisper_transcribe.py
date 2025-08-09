import os
import glob
import json
import argparse
import whisper
import torchaudio
from natsort import natsorted

def main(args):
    # Set torchaudio backend (can be removed if dispatcher is enabled)
    try:
        torchaudio.set_audio_backend("soundfile")
    except Exception:
        pass

    # Set Whisper cache directory
    whisper_cache = os.path.join(args.basepath, "datasets/largefiles")
    os.makedirs(whisper_cache, exist_ok=True)

    # Load Whisper model with custom cache directory
    model_types = ["tiny", "base", "small", "medium"]
    for model_type in model_types[:]:
        print(f"\nLoading Whisper model: {model_type}")
        model = whisper.load_model(model_type, download_root=whisper_cache)

        # Paths
        audio_dir = os.path.join(args.basepath, "datasets/audio_short")
        output_dir = os.path.join(args.basepath, "datasets/transcript")
        os.makedirs(output_dir, exist_ok=True)

        # Collect and sort all .wav files using natural sort
        wav_files = natsorted(glob.glob(os.path.join(audio_dir, "*.wav")))

        audio_names = []
        transcripts = []

        for wav_file in wav_files:
            filename = os.path.basename(wav_file)
            print(f"\n🎧 Transcribing: {filename}")
            result = model.transcribe(wav_file, language="en")
            transcript = result["text"]
            waveform, sample_rate = torchaudio.load(wav_file)
            waveform_list = waveform.squeeze().tolist()
            audio_names.append(wav_file)
            transcripts.append(transcript)

        output_dict = {
            "audio": audio_names,
            "text": transcripts
        }

        output_path = os.path.join(output_dir, f"whisper_transcripts_{model_type}.json")
        with open(output_path, "w") as f:
            json.dump(output_dict, f, indent=2)

        # print(output_dict)
        print(f"\n✅ Transcription and waveform data saved to:\n{output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe .wav files in audio_short and save transcripts.")
    parser.add_argument(
        "--basepath",
        type=str,
        required=True,
        help="Base path to the asr_accented_english_speech directory."
    )
    args = parser.parse_args()
    main(args)



