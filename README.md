# ASR Accented English Speech Fine-Tuning Workflow

This repository provides a workflow for preparing, transcribing, and fine-tuning Automatic Speech Recognition (ASR) models (OpenAI Whisper) on accented English speech data. The workflow is organized into modular scripts and notebooks for audio segmentation, transcription, dataset creation, and model training.

## Workflow Overview

1. **Audio Segmentation**  
   Split long `.wav` files into 30-second segments for easier processing.
   - (Optional) Script: [`01_30sec_audio.py`](01_30sec_audio.py)
   - Usage:
     ```sh
     python 01_30sec_audio.py --basepath /path/to/asr_accented_english_speech
     ```
   - Output: Segmented audio files in `datasets/audio_short/`

2. **Transcription with Whisper**  
   Transcribe segmented audio files using OpenAI Whisper models.
   - Script: [`02_whisper_transcribe.py`](02_whisper_transcribe.py)
   - Usage:
     ```sh
     python 02_whisper_transcribe.py --basepath /path/to/asr_accented_english_speech
     ```
   - Output: Transcripts saved as JSON in `datasets/transcript/`

3. **Dataset Creation for Hugging Face**  
   Combine audio and transcripts into a Hugging Face `DatasetDict` and push to the Hugging Face Hub.
   - Script: [`03_datacreation.py`](03_datacreation.py)
   - Usage:
     ```sh
     python 03_datacreation.py --basepath /path/to/asr_accented_english_speech
     ```
   - Output: Dataset pushed to Hugging Face Hub (e.g., `Kelelu/kehinde_voice`)

4. **Model Fine-Tuning**  
   Fine-tune Whisper models on your custom dataset.
   - Notebook: [`04_ASR_finetune.ipynb`](04_ASR_finetune.ipynb)
   - Steps:
     - Load dataset from Hugging Face Hub
     - Preprocess audio and text
     - Configure and train the model
     - Evaluate and compare WER (Word Error Rate)

## Directory Structure

```
asr_accented_english_speech/
├── 01_30sec_audio.py
├── 02_whisper_transcribe.py
├── 03_datacreation.py
├── 04_ASR_finetune.ipynb
├── datasets/
│   ├── audio_short/
│   ├── transcript/
│   └── largefiles/
├── utils_audio.py
├── requirements.txt
└── ...
```

## Requirements

- Python 3.8+
- [requirements.txt](requirements.txt) (install with `pip install -r requirements.txt`)
- Hugging Face account and token (`HF_TOKEN` environment variable)
- OpenAI Whisper, torchaudio, pandas, natsort, dotenv

## Usage Notes

- Set your Hugging Face token in your environment:
  ```sh
  export HF_TOKEN=your_hf_token
  ```
- All scripts require the `--basepath` argument pointing to the root directory.
- The workflow assumes `.wav` files are stored in `datasets/audio_full/`.

## Citation

If you use this workflow, please cite the original Whisper paper and Hugging Face datasets.

<!-- ## License

See [LICENSE](LICENSE) for details. -->