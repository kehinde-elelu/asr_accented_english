
import os
from dotenv import load_dotenv
import json
import pandas as pd
from datasets import Dataset, DatasetDict, Audio


# --- Argument Parsing ---
import argparse
parser = argparse.ArgumentParser(description="Transcribe .wav files in audio_short and save transcripts.")
parser.add_argument(
    "--basepath",
    type=str,
    required=True,
    help="Base path to the asr_accented_english_speech directory."
)
args = parser.parse_args()

# --- Environment Setup ---
load_dotenv()
os.environ["HF_DATASETS_CACHE"] = os.path.join(os.path.dirname(__file__), "datasets/largefiles")
os.environ["HF_HUB_CACHE"] = os.path.join(os.path.dirname(__file__), "datasets/largefiles")
HF_TOKEN = os.environ.get("HF_TOKEN")

# --- Load Data ---
basepath = args.basepath
json_path = os.path.join(basepath, "datasets/transcript/whisper_transcripts.json")
with open(json_path, "r") as f:
    data = json.load(f)

# --- DataFrame Creation ---
df = pd.DataFrame({
    "audio": data["audio"],
    "text": data["text"]
})

# --- Hugging Face Dataset Creation ---
ds = Dataset.from_pandas(df).cast_column("audio", Audio())

# --- Train/Test Split ---
if len(ds) > 2:
    # First split: train (80%), temp (20%)
    split_1 = ds.train_test_split(test_size=0.2, seed=42)
    train_ds = split_1["train"]
    temp_ds = split_1["test"]
    # Second split: validation (10%), test (10%) from temp
    split_2 = temp_ds.train_test_split(test_size=0.5, seed=42)
    val_ds = split_2["train"]
    test_ds = split_2["test"]
    dataset_dict = DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "test": test_ds
    })
else:
    dataset_dict = DatasetDict({"train": ds})

# --- Push to Hugging Face Hub ---
if not HF_TOKEN:
    raise RuntimeError("Please set the HF_TOKEN environment variable with your Hugging Face token.")
dataset_dict.push_to_hub("Kelelu/kehinde_voice", token=HF_TOKEN)



