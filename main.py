#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import datetime
import torch
import ffmpeg
import whisper
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from dotenv import load_dotenv

load_dotenv()

# --- 1. Helper Function ---
def format_time(seconds: float) -> str:
    """Converts seconds to a HH:MM:SS.ms string format."""
    td = datetime.timedelta(seconds=seconds)
    minutes, seconds = divmod(td.seconds, 60)
    hours, minutes = divmod(minutes, 60)
    milliseconds = int(td.microseconds / 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{milliseconds:03}"

# --- 2. Core Logic ---
def run_transcription_pipeline(
    input_path: str,
    hf_token: str,
    model_size: str = "medium",
    language: str = "Chinese",
    output_filename: str | None = None
):
    """
    Runs the full speaker diarization and transcription pipeline.

    Args:
        input_path (str): Path to the input audio/video file.
        hf_token (str): Your Hugging Face access token.
        model_size (str): The Whisper model size to use (e.g., "tiny", "base", "medium", "large").
        language (str): The language of the audio.
        output_filename (str): The name of the output text file.
    """

    # --- Step A: Setup & Preprocessing ---
    if not os.path.exists(input_path):
        print(f"❌ Error: Input file not found at '{input_path}'")
        return

    print("Step 1: Setting up device (GPU/CPU)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✅ Device set to: {device.upper()}")

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    if not os.path.exists("outputs"):
        os.makedirs("outputs", exist_ok=True)
    outputs_dir = os.path.join("outputs", base_name)
    os.makedirs(outputs_dir, exist_ok=True)
    
    wav_path = os.path.join(outputs_dir, f"{base_name}.wav")

    print(f"\nStep 2: Converting '{input_path}' to 16kHz mono WAV format...")
    try:
        (
            ffmpeg
            .input(input_path)
            .output(wav_path, acodec='pcm_s16le', ac=1, ar=16000)
            .run(quiet=True, overwrite_output=True)
        )
        print(f"✅ Conversion successful. WAV file at: '{wav_path}'")
    except ffmpeg.Error as e:
        print(f"❌ Error during conversion: {e.stderr.decode()}")
        return

    # --- Step B: Speaker Diarization (pyannote) ---
    print("\nStep 3: Performing speaker diarization...")
    cache_dir = os.path.expanduser("~/.cache/pyannote")
    os.makedirs(cache_dir, exist_ok=True)
    
    try:
        diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            cache_dir=cache_dir,
            use_auth_token=hf_token
        )
        diarization_pipeline.to(torch.device(device))
        
        with ProgressHook() as hook:
            diarization = diarization_pipeline(wav_path, hook=hook)

        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                'start': turn.start,
                'end': turn.end,
                'speaker': speaker
            })
        print(f"✅ Diarization complete. Found {len(diarization.labels())} speakers.")
    except Exception as e:
        print(f"❌ Error during diarization: {e}")
        print("   Please ensure you have accepted the user conditions on Hugging Face for:")
        print("   - pyannote/speaker-diarization-3.1")
        print("   - pyannote/segmentation-3.0")
        return

    # --- Step C: Transcription (Whisper) ---
    print(f"\nStep 4: Transcribing audio with Whisper (model: {model_size})...")
    whisper_model = whisper.load_model(model_size)
    whisper_result: dict = whisper_model.transcribe(
        wav_path, language=language, word_timestamps=True
    )
    print("✅ Transcription complete.")

    # --- Step D: Aligning and Formatting ---
    print("\nStep 5: Aligning diarization and transcription results...")
    all_words = [word for segment in whisper_result.get('segments', []) for word in segment.get('words', [])]
    
    for word in all_words:
        mid_time = (word['start'] + word['end']) / 2
        # Find speaker for the word
        word['speaker'] = next((seg['speaker'] for seg in speaker_segments if seg['start'] <= mid_time <= seg['end']), "Unknown")
        
    initial_transcript = []
    if all_words:
        current_speaker = all_words[0]['speaker']
        current_text = ""
        start_time = all_words[0]['start']
        for i, word in enumerate(all_words):
            if word['speaker'] == current_speaker:
                current_text += word['word']
            else:
                initial_transcript.append({
                    'speaker': current_speaker,
                    'text': current_text,
                    'start': start_time,
                    'end': all_words[i-1]['end']
                })
                current_speaker = word['speaker']
                current_text = word['word']
                start_time = word['start']
        initial_transcript.append({
            'speaker': current_speaker,
            'text': current_text,
            'start': start_time,
            'end': all_words[-1]['end']
        })

    print("\nCleaning up 'Unknown' speakers and merging segments...")

    final_transcript = []
    # 遍歷所有片段，如果一個片段是'Unknown'且前後是同一個說話者，就將其歸屬給該說話者
    for i, entry in enumerate(initial_transcript):
        # 檢查是否為 'Unknown'，且不是第一個或最後一個片段
        if (entry['speaker'] == 'Unknown' and 
            i > 0 and 
            i < len(initial_transcript) - 1 and
            # 檢查前後說話者是否相同
            initial_transcript[i-1]['speaker'] == initial_transcript[i+1]['speaker']):
            
            # 將 'Unknown' 片段的說話者修改為與前一個片段相同
            initial_transcript[i]['speaker'] = initial_transcript[i-1]['speaker']
    final_transcript = initial_transcript
    # # 合併連續的、來自同一個說話者的片段
    # if initial_transcript:
    #     # 將第一個片段先加入最終列表
    #     final_transcript.append(initial_transcript[0])
        
    #     # 從第二個片段開始遍歷
    #     for i in range(1, len(initial_transcript)):
    #         # 如果當前片段的說話者與最終列表中的最後一個片段相同
    #         if initial_transcript[i]['speaker'] == final_transcript[-1]['speaker']:
    #             # 合併文字
    #             final_transcript[-1]['text'] += initial_transcript[i]['text']
    #             # 更新結束時間
    #             final_transcript[-1]['end'] = initial_transcript[i]['end']
    #         else:
    #             # 如果說話者不同，則直接將新片段加入列表
    #             final_transcript.append(initial_transcript[i])

    print("✅ Cleanup complete.")

    # --- (Output generation logic remains the same, but uses 'final_transcript') ---
    print("\n" + "="*50)
    print("\n--- FINAL TRANSCRIPT ---")
    print("="*50)
    output_string = ""
    for entry in final_transcript:
        formatted_start = format_time(entry['start'])
        formatted_text = "".join(entry['text'].strip().split())
        line = f"[{formatted_start}] {entry['speaker']}: {formatted_text}"
        print(line)
        output_string += line + "\n"

    transcript_filename = f"{base_name}_transcript.txt"
    with open(os.path.join(outputs_dir, transcript_filename), 'w', encoding='utf-8') as f:
        f.write(output_string)

    print("\n" + "="*50)
    print(f"\n✅ Transcript saved to '{os.path.join(outputs_dir, transcript_filename)}'")

# --- 3. Command-Line Interface ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a speaker-aware transcript from an audio/video file using Whisper and Pyannote."
    )
    parser.add_argument(
        "input_file",
        type=str,
        help="Path to the input audio or video file (e.g., my_video.mkv)."
    )
    parser.add_argument(
        "--model_size",
        type=str,
        default="medium",
        choices=["tiny", "base", "small", "medium", "large"],
        help="The Whisper model size to use (default: medium)."
    )
    parser.add_argument(
        "--language",
        type=str,
        default="Chinese",
        help="The language of the audio (default: Chinese)."
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Optional: Path to save the output transcript file. Defaults to '[input_filename]_transcript.txt'."
    )
    
    args = parser.parse_args()

    run_transcription_pipeline(
        input_path=args.input_file,
        hf_token=os.getenv("HF_TOKEN", ""),
        model_size=args.model_size,
        language=args.language,
        output_filename=args.output_file
    )