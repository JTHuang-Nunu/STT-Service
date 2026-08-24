"""
Pyannote Processor for speaker diarization
"""

from src.stt_service.core import BaseProcessor, AudioSegment
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
import torch
import os

class PyannoteProcessor(BaseProcessor):
    def __init__(self, hf_token: str):
        self.hf_token = hf_token
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )

    def process(self, audio_path: str, **kwargs) -> list[AudioSegment]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline.to(device)
        with ProgressHook() as hook:
            diarization = self.pipeline(audio_path, hook=hook)
        return [
            AudioSegment(start=turn.start, end=turn.end, speaker=speaker)
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ] 