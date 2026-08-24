"""
Whisper Processor for transcribing audio
"""

from src.stt_service.core import BaseProcessor, TranscriptionResult, AudioSegment
import whisper

class WhisperProcessor(BaseProcessor):
    def __init__(self, model_size: str = "medium"):
        self.model_size = model_size
        self.model = whisper.load_model(model_size)

    def process(self, audio_path: str, **kwargs) -> TranscriptionResult:
        language = kwargs.get('language', 'en')
        result: dict = self.model.transcribe(audio_path, language=language, word_timestamps=True)
        segments = [
            AudioSegment(start=word['start'], end=word['end'], speaker="", text=word['word'])
            for segment in result.get('segments', [])
            for word in segment.get('words', [])
        ]
        return TranscriptionResult(segments=segments, language=language, model_used=self.model_size) 