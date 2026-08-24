"""
Base classes and interfaces for STT Service
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

@dataclass
class AudioSegment:
    """Represents an audio segment with speaker information"""
    start: float
    end: float
    speaker: str
    text: str = ""

@dataclass
class TranscriptionResult:
    """Result of transcription process"""
    segments: List[AudioSegment]
    language: str
    model_used: str

class BaseProcessor(ABC):
    """Base class for audio processors"""
    
    @abstractmethod
    def process(self, audio_path: str, **kwargs) -> Any:
        """Process audio file and return results"""
        pass

class BaseOutputFormatter(ABC):
    """Base class for output formatters"""
    
    @abstractmethod
    def format(self, result: TranscriptionResult, output_path: str) -> None:
        """Format and save transcription result"""
        pass 