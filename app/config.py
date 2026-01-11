from dataclasses import dataclass

@dataclass
class AppConfig:
    samplerate: int = 16000
    channels: int = 1

    whisper_model: str = "base"     # tiny/base/small...
    whisper_device: str = "cpu"     # "cuda" if available
    whisper_compute: str = "int8"   # int8 for CPU speed

    language: str = "en"

    text_weight: float = 0.7
    audio_weight: float = 0.3
