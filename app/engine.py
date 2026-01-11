import tempfile
from .capture import record_to_wav
from .stt import LocalWhisper
from .text_emotion import GoEmotions
from .audio_emotion import SpeechBrainSER

def topk(d: dict, k=5):
    return sorted(d.items(), key=lambda x: x[1], reverse=True)[:k]

class EmotionEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.stt = LocalWhisper(cfg.whisper_model, cfg.whisper_device, cfg.whisper_compute)
        self.go = GoEmotions()
        self.ser = SpeechBrainSER()

    def run_once(self, seconds: int, mode: str, mic_device=None, sys_device=None):
        wav_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name

        record_to_wav(
            wav_path, seconds, mode,
            samplerate=self.cfg.samplerate, channels=self.cfg.channels,
            mic_device=mic_device, sys_device=sys_device
        )

        stt_out = self.stt.transcribe(wav_path, language=self.cfg.language)
        text = stt_out["text"]

        go_probs = self.go.predict_all(text)
        ser_probs = self.ser.predict_all(wav_path)

        return {
            "wav": wav_path,
            "transcript": text,
            "go_top5": topk(go_probs, 5),
            "ser_top5": topk(ser_probs, 5),
            "go_all": go_probs,     # keep if you want later, harmless
            "ser_all": ser_probs,
        }
