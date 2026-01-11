from speechbrain.inference.interfaces import foreign_class

class SpeechBrainSER:
    def __init__(self):
        # downloads model on first run (local cache)
        self.classifier = foreign_class(
            source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
            pymodule_file="custom_interface.py",
            classname="CustomEncoderWav2vec2Classifier",
        )

    def predict_all(self, wav_path: str) -> dict:
        """
        Returns probs across model labels, e.g. angry/happy/sad/neutral
        """
        out = self.classifier.classify_file(wav_path)
        # SpeechBrain returns (probability, score, index, text) depending on interface;
        # We'll derive probs from score vector if available.
        # Robust fallback: use text label confidence only.
        try:
            # out: (prob, score, index, text) - prob is tensor of probs per class
            probs = out[0].squeeze().tolist()
            labels = self.classifier.hparams.label_encoder.decode_ndim(range(len(probs)))
            return {str(labels[i]): float(probs[i]) for i in range(len(probs))}
        except Exception:
            # fallback: single top label
            label = str(out[-1])
            return {label: 1.0}
