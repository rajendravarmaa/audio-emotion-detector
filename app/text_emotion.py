import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "SamLowe/roberta-base-go_emotions"

class GoEmotions:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(self.device)
        self.model.eval()
        self.labels = self.model.config.id2label

    @torch.no_grad()
    def predict_all(self, text: str) -> dict:
        if not text.strip():
            return {self.labels[i]: 0.0 for i in range(len(self.labels))}

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True).to(self.device)
        logits = self.model(**inputs).logits[0].detach().cpu().numpy()

        # multi-label
        probs = 1 / (1 + np.exp(-logits))
        return {self.labels[i]: float(probs[i]) for i in range(len(probs))}

    def top5(self, probs: dict):
        return sorted(probs.items(), key=lambda x: x[1], reverse=True)[:5]
