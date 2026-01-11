# 🎧 EmotionPTT — Local Audio Emotion Detection

EmotionPTT is a **fully offline, push-to-talk audio emotion detection system** that analyzes **both what you say and how you say it**.

It combines:
- **Speech-to-Text (STT)** using Faster-Whisper
- **Text-based emotion detection** using GoEmotions (RoBERTa)
- **Audio tone emotion recognition (SER)** using SpeechBrain

The system runs **entirely locally**, supports **mic / system audio / both**, and can be used via a **CLI** or a **local Web UI**.

---

## ✨ Key Features

- 🎙️ **Audio source modes**
  - Microphone
  - System audio (loopback / virtual device)
  - Both (via mixed input)

- ⏱️ **Push-to-Talk with fixed durations**
  - 5 seconds
  - 10 seconds
  - 20 seconds

- 🧠 **Emotion analysis**
  - **GoEmotions (Text)** → Top 5 semantic emotions
  - **SER (Audio tone)** → Top 5 vocal emotions
  - Displayed **side-by-side** (no misleading fusion)

- 🖥️ **Two ways to use**
  - Local **Web UI** (recommended for most users)
  - **CLI** (for developers & power users)

- 🔒 **100% offline**
  - No APIs
  - No cloud calls
  - No data leaves your machine

---

## 🧩 Architecture Overview

