import numpy as np
import sounddevice as sd
import soundfile as sf

def list_input_devices():
    devs = sd.query_devices()
    out = []
    for i, d in enumerate(devs):
        if d["max_input_channels"] > 0:
            out.append((i, d["name"], d["max_input_channels"]))
    return out

def device_choices():
    # For dropdown: "12 | Microphone (Realtek...)"
    choices = []
    for i, name, ch in list_input_devices():
        choices.append(f"{i} | {name}")
    return choices

def parse_device_choice(choice: str):
    # "12 | Name" -> 12
    if choice is None:
        return None
    return int(choice.split("|")[0].strip())

def _record(device, seconds, samplerate, channels):
    frames = int(seconds * samplerate)
    audio = sd.rec(frames, samplerate=samplerate, channels=channels, dtype="float32", device=device)
    sd.wait()
    return audio

def record_to_wav(out_path: str,
                  seconds: int,
                  mode: str,
                  samplerate: int = 16000,
                  channels: int = 1,
                  mic_device=None,
                  sys_device=None,
                  both_mix=(1.0, 1.0)):
    """
    mode: mic/system/both
    On Windows, system audio usually requires:
      - Stereo Mix enabled, OR
      - VB-Audio Cable/Voicemeeter, OR
      - WASAPI loopback capture (more advanced)
    """
    if mode == "mic":
        audio = _record(mic_device, seconds, samplerate, channels)

    elif mode == "system":
        audio = _record(sys_device, seconds, samplerate, channels)

    elif mode == "both":
        # Best practice: use a virtual device that already mixes mic+system into one input.
        # This fallback records sequentially then mixes (demo-friendly, not perfect sync).
        mic = _record(mic_device, seconds, samplerate, channels)
        sysa = _record(sys_device, seconds, samplerate, channels)

        n = min(len(mic), len(sysa))
        mic, sysa = mic[:n], sysa[:n]
        g_mic, g_sys = both_mix
        audio = np.clip(g_mic * mic + g_sys * sysa, -1.0, 1.0)

    else:
        raise ValueError("mode must be mic/system/both")

    sf.write(out_path, audio, samplerate)
    return out_path
