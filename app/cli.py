from pynput import keyboard
from .config import AppConfig
from .engine import EmotionEngine
from .capture import list_devices

def print_devices():
    devs = list_devices()
    for i, d in enumerate(devs):
        print(f"[{i}] {d['name']} | in={d['max_input_channels']} out={d['max_output_channels']}")

def print_block(title, items):
    print(f"\n=== {title} ===")
    for k, v in items:
        print(f"{str(k):16s} {float(v):0.4f}")

def run_cli():
    cfg = AppConfig()
    engine = EmotionEngine(cfg)

    mode_cycle = ["mic", "system", "both"]
    mode_idx = 0
    seconds = 5

    mic_device = None
    sys_device = None

    print("Controls: m toggle mode | 5=5s | 1=10s | 2=20s | space run | d list devices | q quit")
    print(f"Mode={mode_cycle[mode_idx]} Time={seconds}s")

    def on_press(key):
        nonlocal mode_idx, seconds, mic_device, sys_device

        try:
            k = key.char
        except Exception:
            k = str(key).replace("Key.", "")

        if k == "q":
            return False

        if k == "d":
            print_devices()
            return

        if k == "m":
            mode_idx = (mode_idx + 1) % len(mode_cycle)
            print(f"Mode={mode_cycle[mode_idx]} Time={seconds}s")
            return

        if k == "5":
            seconds = 5
            print(f"Mode={mode_cycle[mode_idx]} Time={seconds}s")
            return
        if k == "1":
            seconds = 10
            print(f"Mode={mode_cycle[mode_idx]} Time={seconds}s")
            return
        if k == "2":
            seconds = 20
            print(f"Mode={mode_cycle[mode_idx]} Time={seconds}s")
            return

        if k == "space":
            mode = mode_cycle[mode_idx]
            print(f"\nRecording {seconds}s ({mode}) ...")
            res = engine.run_once(seconds, mode, mic_device=mic_device, sys_device=sys_device)

            print("\nTranscript:")
            print(res["transcript"] if res["transcript"] else "(empty)")

            # full lists are in res["go_all"], res["ser_all"], res["fused_all"]
            print_block("GoEmotions TOP10", res["go_top10"])
            print_block("SER TOP10", res["ser_top10"])
            print_block("FUSED TOP10 (70/30)", res["fused_top10"])
            return

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()
