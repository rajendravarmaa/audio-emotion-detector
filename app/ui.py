import gradio as gr
from .config import AppConfig
from .engine import EmotionEngine
from .capture import device_choices, parse_device_choice

cfg = AppConfig()
engine = EmotionEngine(cfg)

def infer(seconds, mode, mic_dev_choice, sys_dev_choice):
    mic_device = parse_device_choice(mic_dev_choice)
    sys_device = parse_device_choice(sys_dev_choice)

    res = engine.run_once(int(seconds), mode, mic_device=mic_device, sys_device=sys_device)

    transcript = res["transcript"]
    go_top5 = res["go_top5"]
    ser_top5 = res["ser_top5"]

    return transcript, go_top5, ser_top5

def launch():
    choices = device_choices()
    default = choices[0] if choices else None

    with gr.Blocks(title="EmotionPTT (Local)") as demo:
        gr.Markdown("# EmotionPTT (Local)\nChoose mode + time → **Record + Infer** → see Top 5 emotions.")

        with gr.Row():
            mode = gr.Dropdown(["mic", "system", "both"], value="mic", label="Audio Source Mode")
            seconds = gr.Dropdown(["5", "10", "20"], value="5", label="Clip length (seconds)")

        with gr.Row():
            mic_dev = gr.Dropdown(choices, value=default, label="Mic Input Device")
            sys_dev = gr.Dropdown(choices, value=default, label="System/Loopback Input Device")

        btn = gr.Button("Record + Infer")
        transcript = gr.Textbox(label="Transcript", lines=3)

        with gr.Row():
            go_tbl = gr.Dataframe(headers=["GoEmotion", "Score"], label="GoEmotions (Top 5)", interactive=False)
            ser_tbl = gr.Dataframe(headers=["SER Emotion", "Prob"], label="SER (Top 5)", interactive=False)

        btn.click(fn=infer, inputs=[seconds, mode, mic_dev, sys_dev], outputs=[transcript, go_tbl, ser_tbl])

    demo.launch(inbrowser=True)

if __name__ == "__main__":
    launch()
