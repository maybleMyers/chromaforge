"""Gradio GUI for super-resolving images with Kandinsky ImageSR 2.0."""

from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch

MODEL_PATH = Path(__file__).resolve().parent.parent / "Kandinsky-ImageSR-2.0"

pipe = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_pipeline(progress=gr.Progress()):
    global pipe
    if pipe is None:
        from kandinsky_image_sr import KandinskyImageSRPipeline

        progress(0, desc="Loading model...")
        pipe = KandinskyImageSRPipeline.from_pretrained(str(MODEL_PATH), dtype=torch.bfloat16).to(device)
    return pipe


def upscale(image: np.ndarray | None, factor: str, creativity: int, seed: int, progress=gr.Progress()):
    if image is None:
        raise gr.Error("Upload an image first.")
    progress(0, desc="Upscaling...")
    get_pipeline(progress)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.perf_counter()
    with torch.inference_mode():
        result = pipe(image, upscale_factor=int(factor), creativity=int(creativity))
    out = result.images[0]
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        out.save(f)
        out_path = f.name
    info = (
        f"{image.shape[1]}x{image.shape[0]} -> {out.size[0]}x{out.size[1]} "
        f"(x{factor}, creativity {creativity}, seed {seed}) in {time.perf_counter() - start:.1f}s"
    )
    return np.array(out), out_path, info


demo = gr.Blocks(title="Kandinsky ImageSR 2.0")
with demo:
    gr.Markdown("# Kandinsky ImageSR 2.0 Upscaler")
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="numpy", label="Input image")
            factor = gr.Radio(["2", "4"], value="4", label="Upscale factor")
            creativity = gr.Slider(0, 8, step=1, value=4, label="Creativity (0 = faithful, 8 = creative)")
            seed = gr.Number(value=0, precision=0, label="Seed")
            run_btn = gr.Button("Upscale", variant="primary")
        with gr.Column():
            output_image = gr.Image(type="numpy", label="Output image")
            out_file = gr.File(label="Download PNG")
            status = gr.Textbox(label="Status", interactive=False)
    run_btn.click(upscale, inputs=[input_image, factor, creativity, seed], outputs=[output_image, out_file, status])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)
