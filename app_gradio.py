import torch
import gradio as gr
import numpy as np
from diffusers import AudioLDM2Pipeline
import gradio_client.utils as client_utils
from text_to_audio import load_pipeline

# Store the original function
original_recursive_parser = client_utils._json_schema_to_python_type  # this function was breaking when running. This is a temporary fix

# this is the fix
def patched_recursive_parser(schema, defs):
    # If the schema is just a boolean (True/False), Gradio crashes.
    # We catch it here and return "Any" to keep the app running.
    if isinstance(schema, bool):
        return "Any"

    # If it's not a dictionary, it's not a valid schema for Gradio to parse
    if not isinstance(schema, dict):
        return "Any"

    try:
        return original_recursive_parser(schema, defs)
    except Exception:
        # If anything else fails during parsing of this specific node,
        # just return "Any" instead of crashing the whole app.
        return "Any"


# Overwrite the internal Gradio Client function
client_utils._json_schema_to_python_type = patched_recursive_parser


# ==========================================================

# 1. Load Model
pipe, device = load_pipeline()


# 2. Audio Generation Logic
def generate_audio(prompt, neg_prompt, steps, duration, guidance):
    # Safety check for empty strings
    n_prompt = neg_prompt if (neg_prompt and neg_prompt.strip()) else None

    with torch.inference_mode():
        # Autocast handles float16 precision on GPU
        context = torch.autocast("cuda") if device == "cuda" else torch.inference_mode()
        with context:
            result = pipe(
                prompt=prompt,
                negative_prompt=n_prompt,
                num_inference_steps=int(steps),
                audio_length_in_s=float(duration),
                guidance_scale=float(guidance),
            )

    audio_data = result.audios[0]
    sample_rate = pipe.config.get('sample_rate', 16000)

    # Gradio gr.Audio requires (sample_rate, numpy_array)
    return (sample_rate, audio_data)


# 3. UI Layout
with gr.Blocks(title="AudioLDM2 Text-to-Audio") as demo:
    gr.Markdown("# 🎵 AudioLDM2 Generator")
    gr.Markdown("Describe a sound, and wait for the model to generate the audio clip.")

    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="Prompt",
                value="soft rain in a forest",
                placeholder="e.g., heavy thunder, car engine idling..."
            )
            neg_input = gr.Textbox(
                label="Negative Prompt",
                placeholder="e.g., music, voices, low quality"
            )

            with gr.Row():
                steps_slider = gr.Slider(10, 150, value=50, step=5, label="Steps")
                duration_slider = gr.Slider(2, 20, value=10, step=1, label="Seconds")

            guidance_slider = gr.Slider(1, 10, value=3.5, step=0.5, label="Guidance Scale")

            generate_btn = gr.Button("Generate Audio", variant="primary")

        with gr.Column():
            audio_output = gr.Audio(label="Result", type="numpy")

    # Connect the button to the function generate audio
    generate_btn.click(
        fn=generate_audio,
        inputs=[prompt_input, neg_input, steps_slider, duration_slider, guidance_slider],
        outputs=audio_output,
        api_name=None
    )

if __name__ == "__main__":
    demo.launch(share=True, show_api=False)