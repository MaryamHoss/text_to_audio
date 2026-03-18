## Text-to-Audio Demo (AudioLDM2)

This project shows a complete **text → audio** pipeline using the `AudioLDM2` model from the `diffusers` library, with both a simple CLI and a **Gradio** web interface.

**High-level flow:**

- **User prompt** (e.g. `"soft rain in a forest"`)
- **Text encoder** (inside the AudioLDM2 pipeline)
- **Audio generation model** (diffusion)
- **Post-processing**
- **Playable audio file** (WAV)

---

### 1. Requirements & installation

- Python 3.10+ is recommended.
- A GPU with CUDA is recommended (CPU also works but will be slower).

Install dependencies from the repo root:

```bash
pip install -r requirements.txt
```

This will install:

- **PyTorch / torchaudio**
- **diffusers**, **transformers**, **accelerate**
- **soundfile** (for saving WAV)
- **gradio** (for the web UI)

---

### 2. Command-line usage

Run the CLI script from the repository root:

```bash
python text_to_audio.py
```

You will be prompted, for example:

```text
Enter a text prompt (e.g. 'soft rain in a forest'):
```

Enter something like:

```text
soft rain in a forest
```

The script will:

- Load the AudioLDM2 text-to-audio pipeline
- Generate ~12 seconds of audio from your text prompt
- Save the output as `generated_ambience.wav`

Open `generated_ambience.wav` with any media player to listen.

---

### 3. Gradio web interface

To use the browser-based interface, run:

```bash
python app_gradio.py
```

This will start a local Gradio server and print a URL in the terminal, usually something like:

```text
http://127.0.0.1:7860
```

Open that URL in your browser. The UI lets you:

- Enter a **Prompt** (e.g. `"soft rain in a forest"`)
- Optionally enter a **Negative prompt** (e.g. `"no voices, no music"`)
- Adjust:
  - **Diffusion steps** (quality vs. speed)
  - **Audio length (seconds)**
  - **Guidance scale** (how strongly the model follows the prompt)

Click **Generate** and listen to the resulting clip directly in the browser.

---

### 4. Project structure

- **`text_to_audio.py`**: CLI entry point. Handles user input, text encoding (via the AudioLDM2 pipeline), audio generation, and saving the WAV file.
- **`app_gradio.py`**: Gradio web UI for interactive text-to-audio generation.
- **`requirements.txt`**: Python dependencies for the project.
- **`README.md`**: Project documentation and usage instructions.
