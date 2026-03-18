import torch
import soundfile as sf
from diffusers import AudioLDM2Pipeline


def load_pipeline(device: str | None = None):
    """
    Load the AudioLDM2 text-to-audio pipeline (pretrained on generic sounds).
    This encapsulates:
      - text encoder
      - diffusion-based audio generator
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_id = "cvssp/audioldm2"  #name of the model to download from HuggingFace
    pipe = AudioLDM2Pipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    pipe = pipe.to(device)
    return pipe, device


def generate_audio_from_text(
    pipe: AudioLDM2Pipeline,
    prompt: str,
    negative_prompt: str | None = None,
    num_inference_steps: int = 50,
    audio_length_in_s: float = 10.0,
    guidance_scale: float = 3.5,
):
    """
    Complete pipeline:
      - Text prompt → text embeddings (text encoder inside `pipe`)
      - Embeddings → waveform (diffusion model inside `pipe`)
      - Returns a mono waveform in float32 numpy array in [-1, 1]
    """
    generator_args = dict(prompt=prompt)
    if negative_prompt:
        generator_args["negative_prompt"] = negative_prompt

    with torch.autocast(pipe.device.type):   #Optimize calculations automatically based on the hardware
        result = pipe(  #starts the diffusion process to create the sound.
            **generator_args,
            num_inference_steps=num_inference_steps,
            audio_length_in_s=audio_length_in_s,
            guidance_scale=guidance_scale,
        )

    audio = result.audios[0]
    sample_rate = pipe.config.get("sample_rate", 16000)
    return audio, sample_rate


def postprocess_and_save(audio, sample_rate: int, out_path: str = "generated_ambience.wav"):
    """
    Post-processing:
      - Ensure audio is in [-1, 1]
      - Save WAV file
    """
    audio = audio.clip(-1.0, 1.0) # clip the sound if too loud
    sf.write(out_path, audio, sample_rate)
    print(f"Saved generated audio to: {out_path}")


def main():
    prompt = input("Enter a text prompt (e.g. 'soft rain in a forest'): ").strip()
    if not prompt:
        print("Empty prompt, exiting.")
        return

    pipe, device = load_pipeline()
    print(f"Using device: {device}")
    print("Generating audio... this may take a while.")

    audio, sample_rate = generate_audio_from_text(
        pipe,
        prompt=prompt,
        num_inference_steps=20, #with a gpu you could use higher values like 80 for better quality
        audio_length_in_s=5.0, #12.0 if you have gpu
        guidance_scale=3.5,
    )

    postprocess_and_save(audio, sample_rate, out_path="generated_ambience.wav")
    print("Done. Open 'generated_ambience.wav' in your audio player.")


if __name__ == "__main__":
    main()

