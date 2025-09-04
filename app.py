#app.py
import gradio as gr
from transformers import pipeline
import numpy as np
import soundfile as sf
import os

# Load Hugging Face API key from Space Secrets
HF_API_KEY = os.getenv("HF_API_KEY")

# Pipelines
text_generator = pipeline(
    "text2text-generation",  # fixed for T5
    model="google/flan-t5-base",
    token=HF_API_KEY
)

tts_pipeline = pipeline(
    "text-to-speech",
    model="facebook/mms-tts-eng",
    device=-1  # CPU
)

# Functions
def rewrite_text(text, tone):
    prompt = f"Rewrite the following text in a {tone} tone while keeping the meaning:\n\n{text}"
    result = text_generator(prompt, max_new_tokens=300, temperature=0.7, do_sample=True)
    return result[0]["generated_text"]

def text_to_speech(text):
    output = tts_pipeline(text)
    audio_array = np.array(output["audio"], dtype=np.float32).flatten()
    sampling_rate = int(output["sampling_rate"])
    audio_int16 = (audio_array * 32767).astype(np.int16)
    
    # Save audio to a temporary file and return path
    temp_path = "output.wav"
    sf.write(temp_path, audio_int16, sampling_rate, format="WAV", subtype="PCM_16")
    return temp_path

def rewrite_and_tts(text, tone):
    rewritten = rewrite_text(text, tone)
    audio_file = text_to_speech(rewritten)
    return rewritten, audio_file

# Gradio Monochrome theme with violet accents
theme = gr.themes.Monochrome(
    primary_hue="violet",
    secondary_hue="fuchsia",
    neutral_hue="slate",
    text_size="lg",
    font=[gr.themes.GoogleFont("Segoe UI"), "Tahoma", "Geneva", "Verdana", "sans-serif"],
    radius_size="lg",
)

# Gradio Interface with theme
demo = gr.Interface(
    fn=rewrite_and_tts,
    inputs=[
        gr.Textbox(label="Enter text", lines=3, placeholder="Type your text here..."),
        gr.Dropdown(
            [
                "Neutral",
                "Suspenseful",
                "Inspiring",
                "Romantic",
                "Humorous",
                "Motivational",
                "Dramatic",
                "Mystical"
            ],
            label="Tone"
        )
    ],
    outputs=[
        gr.Textbox(label="Rewritten Text"),
        gr.Audio(label="TTS Audio", type="filepath")
    ],
    title="🎤 EchoVerse",
    description="Rewrite text in different tones and listen to it as speech.",
    theme=theme
)

demo.launch()



