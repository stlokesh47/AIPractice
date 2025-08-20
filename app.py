from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
import torch
from pydantic import BaseModel
from diffusers import StableDiffusionPipeline
import base64
from io import BytesIO
from PIL import Image
import requests

# Load Whisper model (small version for speed)
transcriber = pipeline("automatic-speech-recognition", model="openai/whisper-small")

app = FastAPI()

# Load Stable Diffusion model (on CPU/GPU)
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
pipe = pipe.to("cpu")

# Request schema
class PromptRequest(BaseModel):
    prompt: str

# Allow Angular frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For dev only; restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    # Save the uploaded audio file temporarily
    audio_path = f"temp_{file.filename}"
    with open(audio_path, "wb") as buffer:
        buffer.write(await file.read())

    # Run transcription
    result = transcriber(audio_path)
    
    return {"text": result["text"]}

@app.post("/generate")
def generate_image(request: PromptRequest):
    image = pipe(request.prompt).images[0]
    # Convert to Base64
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return {"image_base64": img_str}


OLLAMA_URL = "http://localhost:11434/api/generate"

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    # Save temporarily
    with open("temp.wav", "wb") as f:
        f.write(audio_bytes)

    # Call Ollama whisper
    payload = {
        "model": "whisper",
        "input": "file://temp.wav"
    }
    response = requests.post(OLLAMA_URL, json=payload, stream=True)

    text = ""
    for line in response.iter_lines():
        if line:
            part = line.decode("utf-8")
            text += part

    return {"text": text}

@app.post("/generate-image")
async def generate_image(data: PromptRequest):
    payload = {
        "model": "stable-diffusion",
        "prompt": data.prompt
    }

    r = requests.post(OLLAMA_URL, json=payload)
    r.raise_for_status()
    data_response = r.json()

    # Get image Base64
    image_base64 = data_response.get("image", "")

    return {
        "message": "Image generated",
        "image_base64": image_base64
    }

@app.post("/ask")
def ask_llm(prompt: PromptRequest):
    payload = {"model": "llama3", "prompt": prompt.prompt}
    response = requests.post(OLLAMA_URL, json=payload, stream=True)
    output = ""
    for line in response.iter_lines():
        if line:
            data = line.decode("utf-8")
            output += data
    return {"response": output}