# LAB 6: Text-to-Image Generation Using Stable Diffusion

import torch

if torch.cuda.is_available():
  print("GPU is available")
  print(torch.cuda.get_device_name(0))
else:
      print("GPU is not available")

import torch
from diffusers import StableDiffusionPipeline
from IPython.display import display

model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    use_safetensors=True
)
pipe = pipe.to(device)
print("Stable Diffusion model loaded successfully!")

prompt = "A cute small robot reading a book in a library, digital art"
print("Prompt:", prompt)

image = pipe(
    prompt,
    num_inference_steps=25,
    guidance_scale=7.5
).images[0]
display(image)

image.save("practical6_robot.png")
print("Image saved successfully!")
print("Generated image size (width, height):", image.size)

prompt2 = (
    "A peaceful green garden with colorful flowers, "
    "a small wooden bench, morning sunlight, digital art"
)
image2 = pipe(
    prompt2,
    num_inference_steps=25,
    guidance_scale=7.5
).images[0]
display(image2)
image2.save("practical6_garden.png")

def run_experiment(experiment_name, prompt_text):
    print(f"\nRunning {experiment_name}...")
    print(f"Prompt: {prompt_text}")
    img = pipe(
        prompt_text,
        num_inference_steps=25,
        guidance_scale=7.5
    ).images[0]
    display(img)

run_experiment(
    "Experiment E: 3D Cartoon Style",
    "A cute baby elephant playing in a green meadow, 3D cartoon style, soft lighting, vibrant colours, adorable expression"
)

# Algorithm
# 1. Start. Check for a GPU and import the libraries.
# 2. Load the Stable Diffusion v1.5 pipeline and move it to the device.
# 3. Define a text prompt.
# 4. Generate an image (25 steps, guidance scale 7.5).
# 5. Display it.
# 6. Repeat with a second prompt and compare. Stop.
