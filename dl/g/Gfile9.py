# LAB 9: Stable Diffusion Image Generation with Gradio and FID Evaluation

import torch

print("GPU Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))

!pip install -q diffusers transformers accelerate
!pip install -q gradio
!pip install -q clean-fid
!pip install -q safetensors

import torch
import gradio as gr
from diffusers import StableDiffusionPipeline
from PIL import Image
import os

print("All libraries imported successfully!")

model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)

pipe = pipe.to("cuda")

print("Stable Diffusion model loaded successfully!")

if pipe.safety_checker is None:
    raise RuntimeError(
        "Safety checker is not available. "
        "Use a compatible Stable Diffusion checkpoint "
        "with its safety checker enabled."
    )

print("Safety checker is available!")

prompt = (
    "A cute orange cat sitting under a tree, "
    "cartoon illustration, bright colors"
)

result = pipe(
    prompt,
    num_inference_steps=25,
    guidance_scale=7.5
)

image = result.images[0]

safety_flags = result.nsfw_content_detected

if safety_flags and safety_flags[0]:
    print("Safety filter detected potentially unsafe content.")
else:
    display(image)
    image.save("generated_cat.png")
    print("Image saved successfully!")

def generate_image(prompt):
    if not prompt.strip():
        return None, "Please enter a prompt."

    result = pipe(
        prompt,
        num_inference_steps=25,
        guidance_scale=7.5
    )

    generated_image = result.images[0]

    safety_flags = result.nsfw_content_detected

    if safety_flags and safety_flags[0]:
        return None, "Safety filter detected potentially unsafe content."

    return generated_image, "Image generated successfully!"

print("Image generation function created successfully!")

with gr.Blocks() as demo:
    gr.Markdown("# Stable Diffusion Image Generator")
    gr.Markdown("Enter a text prompt to generate an image.")

    prompt = gr.Textbox(
        label="Enter Your Prompt",
        placeholder="Describe the image you want..."
    )

    generate_btn = gr.Button("Generate Image")

    output_image = gr.Image(
        label="Generated Image"
    )

    status = gr.Textbox(
        label="Status"
    )

    generate_btn.click(
        fn=generate_image,
        inputs=prompt,
        outputs=[output_image, status]
    )

demo.launch(share=True)

with gr.Blocks() as demo:
    gr.Markdown("# Stable Diffusion Image Generator")
    gr.Markdown("Enter a text prompt to generate an image.")

    prompt = gr.Textbox(
        label="Enter Your Prompt",
        placeholder="Describe the image you want..."
    )

    generate_btn = gr.Button("Generate Image")

    output_image = gr.Image(
        label="Generated Image"
    )

    status = gr.Textbox(
        label="Status"
    )

    generate_btn.click(
        fn=generate_image,
        inputs=prompt,
        outputs=[output_image, status]
    )

demo.launch(share=True)

with gr.Blocks() as demo:
    gr.Markdown("# Stable Diffusion Image Generator")
    gr.Markdown("Enter a text prompt to generate an image.")

    prompt = gr.Textbox(
        label="Enter Your Prompt",
        placeholder="Describe the image you want..."
    )

    generate_btn = gr.Button("Generate Image")

    output_image = gr.Image(
        label="Generated Image"
    )

    status = gr.Textbox(
        label="Status"
    )

    generate_btn.click(
        fn=generate_image,
        inputs=prompt,
        outputs=[output_image, status]
    )

demo.launch(share=True)

import os

os.makedirs("real_images", exist_ok=True)
os.makedirs("generated_images", exist_ok=True)

print("Folders created successfully!")

from google.colab import files
import os

os.makedirs("real_images", exist_ok=True)

uploaded = files.upload()

for filename in uploaded.keys():
    os.replace(
        filename,
        os.path.join("real_images", filename)
    )

print("Reference images uploaded!")
print("Total uploaded files:", len(uploaded))

import os

os.makedirs("real_images", exist_ok=True)

print("Files currently in real_images:")
print(os.listdir("real_images"))
print("Total files:", len(os.listdir("real_images")))

from google.colab import files
import os
import shutil

os.makedirs("real_images", exist_ok=True)

uploaded = files.upload()

for filename in uploaded.keys():
    destination = os.path.join(
        "real_images",
        os.path.basename(filename)
    )

    base, ext = os.path.splitext(destination)
    counter = 1

    while os.path.exists(destination):
        destination = f"{base}_{counter}{ext}"
        counter += 1

    shutil.move(filename, destination)

print("Reference images uploaded!")
print("Total files in real_images:",
      len(os.listdir("real_images")))

!pip install -q pillow-avif-plugin

import os
import pillow_avif
from PIL import Image

source_dir = "real_images"
clean_dir = "real_images_fid"

os.makedirs(clean_dir, exist_ok=True)

supported_formats = (
    ".jpg", ".jpeg", ".png",
    ".webp", ".bmp", ".avif"
)

converted = 0
failed = []

for filename in os.listdir(source_dir):
    if not filename.lower().endswith(supported_formats):
        continue

    source_path = os.path.join(source_dir, filename)
    output_name = os.path.splitext(filename)[0] + ".jpg"
    output_path = os.path.join(clean_dir, output_name)

    try:
        with Image.open(source_path) as img:
            img.convert("RGB").save(
                output_path,
                format="JPEG",
                quality=95
            )

        converted += 1
        print("Converted:", filename)

    except Exception as e:
        failed.append(filename)
        print("Could not convert:", filename, "-", str(e))

print("\nDataset preparation completed!")
print("JPEG images ready:", converted)
print("Files that failed:", len(failed))

import os

os.makedirs("generated_images", exist_ok=True)

prompts = [
    "A realistic orange cat sitting in a garden",
    "A realistic white cat playing with a ball",
    "A realistic black cat sitting near a window",
    "A realistic kitten sleeping on a sofa",
    "A realistic cat sitting under a tree"
]

saved_count = 0

for i, prompt_text in enumerate(prompts, start=1):
    print(f"\nGenerating image {i}/5: {prompt_text}")

    try:
        result = pipe(
            prompt_text,
            num_inference_steps=25,
            guidance_scale=7.5
        )

        generated_image = result.images[0]
        flags = result.nsfw_content_detected

        if flags is not None and len(flags) > 0 and flags[0]:
            print(f"Image {i} blocked by safety checker.")
            continue

        filename = f"generated_images/image_{i}.png"
        generated_image.save(filename)

        saved_count += 1
        print(f"Image saved: {filename}")

    except Exception as e:
        print(f"Image {i} failed: {type(e).__name__}: {e}")

print("\nImage generation completed!")
print("Total images saved:", saved_count)

from PIL import Image
import os

generated_dir = "generated_images"

image_files = [
    f for f in os.listdir(generated_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

print("Total generated images:", len(image_files))

for filename in sorted(image_files):
    path = os.path.join(generated_dir, filename)

    with Image.open(path) as img:
        print(filename, "-", img.size)

!pip install -q clean-fid

from cleanfid import fid

print("Clean-FID imported successfully!")

import os

real_dir = "real_images_fid"
generated_dir = "generated_images"

real_files = [
    f for f in os.listdir(real_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

generated_files = [
    f for f in os.listdir(generated_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("Real reference images:", len(real_files))
print("Generated images:", len(generated_files))

score = fid.compute_fid(
    real_dir,
    generated_dir,
    mode="clean"
)

print("FID Score:", score)

import os

experiments = {
    "A": {"steps": 15, "guidance": 5.0},
    "B": {"steps": 25, "guidance": 7.5},
    "C": {"steps": 40, "guidance": 10.0}
}

prompts = [
    "A realistic orange cat sitting in a garden",
    "A realistic white cat playing with a ball",
    "A realistic black cat sitting near a window",
    "A realistic kitten sleeping on a sofa",
    "A realistic cat sitting under a tree"
]

for name, settings in experiments.items():
    folder = f"generated_experiment_{name}"
    os.makedirs(folder, exist_ok=True)

    for filename in os.listdir(folder):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            os.remove(os.path.join(folder, filename))

    print(f"\nExperiment {name}: "
          f"steps={settings['steps']}, "
          f"guidance={settings['guidance']}")

    saved_count = 0

    for i, prompt_text in enumerate(prompts, start=1):
        try:
            result = pipe(
                prompt_text,
                num_inference_steps=settings["steps"],
                guidance_scale=settings["guidance"]
            )

            flags = result.nsfw_content_detected

            if flags is not None and len(flags) > 0 and flags[0]:
                print(f"Image {i} blocked by safety checker.")
                continue

            path = os.path.join(folder, f"image_{i}.png")
            result.images[0].save(path)
            saved_count += 1
            print(f"Saved {path}")

        except Exception as e:
            print(f"Image {i} failed: {type(e).__name__}: {e}")

    print(f"Experiment {name}: {saved_count} images saved.")

print("\nAll experiments finished.")

from cleanfid import fid
import os

real_dir = "real_images_fid"
scores = {}

for name in ["A", "B", "C"]:
    generated_dir = f"generated_experiment_{name}"

    image_count = sum(
        1 for f in os.listdir(generated_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    if image_count < 2:
        print(f"Experiment {name}: not enough images for FID.")
        continue

    score = fid.compute_fid(
        real_dir,
        generated_dir,
        mode="clean"
    )

    scores[name] = score
    print(f"Experiment {name} FID: {score:.2f}")

print("\nFID comparison completed.")

# Algorithm
# 1. Start. Check for a GPU, then install and import the libraries.
# 2. Load Stable Diffusion v1.5 and confirm the safety checker is available.
# 3. Generate and save a test image.
# 4. Define a function that rejects empty prompts, generates an image and checks safety.
# 5. Build and launch the Gradio interface.
# 6. Upload real cat images.
# 7. Generate cat images from 5 prompts and save the safe ones.
# 8. Calculate the FID between the two folders (lower is better).
# 9. Print the score and interpretation. Stop.
