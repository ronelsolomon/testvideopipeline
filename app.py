import torch
from diffusers import I2VGenXLPipeline
from diffusers.utils import export_to_gif, load_image

# Force CPU device
device = "cpu"

pipeline = I2VGenXLPipeline.from_pretrained(
    "ali-vilab/i2vgen-xl", torch_dtype=torch.float32
)
pipeline = pipeline.to(device)

image = load_image("midjorney.png").convert("RGB")
prompt = "waves gently moving in the ocean"
negative_prompt = "Distorted, blurry, low resolution, motionless, static"

frames = pipeline(
    prompt=prompt,
    image=image,
    num_inference_steps=50,
    negative_prompt=negative_prompt,
    guidance_scale=9.0,
    generator=torch.manual_seed(42)
).frames[0]

export_to_gif(frames, "output.gif")