# pip install -U accelerate transformers bitsandbytes
# pip install -U git+https://github.com/huggingface/diffusers

from transformers import T5EncoderModel
from diffusers import Transformer2DModel, PixArtSigmaPipeline
import torch
import gc


def flush():
    gc.collect()
    torch.cuda.empty_cache()

def bytes_to_giga_bytes(bytes):
    return bytes / 1024 / 1024 / 1024

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Loading in 8 bits needs `bitsandbytes`.
text_encoder = T5EncoderModel.from_pretrained(
    "output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers",
    subfolder="text_encoder",
    load_in_8bit=True,
    device_map="auto",
)

pipe = PixArtSigmaPipeline.from_pretrained(
    "output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers",
    text_encoder=text_encoder,
    transformer=None,
    device_map="balanced",
    torch_dtype=torch.float16,
)

with torch.no_grad():
    prompt = "cute cat"
    prompt_embeds, prompt_attention_mask, negative_embeds, negative_prompt_attention_mask = pipe.encode_prompt(prompt)

del text_encoder
del pipe
flush()

transformer = Transformer2DModel.from_pretrained(
    "output/PixArt-Sigma-XL-2-2K-MS",
    subfolder='transformer',
    torch_dtype=torch.float16,
)

pipe = PixArtSigmaPipeline.from_pretrained(
    "output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers",
    text_encoder=None,
    transformer=transformer,
    torch_dtype=torch.float16,
).to(device)
print("Loaded on Device!")


latents = pipe(
    negative_prompt=None, 
    prompt_embeds=prompt_embeds,
    negative_prompt_embeds=negative_embeds,
    prompt_attention_mask=prompt_attention_mask,
    negative_prompt_attention_mask=negative_prompt_attention_mask,
    num_images_per_prompt=1,
    output_type="latent",
).images

del pipe.transformer
flush()

with torch.no_grad():
    image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
image = pipe.image_processor.postprocess(image, output_type="pil")

image[0].save("cat.png")

print(
    f"Max memory allocated: {bytes_to_giga_bytes(torch.cuda.max_memory_allocated())} GB"
)