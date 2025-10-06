# pip install -U accelerate transformers bitsandbytes
# pip install -U git+https://github.com/huggingface/diffusers
# pip install gradio

import argparse
from transformers import T5EncoderModel
from diffusers import Transformer2DModel, PixArtSigmaPipeline
import torch
import gc
import gradio as gr
from PIL import Image
import os
PORT = int(os.getenv("DEMO_PORT", "15332"))

def flush():
    gc.collect()
    torch.cuda.empty_cache()

def bytes_to_giga_bytes(bytes):
    return bytes / 1024 / 1024 / 1024

def load_models_generate_image(pipeline_path, model_path, prompt):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Loading in 8 bits needs `bitsandbytes`.
    text_encoder = T5EncoderModel.from_pretrained(
        pipeline_path,
        subfolder="text_encoder",
        load_in_8bit=True,
        device_map="auto",
    )

    pipe = PixArtSigmaPipeline.from_pretrained(
        pipeline_path,
        text_encoder=text_encoder,
        transformer=None,
        device_map="balanced",
        torch_dtype=torch.float16,
    )

    print("Models loaded successfully!")
    with torch.no_grad():
        prompt_embeds, prompt_attention_mask, negative_embeds, negative_prompt_attention_mask = pipe.encode_prompt(prompt)

    del text_encoder
    del pipe
    flush()

    transformer = Transformer2DModel.from_pretrained(
        model_path,
        subfolder='transformer',
        torch_dtype=torch.float16,
    )

    pipe = PixArtSigmaPipeline.from_pretrained(
        pipeline_path,
        text_encoder=None,
        transformer=transformer,
        torch_dtype=torch.float16,
    ).to(device)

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

    return image[0]



def main():
    parser = argparse.ArgumentParser(description="PixArt-Linear Image Generation with Gradio Interface")
    parser.add_argument('--pipeline_path', type=str, required=True, help='Path to the pretrained PixArtSigmaPipeline')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the Transformer2DModel')
    parser.add_argument('--logo_path', type=str, required=True, help='Path to the logo image (logo.png)')

    args = parser.parse_args()

    # Define Gradio interface
    with gr.Blocks() as demo:
        with gr.Row():
            gr.Markdown("# PixArt-Sigma, on-device development, powered by laptop")
            gr.Markdown("## Resolution 1024×1024")

        with gr.Row():
            gr.Image(value=args.logo_path, width=100)  # Adjust width as needed
            prompt_input = gr.Textbox(label="Enter your text prompt", placeholder="e.g., cute cat")

        generate_button = gr.Button("Generate Image")
        output_image = gr.Image(label="Generated Image")

        max_memory_output = gr.Textbox(label="Max GPU Memory Used (GB)", interactive=False)

        def process_prompt(prompt):
            if not prompt:
                return None, "Please enter a valid text prompt."
            try:
                image = load_models_generate_image(args.pipeline_path, args.model_path, prompt)
                max_mem = bytes_to_giga_bytes(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
                return image, f"{max_mem:.2f} GB"
            except Exception as e:
                return None, f"Error: {str(e)}"

        generate_button.click(fn=process_prompt, inputs=prompt_input, outputs=[output_image, max_memory_output])

    demo.queue(max_size=20).launch(server_name="0.0.0.0", server_port=PORT, debug=True)

if __name__ == "__main__":
    main()