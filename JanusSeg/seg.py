# Modified from:
# https://github.com/deepseek-ai/Janus/blob/main/generation_inference.py
import os
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torchvision import transforms
from model.janus.models import MultiModalityCausalLM, VLChatProcessor
from model.seg_processor import SegProcessor
from model.janus.models.processing_vlm import BatchedVLChatProcessorOutput
from model.janus.utils.io import load_pil_images
from PIL import Image
import argparse


@torch.inference_mode()
def generate(
    model: MultiModalityCausalLM,
    processor: SegProcessor,
    prepare_inputs: dict,
    temperature: float = 1,
    image_token_num_per_image: int = 576,
    img_size: int = 384,
    patch_size: int = 16,
    device: str = 'cuda'
):
    input_ids = prepare_inputs.input_ids
    inputs_embeds = model.prepare_inputs_embeds(**prepare_inputs)
    generated_tokens = torch.zeros((1, image_token_num_per_image,), dtype=torch.int).to(device)
    attention_mask = prepare_inputs.attention_mask

    for i in range(image_token_num_per_image):
        outputs = model.language_model.model(
            inputs_embeds=inputs_embeds, 
            attention_mask=attention_mask,
            use_cache=True, 
            past_key_values=outputs.past_key_values if i != 0 else None)
        hidden_states = outputs.last_hidden_state
        
        logits = model.gen_head(hidden_states[:, -1, :])
        probs = torch.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated_tokens[:, i] = next_token.squeeze(dim=-1)

        img_embeds = model.prepare_gen_img_embeds(next_token)
        inputs_embeds = img_embeds
        attention_mask = torch.cat([attention_mask, torch.tensor([[1]], device=device)], dim=1)

    mask = model.gen_vision_model.decode_code(generated_tokens.to(dtype=torch.int), shape=[1, 8, img_size//patch_size, img_size//patch_size])
    mask = mask[0].float().cpu().numpy().transpose(1, 2, 0)
    mask = np.clip((mask + 1) / 2 * 255, 0, 255).astype(np.uint8)

    return Image.fromarray(mask)


def main(args):
    device = 'cuda'
    precision = torch.bfloat16
    
    model = MultiModalityCausalLM.from_pretrained(args.base_model_path)
    processor = SegProcessor.from_pretrained(args.base_model_path)
    lora_config = LoraConfig.from_pretrained(args.checkpoint_path)
    model = get_peft_model(model, lora_config)
    checkpoint = torch.load(os.path.join(args.checkpoint_path, "checkpoint.pt"), map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    del checkpoint

    model.merge_and_unload()
    merged_model = model.to(precision).to(device)
    merged_model.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    img = Image.open(args.image_path).convert('RGB')
    img = img.resize((384, 384))
    img.save(f"{args.output_dir}/inference_input_image.jpg")

    conversation = [
        {
            "role": "<|User|>",
            "content": f"{args.text}\n{processor.image_tag}",
            "images": [f"{args.output_dir}/inference_input_image.jpg"],
        },
        {"role": "<|Assistant|>", "content": ""},
    ]

    img = load_pil_images(conversation)
    prepare_inputs = processor(
        conversations=conversation, images=img, add_image_start_tag=True, inference_left_pad=True, force_batchify=False,
    ).to(device)

    output_mask = generate(
        model=merged_model,
        processor=processor,
        prepare_inputs=prepare_inputs,
        device=device,
    )

    save_path = os.path.join(args.output_dir, "output_mask.jpg")
    output_mask.save(save_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="JanusSeg Segmentation Inference")
    parser.add_argument("--base_model_path", type=str, default="deepseek-ai/Janus-Pro-1B", help="Base model identifier")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the LoRA checkpoint")
    parser.add_argument("--image_path", type=str, required=True, help="Path to the input image")
    parser.add_argument("--text", type=str, required=True, help="Text prompt for segmentation")
    parser.add_argument("--output_dir", type=str, default="./vis_output", help="Directory to save output mask")
    args = parser.parse_args()
    main(args)
