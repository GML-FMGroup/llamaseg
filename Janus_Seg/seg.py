import os
import random
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from torchvision import transforms
from torchvision.utils import save_image
from model.janus.models import MultiModalityCausalLM
from model.seg_processor import SegProcessor
from model.janus.utils.io import load_pil_images
from PIL import Image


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
    print('inputs_embeds', inputs_embeds.shape)

    generated_tokens = torch.zeros((1, image_token_num_per_image,), dtype=torch.int).to(device)
    attention_mask = prepare_inputs.attention_mask

    for i in range(image_token_num_per_image):
        outputs = model.language_model.model(
            inputs_embeds=inputs_embeds, 
            attention_mask=attention_mask,
            use_cache=True, 
            past_key_values=outputs.past_key_values if i != 0 else None)
        hidden_states = outputs.last_hidden_state
        # print('outputs', outputs.keys())
        # print('outputs.last_hidden_state', outputs.last_hidden_state)
        
        logits = model.gen_head(hidden_states[:, -1, :])
        probs = torch.softmax(logits / temperature, dim=-1)
        # print(i)
        # print('probs', probs.shape)

        # top5_probs, top5_indices = torch.topk(probs, k=5, dim=-1)
        # print(i, top5_probs.cpu().tolist(), top5_indices.cpu().tolist())

        next_token = torch.multinomial(probs, num_samples=1)
        # _, next_token = torch.topk(probs, k=1, dim=-1)
        # print('next_token', next_token.shape, next_token)
        generated_tokens[:, i] = next_token.squeeze(dim=-1)
        # print('generated_tokens', generated_tokens.shape)

        img_embeds = model.prepare_gen_img_embeds(next_token)
        # print('img_embeds', img_embeds.shape)
        inputs_embeds = img_embeds
        # print('inputs_embeds_next', inputs_embeds.shape)

        attention_mask = torch.cat([attention_mask, torch.tensor([[1]], device=device)], dim=1)

    print('generated_tokens', generated_tokens.shape, generated_tokens)
    mask = model.gen_vision_model.decode_code(generated_tokens.to(dtype=torch.int), shape=[1, 8, img_size//patch_size, img_size//patch_size])
    mask = mask[0].float().cpu().numpy().transpose(1, 2, 0)
    mask = np.clip((mask + 1) / 2 * 255, 0, 255).astype(np.uint8)

    return Image.fromarray(mask)


def main():
    device = 'cuda'
    precision = torch.bfloat16
    output_dir = './vis_output'
    os.makedirs(output_dir, exist_ok=True)

    ckpt_path = ""
    base_model_path = "Janus-Pro-1B"
    img_path = ""
    
    model = MultiModalityCausalLM.from_pretrained(base_model_path)
    processor = SegProcessor.from_pretrained(base_model_path)
    lora_config = LoraConfig.from_pretrained(ckpt_path)
    model = get_peft_model(model, lora_config)
    checkpoint = torch.load(os.path.join(ckpt_path, "checkpoint.pt"), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint

    model.merge_and_unload()
    merged_model = model.to(precision).to(device)
    merged_model.eval()

    img = Image.open(img_path).convert('RGB')
    img = img.resize((384, 384))
    img.save("./vis_output/inference_input_image.jpg")

    conversation = [
        {
            "role": "<|User|>",
            "content": f"Segment the giraffe in the provided image.\n{processor.image_tag}",
            "images": ["./vis_output/inference_input_image.jpg"],
        },
        {"role": "<|Assistant|>", "content": ""},
    ]

    img = load_pil_images(conversation)
    prepare_inputs = processor(
        conversations=conversation, images=img, add_image_start_tag=True, inference_left_pad=True, force_batchify=False,
    ).to(device)
    # print('prepare_inputs', prepare_inputs)

    output_mask = generate(
        model=merged_model,
        processor=processor,
        prepare_inputs=prepare_inputs,
        device=device,
    )

    save_path = os.path.join(output_dir, "output_mask.jpg")
    output_mask.save(save_path)
    print(save_path)

if __name__ == '__main__':
    main()