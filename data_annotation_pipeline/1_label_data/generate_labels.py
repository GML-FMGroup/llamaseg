from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from tqdm import tqdm
import os
import random
import re
import json
import argparse


def runQwen(image_path, text):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                },
                {"type": "text", "text": text},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_text=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0]


def runtext(word):
    text = f""""Given a word "{word}", if it is not a noun or a term describing a country, human culture, religion, race, name, or trademark, return False. Otherwise, return True."""
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_text=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0]


def main(args):
    with open(args.label_save_path, 'w') as f:
        pass

    image_path = [file for file in os.listpath(args.image_root_path) if file.lower().endswith('.jpg')]

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype="auto", device_map="auto"
    )

    text = """Identify up to ten distinct prominent objects in the image on their shape and appearance prioritized by prominence. Output these nouns in singular form using the format: word.word.word... Avoid repetition, extra punctuation, or newlines."""

    for image_p in tqdm(image_path):
        file_name = image_p
        image_file = os.path.join(image_path, image_p)
        json_path = os.path.join(image_path, file_name.replace("jpg", "json"))
        
        if not os.path.exists(json_path):
            continue
        with open(json_path, 'r') as f:
            data = json.load(f)
        annotations = data.get("annotations", [])

        image = Image.open(image_file)
        image.thumbnail((512,512))
        image.save(f"./txt_results/{args.sa_number}.jpg")
        image_path = f"./txt_results/{args.sa_number}.jpg"

        output_text = runQwen(image_path, text)
        output_text = output_text.replace(",", ".")
        output_text = output_text.replace("\\n", ".")

        words = output_text.split(".")
        unique_words = list(set(words))
        unique_words = [word.lower() for word in unique_words if word != "" and len(word) > 2 and len(word) < 20 and re.fullmatch(r"[a-z]+", word)]
        text_words = ".".join(unique_words)
        if len(text_words) == 0:
            continue
        input_text = f"{file_name}:{text_words}"
        with open(args.label_save_path, 'a') as f:
            f.write(input_text + '\n')
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_root_path", type=str, required=True)
    parser.add_argument("--label_save_path", type=str, required=True)
    parser.add_argument("--sa_number", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    args = parser.parse_args()
    main(args)
