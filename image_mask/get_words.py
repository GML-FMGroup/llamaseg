from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
from tqdm import tqdm
import os
import random
from configs import prompt_txt, image_dir, model_dir
import re
import json

# default: Load the model on the available device(s)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_dir, torch_dtype="auto", device_map="auto"
)

# text = "Identify up to five objects in the image, in order of prominence. Use singular form and output them in the format: word.word.word.... No extra punctuation or newlines. No repeated words."
text = """Identify up to five distinct prominent objects in the image on their shape and appearance prioritized by prominence. Output these nouns in singular form using the format: word.word.word... Avoid repetition, extra punctuation, or newlines."""
# text = """Identify up to five distinct prominent objects in the image on their shape and appearance prioritized by prominence"""

# text = """Context: You will receive an image containing multiple objects.
# Objective: Identify up to five of the most prominent objects in the image.
# Style: Use concise and clear descriptive language.
# Tone: Professional and accurate.
# Audience: The AI model itself, for image recognition purposes.
# Response: Output the objects in the format “word.word.word…”, without any extra punctuation or newlines, using singular forms of the words, and avoiding repetitions.
# Workflow: First, observe the image, then identify the most prominent objects, and finally output them in the specified format.
# Examples: If the image features a book, a cat, an apple, a cup of coffee, and a chair, the output should be “book.cat.apple.coffee.chair”."""

processor = AutoProcessor.from_pretrained(model_dir)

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
    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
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

    # Inference: Generation of the output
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
    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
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

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0]
if __name__ == "__main__":
    GT_dir = image_dir

    image_path = [file for file in os.listdir(image_dir) if file.lower().endswith('.jpg')]

    random.shuffle(image_path)
    for image_p in tqdm(image_path):
        file_name = image_p
        image_file = os.path.join(image_dir, image_p)
        GT_json_path = os.path.join(GT_dir, file_name.replace("jpg","json"))
        
        with open(GT_json_path, 'r') as f:
            data = json.load(f)  # Parse the JSON data,annotations[scores,labels,coordinates]
        annotations = data.get("annotations", [])
        # print(len(annotations))
        if len(annotations) > 100:
            continue
        image = Image.open(image_file)
        image.thumbnail((128,128))
        image.save("1.jpg")
        image_path = "1.jpg"

        output_text = runQwen(image_path, text)
        output_text = output_text.replace(",", ".")
        # output_text = output_text.replace(" ", "")
        output_text = output_text.replace("\\n", ".")


        words = output_text.split(".")
        unique_words = list(set(words))
        unique_words = [word.lower() for word in unique_words if word != "" and len(word) > 2 and len(word) < 20 and re.fullmatch(r"[a-z]+", word)]
        # final_words = unique_words
        # for word in unique_words:
        #     output = runtext(word)
            
        #     if output == "False" or output == "false":
        #         continue
        #     final_words.append(word)
            
        text_words = ".".join(unique_words)
        if len(text_words) == 0:
            continue
        input_text = f"{file_name}:{text_words}"
        with open(prompt_txt, 'a') as f:
            f.write(input_text + '\n')  # '\n' ensures the text is on a new line
