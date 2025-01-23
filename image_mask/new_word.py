
import re
txt = "/data/wengtengjin/image2mask/sa_000000/output.txt"
new_txt = txt.replace("output","output_new")
prompts_list = []
# Open the file and process each line
with open(txt, 'r') as file:
    for line in file:
        line = line.strip()  # Remove leading/trailing whitespace
        prompts_list.append(line)
for file_prompt in prompts_list:
    file_name = file_prompt.split(":")[0]
    if len(file_prompt.split(":")) == 1:
        continue
    prompt = file_prompt.split(":")[1]
    prompt_list = prompt.split(".")
    unique_words = [word.lower() for word in prompt_list if word != "" and len(word) > 2 and len(word) < 20 and re.fullmatch(r"[a-z\s]+", word.lower())]
    text_words = ".".join(unique_words)
    input_text = f"{file_name}:{text_words}"
    with open(new_txt, 'a') as f:
        f.write(input_text + '\n')  # '\n' ensures the text is on a new line
            