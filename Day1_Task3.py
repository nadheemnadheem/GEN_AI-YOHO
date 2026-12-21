from pathlib import Path




def load_prompt(name, version, ticket):
    file_path = Path("prompts") / f"{name}_v{version}.txt"


    with open(file_path, "r", encoding="utf-8") as file:
        prompt = file.read()


    return prompt.replace("{ticket}", ticket)




ticket = "I was charged twice"


prompt_v1 = load_prompt("classifier", 1, ticket)
prompt_v2 = load_prompt("classifier", 2, ticket)


print("VERSION 1 PROMPT:")
print(prompt_v1)


print("\nVERSION 2 PROMPT:")
print(prompt_v2)