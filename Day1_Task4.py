import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"




def run_eval(version):
    prompt_file = Path("prompts") / f"classifier_v{version}.txt"


    with open(prompt_file, encoding="utf-8") as file:
        base_prompt = file.read()


    with open("golden.jsonl", encoding="utf-8") as file:
        dataset = [json.loads(line) for line in file if line.strip()]


    correct = 0


    for index, item in enumerate(dataset, 1):
        prompt = base_prompt.replace("{ticket}", item["ticket"])


        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0)
                )
                break
            except Exception as error:
                if attempt == 2:
                    raise error
                print("Rate limit. Waiting 20 seconds...")
                time.sleep(20)


        prediction = response.text.strip().split()[0].strip(".*")


        if prediction == item["category"]:
            correct += 1


        print(f"V{version} Test {index}: {prediction}")


        time.sleep(4)


    accuracy = correct / len(dataset) * 100
    print(f"\nV{version}: {correct}/{len(dataset)} ({accuracy:.0f}%)")


    return accuracy




v1 = run_eval(1)
v2 = run_eval(2)


print("\nPROMPT COMPARISON")
print(f"V1 Accuracy: {v1:.0f}%")
print(f"V2 Accuracy: {v2:.0f}%")
print(f"Difference: {v2-v1:.0f}%")