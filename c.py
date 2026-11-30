# pip install openai   (yes — the same library!)
import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

# point the SAME client at Groq instead of OpenAI 👇
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",        # a free openai model on Groq
    messages=[
        {"role": "system", "content": "You are a recruitment agent."},
        {"role": "user",   "content": "summarise from top most job vacancies titles for a data analyst in Auckland, New Zealand."},
    ],
)
print(response.choices[0].message.content)