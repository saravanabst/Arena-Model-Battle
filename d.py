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
        {"role": "system", "content": "You are a studylink agent, New Zealand."},
        {"role": "user",   "content": "How much will i get paid as net in student allowance including partners form and parter income is 0/week(partner is in india), renting house and how much i can work and earn, New Zealand."},
    ],
)
print(response.choices[0].message.content)