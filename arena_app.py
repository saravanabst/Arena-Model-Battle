
import os
import gradio as gr
from openai import OpenAI
from dotenv import load_dotenv
from scraper import fetch_website_contents

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

MODEL_A = "openai/gpt-oss-120b"
MODEL_B = "qwen/qwen3.8-27b"

SOURCE_INSTRUCTIONS = """
You are an accurate AI assistant analysing supplied source material.

IMPORTANT RULES:
1. Use ONLY the supplied source material for factual claims.
2. Never invent names, locations, affiliations, dates, figures or programmes.
3. Do not use outside knowledge to fill missing information.
4. If information is missing, clearly say it is not stated in the source.
5. Preserve exact names, numbers, dates and institutional details.
6. If the source is ambiguous or incomplete, explain the uncertainty.
7. Do not confuse this organisation with another organisation.
8. Respond clearly using Markdown.
"""

QUESTION_INSTRUCTIONS = """
You are a helpful AI assistant.
Answer the user's question clearly and accurately.
Do not claim to have visited or checked a website.
Distinguish established facts from uncertainty.
If you do not know something, say so.
Respond using Markdown.
"""


def ask_model(model, system_prompt, user_prompt):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=1000,
            temperature=0.2
        )
        return response.choices[0].message.content

    except Exception as error:
        return f"Model error: {str(error)}"


def battle(mode, content):
    content = content.strip()

    if not content:
        raise gr.Error("Please enter a website URL, question or text.")

    if mode == "Website URL":
        source = fetch_website_contents(content)

        if source.startswith((
            "Could not fetch website:",
            "Error:",
            "No readable webpage content"
        )):
            raise gr.Error(source)

        system_prompt = SOURCE_INSTRUCTIONS
        user_prompt = (
            "Analyse and summarise this website using only "
            "the extracted website content below.\n\n"
            f"{source}"
        )

        source_preview = source

    elif mode == "Pasted text / transcript":
        source = content[:20000]

        system_prompt = SOURCE_INSTRUCTIONS
        user_prompt = (
            "Summarise the supplied article, document or transcript. "
            "Identify its main ideas, key facts and important points. "
            "Use only the supplied material.\n\n"
            f"{source}"
        )

        source_preview = source

    else:
        system_prompt = QUESTION_INSTRUCTIONS
        user_prompt = content
        source_preview = "General question mode: no external source supplied."

    answer_a = ask_model(MODEL_A, system_prompt, user_prompt)
    answer_b = ask_model(MODEL_B, system_prompt, user_prompt)

    return answer_a, answer_b, source_preview


def vote(label):
    return f"Thank you! You voted for {label}."


with gr.Blocks(title="Arena Model Battle") as demo:

    gr.Markdown("""
    # Arena Model Battle

    Compare two AI models using the same question or source material.

    Website URLs, questions and pasted text are supported.
    """)

    mode = gr.Radio(
        choices=[
            "Website URL",
            "Question",
            "Pasted text / transcript"
        ],
        value="Website URL",
        label="Choose your input type"
    )

    content = gr.Textbox(
        label="Enter your website URL, question or text",
        placeholder="Enter https://example.com, ask a question, or paste an article...",
        lines=8
    )

    go = gr.Button("Battle Both Models", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("## Model A")
            out_a = gr.Markdown()
            up_a = gr.Button("👍 Vote Model A")
            down_a = gr.Button("👎 Vote against Model A")

        with gr.Column():
            gr.Markdown("## Model B")
            out_b = gr.Markdown()
            up_b = gr.Button("👍 Vote Model B")
            down_b = gr.Button("👎 Vote against Model B")

    verdict = gr.Markdown()

    with gr.Accordion("View source content sent to both models", open=False):
        source_preview = gr.Textbox(
            label="Shared source content",
            lines=12,
            interactive=False
        )

    go.click(
        battle,
        inputs=[mode, content],
        outputs=[out_a, out_b, source_preview]
    )

    up_a.click(lambda: vote("Model A"), outputs=verdict)
    down_a.click(lambda: vote("against Model A"), outputs=verdict)
    up_b.click(lambda: vote("Model B"), outputs=verdict)
    down_b.click(lambda: vote("against Model B"), outputs=verdict)


demo.launch(
    server_name="127.0.0.1",
    server_port=int(os.environ.get("PORT", 10000)),
    share=False
)
