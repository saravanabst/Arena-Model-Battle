
import os
import gradio as gr
from openai import OpenAI
from dotenv import load_dotenv
from scraper import fetch_website_contents

load_dotenv()

# One existing Groq API key for both models
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

# Model configuration
MODEL_A = "openai/gpt-oss-120b"
MODEL_B = "qwen/qwen3.8-27b"

# Individual output limits
MODEL_A_MAX_TOKENS = 1000
MODEL_B_MAX_TOKENS = 850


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
9. Provide a detailed and comprehensive analysis within your output limit.
10. Use descriptive headings and subheadings.
11. Include important facts, programmes, facilities, rankings,
    partnerships and figures found in the source.
12. Organise information into logical sections and bullet points.
13. Avoid unnecessary repetition.
14. Do not invent information to make the response longer.
15. Cover the most important information first if the response
    must be shortened.
"""

QUESTION_INSTRUCTIONS = """
You are a helpful AI assistant.

Answer the user's question clearly, accurately and in sufficient detail.

1. Explain important points using headings where appropriate.
2. Provide useful examples when relevant.
3. Distinguish established facts from uncertainty.
4. Do not invent facts or references.
5. If you do not know something, say so.
6. Respond using Markdown.
"""


def ask_model(model, system_prompt, user_prompt, max_output_tokens):

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            max_tokens=max_output_tokens,
            temperature=0.2
        )

        answer = response.choices[0].message.content

        if not answer:
            return "The model returned an empty response. Please try again."

        return answer

    except Exception as error:

        status_code = getattr(error, "status_code", None)

        if status_code == 429 or "429" in str(error):

            return (
                "Temporary API rate limit reached. "
                "Please wait approximately one minute and try again. "
                "Your model's available output-token quota may be exhausted."
            )

        print(f"Error from {model}: {error}")

        return (
            "This model could not generate a response. "
            "Please try again shortly."
        )


def battle(mode, content):

    content = (content or "").strip()

    if not content:
        raise gr.Error(
            "Please enter a website URL, question or text."
        )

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
            "Identify its main ideas, key facts, important details "
            "and conclusions. Use only the supplied material.\n\n"
            f"{source}"
        )

        source_preview = source

    else:

        system_prompt = QUESTION_INSTRUCTIONS
        user_prompt = content

        source_preview = (
            "General question mode: no external source supplied."
        )

    # Model A: GPT-OSS 120B
    answer_a = ask_model(
        MODEL_A,
        system_prompt,
        user_prompt,
        MODEL_A_MAX_TOKENS
    )

    # Model B: Qwen 3.8 27B
    answer_b = ask_model(
        MODEL_B,
        system_prompt,
        user_prompt,
        MODEL_B_MAX_TOKENS
    )

    return answer_a, answer_b, source_preview


def vote(label):

    return f"Thank you! You voted for {label}."


with gr.Blocks(title="Arena Model Battle") as demo:

    gr.Markdown("""
    # Arena Model Battle

    Compare two different AI models using the same question or source material.

    **Model A:** GPT-OSS 120B

    **Model B:** Qwen 3.8 27B

    Website URLs, general questions and pasted text are supported.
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
        placeholder=(
            "Enter https://example.com, ask a question, "
            "or paste an article..."
        ),
        lines=8
    )

    go = gr.Button(
        "Battle Both Models",
        variant="primary"
    )

    with gr.Row():

        with gr.Column():

            gr.Markdown("## Model A – GPT-OSS 120B")

            out_a = gr.Markdown()

            up_a = gr.Button("👍 Vote Model A")

            down_a = gr.Button("👎 Vote against Model A")

        with gr.Column():

            gr.Markdown("## Model B – Qwen 3.8 27B")

            out_b = gr.Markdown()

            up_b = gr.Button("👍 Vote Model B")

            down_b = gr.Button("👎 Vote against Model B")

    verdict = gr.Markdown()

    with gr.Accordion(
        "View source content sent to both models",
        open=False
    ):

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

    up_a.click(
        lambda: vote("Model A"),
        outputs=verdict
    )

    down_a.click(
        lambda: vote("against Model A"),
        outputs=verdict
    )

    up_b.click(
        lambda: vote("Model B"),
        outputs=verdict
    )

    down_b.click(
        lambda: vote("against Model B"),
        outputs=verdict
    )


# Render-compatible server configuration
demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000)),
    share=False
)
