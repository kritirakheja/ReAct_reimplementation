import os
from dotenv import load_dotenv
from openai import OpenAI
from config import MODEL, TEMPERATURE

load_dotenv()
client = OpenAI()

def call_llm(prompt: str, stop: list[str] | None = None) -> str:
    """
    Calls the OpenAI API with the given prompt and returns the response.

    Args:
        prompt (str): The input prompt to send to the LLM.

    Returns:
        str: The response from the LLM.
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        stop=stop,
        max_tokens=400,

    )
    return response.choices[0].message.content
