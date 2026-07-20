import os
import time
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from config import MODEL, TEMPERATURE

load_dotenv()
client = OpenAI()

_MAX_RETRIES = 5
_RETRY_BACKOFF = 2.0  # seconds; doubles each attempt

def call_llm(prompt: str, stop: list[str] | None = None) -> str:
    """
    Calls the OpenAI API with the given prompt and returns the response.

    Args:
        prompt (str): The input prompt to send to the LLM.

    Returns:
        str: The response from the LLM.
    """
    delay = _RETRY_BACKOFF
    for attempt in range(_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                stop=stop,
                max_tokens=400,

            )
            return response.choices[0].message.content
        except RateLimitError:
            if attempt == _MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2
