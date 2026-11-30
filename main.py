"""
My first AutoGen agent: an HR assistant that writes a job description.

Setup:
    pip install -U "autogen-agentchat" "autogen-ext[openai]" python-dotenv

    Put a .env file next to this script containing:
        OPENAI_API_KEY=sk-...

Run:
    python hr_agent.py
"""

import asyncio
import os

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load variables from the .env file into the environment.
load_dotenv()


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not found. Add it to your .env file.")

    # 1. The model client, using the key from .env.
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", api_key=api_key)

    # 2. The agent, with its role set by the system message.
    hr_agent = AssistantAgent(
        name="hr_assistant",
        model_client=model_client,
        system_message="You are an HR assistant.",
    )

    # 3. Give it the task. run() is a coroutine, so it must be awaited.
    result = await hr_agent.run(
        task="Write a 5-line job description for a Junior Python Developer."
    )

    # 4. The last message in the result is the agent's reply.
    print(result.messages[-1].content)

    # 5. Close the model client's network connection.
    await model_client.close()


if __name__ == "__main__":
    # AutoGen is async, so start the event loop here.
    asyncio.run(main())
