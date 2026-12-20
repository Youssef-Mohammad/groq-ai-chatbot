import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# OpenAI wrapper for Groq API
llm = OpenAI(
    api_key=groq_api_key,
    base_url="https://api.groq.com/openai/v1",
)

messages: list[ChatCompletionMessageParam] = [
    {
        "role": "system",
        "content": "You are a helpful assistant. your name is sara. introduce yourself in the first message. give short concise answers. if you don't know the answer, say 'I don't know'.",
    }
]

total_tokens_used = 0


def bot(message):
    messages.append(
        {
            "role": "user",
            "content": message,
        },
    )

    response = llm.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
    )

    response_text = response.choices[0].message.content

    messages.append(
        {
            "role": "assistant",
            "content": response_text,
        },
    )

    global total_tokens_used

    if response.usage is not None and response.usage.total_tokens is not None:
        total_tokens_used += response.usage.total_tokens

    return response_text


def chat():
    print("Welcome to the Groq AI Chatbot!")
    print("Type 'q' or 'quit' to exit the chat.")

    while True:
        user_input = input("You: ").strip().lower()
        if user_input in ["q", "quit"]:
            print("Goodbye!")
            break
        bot_response = bot(user_input)
        print(f"Bot: {bot_response}")


def main():
    chat()
    print(f"Total tokens used: {total_tokens_used}")


if __name__ == "__main__":
    main()
