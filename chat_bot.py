import os

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")


class ChatBot:
    def __init__(self):
        # OpenAI wrapper for Groq API
        self.llm = OpenAI(
            api_key=groq_api_key,
            base_url="https://api.groq.com/openai/v1",
        )

        self.messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": "You are a helpful assistant. your name is sara. introduce yourself in the first message. give short concise answers. if you don't know the answer, say 'I don't know'.",
            }
        ]

        self.total_tokens_used = 0
        self.input_tokens_used = 0
        self.output_tokens_used = 0

    def bot(self, message):
        self.messages.append(
            {
                "role": "user",
                "content": message,
            },
        )

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
        )

        response_text = response.choices[0].message.content

        self.messages.append(
            {
                "role": "assistant",
                "content": response_text,
            },
        )

        if response.usage is not None and response.usage.total_tokens is not None:
            self.total_tokens_used += response.usage.total_tokens
            self.input_tokens_used += response.usage.prompt_tokens
            self.output_tokens_used += response.usage.completion_tokens

        return response_text

    def chat(self):
        encoding = tiktoken.get_encoding("cl100k_base")

        print("Welcome to the Groq AI Chatbot!")
        print("Type 'q' or 'quit' to exit the chat.")

        while True:
            user_input = input("You: ").strip().lower()
            if user_input in ["q", "quit"]:
                print("Goodbye!")
                break

            token_count = len(encoding.encode(user_input))
            if token_count > 10:
                print(
                    "Your input exceeds the maximum token limit of 10. Please enter a shorter message."
                )
                continue

            if self.total_tokens_used > 300:
                print(
                    "You have exceeded the maximum token limit of 300. Please start a new chat session."
                )
                break

            bot_response = self.bot(user_input)
            print(f"Bot: {bot_response}")

    def report(self):
        for message in self.messages:
            print(message)

        print(f"Input tokens used: {self.input_tokens_used}")
        print(f"Output tokens used: {self.output_tokens_used}")
        print(f"Total tokens used: {self.total_tokens_used}")
        print(
            f"Total cost: ${(self.input_tokens_used * 0.05 + self.output_tokens_used * 0.08) / 1e6:.4f}"
        )


def main():
    chatbot = ChatBot()
    chatbot.chat()
    chatbot.report()


if __name__ == "__main__":
    main()
