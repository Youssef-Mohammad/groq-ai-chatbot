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

        self.iteration = 0

    def trim_messages(self, max_number_of_messages: int = 4):
        if len(self.messages) < max_number_of_messages:
            return

        system_messages = [
            message for message in self.messages if message["role"] == "system"
        ]
        other_messages = [
            message for message in self.messages if message["role"] != "system"
        ]

        trimmed_other_messages = other_messages[-max_number_of_messages:]

        self.messages = system_messages + trimmed_other_messages

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [
            message for message in self.messages if message["role"] == "system"
        ]
        other_messages = [
            message for message in self.messages if message["role"] != "system"
        ]

        early_messages, last_messages = other_messages[:5], other_messages[5:]

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely, keeping key facts and decisions.",
                },
                *early_messages,
            ],
        )

        summarized_message: ChatCompletionMessageParam = {
            "role": "system",
            "content": f"""This is the summary of the early five messages: {response.choices[0].message.content}""",
        }

        self.messages = [*system_messages, summarized_message, *last_messages]

        print("Summarization was successful")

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
            stream=True,
        )

        response_text = ""

        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_text += delta

            if chunk.usage is not None and chunk.usage.total_tokens is not None:
                self.total_tokens_used += chunk.usage.total_tokens
                self.input_tokens_used += chunk.usage.prompt_tokens
                self.output_tokens_used += chunk.usage.completion_tokens

        print()  # Print a newline after the response is complete

        self.messages.append(
            {
                "role": "assistant",
                "content": response_text,
            },
        )

        # self.trim_messages()
        self.summarize_messages()

        return response_text

    def chat(self):
        encoding = tiktoken.get_encoding("cl100k_base")

        print("Welcome to the Groq AI Chatbot!")
        print("Type 'q' or 'quit' to exit the chat.")

        while True:
            self.iteration += 1

            user_input = input("You: ").strip().lower()
            if user_input in ["q", "quit"]:
                print("Goodbye!")
                break

            token_count = len(encoding.encode(user_input))
            if token_count > 46000:
                print(
                    "Your input exceeds the maximum token limit of 46000. Please enter a shorter message."
                )
                continue

            if self.total_tokens_used > 46000:
                print(
                    "You have exceeded the maximum token limit of 46000. Please start a new chat session."
                )
                break

            self.bot(user_input)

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
