
import gradio as gr
from openai import OpenAI

# Connect to vLLM running in the same Pod
client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY"
)

MODEL = client.models.list().data[0].id

def chat(message, history):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant."
        }
    ]

    messages.extend(history)
    messages.append({
        "role": "user",
        "content": message
    })

    response = ""

    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=1024,
        temperature=0.7,
        stream=True
    )

    for chunk in stream:
        token = chunk.choices[0].delta.content
        if token:
            response += token
            yield response


demo = gr.ChatInterface(
    fn=chat,
    title="Qwen 14B | vLLM - Samip Rai",
    description="Live LLM inference",
    examples=[
        "Explain PagedAttention.",
        "Write a Python binary search.",
        "What is continuous batching?"
    ], 
    concurrency_limit=10,
)

demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=False
)
