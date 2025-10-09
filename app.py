

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import gradio as gr


model_name = "EleutherAI/gpt-neo-1.3B"

print("🔄 Loading model and tokenizer... (this may take a minute)")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16
)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"✅ Model loaded successfully on: {device}")


def generate_text(prompt, max_length=200, temperature=0.8, top_p=0.9, top_k=50):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_length=max_length,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        do_sample=True,
        repetition_penalty=1.2,
        pad_token_id=tokenizer.eos_token_id
    )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

iface = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(label="Enter your prompt", lines=2, placeholder="Type something..."),
        gr.Slider(50, 500, value=200, step=10, label="Max output tokens"),
        gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature"),
        gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p (nucleus sampling)"),
        gr.Slider(1, 100, value=50, step=1, label="Top-k sampling")
    ],
    outputs=gr.Textbox(label="Generated Text"),
    title="🚀 GPT-Neo 1.3B Text Generator",
    description="Enter a text prompt and generate text using EleutherAI/gpt-neo-1.3B on GPU."
)


iface.launch(share=True)
