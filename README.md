# 🚀 Advanced Transformer Text Generation (GPT-Neo 1.3B + Gradio + GPU)

[🌐 Open Gradio App](https://huggingface.co/spaces/navaneethakrishnan1234/Text-generation-Transformers)

---

## 🌟 Overview
This project is a **GPU-accelerated text generation web app** using **EleutherAI's GPT-Neo 1.3B**, an open-weight GPT-like model.  
The app uses **Gradio** for a clean web interface, allowing users to input a prompt and generate text interactively.

- Model: `EleutherAI/gpt-neo-1.3B`
- Frameworks: PyTorch, Transformers, Gradio
- Hardware: GPU (CUDA 12.1 supported)

---

## ⚡ Features

- ✅ GPU-enabled for fast inference
- ✅ Adjustable parameters: 
  - Max output tokens  
  - Temperature (creativity)  
  - Top-p (nucleus sampling)  
  - Top-k (next-token selection)
- ✅ Open-source model, easy to fine-tune
- ✅ Simple and interactive web interface using Gradio
- ✅ Works locally or via public shareable link

---

## 📦 Installation

1. **Clone the repository**
```bash
git clone <repo-url>
cd <repo-folder>

Install dependencies

pip install -r requirements.txt


Optional: Install GPU-compatible PyTorch (CUDA 12.1)

pip install torch --index-url https://download.pytorch.org/whl/cu121

---

🖥️ Usage

Run the Gradio app:

python app.py


---

🛠️ Parameters Explained
Parameter	Description
Max output tokens	Maximum length of generated text (in tokens)
Temperature	Creativity level (0 = deterministic, >1 = more random)
Top-p (nucleus sampling)	Limits next token selection to top probability mass
Top-k	Only consider top K next token candidates

---

🎯 Example

Input Prompt:

Once upon a time in a futuristic city,


Generated Output:

Once upon a time in a futuristic city, humans and AI coexisted peacefully...

🔧 Project Structure
├─ app.py            # Main Gradio + GPT-Neo script
├─ requirements.txt  # Dependencies
└─ README.md         # Project documentation

---

⚡ Notes

The first load may take a minute as the model weights (~5GB) are downloaded.

Works best on GPU; CPU inference will be slower.

The app supports half-precision (float16) for faster inference.