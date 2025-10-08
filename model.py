# ==========================================================
# 🚀 ADVANCED TRANSFORMER TEXT GENERATION (GPU + CUDA 12.1)
# Model: EleutherAI/gpt-neo-1.3B  — GPT-3–like open model
# ==========================================================

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# -----------------------------
# 1️⃣ Choose and load the model
# -----------------------------
model_name = "EleutherAI/gpt-neo-1.3B"  # powerful open GPT-like model

print("🔄 Loading model and tokenizer... (this may take a minute)")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16   # use half precision for faster inference
)

# -----------------------------
# 2️⃣ Set GPU device
# -----------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"✅ Model loaded successfully on: {device}")

# -----------------------------
# 3️⃣ Get user input
# -----------------------------
prompt = input("\n💬 Enter your text prompt: ")

# -----------------------------
# 4️⃣ Tokenize input and move to GPU
# -----------------------------
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# -----------------------------
# 5️⃣ Generate text
# -----------------------------
print("\n⚙️ Generating text... Please wait.\n")

outputs = model.generate(
    **inputs,
    max_length=200,           # total output length (tokens)
    temperature=0.8,          # creativity level (lower = more deterministic)
    top_p=0.9,                # nucleus sampling
    top_k=50,                 # consider top 50 next tokens
    do_sample=True,           # enable randomness
    repetition_penalty=1.2,   # avoid repeating phrases
    pad_token_id=tokenizer.eos_token_id
)

# -----------------------------
# 6️⃣ Decode output
# -----------------------------
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------------
# 7️⃣ Display result
# -----------------------------
print("📝 ===== GENERATED TEXT =====\n")
print(generated_text)
print("\n=============================")
