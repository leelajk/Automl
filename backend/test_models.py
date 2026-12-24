import os
import openai
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI(
    base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    api_key=os.getenv("NVIDIA_API_KEY"),
)

# Edit this list to the model ids you want to probe (NIM retires ids without notice). Verified live: the first two.
candidates = [
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "minimaxai/minimax-m3.1-flash",
]

for model in candidates:
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )
        print(f"✅ WORKS: {model}")
    except Exception as e:
        print(f"❌ FAILS: {model} — {str(e)[:300]}")