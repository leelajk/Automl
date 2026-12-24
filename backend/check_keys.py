"""
check_keys.py - test EVERY key in .env against the models the experiment uses.

.env needs:
    NVIDIA_API_KEYS=nvapi-aaa,nvapi-bbb,nvapi-ccc,nvapi-ddd,nvapi-eee
    (plus your existing AUTOML_*_MODEL lines)

Run from backend/:   python check_keys.py
Prints OK/FAIL, latency, and the error for each (key, model). Keys are shown masked.
"""
import os
import time

from dotenv import load_dotenv
import openai

load_dotenv()

BASE = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
raw = os.getenv("NVIDIA_API_KEYS", "")
keys = [k.strip() for k in raw.replace(";", ",").split(",") if k.strip()]
single = (os.getenv("NVIDIA_API_KEY") or "").strip()
if single and single not in keys:
    keys.append(single)

models = []
for name, default in [
    ("AUTOML_SUPERVISOR_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
    ("AUTOML_TRAINING_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
    ("AUTOML_SUPERVISOR_MODEL_ALT", "minimaxai/minimax-m3.1-flash"),
    ("AUTOML_REPORT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
]:
    m = os.getenv(name, default)
    if m not in models:
        models.append(m)

if not keys:
    raise SystemExit("No keys found. Set NVIDIA_API_KEYS=key1,key2,... in .env")

print(f"{len(keys)} key(s) x {len(models)} model(s)\n")
for i, key in enumerate(keys, 1):
    masked = key[:9] + "..." + key[-4:]
    client = openai.OpenAI(base_url=BASE, api_key=key, timeout=60, max_retries=0)
    for model in models:
        t0 = time.time()
        try:
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with the word ok."}],
                max_tokens=16,
            )
            print(f"OK    key{i} {masked}  {model}  {time.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  key{i} {masked}  {model}  {time.time() - t0:.1f}s  {type(e).__name__}: {str(e)[:160]}")