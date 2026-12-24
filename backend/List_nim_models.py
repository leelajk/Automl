import os, sys, urllib.request, json

api_key = os.environ.get("NVIDIA_API_KEY") or (sys.argv[1] if len(sys.argv) > 1 else None)
if not api_key:
    print("Usage: python list_nim_models.py <NVIDIA_API_KEY>  (or set NVIDIA_API_KEY env var)")
    sys.exit(1)

req = urllib.request.Request(
    "https://integrate.api.nvidia.com/v1/models",
    headers={"Authorization": f"Bearer {api_key}"},
)
with urllib.request.urlopen(req) as resp:
    data = json.load(resp)

ids = sorted(m["id"] for m in data.get("data", []))
print(f"{len(ids)} models available for this key:\n")
for i in ids:
    print(i)

print("\n--- filtered: likely chat/instruct candidates ---")
for i in ids:
    low = i.lower()
    if any(k in low for k in ["instruct", "chat", "nemotron", "qwen", "llama", "mistral"]):
        print(i)