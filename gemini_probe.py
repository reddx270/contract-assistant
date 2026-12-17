"""gemini_probe.py -- which route + model accepts this key? Prints status and Google's own error text.
  uv run gemini_probe.py            (reads the key from ~/.secrets/gemini; never prints it)
"""
import json, pathlib, urllib.request, urllib.error

KEY = pathlib.Path("~/.secrets/gemini").expanduser().read_text().strip()
BASE = "https://generativelanguage.googleapis.com/v1beta"
MODELS = ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-flash-latest"]

def call(url, body, headers):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()[:160]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300].replace("\n", " ")

for m in MODELS:
    print(f"\n=== {m}")
    s, t = call(f"{BASE}/models/{m}:generateContent",                       # native route, Google's header
                {"contents": [{"parts": [{"text": "Reply with JSON: {\"ok\": true}"}]}],
                 "generationConfig": {"responseMimeType": "application/json"}},
                {"x-goog-api-key": KEY})
    print(f"  native  x-goog-api-key   -> {s}  {t}")
    chat = {"model": m, "messages": [{"role": "user", "content": "Reply with JSON: {\"ok\": true}"}]}
    for name, h in (("Bearer", {"Authorization": f"Bearer {KEY}"}), ("x-goog-api-key", {"x-goog-api-key": KEY})):
        s, t = call(f"{BASE}/openai/chat/completions", chat, h)            # OpenAI-style route
        print(f"  openai  {name:<16} -> {s}  {t}")
