"""Minimal OpenAI-compatible chat client (stdlib only)."""
import json
import os
import time
import urllib.request

BASE = os.environ.get('LEAP_LLM_BASE', '')
MODEL = os.environ.get('LEAP_LLM_MODEL', 'deepseek-v4.1-flash')
KEY = os.environ.get('LEAP_LLM_KEY', '')


def chat(messages, max_tokens=32000, temperature=0.2, timeout=420):
    if not BASE or not KEY:
        raise RuntimeError('set LEAP_LLM_BASE and LEAP_LLM_KEY first')
    body = {'model': MODEL, 'messages': messages, 'max_tokens': max_tokens,
            'temperature': temperature}
    req = urllib.request.Request(
        BASE + '/chat/completions', data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    msg = data['choices'][0]['message'].get('content', '')
    usage = data.get('usage', {})
    return msg, usage, dt
