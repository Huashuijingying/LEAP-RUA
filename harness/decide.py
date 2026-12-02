"""The agent decides, after each execution, what to do next."""
import json
import re
from harness.llm import chat

SYSTEM = '''You are the LEAP agent controlling a robot. You are given a budget of
executions. After each execution you see the outcome and must choose ONE action:

  "resolve"  reuse the current Lean family, re-observe and re-solve the plan.
             Fast (seconds). Use it when the family still describes the task and
             only the scene pose changed.
  "rewrite"  write a new Lean family. Slow (minutes). Choose it when the family
             itself needs to change (the current rows no longer describe the
             scene or the goal).
  "stop"     end the episode (task done, or another attempt is hopeless).

Reply with JSON only, no prose:
{"action": "resolve" or "rewrite" or "stop", "hint": "...", "reason": "..."}

Each history entry carries the binding row that blocked certification
(binding.row, binding.value) and the plan it was checked against. When you
choose rewrite, name that row in the hint so the family writer can fix it; do
not ask for a rewrite while no binding row is known.

The hint is read by the next step (solver or family writer).'''


def decide(instruction, history, remaining, timeout=120):
    payload = {'task': instruction, 'remaining_attempts': remaining, 'history': history}
    text, usage, dt = chat([
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': json.dumps(payload)}], max_tokens=4000, timeout=timeout)
    m = re.search(r'\{.*\}', text, re.S)
    out = {'action': 'rewrite', 'hint': '', 'reason': 'default', 'llm_s': round(dt, 1)}
    if m:
        try:
            d = json.loads(m.group(0))
            act = str(d.get('action', '')).lower()
            if act.startswith('resol'):
                out['action'] = 'resolve'
            elif act.startswith('stop'):
                out['action'] = 'stop'
            else:
                out['action'] = 'rewrite'
            out['hint'] = str(d.get('hint', ''))[:300]
            out['reason'] = str(d.get('reason', ''))[:300]
        except Exception:
            pass
    out['usage'] = usage
    return out
