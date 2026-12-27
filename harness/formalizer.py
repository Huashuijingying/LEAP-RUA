"""LLM writes the Lean family, then lake compiles it."""
import os
import re
import shutil
import subprocess
import time
from harness.llm import chat, MODEL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTIVE = os.path.join(ROOT, 'lean', 'Feasible', 'Active.lean')
DEFAULT = os.path.join(ROOT, 'lean', 'Feasible', 'Active.default.lean')

API_DOC = '''
You write Lean 4 for a robot action-family checker. The file must define:

  def activeFamily (s : Scene) (p : Plan) (k : Params) : List Row

inside `namespace Feasible`, importing `Feasible.BowlOnPlate`.

Types (already defined, do not redefine):
  Iv      := { lo : Int, hi : Int }                    -- interval, mm / g / mN / milli
  Row     := { name : String, lower : Int }            -- lower >= 0 means the row holds
  Scene   := { bowlX bowlY bowlZ bowlW bowlM mu plateX plateY plateZ tableZ
               rimR rimD floorZ objWx objWy objYaw : Iv }
             -- bowl* = the manipulated object (position, top z, width, mass),
             -- plate* = the target container (rim centre x/y, rim z), tableZ = support,
             -- rimR = opening radius, rimD = depth, floorZ = container floor height,
             -- objWx/objWy = object extents along its own axes, objYaw = object yaw (deg)
  Plan    := { graspX graspY graspZ liftZ placeX placeY placeZ offX offY offZ
             graspYaw graspPitch approachAz : Int }
             -- graspYaw/graspPitch/approachAz are degrees; pitch 0 = top-down,
             -- 90 = horizontal; approachAz is the azimuth of the approach direction
  Params  := { wOpen wClosed gripN rPlace liftMin clearance placeSlack fingerDrop
               wsXmin wsXmax wsYmin wsYmax wsZmin wsZmax : Int }

Helpers: Iv.sub a b, Iv.add a b, Iv.absHi a (max |x| over the interval),
Iv.absLo a, Row.admitted r, and the reference family
`bowlOnPlate s p k : List Row` (imported) which encodes: grasp width open/closed,
friction 2*mu*N >= m*g, placement, lift, transport clearance, workspace.

Rules:
- Return ONE Lean file in a ```lean code block, nothing else.
- Keep the signature exactly; use only Int arithmetic (no Float, no Mathlib).
- Every row must be a lower bound over the belief intervals (use Iv.absHi,
  s.bowlW.hi, etc.). A row with lower >= 0 certifies.
- You may call bowlOnPlate and append task-specific rows, or write rows yourself.
- The goal row must express the task goal explicitly.
'''

PLANNER_DOC = '''
Field semantics (exact):
  objWx / objWy are FULL extents in mm along the object's own x and y axes,
  not half-widths. objYaw is the object yaw in degrees in [0,180), measured
  counter-clockwise from the world +x axis to the object's own x axis.
  graspYaw is the gripper yaw in degrees about the vertical; the fingers close
  along the axis at graspYaw + 90. graspPitch is 0 for a top-down grasp and 90
  for a horizontal one. approachAz is the azimuth (degrees from world +x) of the
  direction in which the gripper moves toward the object; the pre-grasp point is
  grasp - 80 mm * (cos approachAz, sin approachAz).
  The base rows closing_width and approach_clearance already use these:
    closing_width = wOpen - (|cos a|*objWx + |sin a|*objWy), a = graspYaw+90-objYaw
    approach_clearance = |pre - container_centre|^2 - (rimR+10)^2
  Use the same conventions in any row you add. A row near -70 mm on a 40 mm
  object almost always means a half-width/full-width mix-up: check the sign and
  the magnitude before writing it.

Units and constants (important):
  k.rPlace is a placement TOLERANCE in mm (a distance, not a radius).
  The container opening radius is s.rimR. For containment tests use s.rimR,
  never k.rPlace, and keep both sides of a comparison in the same power
  (mm vs mm, mm^2 vs mm^2). Do not square a tolerance and compare it with a
  squared position: that mixes a 60 mm constant with a 100 mm radius.
  A row whose value is thousands of mm^2 away from zero is almost certainly a
  unit mistake; prefer a linear row (mm) over a squared one.

Parameter meanings (important):
  k.rPlace is the container opening radius in mm (e.g. 50) -- use it for
  'the object fits inside the opening'.
  k.fingerDrop is the clearance of the grasp point above the support (5 mm): a
  grasp at height z must stay above tableZ + fingerDrop; it must also stay
  below the object top (around 10-15 mm under it) to close on the body.
  k.placeSlack is only 8 mm of bookkeeping slack for jitter; it is NOT a task
  tolerance. Do not require alignment tighter than k.rPlace, and never tighter
  than the belief interval itself.
  The target's believed position is an interval of half-width about 20 mm:
  even a perfectly centred release can be 20 mm from the true centre, so a row
  like (k.placeSlack - |place - target|) is infeasible by construction.

Coordinates (important): all plan and scene numbers are millimetres in the robot-base
frame. The workspace rows must use k.wsXmin/k.wsXmax/k.wsYmin/k.wsYmax/
k.wsZmin/k.wsZmax (the harness fills these per task; floor scenes have tableZ at 0
and x/y around +-300). Never hardcode workspace numbers.

Planner convention (important):
  The solver is a fixed waypoint planner. It grasps the object at its centre,
  lifts to p.liftZ, moves over the container rim centre, releases at
  p.placeZ = rim + drop (drop is 20-80 mm depending on the task), then retreats.
  p.placeZ is the GRIPPER height at release, not the object's resting height;
  the object falls from there. So an in-container goal must be stated on the
  release pose: release above the rim, footprint aligned with the opening.
  Do not require the object's final height to equal the container floor.


Dimensional sanity (check every row before you answer):
  Every row is a single Int lower bound. Before writing it, decide its unit:
    - distance rows: mm; plausible values lie in [-500, +500];
    - area rows (only when the row genuinely compares two areas, e.g. friction
      force x grip width): mm^2; plausible values lie in [-200000, +200000];
    - force rows: mN; plausible values lie in [-5000, +5000].
  A distance row whose value is thousands (or -100000) is a unit mistake:
  it happens when a squared term is compared with a linear tolerance.
  Common unit mistakes to avoid:
    goal_containment = -109297   (a squared term; rewrite it as mm)
    approach_clearance = -4176   (same)
    closing_width = -1           (borderline: prefer a clearance that is not
                                  exactly zero at the nominal pose)
  Also state, in a short comment above each row you add, the unit and the
  length scale you expect its value to have.
'''


def _extract(text):
    m = re.search(r'```(?:lean)?\s*(.*?)```', text, re.S)
    body = m.group(1) if m else text
    return body.strip() + chr(10)


def _build():
    env = dict(os.environ)
    env['PATH'] = os.path.expanduser('~/.elan/bin') + ':' + env.get('PATH', '')
    t0 = time.time()
    r = subprocess.run(['lake', 'build', 'check'], cwd=os.path.join(ROOT, 'lean'),
                       capture_output=True, text=True, env=env)
    return r.returncode == 0, time.time() - t0, (r.stderr or r.stdout)[-1500:]


def write_family(instruction, beliefs_mm, history=None, hint='', max_retries=2, timeout=420):
    if os.path.exists(DEFAULT) and not os.path.exists(DEFAULT + '.bak'):
        shutil.copy(ACTIVE, DEFAULT)
    base = open(DEFAULT).read() if os.path.exists(DEFAULT) else open(ACTIVE).read()
    scene = ', '.join(f'{k}={v}' for k, v in beliefs_mm.items())
    prompt = (f'Task: {instruction}' + chr(10) + f'Beliefs (mm/g): {scene}' + chr(10))
    if history:
        prompt += 'Execution attempts so far: ' + __import__('json').dumps(history[-4:]) + chr(10)
    if history:
        bad = [h.get('binding') for h in history if h.get('binding') and h['binding']['value'] < 0]
        if bad:
            prompt += 'The verifier rejected the plan on these rows: ' + str(bad[-2:]) + chr(10)
            prompt += 'Fix those rows or relax them; do not invent new numbers for workspace/rim.' + chr(10)
    if hint:
        prompt += 'Hint from the agent (act on it): ' + hint + chr(10)
    prompt += 'Write the family. Encode the task goal explicitly.'
    log = []
    for attempt in range(max_retries + 1):
        text, usage, dt = chat([
            {'role': 'system', 'content': API_DOC + chr(10) + PLANNER_DOC},
            {'role': 'user', 'content': prompt}], timeout=timeout)
        src = _extract(text)
        with open(ACTIVE, 'w') as f:
            f.write(src)
        ok, build_s, err = _build()
        log.append({'attempt': attempt, 'llm_s': round(dt, 1), 'build_s': round(build_s, 2),
                    'ok': ok, 'usage': usage, 'src': src, 'err': err if not ok else ''})
        if ok:
            return {'ok': True, 'attempts': log, 'source': src, 'build_s': build_s,
                    'llm_s': dt, 'usage': usage, 'model': MODEL}
        prompt = (f'The Lean file failed to compile:' + chr(10) + err[:1200] + chr(10) +
                  'Fix it and return the whole file again in a ```lean block.')
    with open(ACTIVE, 'w') as f:
        f.write(base)
    ok, build_s, err = _build()
    return {'ok': False, 'attempts': log, 'fallback_build_s': build_s, 'model': MODEL}
