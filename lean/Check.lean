import Feasible.BowlOnPlate
import Feasible.Active
import Lean.Data.Json

open Feasible

/-- Read one interval `[lo, hi]` from an object field. -/
def getIv (j : Lean.Json) (k : String) : Except String Iv := do
  let v ← j.getObjVal? k
  let a ← v.getArr?
  match a.toList with
  | [x, y] => do
      let lo ← x.getInt?
      let hi ← y.getInt?
      pure ⟨lo, hi⟩
  | _ => throw s!"{k}: expected [lo, hi]"

def jint (j : Lean.Json) (k : String) : Except String Int := do
  let v ← j.getObjVal? k
  v.getInt?

def parseScene (j : Lean.Json) : Except String Scene := do
  let s ← j.getObjVal? "scene"
  pure {
    bowlX := ← getIv s "bowlX", bowlY := ← getIv s "bowlY", bowlZ := ← getIv s "bowlZ",
    bowlW := ← getIv s "bowlW", bowlM := ← getIv s "bowlM", mu := ← getIv s "mu",
    plateX := ← getIv s "plateX", plateY := ← getIv s "plateY",
    plateZ := ← getIv s "plateZ", tableZ := ← getIv s "tableZ",
    rimR := ← getIv s "rimR", rimD := ← getIv s "rimD", floorZ := ← getIv s "floorZ",
    objWx := ← getIv s "objWx", objWy := ← getIv s "objWy", objYaw := ← getIv s "objYaw",
    objBottom := ← getIv s "objBottom" }

def parsePlan (j : Lean.Json) : Except String Plan := do
  let p ← j.getObjVal? "plan"
  pure {
    graspX := ← jint p "graspX", graspY := ← jint p "graspY", graspZ := ← jint p "graspZ",
    liftZ := ← jint p "liftZ",
    placeX := ← jint p "placeX", placeY := ← jint p "placeY", placeZ := ← jint p "placeZ",
    offX := ← jint p "offX", offY := ← jint p "offY", offZ := ← jint p "offZ",
    graspYaw := ← jint p "graspYaw", graspPitch := ← jint p "graspPitch",
    approachAz := ← jint p "approachAz" }

def parseParams (j : Lean.Json) : Except String Params := do
  let p ← j.getObjVal? "params"
  pure {
    wOpen := ← jint p "wOpen", wClosed := ← jint p "wClosed", gripN := ← jint p "gripN",
    rPlace := ← jint p "rPlace", liftMin := ← jint p "liftMin", clearance := ← jint p "clearance",
    placeSlack := ← jint p "placeSlack", fingerDrop := ← jint p "fingerDrop",
    dropMin := ← jint p "dropMin", dropMax := ← jint p "dropMax",
    wsXmin := ← jint p "wsXmin", wsXmax := ← jint p "wsXmax",
    wsYmin := ← jint p "wsYmin", wsYmax := ← jint p "wsYmax",
    wsZmin := ← jint p "wsZmin", wsZmax := ← jint p "wsZmax" }

def run (path : String) : IO Unit := do
  let txt ← IO.FS.readFile path
  match Lean.Json.parse txt with
  | .error e => IO.eprintln s!"json: {e}"
  | .ok j =>
    match (parseScene j : Except String Scene) with
    | .error e => IO.eprintln s!"scene: {e}"
    | .ok s =>
      match (parsePlan j : Except String Plan) with
      | .error e => IO.eprintln s!"plan: {e}"
      | .ok p =>
        match (parseParams j : Except String Params) with
        | .error e => IO.eprintln s!"params: {e}"
        | .ok k =>
          let rows := activeFamily s p k
          let mut all := true
          for r in rows do
            if !r.admitted then all := false
            IO.println s!"ROW {r.name} {r.lower}"
          IO.println s!"ADMITTED {all}"

def main (args : List String) : IO UInt32 := do
  match args with
  | [path] => run path; pure 0
  | _ => IO.eprintln "usage: check <scene.json>"; pure 1
