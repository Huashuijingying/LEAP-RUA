import LeapHello.Basic

open LeapHello

def main : IO Unit := do
  let q : Int := 7
  let theta : Int := 5
  IO.println "LEAP toolchain ok"
  IO.println s!"row(q={q}, θ={theta}) = {row q theta}"
  IO.println s!"satisfied (0 ≤ row): {decide (0 ≤ row q theta)}"
