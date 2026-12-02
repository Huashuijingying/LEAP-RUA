import Feasible.BowlOnPlate

namespace Feasible

def activeFamily (s : Scene) (p : Plan) (k : Params) : List Row :=
  let dx := Iv.absHi (Iv.sub (Iv.mk p.graspX p.graspX) s.bowlX)
  let dy := Iv.absHi (Iv.sub (Iv.mk p.graspY p.graspY) s.bowlY)
  let dpx := Iv.absHi (Iv.sub (Iv.mk p.placeX p.placeX) s.plateX)
  let dpy := Iv.absHi (Iv.sub (Iv.mk p.placeY p.placeY) s.plateY)
  bowlOnPlate s p k ++ [
    { name := "grasp_centred", lower := s.bowlW.lo - k.wClosed - 2 * dx },
    { name := "grasp_centred_y", lower := s.bowlW.lo - k.wClosed - 2 * dy },
    { name := "grasp_above_support", lower := p.graspZ - s.tableZ.hi - k.fingerDrop },
    { name := "grasp_below_top", lower := s.bowlZ.lo - 10 - p.graspZ },
    { name := "place_above_rim", lower := p.placeZ - s.plateZ.hi },
    { name := "goal_in_basket", lower := 2 * k.rPlace - s.bowlW.hi - 2 * (dpx + dpy) }
  ]

end Feasible
