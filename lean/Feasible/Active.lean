import Feasible.BowlOnPlate

namespace Feasible

def activeFamily (s : Scene) (p : Plan) (k : Params) : List Row :=
  let base := bowlOnPlate s p k
  let R := k.rPlace - s.bowlW.hi / 2
  let midX := s.bowlX.lo + s.bowlX.hi
  let midY := s.bowlY.lo + s.bowlY.hi
  let minC := s.bowlZ.lo - s.bowlW.hi / 2
  let maxC := s.bowlZ.hi - s.bowlW.lo / 2
  base ++ [
    { name := "grasp_x_mid_lo", lower := 2 * p.graspX - midX + 1 },
    { name := "grasp_x_mid_hi", lower := midX + 1 - 2 * p.graspX },
    { name := "grasp_y_mid_lo", lower := 2 * p.graspY - midY + 1 },
    { name := "grasp_y_mid_hi", lower := midY + 1 - 2 * p.graspY },
    { name := "grasp_z_mid_lo", lower := 2 * p.graspZ - (minC + maxC) + 1 },
    { name := "grasp_z_mid_hi", lower := (minC + maxC) + 1 - 2 * p.graspZ },
    { name := "approach_clearance", lower := p.liftZ - s.bowlZ.hi - k.clearance },
    { name := "fit_radius", lower := k.rPlace - s.bowlW.hi / 2 },
    { name := "place_x_lo", lower := R - (p.placeX - s.plateX.lo) },
    { name := "place_x_hi", lower := R - (s.plateX.hi - p.placeX) },
    { name := "place_y_lo", lower := R - (p.placeY - s.plateY.lo) },
    { name := "place_y_hi", lower := R - (s.plateY.hi - p.placeY) },
    { name := "place_above_rim", lower := p.placeZ - s.plateZ.hi }
  ]

end Feasible
