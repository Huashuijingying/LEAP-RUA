import Feasible.Basic

/-!
# Family: put the bowl on the plate

Written by the agent in this session (the DeepSeek model), not by a library.
Every quantity is an interval; each row returns the lower bound of g over
the belief set, so `lower >= 0` means the row holds for every scene the
beliefs allow. Units: lengths mm, mass g, force mN, friction milli (500 = 0.5).
-/

namespace Feasible

structure Scene where
  bowlX : Iv
  bowlY : Iv
  bowlZ : Iv
  bowlW : Iv
  bowlM : Iv
  mu : Iv
  plateX : Iv
  plateY : Iv
  plateZ : Iv
  tableZ : Iv
  /-- Opening radius of the target container (mm). -/
  rimR : Iv
  /-- Depth of the container from rim to floor (mm). -/
  rimD : Iv
  /-- Height of the container floor (mm). -/
  floorZ : Iv
  /-- Object extent along its own x axis (mm). -/
  objWx : Iv
  /-- Object extent along its own y axis (mm). -/
  objWy : Iv
  /-- Object yaw in the world (degrees). -/
  objYaw : Iv
  /-- Lowest point of the object relative to the table (mm). -/
  objBottom : Iv
deriving Repr, Inhabited

structure Plan where
  graspX : Int
  graspY : Int
  graspZ : Int
  liftZ : Int
  placeX : Int
  placeY : Int
  placeZ : Int
  offX : Int
  offY : Int
  offZ : Int
  /-- Grasp yaw about the vertical axis (degrees). -/
  graspYaw : Int
  /-- Grasp pitch: 0 = top-down, 90 = horizontal (degrees). -/
  graspPitch : Int
  /-- Azimuth of the approach direction (degrees). -/
  approachAz : Int
deriving Repr, Inhabited

structure Params where
  wOpen : Int
  wClosed : Int
  gripN : Int
  rPlace : Int
  liftMin : Int
  clearance : Int
  placeSlack : Int
  /-- Fingertip extent below the end-effector (mm). -/
  fingerDrop : Int
  /-- Release-height window above the container rim (mm). -/
  dropMin : Int
  dropMax : Int
  wsXmin : Int
  wsXmax : Int
  wsYmin : Int
  wsYmax : Int
  wsZmin : Int
  wsZmax : Int
deriving Repr, Inhabited


/-- Cosines in thousandths for angles 0..345 step 15. -/
def cosTab : Array Int := #[1000, 966, 866, 707, 500, 259, 0, -259, -500, -707, -866, -966,
  -1000, -966, -866, -707, -500, -259, 0, 259, 500, 707, 866, 966]

def sinTab : Array Int := #[0, 259, 500, 707, 866, 966, 1000, 966, 866, 707, 500, 259,
  0, -259, -500, -707, -866, -966, -1000, -966, -866, -707, -500, -259]

def angIdx (deg : Int) : Nat := Int.toNat (((deg % 360) + 360) % 360 / 15)

def cosDeg (deg : Int) : Int := cosTab.getD (angIdx deg) 1000
def sinDeg (deg : Int) : Int := sinTab.getD (angIdx deg) 0
def cosAbs (deg : Int) : Int := ((cosDeg deg).natAbs : Int)
def sinAbs (deg : Int) : Int := ((sinDeg deg).natAbs : Int)

/-- Chebyshev distance between two planar intervals, as a lower bound. -/
def chebLo (p q : Iv) : Int :=
  max (Iv.absLo (Iv.sub p q)) (Iv.absLo (Iv.sub p q))

def bowlAt (s : Scene) (x y : Int) : Iv × Iv :=
  (⟨x + s.bowlX.lo, x + s.bowlX.hi⟩, ⟨y + s.bowlY.lo, y + s.bowlY.hi⟩)

/-- The family. -/
def bowlOnPlate (s : Scene) (p : Plan) (k : Params) : List Row :=
  let bowlFinalX : Iv := ⟨p.placeX + p.offX - k.placeSlack, p.placeX + p.offX + k.placeSlack⟩
  let bowlFinalY : Iv := ⟨p.placeY + p.offY - k.placeSlack, p.placeY + p.offY + k.placeSlack⟩
  let dx : Iv := Iv.sub bowlFinalX s.plateX
  let dy : Iv := Iv.sub bowlFinalY s.plateY
  -- the goal must hold for every target in the belief interval, so take the
  -- *largest* distance, not the smallest
  let cheb : Int := max (Iv.absHi dx) (Iv.absHi dy)
  let bowlZfinal : Iv := ⟨p.placeZ + p.offZ + s.bowlZ.lo, p.placeZ + p.offZ + s.bowlZ.hi⟩
  let liftRow : Int := bowlZfinal.lo - (s.plateZ.hi + k.liftMin)
  let clearRow : Int := (p.liftZ + p.offZ + s.bowlZ.lo) - (s.tableZ.hi + k.clearance)
  -- the carried object's lowest point at the transport height must clear the rim
  let bodyClear : Int := (s.objBottom.lo + p.liftZ - p.graspZ) - s.plateZ.hi - 10
  let hold : Int := s.mu.lo * k.gripN * 2
  let weight : Int := s.bowlM.hi * 9810
  let wsMin : Int :=
    min (min (p.graspX - k.wsXmin) (k.wsXmax - p.graspX))
      (min (min (p.graspY - k.wsYmin) (k.wsYmax - p.graspY))
        (min (min (p.graspZ - k.wsZmin) (k.wsZmax - p.graspZ))
          (min (min (p.liftZ - k.wsZmin) (k.wsZmax - p.liftZ))
            (min (min (p.placeX - k.wsXmin) (k.wsXmax - p.placeX))
              (min (min (p.placeY - k.wsYmin) (k.wsYmax - p.placeY))
                (min (p.placeZ - k.wsZmin) (k.wsZmax - p.placeZ)))))))
  let midX : Int := (s.bowlX.lo + s.bowlX.hi) / 2
  let midY : Int := (s.bowlY.lo + s.bowlY.hi) / 2
  let graspOff : Int := max (p.graspX - midX).natAbs (p.graspY - midY).natAbs
  let relYaw : Int := p.graspYaw + 90 - (s.objYaw.lo + s.objYaw.hi) / 2
  let closeW : Int := (cosAbs relYaw * s.objWx.hi + sinAbs relYaw * s.objWy.hi) / 1000
  let preX : Int := p.graspX - (80 * cosDeg p.approachAz) / 1000
  let preY : Int := p.graspY - (80 * sinDeg p.approachAz) / 1000
  let pcx : Int := (s.plateX.lo + s.plateX.hi) / 2
  let pcy : Int := (s.plateY.lo + s.plateY.hi) / 2
  let ddx : Int := preX - pcx
  let ddy : Int := preY - pcy
  [ ⟨"closing_width", k.wOpen - closeW⟩
  , ⟨"approach_clearance", ddx * ddx + ddy * ddy - (s.rimR.hi + 10) * (s.rimR.hi + 10)⟩
  , ⟨"finger_clearance", p.graspZ - s.tableZ.hi - k.fingerDrop⟩
  , ⟨"grasp_centred", 20 - graspOff⟩
  , ⟨"grasp_width_open", k.wOpen - s.bowlW.hi⟩
  , ⟨"grasp_width_closed", s.bowlW.lo - k.wClosed⟩
  , ⟨"grasp_friction", hold - weight⟩
  , ⟨"place_distance", k.rPlace - cheb⟩
  , ⟨"lift_height", liftRow⟩
  , ⟨"release_window", min (p.placeZ - s.plateZ.hi - k.dropMin) (s.plateZ.hi + k.dropMax - p.placeZ)⟩
  , ⟨"transport_clearance", clearRow⟩
  , ⟨"transport_body_clearance", bodyClear⟩
  , ⟨"workspace", wsMin⟩
  ]

end Feasible
