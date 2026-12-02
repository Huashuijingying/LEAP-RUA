namespace LeapHello

/-- One hard row of a LEAP action family: `g(q, θ) ≥ 0`.

`q` stands for the action, `θ` for the scene. In the real library these
take joint angles and belief intervals; here they are plain integers so the
smoke test stays dependency-free. -/
def row (q theta : Int) : Int := q - theta

/-- A row is satisfied exactly when the scene stays below the action value. -/
theorem row_nonneg_iff (q theta : Int) : 0 ≤ row q theta ↔ theta ≤ q := by
  unfold row
  omega

end LeapHello
