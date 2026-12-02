namespace Feasible

/-- A closed integer interval, in the units chosen by the family (mm, g, mN, milli-μ). -/
structure Iv where
  lo : Int
  hi : Int
deriving Repr, Inhabited

def Iv.sub (a b : Iv) : Iv := ⟨a.lo - b.hi, a.hi - b.lo⟩

def Iv.add (a b : Iv) : Iv := ⟨a.lo + b.lo, a.hi + b.hi⟩

/-- Lower bound of `|x|` over the interval. -/
def Iv.absLo (a : Iv) : Int :=
  if a.lo > 0 then a.lo else if a.hi < 0 then -a.hi else 0

/-- Upper bound of `|x|` over the interval: the universal direction. -/
def Iv.absHi (a : Iv) : Int :=
  max (a.lo.natAbs : Int) (a.hi.natAbs : Int)

/-- One hard row of a family: its name and the verified lower bound of `g`. -/
structure Row where
  name : String
  lower : Int
deriving Repr

def Row.admitted (r : Row) : Bool := r.lower >= 0

end Feasible
