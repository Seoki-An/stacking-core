# Exact culling in motion planning

This note explains how the motion optimizer skips collision work without
changing its results, why the skipping is tied to the ALM multipliers, and how
it avoids discrete changes of the objective that would break the line search.
The rule is implemented in `add_collision_terms` (`src/planner/motion.cpp`)
and will be reused by the GPU motion lanes.

## Where the work was

Every motion call optimizes one or more path segments of 10 to 25 samples.
Each path evaluation computes, at every sample, the collision terms of every
robot collision body (UR5e link hulls, or the carried object) against every
obstacle geometry, plus the listed self pairs. Before culling, every
supported geometry pair went through `compute_diffable_contact`, a direction
search of up to 50 iterations, with no broad or middle phase:
`brute_force_middle_phase` expanded all body pairs into all geometry pairs.

On the frozen corpora this was 98.3% (tabletop) and 96.6% (excavator) of all
motion time, about 1,200 narrow-phase pairs per tabletop evaluation. Most of
those pairs are far apart: a wrist link against a stone across the table, or
the carried stone against stones on the other side of the scene.

## What a geometry pair contributes

At sample t, a geometry pair with signed gap g (distance, or negative
penetration) can contribute three things:

1. Clearance penalty. With `penetration = max(collision_margin - g, 0)`, the
   cost is `dt * w * pen_grad * (penetration - pen_grad / 2)`, where
   `pen_grad = min(penetration, clamp)` (or `penetration` without a clamp).
   It and its gradient are zero once `g >= collision_margin`.
2. Feasibility record. The violation is `feasibility_margin - g`, with a
   margin of 0 for DSF pairs, `plane_feasibility_margin` for planes and
   `-target_collision_tol` for the carried target against non-planes. Only a
   violation above the current worst (which starts at 0) is recorded, so a
   pair with `g >= feasibility_margin` records nothing.
3. ALM term, when the PHR loop is enabled. Collision constraints are grouped
   into keys `(sample, entity pair)`. Each key uses its deepest geometry pair,
   with `c = feasibility_margin - g`, and adds

   ```
   active = max(0, lambda + beta * c)
   cost   = (active^2 - lambda^2) / (2 beta)
   grad   = active * d(c)/dq
   ```

   At the end of an ALM round each recorded key's multiplier becomes
   `max(0, lambda + beta * c)`; a key that was not recorded has multiplier 0.

## The culling rule

A geometry pair is skipped when both hold:

- its key's multiplier is zero, `lambda = 0`, and
- its bounds prove `g > m`, with `m = max(collision_margin, feasibility_margin)`.

The bound test is `bounds_may_intersect(..., m)`. Each geometry has a
frame-space bounding box: robot links and the carried object are transformed
to their pose at the sample, and obstacle boxes are computed once per motion
call. The test returns false only when the boxes are separated by more than
`m` along some axis. A geometry lies inside its box, so the true distance is
at least the box separation, which proves `g > m`. Planes use the exact
plane-to-box distance. Overlapping boxes always count as "may intersect", so
the test can only keep extra pairs, never drop a contributing one.

## Why a culled pair changes nothing

For a pair with `lambda = 0` and `g > m`:

- the clearance penalty and its gradient are zero, because `g > collision_margin`;
- its violation is negative, because `g > feasibility_margin`, so it never
  becomes the recorded worst;
- its ALM term is zero: `c < 0` gives `active = max(0, beta * c) = 0`, so
  `cost = (0 - 0) / (2 beta) = 0` and the gradient is zero;
- the next multiplier is `max(0, 0 + beta * c) = 0`, the same value an
  unrecorded key gets.

Skipping the pair therefore adds nothing where the brute-force code added
`+0.0`, and adding `+0.0` does not change a floating-point sum. The culled
loop visits the remaining pairs in exactly the order of
`brute_force_middle_phase`, so every sum runs in the same order. The result
is bit-identical, not just close.

Two cases need a closer look:

- A key with some pairs culled and some evaluated. The key's recorded
  violation then comes from the deepest evaluated pair, which may be
  shallower than a culled one. With `lambda = 0` both violations are
  negative, so the ALM term (0) and the next multiplier (0) are unchanged.
- A key with all pairs culled is not recorded at all. With `lambda = 0` its
  term would have been 0 and its next multiplier 0, so again nothing changes.

## Why the multiplier gates culling

The PHR cost of a key contains the constant `-lambda^2 / (2 beta)` even when
the key is inactive (`active = 0`). If a key with `lambda > 0` were culled,
that constant would vanish from the objective. Keys with a positive
multiplier are therefore never culled, whatever their distance.

This is the only thing the multiplier gate protects, and it matters because
of the line search, as the next section explains. After the first ALM round
most keys still have `lambda = 0`: on the corpora 97.5% of geometry pairs are
culled.

## The discrete-change problem

The motion solver is projected FISTA with a backtracking line search in the
smoothness metric. Within one ALM round it compares objective values from
different evaluations:

- the sufficient-decrease test accepts a trial when
  `f(trial) <= f(y) + g^T dx + |dx|_A^2 / (2 alpha)`;
- the momentum restart fires when `f(new) > f(path)`;
- convergence is judged on the accepted path.

These comparisons assume that every evaluation computes the same function
`f`. Culling could break that assumption in two ways:

1. A culling margin that does not cover a term's support. With a fixed broad
   phase margin smaller than `collision_margin`, a pair would enter the pair
   list with a nonzero penalty already, and `f` would jump as the path moves
   it across the cutoff. Dropping a key with `lambda > 0` makes the same kind
   of jump: `f` changes by `lambda^2 / (2 beta)` between two nearby trials.
2. A stale pair list. Computing the culled pair list once per iteration or
   once per round and reusing it across line-search trials would miss pairs
   that come into range during the line search. Their contribution would
   appear only at the next list rebuild, as a jump.

A jump of either kind can make the line search accept a step that does not
decrease the true objective or reject a good one, can fire spurious momentum
restarts, and makes the gradient disagree with the values the line search
compares.

## How it is resolved

The culled objective is the brute-force objective, exactly, at every point
the solver evaluates:

- Per-evaluation decisions. Culling is decided inside every path evaluation,
  including every line-search trial, from that evaluation's poses. There is
  no pair list carried between evaluations.
- Margins that cover every term. A pair is skipped only beyond both the
  penalty's support (`collision_margin`) and the feasibility margin, where
  its contribution is exactly zero rather than small.
- Multipliers fixed within a round. The gate reads the round's multipliers,
  which change only at round ends, when FISTA restarts anyway (`y = path`,
  momentum reset). Within a round the culling rule is a fixed function of the
  path, and its result equals the brute-force objective.

Across rounds the objective changes on purpose: new multipliers and a new
penalty `beta` define a new augmented Lagrangian, and the solver restarts its
momentum for it, as before.

## Verification and effect

All 1,426 tabletop and 3,578 excavator motion calls in the frozen corpora
replay bit for bit against their references, and the CPU motion tests,
including the bitwise-repeatability and legacy diffsim parity tests, pass.

| Corpus | Before, 20 workers | After, 20 workers | Speedup | Pairs culled |
|---|---:|---:|---:|---:|
| tabletop | 270.1 s | 19.7 s | 13.7x | 97.6% |
| excavator | 181.4 s | 12.0 s | 15.1x | 97.5% |

These numbers include dropping the scene snapshot that was rebuilt for every
sample; culling removes the pair work.

## Contrast with grasp culling

The grasp pose solve culls obstacle rows differently. Each grasp clearance
row is its own inequality with its own multiplier, and a culled row is kept
in the dense row list with the stored value `-delta` and a zero Jacobian,
where `delta = 2 max(obstacle multipliers) / beta + 1e-9`. Because the row
stays, its `-lambda^2 / (2 beta)` constant stays too, so grasp can cull rows
with positive multipliers: the margin `delta` keeps them inactive under both
the true and the stored value.

Motion groups pairs into keys and removes culled pairs entirely, so it
cannot keep a culled key's constant without evaluating the key. The simpler
rule, never cull a key with a positive multiplier, already culls 97.5% of the
pairs. A grasp-style variant that also culls positive-multiplier keys beyond
`feasibility_margin + lambda / beta` and adds their constant directly would be
exact as well, if those keys ever matter.

## On the GPU

The GPU motion lanes store each lane's multipliers per `(sample, key)` and
update them at round ends with the CPU rule; a key with no evaluated pair
reports violation `-inf`, so `max(0, lambda + beta * c)` resets it to zero, as
an unrecorded key does on the CPU. Device culling, which arrives with the
integrated GPU round, will use the same gate, the lane's multiplier array,
and the same margins, with outward-rounded FP32 bounds as in the GPU grasp
refiner, so the device objective stays one fixed function within each round.
