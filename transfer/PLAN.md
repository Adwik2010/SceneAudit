# Local protocol for two synthetic TwoRoom tests

Record the SHA-256 digests of this plan, the generator and scorer, the
existing controller, policy file, renderer and swept geometry before drawing
any episodes. Verify the digests on every run. This local record supports
reproducibility. It has no external registration or independent timestamp.
The archive and its analyses were already seen. They motivated this test.

## Estimands

For each of two synthetic sources, estimate the probability of a Strict
first hit by action 50 for each frozen rule and the paired difference
(margin 0 minus 10). Keep the sources separate. Also report Moderate first
hits, distance-only and route-gated first hits at both radii, step-50
Moderate and Strict, switches in both directions and proposal yield.
Use two-sided 95% Wilson score intervals for each proportion and 95%
percentile intervals for paired differences from 10,000 paired bootstrap
resamples of accepted episodes within each source, PCG64([731905, 2, j])
for source index j, reusing draws across outcomes. These are marginal
Monte Carlo intervals under each conditional design. No pooled score,
acceptance cutoff on policy performance or multiplicity-adjusted tests.

## Fixed sampling design

For j=0,1 sample proposals independently with PCG64([731905, j]). In each
source take the first 1,024 eligible proposals, one +25 window per episode,
or all eligible among the first 100,000 if fewer. Never inspect policy
success to determine inclusion. Signs are equiprobable, continuous draws
uniform and independent before conditioning. Distances are in pixels.

* **Heading (j=0).** Start at (112 + sign U[12,72], U[21,111]). Aim at
  (112, U[42,56]). Scale this heading to maximum absolute component U[2,4]
  pixels per step, divide by five and add independent U[-0.12,0.12]
  command noise on each axis at each of 25 steps. No steering updates.
* **Waypoints (j=1).** Independently draw start and intended end within
  opposite rectangles x in [21,99] and [125,203], y in [21,203].
  Use a random common y in [43,55] for waypoints at the inner x edges.
  Traverse between them in six commands. For each outer leg reserve at
  least one command and the ceiling of its maximum axis distance divided
  by five. Reject if the minima sum to more than 19. Split spare commands
  uniformly over integer allocations to those legs. Use constant actions
  within each leg. Feasibility is conditional on this construction.

The goal is the actual position after command 25 under the bundled
canonical swept-disk geometry. Require clear endpoints, all 25 source
segments valid, a full-clearance crossing, opposite room sides and
initial Euclidean distance at least 16. This common subset excludes
Strict-only starts at distances in [8,16). Preserve all rejection counts.
There is no episode, window or action sampling from the public archive.

## Rules and outcomes

Use the archived goal RGB renderer and red-minus-green argmax with
row-major ties. Each plan sees only the goal frame. No initial or later
observation, demonstration, proposal information or metadata. Keep the
original switch at decoded y <= 110, sweep [22,3,0,0], and door [12,3,r]
with r in {10,0}. No retuning. Simulate all 50 commands for both rules
using the pinned CLEAR-LeWM v0.8 swept motion and route checks.
Moderate requires distance <16. Strict requires distance <8, a valid
route through that step, a crossing with full clearance by that step
and the current center on the goal side. Test simultaneously after
each action. A first hit persists in the first-hit statistic even if
step 50 fails. A synthetic result estimates neither archive performance
nor a leaderboard score.
