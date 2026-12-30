# A one-pixel boundary for map-blind planning

A 25-step plan can work on both maps for all four start–goal pairs at target x = 170. Moving only the target to x = 171 makes that impossible on every pair. Yet **all 308,880 binary outcomes** on the 38,610-plan menu stay the same. A menu can make the map necessary for selection even where unrestricted planning can dispense with it.

## What the bound covers

The controller knows both dot positions, the dynamics and the family of possible doors. It receives no information identifying the actual door within a pair. A common sequence of H commands in [−1,1]² is run without feedback in the two physical environments. A hit requires Euclidean distance strictly below 16 after some action. The two runs may hit at different times. The proof also covers terminal credit, because the attaining policy achieves all its hits at the deadline. Randomization independent of the actual door cannot improve the pair average over the best common sequence.

Use the collision law in [rooms.py](rooms.py). Vertical motion is independent of horizontal position and the wall. Both coordinates move by at most five per command before wall correction and are clipped to [21,203]. A center can cross at post-action height within 15.75 of the door center. Else a proposed x greater than 100 from the left side snaps to 99.5. A proposed x less than 124 from the right snaps to 124.5. The previous position determines the side, and x = 112 belongs to the right.

Use directed horizontal coordinate X = x for rightward travel and X = 224 − x for leftward travel. Write a and D for directed start and goal coordinates. The result below holds for integer dots with 55 ≤ a ≤ 68, 161 ≤ D ≤ 177 and H ≥ 25. A common shift r in {0,26,52} is added to both door heights {49,101} and to the two dot heights, each in [54,60] or [90,96]. The starting height identifies r because these translated bands are disjoint. It gives no information about which of the two doors is active.

## Upper bound for arbitrary continuous commands

Count the first action as step 1. The first possible change to the goal side is bounded below by

* T = ⌈(112 − a)/5⌉ rightward, since reaching 112 suffices.
* T = ⌊(112 − a)/5⌋ + 1 leftward, since x must become strictly less than 112.

Until crossing, a wall correction can only reduce directed progress. Outer clipping cannot increase a forward step past five. Both runs must cross before a hit because D − 16 > 112.

Suppose both cross. Their heights remain identical even if the two horizontal trajectories differ. At the earlier first crossing t ≥ T, y must be in that door's permitted interval. Simultaneous first crossings are impossible. The two intervals are 52 − 2 × 15.75 = 20.5 pixels apart. Reaching the other interval requires at least five additional actions. Through step t + 4, the other run is still on its initial side with X ≤ 100. From there, reaching the goal side takes at least three steps, so the later first crossing occurs at u ≥ t + 7.

At step u the later run has X ≤ 117. One step later it has X ≤ 124.5, allowing the wall to push it forward. At every subsequent step X is at most the larger of 124.5 and the previous X plus five. This also covers recrossings. Consequently at any potential hit through H the later run satisfies

**X ≤ R = 124.5 + 5(H − T − 8).**

Here H ≥ T + 8, so this bound also covers u = H. Whenever D − R ≥ 16, at most one door can yield a hit. This necessity holds for every ordering of crossings and for different hit times.

## A common sequence that attains the bound

[continuous.py](continuous.py) uses just the two dots and the horizon. Values below are pixel increments. Divide by five for physical commands and reverse the horizontal sign for leftward travel. Use vertical waypoints 64.5 + r and 85.5 + r. Call the one farther from the goal height A and the other B. At each action move up to five vertically toward the current waypoint.

| Steps, inclusive | Directed horizontal increment | Vertical waypoint |
|---|---:|---|
| 1 to T | 5 | A |
| T + 1 to T + 4 | 0 | B |
| T + 5 to T + 7 | 5 | B |
| T + 8 | 5 | One pixel from B toward A |
| T + 9 through H | Up to 5, stopping the later run at D − 9 | Goal height |

The schedule is computed in advance. No collision signal is needed. A is reached by step 7, before or at the earliest step at which the wall can block entry. At step T one run crosses and the other is at X = 99.5. At T + 1 the first leaves its opening and snaps to 124.5. The second reaches B at T + 5 and crosses at T + 7. At T + 8 it leaves the opening and snaps to 124.5 while the first has reached 144.5. There are at least five more actions, enough to reach the exact goal height. Neither outer boundary intervenes.

The final directed coordinates are L = min(D − 9, R) and L + 20. Since T ≤ 12 and H ≥ 25, R ≥ 149.5. With D ≤ 177 the first run ends between D − 7.5 and D + 11, always a hit. The later run hits exactly when D − R < 16. Thus **the sharp number of hits per pair is 1 + 𝟙{D − R < 16}** for both scoring rules. These results use the simulator's wall correction, including the forward snap after crossing.

## Results on the controlled panels

| Panel | Cases | 25 actions | 26 | 27 | 28 |
|---|---:|---:|---:|---:|---:|
| Original and translated | 1,024 | 968 | 1,024 | 1,024 | 1,024 |
| Midpoint | 512 | 504 | 512 | 512 | 512 |
| Ordered seven-plan layouts | 1,024 | 840 | 984 | 1,016 | 1,024 |
| Balanced permutations, D = 170 | 8 | 8 | 8 | 8 | 8 |
| Same, D = 171 | 8 | 4 | 8 | 8 | 8 |
| Same, D = 172 | 8 | 4 | 8 | 8 | 8 |

Counts give exact best map-blind scores with freely chosen commands. They are post-hoc measurements on these controlled layouts. For the last three rows a = 60, T = 11 and R = 154.5 at 25 actions. The strict 16-pixel test distinguishes D = 170 from 171. The corresponding finite menu caps map-blind success at 4/8 in all three rows. [temporal_x.py](temporal_x.py) verifies identical any-hit and terminal labels for each of 38,610 plans in all eight cells, at all three targets. The counts of winners in door, start, goal order are 8,820, 65, 65, 1, 1, 65, 65 and 8,820. This equality concerns binary success. Distances and rendered goals can change.

## Independent replay

From the extension directory use Python with NumPy and assertions enabled. No weights, fitting or network access are needed.

~~~sh
python -B continuous.py
python -B temporal_x.py
~~~

The first check reads only dot coordinates, shifts and doors from controls/doors/rooms_doors.npz, adapted/midpoint.npz and ordering/ordered.npz. It generates both door trajectories for each common sequence and requires exact agreement between the float32 simulator and a separate integer recurrence in quarter pixels at every step. It checks each crossing time, the positions after the two snaps, endpoint coordinates, and exact integer squared distances for both criteria. The temporal fixtures are constructed directly. The second check uses temporal.make() and independently replays all menu entries in float32 and exact twentieths of a pixel, comparing all stepwise success indicators. Use --extension DIR to point to a separate extension tree, --ordered FILE for a separate ordered bank, or --temporal-dir DIR for a separate temporal.py.
