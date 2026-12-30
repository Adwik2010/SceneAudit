# SceneAudit

**[Read the paper](paper/main.pdf)** · [Editable LaTeX](paper/main.tex) · [Evidence and commands](REPRODUCIBILITY.md) · [Sources](THIRD_PARTY.md)

Can a world-model evaluation require the starting image? In TwoRoom, two agents beginning 149.6 pixels apart can issue the same commands, meet in a corner and reach nearly identical goals. Wall contact removes uncertainty about position.

| Test | Outcome | What it tells us |
|---|---|---|
| One draw per original confirmation episode | Goal only reached 1,967/1,990 by step 50 and 1,717/1,990 at step 50 | Visiting a target and staying there give different conclusions. |
| Fresh generated episodes under CLEAR Strict | With the revised return distance, 931/1,024 on Heading and 890/1,024 on Waypoints | A rule chosen after public inspection transfers to these two conditional populations. |
| Same 512 model test cases with the door hidden | Best shared supplied plan 256/512. Free commands achieved 484/512. | Restricting proposals can create an apparent need to see the map. |
| Two designed starts, 50 actions | Best success falls from 100% to 50% when the first state observation moves from step 21 to 22 | The deadline for information can be established exactly. |
| New training comparison on four held-out heights | Varied training lost 106 of 1,024 hits relative to fixed training, net | An earlier improvement did not generalize. |

These are local simulation experiments. They establish what information can suffice in this environment. They do not identify the strategy used by the released neural planner during its own search.

## Try a policy

Use Python 3.11 or later and NumPy 2 with assertions enabled. Run from the repository root. The examples require no network, original archive, model weights or GPU.

```sh
python -B extension/challenge.py witness
python -B extension/challenge.py blind-wall
python -B extension/challenge.py menu
python -B run_checks.py
python -B run_checks.py --full
```

The first two commands run an informed policy and a policy that ignores the door. Expect matched success of 1.0 and 0.5. The third asks the informed rule to choose from eight supplied plans. Download the project and open [Boundary.html](extension/Boundary.html) locally to move the target by a pixel and replay each trajectory.

For a custom policy, run the following in `extension/`. A free policy receives two uint8 RGB images and returns 25 pairs of raw commands in [−1,1]. A menu policy additionally receives a shuffled candidate array and returns an integer index. The same shuffled array is shown in all eight cases of a layout.

```python
import challenge

def policy(start_rgb, goal_rgb):
    return challenge.fixed_wall(start_rgb, goal_rgb)

report = challenge.evaluate(policy, interface="free", layouts=64)
print(report["any_hit"])
```

Read `matched` alongside `terminal` and look at each factor separately. `swapped` replays commands chosen for the other level. `independent` averages the matched and swapped outcomes. `alignment` is matched minus independent. The omission ceiling applies to balanced pairs with no side channels, under the specified dynamics and deadline. Use fresh layouts and presentation randomness for new evaluation. The bound holds in expectation for randomized controllers. A single run with independent random choices can exceed it by chance. Couple the random tape within each pair for the deterministic comparison or quantify sampling variation across repeated evaluations. This interface runs trusted, stateless code.

## Status

AI agents designed and conducted the study, implemented the experiments, checked results and wrote the manuscript. The question and revision request came from a human. This public research record has no conference submission, independent human verification or claim of primary human authorship. The [UniWorld call](https://uniworld-ai.github.io/) requires primarily human-authored manuscripts. The full AI use statement is on page 8.
