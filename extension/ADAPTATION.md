# Matched adaptation

The [original design](ADAPT_PLAN.md), [midpoint design](MIDPOINT_PLAN.md) and [repeat design](REPEAT_PLAN.md) describe earlier experiments. The actual implementation in [adapt.py](adapt.py) uses raw projected mean squared error. These local planning notes record intent. Superseded details in a plan do not override the code or measured results.

Use the following commands in this directory to write tables to a new local output folder.

```sh
python -B training_check.py scratch
python -B repeats_check.py scratch
python -B bridge.py
```

The earlier three matched training draws are averaged within each base layout before the bootstrap. The [mean aligned improvement](results/repeated_effects.csv) of 10.19 percentage points included 9.98 points retained when the display was independent of the actual door. The additional 0.21 points had a 95% interval spanning zero. The separate midpoint result was −1.43 points. See [the fresh comparison](../fits/README.md) for the additional draw and all three minibatch orders. Comparing across these two studies changes both training and evaluation data.

The eight supplied sequences per layout are generated in [doors.py](doors.py). With freely chosen controls on the same layouts, [bridge.py](bridge.py) achieves 484 of 512 at shifts 0 and 52, and 504 of 512 at 13, 26 and 39. A single additional step solves every pair. The information available to this controller is the start, goal and two possible openings. It never observes which opening is real.
