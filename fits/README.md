# Does displaying the right opening help after adaptation?

[Plan written before scoring](PLAN.md) • [Original study](../extension/ADAPTATION.md) • [Effects](results/effects.csv) • [Counts](results/counts.csv) • [Probes](results/probes.csv)

## The primary fit lost ground on unseen heights

The earlier gain on training heights did not carry over to these four held-out heights. With true openings displayed, varying the training wall lost 124 cases and gained 18 relative to fixed training. The net loss of 106 hits splits into 71.5 fewer expected hits with a random wall and 34.5 fewer from the additional value of displaying the correct wall. The frozen checkpoint scored 323 with true openings, 290.5 with random openings and 258 with swapped openings.

| Order 6444, 1,024 cases | Fixed hits | Varied hits | Varied − fixed, percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Correct wall M | 371 | 265 | −10.35 | [−12.30, −8.40] |
| Random wall L | 338.5 | 267 | −6.98 | [−8.15, −5.71] |
| Swapped wall W | 306 | 269 | −3.61 | [−4.59, −2.64] |
| **Primary contrast M − L** | **32.5** | **−2** | **−3.37** | **[−4.35, −2.44]** |

The primary gap arose mostly at +39 pixels. There the fixed arm gained 32.5 expected hits from correct alignment and the varied arm gained 0.5. At +13 the corresponding changes were 0 and −2.5. In particular, the fixed arm reached 50% at +13 by succeeding at every upper opening and failing at every lower one. Swapping the wall never changed its choice at this translation. The varied arm's own pooled alignment effect was −0.20 points [−0.63, +0.29], so the negative contrast largely reflects a benefit to the fixed arm.

| Physical opening | Translation | Frozen | Fixed | Varied |
|---|---:|---:|---:|---:|
| 62 | +13 | 256 | 256 | 214 |
| 114 | +13 | 0 | 0 | 8 |
| 88 | +39 | 32 | 49 | 4 |
| 140 | +39 | 35 | 66 | 39 |

Each entry counts aligned successes out of 256. These different heights and layouts make the comparison with earlier studies descriptive. We cannot separate a height effect from changes in the training draw or test layouts.

## Two additional minibatch orders

We reran both fits twice from the original weights. All three pairs share **one new training sample and one test bank**. Only the order of minibatches changed. Each row below reports varied minus fixed in percentage points, with its conditional 95% layout interval. The losses persisted, with larger magnitudes in the two additional orders.

| Order | Correct wall | Random wall | Swapped wall | Correct minus random |
|---|---:|---:|---:|---:|
| 6445 | −12.11 [−13.77, −10.45] | −8.06 [−9.03, −7.03] | −4.00 [−5.08, −2.93] | −4.05 [−5.03, −3.08] |
| 6446 | −15.43 [−16.80, −14.16] | −11.04 [−11.67, −10.35] | −6.64 [−7.91, −5.37] | −4.39 [−5.57, −3.27] |

Any-hit and final-step success agree on all 8,192 case–plan pairs. No adapted choice tied for minimum cost. At order 6446 the varied arm scored 227 under every wall condition. It nevertheless changed its choice 24 times on swapping the wall, gaining one hit and losing one. An aggregate zero can hide individual responses.

## Grouped readout of the opening

The frozen LeWM embedding allowed a nearest-centroid probe to identify the opening on 257/304 distinct images at +13 (84.5%) and 263/304 at +39 (86.5%). Each fold held out the entire set of even or odd horizontal coordinates. No repeated RGB image crossed folds. This result shows that a supervised reader can extract a signal even where the aligned planner fails. The adapted models share these frozen features.

On the earlier layouts the same grouped procedure yielded 286/294 and 261/294 for LeWM at shifts 0 and +52. The second checkpoint yielded 251/294 and 223/294. The original display-weighted estimates used a different weighting of duplicates during training. The [new probe table](results/probes.csv) reports both distinct-image counts and accuracy reweighted by display frequency after grouping.

## What changed

The initial studies used shifts of 0 and 52 pixels and subsequently tested the midpoint, +26. We drew 64 layouts with seed 200524, using both +13 and +39 for each layout. The resulting doors at 62, 114, 88 and 140 are absent from both adaptation arms. Within each translation, two openings, two start dots and two goal dots give eight equally weighted cases. Every case offers the same eight candidate plans as its translated counterparts. This tests interpolation in a familiar route family. Relative to the training distribution, door height, dot positions and their interactions can all change.

In the new bank, 792 of 1,024 cases have one winning plan and 232 have two. The analytic RGB route succeeds in 1,024 cases. The displacement rule succeeds in 512. These checks establish what the menu permits. Neither control participates in optimization.

The adapted models start from the same public TwoRoom checkpoint. Both see the same 512 initial dots and attempted trajectories from seed 748116. The fixed arm sees one opening at 49 and the varied arm sees 49, 101 and 153 in counts 128, 256 and 128. The visible walls and resulting states can differ at matched commands. Each model learns from 2,560 one-block transitions, with 5 commands per block. The RGB encoder and input projection stay frozen. The action encoder, six-block predictor and prediction projection receive 320 AdamW updates at learning rate 0.00003, gradient norm clip 1, batch size 64. Dropout stays off and BatchNorm statistics stay fixed. We use the original raw projected mean squared error and all eight epochs. At inference the model rolls its own forecasts forward five times with history one. It selects the first plan minimizing squared distance to the goal embedding.

## How to read the comparison

For the same physical row we supply both true images (M), or both images at the opposite opening (W). The swapped choice comes from the other opening row after verifying equal dots, menu and translation. The environment used for scoring stays fixed. A fair coin selecting either opening for both images gives L = (M + W) / 2 in expectation. This withholds the actual opening conditional on layout and translation. Position and translation cues remain available. L is a feasible policy under that restriction and has a 50% ceiling over the balanced opening pairs. Each row has a winning plan. For each of the three omitted factors, no plan wins on both values of that factor when the others are fixed.

The difference between the varied and fixed arms on M equals the sum of their differences on L and on M − L. The latter term measures the *additional* sensitivity to correct alignment. It is half the difference between their aligned and swapped effects. It can be negative even when displaying the true opening helps one or both models. These are net differences and cannot assign individual hits to information pathways.

We resample 64 whole layouts 40,000 times with seed 6444. Both translations, all cells, arms and view conditions move together. The unadjusted percentile intervals condition on the fitted models, route generator and height choices. They omit training-sample, checkpoint and optimizer variation. The plan followed prior results and carries only local provenance.

## Reproduce

Keep `fits` and `extension` side by side. Use Python with NumPy for saved-output checks. From this directory run

```sh
python -B replay.py replay-results
```

The replay checks all training paths against the simulator and re-simulates every test plan, including terminal outcomes, solvability, omission ceilings and the analytic RGB selector. It also recomputes image hashes for the grouped probes. It trusts saved model costs and features. Full regeneration requires the [model environment](../extension/EXPERIMENTS.md), the pinned `rooms.pt`, `module.py` and `jepa.py` from [checkpoints.py](../extension/checkpoints.py) and clean scratch directories. With local inputs in `weights`, run

```sh
python -B fresh.py weights scratch new-data
python -B fresh.py weights scratch new-data --seed 6445
python -B fresh.py weights scratch new-data --seed 6446
python -B replay.py new-results --data new-data
```

The training code runs on CPU with three compute threads. Floating-point choices may vary with hardware and libraries. We include no checkpoints. The archive stores simulated paths and attempted commands in `data/paths.npz`, the full test bank with embeddings and original costs in `data/test.npz`, and all minibatch losses and fitted costs in `data/fit*.npz`. Costs have axes of row, start, goal and plan. The 256 rows consist of four consecutive rows per base layout, with two openings in each translation.

### Table guide

* [counts.csv](results/counts.csv) records the displayed-wall outcomes in counts. `changed` counts plan changes on swapping the wall. `swap_gains` and `swap_losses` compare swapped outcomes against aligned outcomes. Fractional values in `random` and `alignment` are exact expectations. An opening-specific row alone has no 50% ceiling.
* [effects.csv](results/effects.csv) gives percentages and paired differences in percentage points. `closest` means any post-step hit, `terminal` means the final step only. Both use a strict 16-pixel radius. The primary comparison uses `closest`, translation `all`, measure `alignment`. Positive and negative cells indicate signs and can have different magnitudes.
* [layouts.csv](results/layouts.csv) gives varied minus fixed in proportions, by cluster, and [training.csv](results/training.csv) gives epoch means. The `all` rows aggregate the translations and must not be counted as additional layouts.
* [probes.csv](results/probes.csv) gives two-fold nearest-centroid accuracies. Each distinct image receives equal weight in the fitted centroids. We average frozen embeddings of identical pixels, train on even x and test on odd x, then reverse. Weights by number of displays affect only the final display-weighted accuracy. Results concern supervised decoding within a translation.
