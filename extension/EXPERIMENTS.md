# Environments

The offline suite used Python 3.15.0 with NumPy 2.6.0 on CPU. Install `requirements.txt` from the project root for an offline replay once NumPy is available. For numerical consistency keep NumPy assertions active and set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. The top-level runner sets these variables itself.

## Additional runs

* [TwoRoom source recovery](ROOMS.md) uses Python 3.12, NumPy 2.4.2, h5py 3.16.0, zstandard 0.26.0 and blosc 1.11.4. Figure generation adds ReportLab 5.2.0. Raw downloads are optional and several gigabytes in size.
* The model environment used Python 3.12, NumPy 2.4.2, CPU Torch 2.16.0, transformers 4.57.3, pygame 2.6.1 and pymunk 7.1.0. For a model run, place the pinned files from [checkpoints.py](checkpoints.py) in a separate local weights directory. The command `python -B checkpoints.py weights` from this directory downloads all listed inputs. Only rooms.pt, module.py and jepa.py are needed for [fresh adaptation](../fits/README.md). Model runs load upstream definitions. Review them before use.
* The eight-plan test uses a single initial image, a goal image, standardized commands, five blocks of five steps and a predicted endpoint embedding. Scores are squared distances to the target embedding. The first minimum wins. The stored history-one cost arrays have a third, gray initial condition. [controls_check.py](controls_check.py) evaluates the first two real starts and separately checks ranking by encoded simulator endpoints.
* Optional contact-tree training uses scikit-learn. Run `python -B frames.py` then `python -B run.py fit` from [pixels](pixels/) in a working copy. The saved trees suffice for offline evaluation. The local classifier receives seven rows of brightness near the proposed height. The absolute classifier receives the height and opening center. Both receive side-relative horizontal distance. Door heights used in the tight test are withheld.
* The limited PushT appendix result is an auxiliary aggregate only. [push.py](push.py) provides the headless physics adapter imported by the shared model code. The full PushT evaluation materials and original datasets are outside this release.

Only the generated transfer studies have a local hash lock recorded before their draws. The [new fit plan](../fits/PLAN.md) describes when it was written and which data were already exposed. No external preregistration is claimed.
