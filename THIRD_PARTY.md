# Data and software provenance

* [TwoRoom data](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4) by quentinll is marked MIT on the dataset card. This repository contains compact numeric derivatives for replay. The original pixel archive and trained weights are omitted. See [acquisition and hashes](extension/ROOMS.md).
* [LeWorldModel](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) supplies the evaluation configuration and model definitions. The [checkpoint manifest](extension/checkpoints.py) specifies source URLs and hashes for the release and [NGC retraining](https://huggingface.co/Zunzhi/ngc-checkpoints). Optional downloads are separate from offline verification.
* [Stable Worldmodel](https://github.com/galilai-group/stable-worldmodel/tree/21446f1ede6d5284e981bd7b47f432b994e6d812) supplies the simulator reference. The MIT notice for the adapted PushT code is included in [push.py](extension/push.py).
* [CLEAR-LeWM v0.8.0](https://github.com/DavidSunok/CLEAR-LeWM/tree/e8292bb0eb796f52220c061c2568ec1984a48011) supplies the corrected physics, success semantics and public lists. Its [MIT license](extension/clear/LICENSE) accompanies the [geometry code](extension/clear/topology.py).
* The [ICLR 2027 author kit](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip) supplies the style, bibliography style, supporting TeX packages and math commands in [paper](paper/). The original notices remain in these files. Archive SHA-256 is `0d940dfa9398ae99a18f24a85a8a683f367204b6af6d17d2899e60a67102529e`.

Third-party materials retain their respective terms. The paper cites the primary research in [references.bib](paper/references.bib).
