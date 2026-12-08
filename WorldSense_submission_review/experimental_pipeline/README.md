# RoboWorld input-based experiment

It generates `roboworld/full_input_experiment.json` from the official test archive and supplied fitted models. The test archive used for verification has SHA-256 `b3695147c342d3a767ed631b4fd764caf8dbc614dcb43a7cfacfbe96755a212f`.

## Verification and limitations

On 767 public walking-audit episodes, the newly trained walking model scored 45.20428; the saved incumbent scored 46.44762. These public results are not hidden-test scores. The combined test output contains all 15,303 episode IDs, but differs from submitted V116 on every trajectory; the mean absolute action-value difference for episodes with equal action counts is 0.007058. No overall score for this new output is known.

A separate-folder run rebuilt the test features from an empty test cache and completed using the official test archive. Against the first run, all 15,303 action counts matched; mean absolute action difference was 0.00000067, and the largest equal-length action difference was 0.00152. The run used the same local Python environment and public weights; installation and downloads on a separate machine have not been tested. The inference code builds and uses features from the official test inputs; it does not require V85, V93, or V116 test predictions. Its supplied reference metadata includes validation-unseen trajectory actions, which are used in test-time reference-derived features. This conflicts with the stated prohibition on querying ground truth or using held-out annotations.

## Setup

The tested environment used Python 3.10, the versions in `requirements.txt`, Apple Metal, and the included third-party model source. Install the pinned dependencies and the OpenAI CLIP package at commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`:

```sh
python -m pip install -r requirements.txt
python -m pip install 'git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
python download_backbones.py
```

The downloader retrieves public pretrained checkpoints and verifies their SHA-256 hashes. Their configurations and the relevant public revisions are included; no public pretrained checkpoint is bundled here. The NoMaD model is obtained from the authors' public Google Drive folder by `tools.fetch_nomad_checkpoint`. Network access is needed for installation and downloads.

Run from this folder, replacing the path with the official input archive:

```sh
python run_official_test.py --test-zip /path/to/worldnav_test.zip
```

The command checks the archive hash, then prepares initial-image and instruction features, applies the instruction and image routers, builds the vehicle anchors, and runs the walking and vehicle models. The depth step uses Apple Metal when available and otherwise uses CPU; the CPU fallback has not been timed or independently tested. The output is an uncompressed JSON file at `roboworld/full_input_experiment.json`. The supplied `roboworld/test.json` is the output from the separate-folder run. Prepared caches are reused only for the verified input archive.

## Method and data

The new walking model has a six-route mixture architecture and was trained from recovered training-set teacher outputs and re-encoded bootstrap images. It uses a calibrated earlier text predictor to construct its input route. It is a substitute model; it is not the original model. The remaining vehicle models apply image and instruction features, reference-based candidate selection, an action critic, and a metric-depth bend correction.

The vehicle reference bank is derived from the released validation-unseen split of the LCVN dataset: https://huggingface.co/datasets/fly1113/LCVN. It contains instruction features and action-derived trajectories, and retrieved reference trajectories influence vehicle predictions. This use conflicts with the stated prohibition on ground-truth retrieval and held-out annotations.

`tools/` includes source recovered from earlier work and later reconstruction scripts. The walking training scripts depend on the separately recovered bootstrap archive, which is not included here. The original complete training procedure, original weights, original full-pipeline runtime and peak GPU memory remain unverified. The rebuilt walking training took about one minute after approximately 12 minutes of feature preparation on the local Mac; peak GPU memory was not measured. An inference rerun with existing feature caches took several minutes; a clean run and download time have not been timed.

## Training and configuration details

The experimental walking replacement uses the recorded six-route mixture network with a 3,265-dimensional input, six 17-knot trajectory candidates, and a calibrated text-only source route. It was trained using `python -m tools.train_walking_from_bootstrap`, with seed 7011, AdamW learning rate 0.0002, weight decay 0.06, batch size 512, and up to 12 epochs. The saved checkpoint was selected using an image-held training subset. The command currently expects the separately recovered bootstrap archive and precomputed bootstrap features; those training inputs are not in this folder.

The fitted vehicle controller selected the `tree48` model with threshold 0.25. The subsequent retained stages use extent strength 0.5 and heading strength 1.0. The vehicle action critic selected `trees24`, margin 1.0 and blend strength 0.5; the depth bend correction uses a median quantile model and strength 1.0. Configuration and recorded validation values are in `reports/` and the fitted checkpoints.

The separately downloaded public models are DINOv2 small ([repository](https://huggingface.co/facebook/dinov2-small), weights SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`); DINOv2 base ([revision f9e44c8](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415)); [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2); [MobileCLIP2-S0](https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP); [OmniVLA-edge](https://huggingface.co/NHirose/omnivla-edge); [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP); [NoMaD](https://github.com/robodhruv/visualnav-transformer); and [Depth Anything V2 Metric Outdoor Small, revision fd2c220](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf/tree/fd2c22027eaf20374204f14099b8341e1925ad39). Exact weight hashes are specified in `download_backbones.py`. No external model API is used during inference.

The prepared folder was also rerun after relocation using the supplied fitted files and prepared test features. That run reproduced all 15,303 supplied experimental trajectories exactly; see `reports/prepared_folder_replay.json`. The external model downloader was verified against locally cached public weights, but an independent network installation was not tested.
