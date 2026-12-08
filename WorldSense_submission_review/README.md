# WorldSense — WorldNav

Team: WorldSense  
CodaBench username: syeda_anika_jerin  
Submission ID: 1074427  
Recorded leaderboard score: 55.342852

The original submitted predictions are in `submitted_predictions/test.json`. The runnable pipeline described below is in `experimental_pipeline/`; its output differs from the submitted predictions. The exact competition-time weights and full training workflow have not been verified.

## Method and architecture

The pipeline extracts visual and language features from the initial RGB image and instruction for each episode, then applies separate walking and vehicle prediction stages. The walking model uses a 3,265-dimensional feature vector, a text-derived source route and a six-mode mixture network that predicts complete trajectories with 17 knots each. The vehicle stages combine image and instruction features with a reference bank, select and adjust candidate routes, and apply a route critic and depth-based bend correction. Trajectories are decoded into bounded relative actions.

The fitted pipeline weights are in `experimental_pipeline/checkpoints/`. Supporting models and reference metadata are in `experimental_pipeline/assets/runtime_seed/cache/`. Public pretrained backbones are obtained separately using `download_backbones.py`. No external model API is called at inference.

## Data and retrieval

Training and validation data come from the [LCVN dataset](https://huggingface.co/datasets/fly1113/LCVN). Walking training used recovered training-set teacher outputs and initial images from a bootstrap archive, with 82,047 training instructions and 4,287 held-out training instructions for checkpoint selection. Public walking validation was used for evaluation. The official test ZIP provides an initial image and instruction per episode.

The vehicle reference bank was built from the released validation-unseen split. It contains instruction and image features and action-derived trajectories. For a test instruction and image, the system scores reference similarity; retrieved reference actions and trajectory-derived features influence candidate selection and resulting vehicle predictions. **The supplied inference pipeline uses validation-unseen ground-truth actions at test time; this conflicts with the organizers' stated prohibition on querying ground truth or using held-out annotations.**

## Environment and setup

The documented local environment used Python 3.10.11, PyTorch 2.14.1 and Apple Metal. CUDA was not used in that local run. A Colab environment reported on 8 December 2026 used Python 3.13.16, PyTorch 2.14.1+cu130, CUDA runtime 13.0, NVIDIA driver 580.82.07 and a Tesla T4 with 15,360 MiB total GPU memory. This snapshot does not establish the environment of an earlier run or its peak training memory. The T4 Colab notebook installed `transformers==4.57.6` and `peft==0.17.1`; that walking experiment was not included in the submitted output.

From `experimental_pipeline/`:

```sh
python -m pip install -r requirements.txt
python -m pip install 'git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
python download_backbones.py
```

The downloader checks public model hashes. The tested versions of other dependencies are listed in `experimental_pipeline/requirements.txt`.

## Training

From `experimental_pipeline/`, the recorded walking training command is:

```sh
python -m tools.train_walking_from_bootstrap
```

Its configuration uses seed 7011, AdamW learning rate 0.0002, weight decay 0.06, batch size 512 and up to 12 epochs. The required records, precomputed 3,265-dimensional features and teacher outputs are included in `training_data/`, together with the source-route model in `assets/runtime_seed/cache/`. Paths are relative to the pipeline directory. The command saves a new checkpoint to `training_runs/walking_model.pt` and does not overwrite the supplied inference weights. These inputs reproduce this walking training procedure; they do not include the complete original submission-time training workflow or instructions to rebuild every feature from raw images. Vehicle model settings include a `tree48` controller with threshold 0.25, extent strength 0.5, heading strength 1.0, a `trees24` critic with margin 1.0 and blend strength 0.5, and depth-bend strength 1.0.

A full 12-epoch run using the included features completed in approximately 75 seconds on the local Mac. Its selected model parameters exactly matched the supplied walking checkpoint in that environment. Earlier feature preparation took approximately 12 minutes. Peak GPU memory was not measured. An inference rerun using prepared feature caches took several minutes; clean-run time was not measured.

## Inference

From `experimental_pipeline/`, provide the official test archive:

```sh
python run_official_test.py --test-zip /path/to/worldnav_test.zip
```

The script verifies the archive SHA-256 and writes `roboworld/full_input_experiment.json`. Its recorded test archive SHA-256 is `b3695147c342d3a767ed631b4fd764caf8dbc614dcb43a7cfacfbe96755a212f`. The file `roboworld/test.json` is the output of the documented run. To create the requested name without changing its contents:

```sh
cp roboworld/full_input_experiment.json test.json
```

The pipeline was run locally from the official inputs and also replayed with prepared features. On comparison with `submitted_predictions/test.json`, all 15,303 episode IDs match but all trajectories differ. For 9,070 episodes with matching action counts, the mean absolute action-value difference was 0.007058. These comparisons do not establish a leaderboard score.

## Public pretrained models

- [DINOv2 small](https://huggingface.co/facebook/dinov2-small) and [DINOv2 base, revision f9e44c8](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415)
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [MobileCLIP2-S0](https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP)
- [OmniVLA Edge](https://huggingface.co/NHirose/omnivla-edge)
- [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP), code commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`
- [NoMaD / visualnav-transformer](https://github.com/robodhruv/visualnav-transformer)
- [Depth Anything V2 Metric Outdoor Small, revision fd2c220](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf/tree/fd2c22027eaf20374204f14099b8341e1925ad39)

The exact pretrained weight hashes and download locations are in `experimental_pipeline/download_backbones.py`. Third-party documentation and license files are retained in their respective directories.
