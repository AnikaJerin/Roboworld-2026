# SpatialForge — RoboWorld 2026 WorldNav

**Rank: 24 / 122 participants (top 19.7%).** The best documented leaderboard result is **55.342852**, submission `1074427` (V116). Rank and score are reported from the participant's leaderboard record; they are not independently verified here.

This project explores open-loop, language-conditioned navigation for [RoboWorld Track 1](https://roboworld2026.github.io/track1.html). Given an initial image and a navigation instruction, the task is to predict continuous forward, lateral and yaw actions. The V116 submission contains 15,303 episode predictions.

## Results and baseline comparison

| Submission | Leaderboard score | Evidence |
| --- | ---: | --- |
| V63 full decoder | 54.328217 | Participant submission 1072850 |
| V70 heading | 54.413333 | Participant submission 1072953 |
| V90 posterior | 54.837690 | Participant submission 1074029 |
| V93 cumulative | 55.145586 | Participant submission 1074088 |
| **V116 cumulative** | **55.342852** | Participant submission 1074427 |

V116 improved on the earlier V63 submission by **1.014635 points**, and on V93 by **0.197266 points**. These are measured leaderboard differences between our submissions, not a comparison with an official baseline.

The organizers' [reference baselines](https://roboworld2026.github.io/track1.html) report success rate (SR), absolute trajectory error (ATE), and relative pose error (RPE): LCVN-Uni reports **0.36 / 0.65 / 0.22**, and LCVN-WM + LCVN-AC reports **0.34 / 0.76 / 0.26**, respectively. The published table does not provide the same composite leaderboard score or our corresponding component metrics, so an improvement over the official baseline cannot be established from those figures.

## Method

The system combines complete-route prediction with separate walking and vehicle refinements. A six-mode route model predicts candidate full trajectories and action counts from precomputed visual, language, and route features; its selected route is decoded into local actions. Successive vehicle refinements use a learned counterfactual route selector and an image-derived metric-depth model to adjust route geometry. Candidate changes were compared against retained predictions using organizer-style route scoring and grouped validation.

The V116 export retains the preceding walking predictions: the separately trained DINOv2/MiniLM walking experiment did not pass the public validation gate. Vehicle changes are layered on the retained V104 submission. The export is in [tools/export_v116_cumulative.py](tools/export_v116_cumulative.py); the route model is in [tools/probe_v58_multimodal_routes.py](tools/probe_v58_multimodal_routes.py). These research scripts depend on downloaded data, model weights, and intermediate artifacts that are not included; this repository records the method and experiments rather than offering one-command reproduction.

## Validation experiments

These are sequential public-validation comparisons, not independent leaderboard ablations. Audit data was reused during development, so estimates may be optimistic and do not reliably add up to private leaderboard gains.

| Comparison | Public vehicle score | Change | Decision |
| --- | ---: | ---: | --- |
| V104 → vehicle action critic | 69.3171 → 69.7213 | +0.4042 | Retained |
| V109 → depth-based bend refinement | 69.7213 → 69.9284 | +0.2071 | Retained |
| V109 → depth-based extent refinement | 69.7213 → 69.6120 | −0.1093 | Rejected |
| Separate trained walking model | — | No confirmed public gain | Rejected from V116 |

See [vehicle critic results](reports/v109_vehicle_action_critic.json), [depth refinement results](reports/v110_depth_vehicle.json), [walking experiment](reports/v115_mps_grounding.json), and [V116 integrity check](reports/v116_independent_check.json). An earlier V116 report contains a reweighted public estimate of +0.4113; the actual V93-to-V116 leaderboard change was **+0.197266**.

## Repository contents

- `tools/`: representative route-model and V116 export scripts.
- `reports/`: selected experiment results and validation records.
- `vendor/worldnav_metrics.py`: upstream metric implementation; see the official toolkit for current code and licensing.

Datasets, cached embeddings, pretrained weights, environments, and generated submissions are excluded from Git. Consult the [official toolkit](https://github.com/roboworld2026/track1) for data and evaluation instructions, and check its license and competition rules before redistributing data or predictions.
