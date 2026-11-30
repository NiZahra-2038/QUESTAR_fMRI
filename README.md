# QUESTAR-fMRI

Research code for continuous film-consensus emotion-intensity prediction on Emo-FilM and a separate local authenticated-transfer experiment.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| 01-checkpoint-export | Train and export the fold–seed recognition predictors, including time-only fallbacks |
| 02-bold-plus-time-ridge | Evaluate the linear BOLD-plus-time comparator |
| 03-reserved-film-evaluation | Evaluate frozen predictors on the three reserved films |
| 04-reserved-five-comparators | Compare task-adapted neural encoders on the reserved films |
| 05-component-ablation | Evaluate individual recognition-model components on development folds |
| 06-timing-sensitivity | Replay frozen predictions and evaluate one-volume BOLD shifts |
| 07-local-security-diagnostics | Run local loopback diagnostics with synthetic payloads |

## Setup and reproduction

The notebooks were developed for Google Colab. Open each notebook and review its setup and path configuration before executing it. Access to the Emo-FilM release, released MNI-space preprocessed BOLD, film event files, consensus annotations, and the project-specific upstream caches referenced in the notebooks is required for the recognition workflow. The reserved-film evaluation uses the saved checkpoint exports, and the timing notebook additionally uses the saved reserved-film predictions. Run notebook 07 independently with its synthetic default.

This source bundle contains no datasets, model checkpoints, cached features, saved predictions, or notebook cell outputs. Dataset access and terms are maintained by the [Emo-FilM release authors](https://doi.org/10.1038/s41597-025-04803-5).

The manuscript uses provisional film-time alignment. The BOLD-change gate is a signal-change proxy. The security notebook evaluates local synthetic transfers.

## Release status

Prepared for repository staging. Dependency versions and any upstream caches needed for a cold-start reproduction should be documented before a public archival release. License pending author selection.
