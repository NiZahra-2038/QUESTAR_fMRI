# QUESTAR-fMRI experiments and saved models

This directory accompanies the Python implementations in the parent directory. It contains 76 source notebooks for Emo-Film, Friday Night Lights, and related methods, plus saved model artifacts from 19 experiment directories. Original Drive files were left intact. Notebook outputs and runtime metadata were cleared. Some historical filenames still say “executed” or “All Cell Outputs”.

## Verify and restore

From this directory, run the following with Python 3.9 or newer. The first command checks every archive member against its SHA-256 manifest without deserializing any model. The second also extracts the artifacts into a **new** directory. Choose an unused destination outside the repository.

```sh
python verify.py
python verify.py --restore /path/to/new/QRS_fMRI_Colab_Results
```

Each ZIP is independent. The verifier restores experiment names and relative paths, including models and fitted utility records. It refuses an existing destination. For a single experiment, extract its ZIP files into the same experiment directory and check sha256.txt there.

| Artifact | File count |
| --- | ---: |
| PyTorch checkpoint exports, including controls, comparators and fallback states | 2,832 |
| Ridge parameter files | 63 |
| Calibration records | 189 |
| Fitted utility records | 60 |

Counts refer to saved paths. Some runs reuse weights. In the v21.2.1 checkpoint export, both LessonLearned seeds and Sintel seed 1930 selected the time-only fallback.

## Final recognition and framework validation

1. [Matched retraining](notebooks/v23/QUESTAR_EmoFilm_v23_7_2_Matched_Retraining_Phase_A.ipynb) produces the models and fitted utility records.
2. [Final recognition validation](notebooks/v23/QUESTAR_EmoFilm_v23_8_Final_Recognition_Validation.ipynb) records the [frozen selection](v23_8_final_recognition_validation/reports/recognition_freeze.json). The verifier checks the freeze against the original summary, then compares 60 outer checkpoints and 20 utility records against their original hashes.
3. [End-to-end validation](notebooks/v25/QUESTAR_EmoFilm_v25_0_End_to_End_Framework_Validation.ipynb) uses that selection. The reports retain their original Colab paths. They are historical results and have not been regenerated during migration.

The archive covers implementations and model files. Replaying the experiments requires the original datasets, preprocessing outputs, fit records and other run-specific inputs. Review Colab mount paths and output locations before executing historical notebooks. No raw imaging data or evaluation inputs are included.

## Scope

NeuroEmo implementations and checkpoints are excluded. Eleven mixed or dependent notebooks were omitted, along with one duplicate source. In earlier security and timing notebooks, unrelated dataset paths and status entries were removed. Literature citations may still mention the dataset.
