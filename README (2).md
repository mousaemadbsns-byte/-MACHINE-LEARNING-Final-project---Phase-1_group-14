# DS230 · Hotel booking demand

## Continue from R8

Open `Phase1.ipynb` for the team's work through R8. The next section is **R9 — Prepare for unsupervised analysis**. The reported seed-2026 split contains 95,723 development bookings.

To start R9 from the handoff, extract `R8_handoff.zip` into one folder. Load `development_features.csv` with `record_id` as the index. In `feature_sets.json`, use the `clustering` lists to select eligible columns. Save hotel labels separately for descriptive plots. Use the same development sample for the scaled numerical representation and its alternative with a small categorical block. Compare distances for 1,000 fixed pairs and nearest-neighbor overlap for 10 queries. Keep the outcome table and test partition sealed for this comparison.

## Reproduce R1–R8 in Colab

1. Download the [authors’ CSV archive](https://pmc.ncbi.nlm.nih.gov/articles/instance/6297060/bin/mmc2.zip) from the [original paper](https://doi.org/10.1016/j.dib.2018.11.126).
2. Open the combined notebook in Colab. Extract and upload `H1.csv` and `H2.csv` to the notebook’s working directory. Keep their original filenames and row order.
3. Run the notebook from the top through R8. The R2 grouped split uses seed 2026. R8 creates its reusable feature module and writes `phase1_outputs/R8_handoff.zip`.
4. Keep the executed notebook with the figures and explanations. The numbered R4–R8 sections also export supporting tables to `phase1_outputs/`.

### Record the environment

Run this in the Colab runtime used for the successful run and paste its output below before the final submission.

```python
import platform
from importlib.metadata import version

print("Python", platform.python_version())
for package in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn"]:
    print(package, version(package))
```

## Evidence through R8

| Section | Evidence in the notebook |
|---|---|
| R1–R3 | Audit, split IDs, split comparison and exploratory figures F01–F08 |
| R4 | Feature eligibility, task-specific input lists and record-ID alignment |
| R5 | Raw-record checks, imputation comparisons and outlier treatments, F09–F10 |
| R6 | Rare-category coverage, encoding dimensions and memory, actual and unseen room-code traces, F11–F12 |
| R7 | Fitted scaling statistics, distance contributions, neighbor IDs and held-out range check, F13–F14 |
| R8 | Five worked feature calculations, distributions, target associations, redundancy and reduced feature lists, F15–F17 |

For supervised work in R10–R11, join targets by `record_id`, use `development_groups.csv` for duplicate-aware folds and fit learned preprocessing within each training fold. The feature CSV preserves missing values for this purpose. Keep IDs and fold metadata outside the feature matrices.
