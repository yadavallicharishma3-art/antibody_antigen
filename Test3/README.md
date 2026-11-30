# Test 3: Real vs artificially mismatched antibody–antigen pairs

This is an isolated Test 3 workflow. It reads the sibling `abag` project's
SAbDab metadata, curated 240-row pair list, structure parser and CNN definition.
It does not modify that project, its frontend, or its trained Test 1 weights.
The coordinate archive passed with `--source-zip` is read-only; temporary CIF
extracts and all generated data, checkpoints, weights, reports and plots stay in
this `Test3` folder.

## What it predicts

The binary classifier distinguishes documented antibody–antigen pairs from
artificial feature pairings made from antibody and antigen interfaces belonging
to different source complexes. A decoy is not experimentally established as a
nonbinding pair. Results therefore describe this dataset task, not universal
binding or affinity.

## Input tensor

Each sample is a `(20, 20, C)` tensor. Channel 1 reproduces the paper's
normalized amino-acid contact-frequency matrix: antigen interface residue-pair
contacts in the upper triangle and antibody CDR interface residue-pair contacts
in the lower triangle. The diagonal follows the shared matrix convention.
Additional channels summarize relative solvent accessibility, buried-residue
fraction, normalized minimum internal contact distance, and normalized local
contact density. If DSSP is installed and succeeds for every source, three
secondary-structure channels are included too; otherwise none are included.
The summary JSON records the actual channel names and shape.

## Run

Use the Python environment containing TensorFlow, Biopython, NumPy, pandas,
SciPy, scikit-learn and Matplotlib. The sibling `abag` folder must remain at the
same parent level so this workflow can reuse its scientific structure parser
and CNN architecture.

```powershell
python scripts\run_test3.py --source-zip "C:\path\to\splits_final.zip"
```

For a quick data-only run:

```powershell
python scripts\run_test3.py --source-zip "C:\path\to\splits_final.zip" --skip-training
```

The source-feature checkpoint resumes accepted structures after interruption.
Each CV fold's metrics are saved immediately, and Keras stores epoch-level
backups. Re-run the same command with the same inputs and settings to resume.

## Generated artifacts

`data/processed/test3/` contains source validation and residue-feature reports,
the 240-example matrix dataset, per-fold metrics, held-out metrics, training
history, and confusion-matrix/ROC/loss plots. `models/` contains the separate
Test 3 model. Metrics are generated from this run; literature scores in the
JSON are labelled reference values and are not this model's results.
