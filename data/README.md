# Dataset Description

## Source
This project uses a publicly available user review dataset from a single
application domain (e.g., product or service reviews). The dataset consists
of short textual reviews annotated with sentiment labels.

The dataset is used strictly for research and educational purposes.

## Data Organization
- `raw/` contains the original, unmodified dataset files
- `processed/` contains cleaned and preprocessed versions used for modeling

Raw data files are not modified directly. All transformations are applied
programmatically and stored in the processed directory.

## Data Handling Policy
- Raw data files are not committed to version control
- Only lightweight metadata or sample outputs may be committed
- All preprocessing steps are reproducible via source code

## Notes
Specific dataset details (source link, category, size, label distribution)
will be documented once data acquisition and exploration are completed.
