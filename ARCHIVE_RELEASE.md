# ConformityGate accepted-R2 reproducibility release

This release fixes the scientific source at `9811fd9390cfb47ffd0e34ed9d4923f8ef93f696` for the accepted
Measurement article (DOI: 10.1016/j.measurement.2026.124156).
The archival commit adds `.zenodo.json`, `CITATION.cff`, and this note only.
Scientific code, saved results, models, and figure files are unchanged.

## Reproduce

Use Python 3.12 and the pinned `requirements.txt`. Obtain the three original
public raw datasets using the DOI links and exact paths in `README.md`.
Run `python materialize_artifacts.py` to restore the seven original large files
from their checksum-verified parts; `python run_revision.py` does this automatically.

Check the accepted-R2 operational reports from the saved scientific scores with:

```sh
python verify_review_policies.py
python revision_20261129_R2/src/queue_identifiers_r2.py
```

The seven main-figure PDFs were checked against the accepted R2 source package.
`archive/submitted_specification.zip` holds only the original scientific code,
configuration, processed data and results for historical comparisons. It does
not contain the article text, editorial letters, reviewer reports or responses.
Only reproduction materials are archived. Original third-party raw-data releases
remain at their source repositories and retain their original access terms.

The MIT licence applies to this project's analysis software; third-party data
and materials retain their original licences and attribution.
