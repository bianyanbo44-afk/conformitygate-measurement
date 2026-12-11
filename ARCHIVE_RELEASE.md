# ConformityGate code and results

This release accompanies the [Measurement article](https://doi.org/10.1016/j.measurement.2026.124156). It includes the Python workflow, saved scores and models, result tables, and figure code and data.

Start with `README.md` for installation and dataset paths. Run the full analysis with:

```sh
python -m pip install -r requirements.txt
python run_revision.py
```

To reproduce review-policy summaries from the saved scores:

```sh
python verify_review_policies.py
python revision_20261129_R2/src/queue_identifiers_r2.py
```

The attached ZIP includes the large files in assembled form. A GitHub source checkout assembles them automatically when `run_revision.py` starts.

[Code archive](https://doi.org/10.5281/zenodo.25082813) · [Data sources and usage](https://github.com/bianyanbo44-afk/conformitygate-measurement#data)

The software uses the MIT licence. Third-party data retain their original licences.
