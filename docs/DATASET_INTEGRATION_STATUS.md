# Dataset Integration Status

## Real Dataset Integration: Pending

As of the current development stage, **no real datasets have been integrated**.

### What Has Been Completed

1. **Dataset catalog created** — `data/metadata/external_datasets_catalog.json` contains entries for known public datasets with source URLs and license notes.
2. **Conversion scripts created** — `ml/data/converters/` contains format converters for PhishTank, OpenPhish, URLhaus, Majestic Million, SMS datasets, and custom gaming messages.
3. **Download instructions created** — `ml/data/downloaders/` contains manual download guidance for each dataset source.
4. **Data pipeline implemented** — Cleaning, validation, splitting, and leakage checking are ready for real data.
5. **Synthetic test data available** — `ml/deep_learning/datasets.py` contains `SyntheticGameShieldDataset` for code testing only.

### What Is Required Before Real Experiments

1. **Obtain verified datasets** — Download and place real datasets in `data/raw/` following the checklist in `data/DATASET_INTEGRATION_CHECKLIST.md`.
2. **Verify licenses** — Confirm each dataset's license permits academic research use.
3. **Update catalog** — Record actual file paths, record counts, checksums, and download dates in `external_datasets_catalog.json`.
4. **Convert formats** — Run the appropriate converter scripts.
5. **Run data pipeline** — Execute `python -m ml.data.pipeline` to generate splits and quality reports.
6. **Review quality report** — Ensure `data/metadata/data_quality_report.json` shows acceptable data quality.
7. **Train real models** — Only after real data is available, run CNN, Bi-LSTM, and TinyBERT training.
8. **Evaluate on test set** — Use the untouched test split for final metrics.

### Known Dataset Sources

| Dataset | Type | Source URL | Current Status |
|---------|------|-----------|---------------|
| PhishTank | Phishing URLs | https://www.phishtank.com/developer_info.php | LICENSE_VERIFICATION_REQUIRED |
| OpenPhish | Phishing URLs | https://openphish.com/ | LICENSE_VERIFICATION_REQUIRED |
| URLhaus | Phishing URLs | https://urlhaus.abuse.ch/ | LICENSE_VERIFICATION_REQUIRED |
| Majestic Million | Legitimate URLs | https://majestic.com/reports/majestic-million | LICENSE_VERIFICATION_REQUIRED |
| SMS Spam Collection | Social Engineering | https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset | LICENSE_VERIFICATION_REQUIRED |
| Gaming-specific | Gaming Messages | Research team collection | PENDING_COLLECTION |

### Important Warnings

- **Do not** use synthetic test data as real research data.
- **Do not** claim any model has been evaluated on real gaming data until real datasets are integrated.
- **Do not** fabricate dataset statistics or accuracy values.
- All synthetic results are marked with `data_status: SYNTHETIC_TEST_ONLY` and must not appear in the research paper.
