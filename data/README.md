# Dataset Integration Guide

This directory contains raw datasets for GameShield AI.

## Directory Structure

```
data/
├── raw/
│   ├── phishing_urls/       # Verified phishing URL datasets
│   ├── legitimate_urls/     # Verified legitimate URL datasets
│   ├── social_engineering/  # Verified social engineering datasets
│   └── gaming_messages/     # Gaming-specific message dataset
├── interim/                 # Intermediate processing outputs
├── processed/               # Final processed datasets ready for training
├── splits/                  # Train/validation/test splits
│   ├── train/
│   ├── validation/
│   └── test/
└── metadata/                # Dataset manifests, quality reports, catalogs
```

## Known Dataset Sources

Before using any external dataset, verify the license permits academic research use.

| Dataset | Type | Source URL | License Status |
|---------|------|-----------|---------------|
| PhishTank | Phishing URLs | https://www.phishtank.com/developer_info.php | CC BY-SA 4.0 (verify) |
| OpenPhish | Phishing URLs | https://openphish.com/ | VERIFICATION_REQUIRED |
| URLhaus | Phishing URLs | https://urlhaus.abuse.ch/ | CC BY-SA 4.0 |
| Majestic Million | Legitimate URLs | https://majestic.com/reports/majestic-million | VERIFICATION_REQUIRED |
| SMS Spam Collection | Social Engineering | https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset | VERIFICATION_REQUIRED |
| Gaming-specific | Gaming Messages | Research team collection | PENDING_COLLECTION |

## Integration Workflow

1. **Verify source and license** — Check `data/metadata/external_datasets_catalog.json` for current status.
2. **Download manually** — Do not automate downloads from sources requiring login or terms acceptance.
3. **Place raw files** — Put downloaded files in the appropriate `data/raw/` subdirectory.
4. **Update catalog** — Record the actual filename, record count, checksum, and download date.
5. **Convert format** — Use scripts in `ml/data/converters/` to transform raw data into GameShield schema.
6. **Run pipeline** — Execute `python -m ml.data.pipeline` to clean, validate, split, and check leakage.
7. **Review outputs** — Check `data/metadata/data_quality_report.json` and `data/metadata/dataset_manifest.json`.
8. **Train models** — Use the processed splits in `data/splits/` for baseline and deep learning experiments.

## Gaming-Specific Dataset

The gaming-specific dataset must be created separately following the schema documented in `docs/DATASET_METHODOLOGY.md`.

Place the final CSV in:
```
data/raw/gaming_messages/gaming_messages.csv
```

## Conversion Scripts

Available converters in `ml/data/converters/`:
- `PhishTankConverter` — PhishTank JSON → GameShield URL schema
- `OpenPhishConverter` — OpenPhish CSV → GameShield URL schema
- `URLhausConverter` — URLhaus CSV → GameShield URL schema
- `MajesticMillionConverter` — Majestic Million CSV → GameShield legitimate URL schema
- `SMSDatasetConverter` — SMS spam/ham CSV → GameShield message schema
- `GameShieldGamingConverter` — Gaming messages CSV → GameShield schema with validation

## Ethical Notes

- Do not include real passwords, OTPs, API keys, or personal information.
- Do not scrape websites without checking terms of service.
- Synthetic examples (if any) must be labeled `source_type = synthetic_example`.
- The research team is responsible for compliance with data protection regulations.
