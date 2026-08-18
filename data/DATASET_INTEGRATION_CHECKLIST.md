# Dataset Integration Checklist

Use this checklist when integrating real datasets into GameShield AI.

## Before Downloading Any Dataset

- [ ] Verify the source URL is legitimate and accessible
- [ ] Check the license explicitly permits research/academic use
- [ ] Record the source, publication reference, and license in `data/metadata/external_datasets_catalog.json`
- [ ] Ensure no personal information, passwords, or sensitive data is included
- [ ] Confirm the dataset does not violate any terms of service

## After Downloading

- [ ] Place the raw file in the correct `data/raw/` subdirectory
- [ ] Compute the file checksum (SHA-256) and record it in the catalog
- [ ] Update `number_of_records` in the catalog with the actual count
- [ ] Set `downloaded_date` to the actual download date

## After Conversion

- [ ] Run the appropriate converter script in `ml/data/converters/`
- [ ] Verify the output CSV matches the GameShield schema
- [ ] Check that all labels are valid: `SAFE`, `SUSPICIOUS`, `PHISHING`, `SOCIAL_ENGINEERING`
- [ ] Run the data pipeline: `python -m ml.data.pipeline`
- [ ] Review `data/metadata/data_quality_report.json`
- [ ] Review `data/metadata/dataset_manifest.json`

## Before Training

- [ ] Confirm train/validation/test splits exist in `data/splits/`
- [ ] Verify no data leakage between splits
- [ ] Verify class distribution is acceptable for your research methodology
- [ ] Document any class imbalance mitigation strategies
- [ ] Record the dataset version in experiment configs

## Known Dataset Sources

| Dataset | Type | Source | License Status |
|---------|------|--------|---------------|
| PhishTank | Phishing URLs | https://www.phishtank.com/ | CC BY-SA 4.0 (verify) |
| OpenPhish | Phishing URLs | https://openphish.com/ | VERIFICATION_REQUIRED |
| URLhaus | Phishing URLs | https://urlhaus.abuse.ch/ | CC BY-SA 4.0 |
| Majestic Million | Legitimate URLs | https://majestic.com/reports/majestic-million | VERIFICATION_REQUIRED |
| SMS Spam Collection | Social Engineering | https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset | VERIFICATION_REQUIRED |
| Gaming-specific | Gaming Messages | Research team collection | PENDING_COLLECTION |

## Ethical Notes

- Do not include real user credentials or personal information.
- Do not scrape websites without explicit permission.
- Synthetic data must be clearly labeled and never reported as real research data.
- The research team is responsible for compliance with data protection regulations (GDPR, etc.).
