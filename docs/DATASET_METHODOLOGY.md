# Dataset Methodology

## 1. Dataset Sources

GameShield AI uses multiple dataset sources:

### A. Public Phishing URL Datasets
- Sources to be verified and recorded in `data/metadata/external_datasets_catalog.json`.
- Examples of potential sources (verification required before use):
  - PhishTank
  - OpenPhish
  - URLhaus

### B. Public Legitimate URL Datasets
- Sources to be verified and recorded in the catalog.
- Examples (verification required):
  - Common Crawl
  - Alexa Top Sites (archived)

### C. Public Social Engineering / Smishing Datasets
- Sources to be verified and recorded in the catalog.
- Examples (verification required):
  - SMS phishing datasets from research repositories

### D. Gaming-Specific Dataset
- Created separately by the research team.
- Collected with appropriate permissions and ethical review.
- Schema documented below.

## 2. Dataset Selection

Datasets are selected based on:
- Relevance to mobile gaming environments
- License compatibility with academic research
- Availability of ground-truth labels
- Absence of sensitive personal information

## 3. Label Definitions

### SAFE
No identifiable malicious or manipulative behavior.

### SUSPICIOUS
Potentially risky but insufficient evidence for phishing or social engineering.

### PHISHING
Attempts to obtain credentials, financial information, or direct the user to a malicious resource.

### SOCIAL_ENGINEERING
Manipulation using deception, authority, fear, urgency, reward, impersonation, or trust.

### Handling Ambiguous Cases
A message may contain both phishing and social-engineering characteristics. In such cases:
- Assign the primary label that best describes the dominant threat.
- Document the secondary indicators in `attack_type` and indicator fields.
- Maintain consistency through a team labeling protocol.

## 4. Data Cleaning

- Unicode normalization (NFKC)
- Whitespace normalization
- Control character removal
- Empty message removal
- URL normalization (lowercase domain, protocol extraction)
- Duplicate detection
- Emoji preservation where useful for context

## 5. Feature Preservation

Do not remove information useful for phishing detection:
- Suspicious punctuation
- Numbers and symbols
- URL structure
- Domain characteristics

## 6. Data Validation

Each record is validated for:
- Missing required fields
- Invalid labels
- Invalid URLs
- Extreme lengths
- Duplicates

A `data_quality_report.json` is generated after validation.

## 7. Data Leakage Prevention

Leakage artificially inflates model performance because the model sees test data during training.

Prevention measures:
- Exact duplicate removal across all splits
- URL deduplication across splits
- Message text deduplication across splits
- Domain-based leakage checks
- Time-based splitting if timestamps are available

## 8. Train / Validation / Test Splitting

Default split:
- Train: 70%
- Validation: 15%
- Test: 15%

Stratified splitting preserves class distribution. Seed is configurable in `dataset_config.yaml`.

## 9. Dataset Limitations

- Gaming-specific dataset may not represent all gaming communities or languages.
- Public datasets may contain noise or outdated samples.
- Class imbalance is expected and must be addressed during training.

## 10. Ethical / Privacy Considerations

- No real user credentials or personal data are included.
- Synthetic examples are clearly labeled.
- External datasets are used only under their stated licenses.
- The research team is responsible for compliance with data protection regulations.

## 11. Reproducibility

- Dataset version is tracked in `dataset_manifest.json`.
- Random seed is recorded.
- Preprocessing steps are documented.
- File checksums are recorded where practical.
