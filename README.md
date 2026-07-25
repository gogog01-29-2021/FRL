# Retrieval and Accounting-Identity Constraints for Earnings Expectations

Replication code for:

**Retrieval and Accounting-Identity Constraints Improve Earnings Expectations for Distressed Firms**

SeungBin Hong (Jeju National University)
SungHyeon Kim (Seoul National University of Science and Technology)

*Finance Research Letters*, 2026

## Overview

This repository provides replication code for the paper. The analysis uses publicly accessible data from the Korea Financial Supervisory Service (DART) and Korea Exchange.

## Data Sources

- **Financial statements**: [DART Open API](https://opendart.fss.or.kr/) (Korea Financial Supervisory Service)
- **Prices and market data**: Korea Exchange via [pykrx](https://github.com/sharebook-kr/pykrx)

Both data sources are publicly accessible and free to use.

## Requirements

- Python 3.8 or higher
- Required packages:
  ```bash
  pip install pandas numpy scikit-learn torch pykrx requests
  ```

## Replication Steps

### 1. Build Dataset

```bash
python CODE/2_build.py
```

This script:
- Fetches financial statement data from DART Open API
- Downloads price and market data from Korea Exchange
- Constructs the analysis dataset (2016-2026)
- Saves processed data for analysis

**Note**: Data collection may take several hours depending on your connection.

### 2. Run Analysis

```bash
python CODE/3_results.py
```

This script:
- Generates all tables and figures from the paper
- Computes forecast accuracy metrics
- Calculates hedge returns for all models
- Performs distressed-subsample analysis
- Outputs results to console and saves figures

### 3. Verify References (Optional)

```bash
python CODE/check_refs.py
```

Validates bibliography entries against CrossRef.

## Repository Structure

```
FRL/
├── CODE/
│   ├── 2_build.py       # Data construction
│   ├── 3_results.py     # Main analysis
│   └── check_refs.py    # Reference verification
└── README.md
```

## Key Results

- Nearest-neighbor retrieval reduces MAE from 2.30% to 1.99% of assets (t ≈ -50)
- Economic gains concentrate in distressed firms:
  - Persistent loss-makers: ~9% per quarter hedge return
  - Low ROA firms: Significant advantage over conventional SUE
- Accounting-identity constraints preserve drift signal across penalty weights
- Results survive Benjamini-Hochberg multiple testing correction (q=0.10)

## Citation

```bibtex
@article{hong2026retrieval,
  title={Retrieval and Accounting-Identity Constraints Improve Earnings Expectations for Distressed Firms},
  author={Hong, SeungBin and Kim, SungHyeon},
  journal={Finance Research Letters},
  year={2026},
  note={Forthcoming}
}
```

## License

MIT License

## Contact

- SeungBin Hong: hongrizon@stu.jejunu.ac.kr
- SungHyeon Kim: ironwar0000@naver.com

## Data Availability

The financial-statement data and price data are obtained from publicly accessible sources (DART Open API and Korea Exchange). The code in this repository reproduces the complete data construction and all reported results.

For questions about data access or replication, please contact the authors.
