# JSON Deduplication & Merging System



## 📋 Overview

This system merges duplicate JSON records using semantic similarity analysis while preserving data integrity and providing detailed traceability.


## ✨ Features

- **Semantic Deduplication**: Uses NLP to detect similar content with different wording
- **Traceability**: Tracks which original records were merged
- **Comprehensive Metrics**: ROUGE, BERT similarity, TF-IDF, word counts

- **Configurable Thresholds**: Adjust sensitivity for your use case
- **Detailed Reports**: CSV exports and console output

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the project directory
cd json_deduplicate

# Create virtual environment (if not exists)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Your Data

Create `input.json` with your records:

```json
[
  {
    "name": "Record Name",
    "date": "YYYY-MM-DD",
    "type": "category",
    "summary": "Brief description",
    "data": "Detailed information",
    "medicalOrg": "Organization name",
    "careProvider": "Provider name"
  }
]
```

### 3. Run Deduplication

```bash
# Basic deduplication with semantic analysis
python3 tools.py

# Or use the agent-based approach
python3 main.py
```

**Output Files:**
- `merged_output.json` - Deduplicated records with traceability
- `evaluation_report.json` - Summary statistics
- `comparison_dataframe.csv` - Before/after comparison

### 4. Generate Comprehensive Report

```bash
python3 comprehensive_merge_comparison_report.py
```

**Output:**
- `comprehensive_merge_comparison_report.csv` - Detailed metrics for each merge
- Console output with statistics

## 📊 What Gets Analyzed

### Count Metrics
- Word count (original → merged, % reduction)
- Character count (original → merged, % reduction)
- Token count (original → merged, % reduction)

### Quality Metrics
- **ROUGE Scores**: Content overlap (ROUGE-1, ROUGE-2, ROUGE-L)
- **BERT Similarity**: Semantic meaning preservation (0-1 scale)
- **TF-IDF Similarity**: Term frequency similarity (0-1 scale)

### Field-Level Metrics
- Summary field reduction
- Data field reduction
- Cross-field comparison


