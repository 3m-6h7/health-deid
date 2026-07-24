# health-deid
Clinical DeID engine for PHI detection &amp; redaction

![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**Health DeID** is a robust, hybrid Natural Language Processing (NLP) and Regular Expression (Regex) pipeline designed to automatically detect and redact Protected Health Information (PHI) from unstructured clinical notes. 

This project aims to help healthcare data engineers and data scientists prepare datasets that align with the **HIPAA Safe Harbor** de-identification standards, enabling safe downstream analytics, machine learning, and data sharing.

---

## Architecture

The pipeline uses a two-phase approach to ensure maximum recall and precision, minimizing the risk of data leakage.

1. **Phase 1: Deterministic Scrubbing (Regex)**
   - Targets highly structured PHI elements that can sometimes confuse NLP tokenizers.
   - Extracts and masks Social Security Numbers (SSNs), Phone Numbers, and Dates.
2. **Phase 2: Probabilistic Scrubbing (Transformers)**
   - Processes the regex-scrubbed text using a fine-tuned transformer model.
   - Detects contextual unstructured PHI like Patient Names, Provider Names, and Facilities.
3. **Phase 3: Safe Serialization**
   - Outputs a clean, serialized JSON payload ready for database ingestion or analytics.

---

## Models Used

This project utilizes the **Hugging Face Transformers** library.

* **Primary NER Model:** [`obi/deid_roberta_i2b2`](https://huggingface.co/obi/deid_roberta_i2b2)
* **Architecture:** RoBERTa (Robustly Optimized BERT Pretraining Approach)
* **Training Data:** Fine-tuned on the 2014 i2b2/UTHealth clinical NLP challenge dataset.
* **Why this model?** Standard generalized NLP models (like spaCy's `en_core_web_sm`) are trained on web text (news, blogs) and identify generic entities (`PERSON`, `ORG`). This specific RoBERTa model is trained explicitly on clinical notes to detect strict HIPAA-mandated PHI categories (e.g., `PATIENT`, `STAFF`, `HOSPITAL`, `DATE`).

---

## Project Structure

```text
health-deid/
│
├── requirements.txt      # Project dependencies
├── deidentifier.py       # Core NLP engine and regex masking logic
├── main.py               # Execution script to run the pipeline
├── README.md             # Project documentation
└── data/                 # Directory for inputs and outputs (ignored in .gitignore)
    └── safe_harbor_data.json
```

---

## Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/3m-6h7/health-deid.git
cd health-deid
```

**2. Create a virtual environment (Recommended)**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```
*(Note: Installing PyTorch and Transformers may take a few minutes depending on your internet connection).*

---

## Usage

Run the main execution script to test the pipeline with the sample clinical note.

```bash
python main.py
```

### Example I/O

**Input Note:**
> "Patient John Doe, DOB 05/14/1982, was admitted to Boston General Hospital on 10-12-2023. Contact phone: (555) 123-4567. SSN: 999-00-1111. Dr. Sarah Smith prescribed 50mg of Metoprolol for his hypertension."

**Output (Console & JSON):**
> "Patient [PATIENT], DOB [DATE], was admitted to [HOSPITAL] on [DATE]. Contact phone: [PHONE]. SSN: [SSN]. [STAFF] prescribed 50mg of Metoprolol for his hypertension."

The scrubbed text, along with any retained clinical flags (like diagnoses or medications), is automatically saved to `data/safe_harbor_data.json`.

---

## Disclaimer
This software is provided for educational and developmental purposes. While it implements standard techniques for de-identification, deploying this in a production healthcare environment requires rigorous manual validation, auditing, and institutional compliance review to guarantee strict adherence to HIPAA regulations.
