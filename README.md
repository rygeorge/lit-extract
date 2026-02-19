# lit-extract

LLM-powered structured extraction pipeline for systematic literature reviews. Processes management research papers (PDF) through classification and multi-pass variable extraction using a local Ollama model.

## Pipeline

1. **Document Processing** (`process_docs.py`) — text extraction, metadata, summaries, and embeddings
2. **Literature Extraction** (`extract_papers.py`) — classifies papers and extracts structured research variables using a local LLM
3. **Spreadsheet Export** (`json_to_spreadsheet.py`) — converts extraction JSON files to CSV and/or XLSX

## Output

```
output/
  processed/              # Cached extracted text per paper
  extractions/            # Individual JSON per paper (e.g. 0001_extraction.json)
  classifications.csv     # All papers: ID, category, confidence, review flag
  extractions.csv         # Flat CSV with all extracted variables
  extractions.xlsx        # Styled XLSX with headers, filters, frozen panes
  extraction_log.csv      # Processing log: timing, warnings, pass status
```

## Requirements
- macOS with `tesseract` installed for OCR (e.g. `brew install tesseract`)
- Python 3.9+
- [Ollama](https://ollama.com) running locally (free, runs on-device)

## Setup

1. Create the virtual environment and install dependencies:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

2. Install and start Ollama:
```bash
brew install ollama
ollama pull llama3.1:8b   # recommended model for extraction (~4.9GB)
ollama serve              # starts the local server on localhost:11434
```

> **Note on venv**: If `source .venv/bin/activate` does not work in your shell, you can always invoke Python directly with `.venv/bin/python` instead. All examples below use this explicit form.

---

## 1. Document Processing (`process_docs.py`)

Basic run (text extraction + metadata only):
```bash
.venv/bin/python process_docs.py --input ./input_docs --output ./output
```

With LLM summaries (requires Ollama running):
```bash
.venv/bin/python process_docs.py --input ./input_docs --output ./output --summarize
```

With summaries and embeddings:
```bash
.venv/bin/python process_docs.py --input ./input_docs --output ./output --summarize --embeddings
```

---

## 2. Literature Extraction (`extract_papers.py`)

Classifies each paper into one of five categories and runs multi-pass structured extraction on regression-based papers (6 LLM passes) and basic extraction on all others (1 LLM pass).

### Categories
- Empirical Quantitative (Regression-Based) — full 6-pass extraction
- Empirical Quantitative (Other) — basic extraction
- Empirical Qualitative — basic extraction
- Conceptual/Theory — basic extraction
- Not Management Research — classification only

### Run extraction on all papers:
```bash
.venv/bin/python extract_papers.py \
  -i path/to/pdfs \
  -o output
```

### Run with multithreading (faster):
```bash
.venv/bin/python extract_papers.py \
  -i path/to/pdfs \
  -o output \
  -w 2
```

### Test on a subset first:
```bash
.venv/bin/python extract_papers.py \
  -i path/to/pdfs \
  -o output \
  -n 3
```

### Force re-extraction of all papers (ignore existing JSON):
```bash
.venv/bin/python extract_papers.py \
  -i path/to/pdfs \
  -o output \
  -w 2 \
  --no-skip
```

### CLI arguments

| Flag | Default | Description |
|---|---|---|
| `--input`, `-i` | *(required)* | Folder containing PDF files |
| `--output`, `-o` | `output` | Output folder |
| `--limit`, `-n` | `0` (all) | Process only the first N papers |
| `--model` | `llama3.1:8b` | Ollama model name |
| `--num-ctx` | `8192` | Context window size |
| `--workers`, `-w` | `1` | Number of parallel threads |
| `--skip-existing` | `true` | Skip papers that already have a JSON file |
| `--no-skip` | — | Force reprocess all papers |
| `--log-level` | `INFO` | Logging level (DEBUG/INFO/WARNING/ERROR) |

---

## 3. JSON to Spreadsheet Converter (`json_to_spreadsheet.py`)

Reads all `*_extraction.json` files from the extractions folder and produces a flat CSV and/or styled XLSX file.

### Generate both CSV and XLSX:
```bash
.venv/bin/python json_to_spreadsheet.py -f both
```

### Generate XLSX only:
```bash
.venv/bin/python json_to_spreadsheet.py -f xlsx
```

### Generate CSV only:
```bash
.venv/bin/python json_to_spreadsheet.py -f csv
```

### Only include regression-based papers:
```bash
.venv/bin/python json_to_spreadsheet.py -f both --regression-only
```

### Custom input/output paths:
```bash
.venv/bin/python json_to_spreadsheet.py \
  -i output/extractions \
  -o output \
  -f both
```

### CLI arguments

| Flag | Default | Description |
|---|---|---|
| `--input`, `-i` | `output/extractions` | Folder with `*_extraction.json` files |
| `--output`, `-o` | `output` | Output folder for CSV/XLSX |
| `--format`, `-f` | `both` | Output format: `csv`, `xlsx`, or `both` |
| `--regression-only` | `false` | Only include regression-based papers |

### XLSX features
- Bold headers with blue fill
- Frozen header row (scroll data while headers stay visible)
- Auto-filter on all columns
- Auto-fitted column widths (capped at 50 characters)

### Dependency
The XLSX output requires `openpyxl`. If not already installed:
```bash
.venv/bin/pip install openpyxl
```

---

## Codebook: Variable Definitions and Coding Schemes

### Classification Fields

| Column | Description | Values |
|---|---|---|
| `paper_id` | First 4 characters of PDF filename | Free text |
| `filename` | Original PDF filename | Free text |
| `category` | Paper classification | `Empirical Quantitative (Regression-Based)`, `Empirical Quantitative (Other)`, `Empirical Qualitative`, `Conceptual/Theory`, `Not Management Research` |
| `confidence` | Classification confidence | `1` = High (clear methods section), `2` = Medium (methods present but ambiguous), `3` = Low (difficult to determine, needs manual review) |
| `review_flag` | Whether paper needs manual review | `true` = flagged (borderline classification or too many empty fields), `false` = OK |

### Paper Identification (Pass 1)

| Column | Description | Values |
|---|---|---|
| `title` | Full paper title | Free text (exact from paper) |
| `authors` | Author last names | Comma-separated last names |
| `year` | Publication year | 4-digit year |
| `journal` | Journal abbreviation | `SMJ`, `AMJ`, `ASQ`, `OS`, `JOM`, etc. |
| `doi` | Digital Object Identifier | DOI string or `NR` |

### Core Research Question (Pass 1)

| Column | Description | Values |
|---|---|---|
| `rq_summary` | Research question summary | One specific sentence |
| `num_hypotheses` | Total hypothesis count | Integer (counts H1, H2, H2a, H2b separately = 4) |
| `primary_relationship` | Main hypothesized relationship | `<X variable> -> <Y variable>` using actual names from paper |
| `relationship_direction` | Hypothesized direction | `1` = Positive, `2` = Negative, `3` = Curvilinear (U-shaped/inverted-U), `4` = No direction hypothesized |

### Dependent Variable (Pass 2)

| Column | Description | Values |
|---|---|---|
| `dv_name` | Exact DV name from regression table | Free text |
| `dv_construct` | Theoretical construct the DV represents | Free text |
| `dv_measurement` | Specific operationalization | Free text (should include formulas, data sources, scale items) |
| `dv_source` | Data source for the DV | `1` = Survey, `2` = Archival, `3` = Content analysis, `4` = Experiment, `5` = Other |
| `dv_type` | Variable type | `1` = Continuous, `2` = Binary, `3` = Count, `4` = Ordinal, `5` = Categorical |
| `dv_num` | Total number of DVs in paper | Integer |

### Independent Variable (Pass 2)

| Column | Description | Values |
|---|---|---|
| `iv_name` | Exact IV name from regression table | Free text |
| `iv_construct` | Theoretical construct the IV represents | Free text |
| `iv_measurement` | Specific operationalization | Free text |
| `iv_source` | Data source for the IV | `1` = Survey, `2` = Archival, `3` = Content analysis, `4` = Experiment, `5` = Other |
| `iv_type` | Variable type | `1` = Continuous, `2` = Binary, `3` = Count, `4` = Ordinal, `5` = Categorical |
| `iv_num` | Total number of IVs in paper | Integer |

### Mediating Variables (Pass 2)

| Column | Description | Values |
|---|---|---|
| `mediator_present` | Whether mediation is tested | `0` = No, `1` = Yes |
| `mediator_name` | Mediator variable name(s) | Free text or `NA` (if mediator_present=0) |
| `mediator_construct` | Theoretical construct(s) | Free text or `NA` |
| `mediator_measurement` | Operationalization | Free text or `NA` |
| `mediation_method` | Method used to test mediation | `1` = Baron & Kenny, `2` = Sobel test, `3` = Bootstrap, `4` = SEM, `5` = Other, `NA` = no mediation |

### Moderating Variables (Pass 2)

| Column | Description | Values |
|---|---|---|
| `moderator_present` | Whether moderation is tested | `0` = No, `1` = Yes |
| `moderator_name` | Moderator variable name(s) | Free text or `NA` (if moderator_present=0) |
| `moderator_construct` | Theoretical construct(s) | Free text or `NA` |
| `moderator_measurement` | Operationalization | Free text or `NA` |
| `moderation_method` | Method used to test moderation | `1` = Interaction term, `2` = Subgroup analysis, `3` = Both, `4` = Other, `NA` = no moderation |

### Control Variables (Pass 3)

| Column | Description | Values |
|---|---|---|
| `control_num` | Number of control variables | Integer |
| `control_list` | All control variable names | Comma-separated list |
| `control_justified` | Whether inclusion of controls is justified | `0` = No justification, `1` = Partial justification, `2` = Full justification |

### Sample and Data (Pass 3)

| Column | Description | Values |
|---|---|---|
| `sample_size` | Final N in main regression | Integer |
| `sample_context` | Industry, country, time period | Free text (e.g., "US manufacturing firms, 2005-2018") |
| `data_type` | Data structure | `1` = Cross-sectional, `2` = Panel, `3` = Time-series, `4` = Mixed |
| `data_source_primary` | Primary dataset name(s) | Free text (e.g., "Compustat", "WRDS") |
| `unit_of_analysis` | Unit of analysis | `1` = Individual, `2` = Team, `3` = Firm, `4` = Industry, `5` = Country, `6` = Dyad, `7` = Other |
| `time_period` | Years covered | Free text (e.g., "2005-2018") or `NR` |

### Analytical Method (Pass 4)

| Column | Description | Values |
|---|---|---|
| `model_type` | Primary regression model | `1` = OLS, `2` = Logit/Probit, `3` = Fixed Effects, `4` = Random Effects, `5` = GLS, `6` = GMM, `7` = HLM, `8` = SEM, `9` = Count (Poisson/NegBin), `10` = Heckman, `11` = Other |
| `model_type_other` | Description if model_type=11 | Free text or empty |
| `endogeneity_addressed` | Whether endogeneity is addressed | `0` = No, `1` = Yes (authors explicitly discuss and address it) |
| `endogeneity_method` | Method used to address endogeneity | `1` = IV/2SLS, `2` = Heckman, `3` = PSM, `4` = DID, `5` = RDD, `6` = GMM, `7` = Lag DV, `8` = Fixed Effects, `9` = Multiple methods, `10` = Other, `NA` = not addressed |
| `robustness_checks` | Count of distinct robustness tests | Integer |

### Missing Data Handling (Pass 5)

| Column | Description | Values |
|---|---|---|
| `missing_mentioned` | Whether missing data is discussed | `0` = No mention at all, `1` = Yes (even indirectly, e.g., "excluded cases with incomplete data") |
| `missing_rate_reported` | Whether a specific missing rate is reported | `0` = No, `1` = Yes |
| `missing_rate_value` | Exact missing rate from paper | Free text (e.g., "15%", "varies: 5-20%", "453 observations") or `NR` |
| `missing_variables` | Which variables had missing data | Free text or `NR` |
| `missing_handling` | How missing data was handled | `1` = Listwise deletion, `2` = Pairwise deletion, `3` = Mean substitution, `4` = Regression imputation, `5` = Multiple imputation (MI), `6` = FIML, `7` = EM, `8` = Hot-deck, `9` = Not reported, `10` = Other |
| `missing_handling_other` | Description if missing_handling=10 | Free text or empty |
| `missing_justified` | Whether handling approach is justified | `0` = No, `1` = Yes (authors explain why they chose the approach) |
| `missing_pattern_tested` | Whether missing pattern was tested | `0` = No, `1` = Yes (e.g., Little's MCAR test, missing vs. complete comparison) |
| `missing_pattern_result` | Result of pattern test | `1` = MCAR, `2` = MAR, `3` = MNAR, `NA` = not tested |
| `missing_sensitivity` | Whether sensitivity analysis was done | `0` = No, `1` = Yes (tested results with different missing data approaches) |

### Replication Potential (Pass 6)

| Column | Description | Values |
|---|---|---|
| `data_available` | Whether data is accessible | `0` = No / not mentioned, `1` = Open access, `2` = Upon request, `3` = Proprietary but accessible |
| `code_available` | Whether analysis code is shared | `0` = No, `1` = Yes (authors explicitly share code/scripts) |
| `software_reported` | Whether analysis software is mentioned | `0` = No, `1` = Yes |
| `software_name` | Software name and version | Free text (e.g., "Stata 17", "R 4.2") or `NR` |
| `replication_feasibility` | Overall replication feasibility | `1` = High (public data + code), `2` = Medium (data available, no code), `3` = Low (proprietary data), `4` = Not feasible |

### Extraction Metadata

| Column | Description | Values |
|---|---|---|
| `extraction_notes` | Page references and decision documentation | Pipe-separated references (e.g., "RQ: p.3 \| DV measurement: p.15, Table 2 \| Missing data: Not mentioned") or `NR` |

### Special Values

| Value | Meaning | When to use |
|---|---|---|
| `NR` | Not reported | Information was looked for but not found in the paper |
| `NA` | Not applicable | Field does not apply (e.g., mediator fields when no mediation exists) |
| empty string | Missing | Extraction failed or field was not populated |

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `llama3.1:8b` | Model for extraction |
| `OLLAMA_NUM_CTX` | `8192` | Context window size |
| `OLLAMA_TIMEOUT` | `300` | Request timeout in seconds |

To use a different model or remote Ollama instance:
```bash
export OLLAMA_MODEL=mistral
export OLLAMA_URL=http://your-server:11434
```

## Notes
- If Ollama is not running or unreachable, extraction calls will fail after the timeout period.
- Embeddings (via `process_docs.py`) use `sentence-transformers` (`all-MiniLM-L6-v2`) and run locally (no API needed).
- The extraction pipeline removes Wiley download watermarks from PDFs automatically before sending text to the LLM.
- The `review_flag` in extraction output is computed based on field completeness — papers with too many empty fields relative to their category are flagged for manual review.
