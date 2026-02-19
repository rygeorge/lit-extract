#!/usr/bin/env python3
"""
Systematic Literature Extraction Tool for Management Research Papers.

Classifies papers into methodological categories and extracts detailed
structured variables from regression-based empirical papers.
"""
import os
import re
import json
import csv
import time
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple, Any

from utils import read_pdf, normalize_text

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL = os.environ.get('OLLAMA_MODEL', 'llama3.1:8b')
NUM_CTX = int(os.environ.get('OLLAMA_NUM_CTX', '8192'))
OLLAMA_TIMEOUT = int(os.environ.get('OLLAMA_TIMEOUT', '300'))

REGRESSION_CATEGORY = 'Empirical Quantitative (Regression-Based)'

# Shared coding rules injected into every extraction prompt
CODING_RULES = (
    'CRITICAL RULES:\n'
    '1. Output ONLY the numeric code for coded fields, NEVER "1=Survey" format - just "1"\n'
    '2. NEVER copy examples from this prompt into your extraction\n'
    '3. If you cannot find information, use "NR" (not reported), never leave blank\n'
    '4. Use "NA" only for fields that do not apply (e.g., mediator_name when no mediation)\n'
    '5. Be specific and literal - quote exact terminology from the paper\n'
    '6. When uncertain, set any flag fields to true and explain\n'
    '7. Respond with valid JSON ONLY. No markdown, no explanations outside JSON.\n'
)

# Patterns for cleaning and section detection
SECTION_PATTERN = re.compile(r'^(\d+)\s*\|\s*(.+)$', re.MULTILINE)
PAGE_HEADER_PATTERN = re.compile(r'^[A-Z]+(?:ETAL)?\.\s*\d{3,5}$', re.MULTILINE)
WATERMARK_PATTERN = re.compile(
    r'10970266,.*?Creative\s*Commons\s*License',
    re.DOTALL,
)

try:
    import requests as _requests
except ImportError:
    _requests = None

# ---------------------------------------------------------------------------
# Helper: Watermark / artifact cleaning
# ---------------------------------------------------------------------------

def clean_watermarks(text: str) -> str:
    """Remove Wiley download watermarks and page-header artifacts."""
    text = WATERMARK_PATTERN.sub('', text)
    text = PAGE_HEADER_PATTERN.sub('', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# ---------------------------------------------------------------------------
# Helper: Section detection
# ---------------------------------------------------------------------------

def detect_sections(text: str) -> Dict[str, str]:
    """
    Parse paper into named sections using the 'N | TITLE' heading format
    common in SMJ / Wiley journals.
    Returns dict mapping section names (uppercased) to their text content.
    Always includes 'preamble' (abstract / author info before first section).
    """
    matches = list(SECTION_PATTERN.finditer(text))

    if not matches:
        return {'full_text': text}

    sections: Dict[str, str] = {}
    sections['preamble'] = text[:matches[0].start()].strip()

    for i, match in enumerate(matches):
        name = match.group(2).strip().upper()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[name] = text[start:end].strip()

    # Separate references from final content section
    for key in list(sections.keys()):
        ref_idx = sections[key].find('REFERENCES\n')
        if ref_idx > 0 and key != 'REFERENCES':
            sections['references_and_after'] = sections[key][ref_idx:]
            sections[key] = sections[key][:ref_idx].strip()
            break

    return sections

# ---------------------------------------------------------------------------
# Helper: Section text retrieval
# ---------------------------------------------------------------------------

def get_section_text(
    sections: Dict[str, str],
    keywords: List[str],
    max_chars: int = 5000,
    fallback_start_frac: float = 0.0,
    fallback_end_frac: float = 1.0,
) -> str:
    """
    Find section(s) whose names contain any of *keywords*.
    Falls back to a positional slice of the full text if no match.
    """
    matched = []
    for section_name, content in sections.items():
        upper = section_name.upper()
        for kw in keywords:
            if kw.upper() in upper:
                matched.append(content)
                break

    if matched:
        return '\n\n'.join(matched)[:max_chars]

    full = sections.get('full_text', '\n\n'.join(sections.values()))
    start = int(len(full) * fallback_start_frac)
    end = int(len(full) * fallback_end_frac)
    return full[start:end][:max_chars]

# ---------------------------------------------------------------------------
# Helper: Ollama JSON caller
# ---------------------------------------------------------------------------

def call_ollama_json(
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 3,
    num_ctx: int = None,
    temperature: float = 0.1,
) -> Optional[Dict]:
    """
    Call Ollama with JSON format mode.  Returns parsed dict or None.
    """
    if _requests is None:
        logging.error('requests library not available')
        return None

    if num_ctx is None:
        num_ctx = NUM_CTX

    payload = {
        'model': OLLAMA_MODEL,
        'system': system_prompt,
        'prompt': user_prompt,
        'stream': False,
        'format': 'json',
        'options': {
            'num_ctx': num_ctx,
            'temperature': temperature,
        },
    }

    for attempt in range(1, max_retries + 1):
        try:
            resp = _requests.post(
                f'{OLLAMA_URL}/api/generate',
                json=payload,
                timeout=OLLAMA_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            response_text = data.get('response', '').strip()
            result = json.loads(response_text)

            logging.debug(
                'Ollama: prompt_tokens=%s  response_tokens=%s  %.1fs',
                data.get('prompt_eval_count', '?'),
                data.get('eval_count', '?'),
                data.get('total_duration', 0) / 1e9,
            )
            return result

        except json.JSONDecodeError as exc:
            logging.warning('Attempt %d/%d: JSON parse error: %s', attempt, max_retries, exc)
            if attempt < max_retries:
                user_prompt = (
                    'IMPORTANT: Respond with valid JSON only. '
                    'No text before or after the JSON object.\n\n' + user_prompt
                )
        except _requests.exceptions.Timeout:
            logging.warning('Attempt %d/%d: timeout (%ds)', attempt, max_retries, OLLAMA_TIMEOUT)
        except _requests.exceptions.ConnectionError:
            logging.error('Attempt %d/%d: cannot connect to Ollama at %s', attempt, max_retries, OLLAMA_URL)
            time.sleep(5)
        except Exception as exc:
            logging.warning('Attempt %d/%d: %s', attempt, max_retries, exc)

    return None

# ---------------------------------------------------------------------------
# Helper: Validation
# ---------------------------------------------------------------------------

def validate_extraction(data: Dict, paper_id: str) -> Tuple[Dict, List[str]]:
    """Validate extracted fields; return (data, warnings)."""
    warnings: List[str] = []

    required_sections = {
        'paper_identification': ['title', 'authors', 'year'],
        'core_research_question': ['rq_summary', 'num_hypotheses', 'primary_relationship'],
    }
    for section, fields in required_sections.items():
        if section not in data:
            warnings.append(f'Missing section: {section}')
            data[section] = {}
        for field in fields:
            val = data[section].get(field)
            if val is None or val == '':
                warnings.append(f'Missing field: {section}.{field}')

    for var_type in ['dependent_variable', 'independent_variable']:
        if var_type not in data or not data[var_type]:
            warnings.append(f'Missing or empty: {var_type}')

    if data.get('missing_data_handling', {}).get('missing_mentioned') is None:
        warnings.append('Missing data handling section not extracted')

    # Check mediator/moderator consistency
    med = data.get('mediating_variables', {})
    if str(med.get('mediator_present', '0')).startswith('0'):
        for field in ['mediator_name', 'mediator_construct', 'mediator_measurement', 'mediation_method']:
            if med.get(field) not in (None, '', 'NA'):
                med[field] = 'NA'

    mod = data.get('moderating_variables', {})
    if str(mod.get('moderator_present', '0')).startswith('0'):
        for field in ['moderator_name', 'moderator_construct', 'moderator_measurement', 'moderation_method']:
            if mod.get(field) not in (None, '', 'NA'):
                mod[field] = 'NA'

    # Check endogeneity consistency
    am = data.get('analytical_method', {})
    if str(am.get('endogeneity_addressed', '0')).startswith('0'):
        if am.get('endogeneity_method') not in (None, '', 'NA'):
            am['endogeneity_method'] = 'NA'

    # Check for page numbers in extraction_notes
    notes = data.get('extraction_notes', '')
    if not notes or notes == 'NR':
        warnings.append('extraction_notes is empty - page numbers missing')
    elif 'Missing data:' not in notes:
        warnings.append('Missing data page reference not documented in extraction_notes')

    return data, warnings


# ---------------------------------------------------------------------------
# Helper: Clean coded values
# ---------------------------------------------------------------------------

_CODE_STRIP_RE = re.compile(r'^(\d+)\s*[=:]\s*.+$')


def clean_coded_values(data: Any) -> Any:
    """
    Recursively strip '1=Survey' style values down to just '1'.
    Also replaces empty strings with 'NR' for coded fields.
    """
    if isinstance(data, dict):
        return {k: clean_coded_values(v) for k, v in data.items()}
    if isinstance(data, list):
        return [clean_coded_values(v) for v in data]
    if isinstance(data, str):
        m = _CODE_STRIP_RE.match(data.strip())
        if m:
            return m.group(1)
    return data

# ---------------------------------------------------------------------------
# Helper: Flatten to CSV row
# ---------------------------------------------------------------------------

def flatten_to_csv_row(result: Dict) -> Dict[str, Any]:
    """Flatten nested extraction JSON into a single flat dict for CSV."""
    row: Dict[str, Any] = {}

    row['paper_id'] = result.get('paper_id', '')
    row['filename'] = result.get('filename', '')

    # Classification
    cls = result.get('classification', {})
    row['category'] = cls.get('classification', '')
    row['confidence'] = cls.get('confidence', '')
    row['review_flag'] = cls.get('review_flag', False)

    # Paper identification
    pid = result.get('paper_identification', {})
    for k in ['title', 'authors', 'year', 'journal', 'doi']:
        row[k] = pid.get(k, '')

    # Core RQ
    rq = result.get('core_research_question', {})
    for k in ['rq_summary', 'num_hypotheses', 'primary_relationship',
              'relationship_direction']:
        row[k] = rq.get(k, '')

    # DV
    dv = result.get('dependent_variable', {})
    for k in ['dv_name', 'dv_construct', 'dv_measurement', 'dv_source',
              'dv_type', 'dv_num']:
        row[k] = dv.get(k, '')

    # IV
    iv = result.get('independent_variable', {})
    for k in ['iv_name', 'iv_construct', 'iv_measurement', 'iv_source',
              'iv_type', 'iv_num']:
        row[k] = iv.get(k, '')

    # Mediators
    med = result.get('mediating_variables', {})
    for k in ['mediator_present', 'mediator_name', 'mediator_construct',
              'mediator_measurement', 'mediation_method']:
        row[k] = med.get(k, '')

    # Moderators
    mod = result.get('moderating_variables', {})
    for k in ['moderator_present', 'moderator_name', 'moderator_construct',
              'moderator_measurement', 'moderation_method']:
        row[k] = mod.get(k, '')

    # Controls
    ctrl = result.get('control_variables', {})
    for k in ['control_num', 'control_list', 'control_justified']:
        row[k] = ctrl.get(k, '')

    # Sample & Data
    sd = result.get('sample_data', {})
    for k in ['sample_size', 'sample_context', 'data_type', 'data_source_primary',
              'unit_of_analysis', 'time_period']:
        row[k] = sd.get(k, '')

    # Analytical Method
    am = result.get('analytical_method', {})
    for k in ['model_type', 'model_type_other', 'endogeneity_addressed',
              'endogeneity_method', 'robustness_checks']:
        row[k] = am.get(k, '')

    # Missing Data
    md = result.get('missing_data_handling', {})
    for k in ['missing_mentioned', 'missing_rate_reported', 'missing_rate_value',
              'missing_variables', 'missing_handling', 'missing_handling_other',
              'missing_justified', 'missing_pattern_tested', 'missing_pattern_result',
              'missing_sensitivity']:
        row[k] = md.get(k, '')

    # Replication
    rep = result.get('replication_potential', {})
    for k in ['data_available', 'code_available', 'software_reported',
              'software_name', 'replication_feasibility']:
        row[k] = rep.get(k, '')

    row['extraction_notes'] = result.get('extraction_notes', '')

    # Stringify any lists/dicts that slipped through
    for k, v in row.items():
        if isinstance(v, (list, dict)):
            row[k] = json.dumps(v, ensure_ascii=False)

    return row

# ===========================================================================
# Classification
# ===========================================================================

CLASSIFICATION_SYSTEM = (
    'You are an expert in management research methodology.\n\n'
    'Classify the paper into exactly ONE category using this decision tree:\n\n'
    'Step 1: Does it have empirical data?\n'
    '  No → Is it theory/conceptual? → "Conceptual/Theory"\n'
    '       Is it out of scope? → "Not Management Research"\n'
    '  Yes → Continue to Step 2\n\n'
    'Step 2: Does it use regression or econometric models as PRIMARY analysis?\n'
    '  (OLS, logit, probit, fixed effects, panel regression, DID, IV/2SLS, GMM, Heckman, '
    'negative binomial, Poisson, survival analysis, etc.)\n'
    '  Yes → "Empirical Quantitative (Regression-Based)"\n'
    '  No → Continue to Step 3\n\n'
    'Step 3: Is the primary method quantitative?\n'
    '  Yes → "Empirical Quantitative (Other)"\n'
    '  (Examples: experiments without regression, ML classification, simulation, '
    'agent-based modeling, meta-analysis, pure SEM, network analysis)\n'
    '  No → "Empirical Qualitative"\n'
    '  (Examples: case studies, interviews, ethnography, grounded theory)\n\n'
    'IMPORTANT: Papers that run experiments BUT analyze results with regression '
    'should be classified as "Empirical Quantitative (Regression-Based)".\n\n'
    'Confidence:\n'
    '  1 = High: Clear methods section with explicit model specification\n'
    '  2 = Medium: Methods present but ambiguous\n'
    '  3 = Low: Difficult to determine, needs manual review\n\n'
    'Respond with valid JSON only.'
)


def classify_paper(text: str, sections: Dict[str, str]) -> Dict:
    abstract = sections.get('preamble', text[:3000])[:2500]
    intro = get_section_text(sections, ['INTRODUCTION'], max_chars=1500)
    method_preview = get_section_text(
        sections,
        ['METHOD', 'EMPIRICAL', 'DATA', 'ANALYS', 'ESTIMATION', 'RESULT'],
        max_chars=2000,
        fallback_start_frac=0.35,
        fallback_end_frac=0.6,
    )

    user_prompt = (
        'Classify this management research paper using the decision tree.\n\n'
        f'ABSTRACT / PREAMBLE:\n{abstract}\n\n'
        f'INTRODUCTION (excerpt):\n{intro}\n\n'
        f'METHOD / RESULTS SECTION (excerpt):\n{method_preview}\n\n'
        'Return JSON:\n'
        '{\n'
        '  "classification": "<exact category name from the 5 options>",\n'
        '  "confidence": <1 or 2 or 3>,\n'
        '  "reasoning": "<1-2 sentences: what method does the paper use?>",\n'
        '  "review_flag": <true if borderline or uncertain, false otherwise>,\n'
        '  "flag_reason": "<explanation if flagged, else empty string>"\n'
        '}'
    )

    result = call_ollama_json(CLASSIFICATION_SYSTEM, user_prompt)
    if result is None:
        return {
            'classification': 'EXTRACTION_FAILED',
            'confidence': 3,
            'reasoning': 'LLM call failed',
            'review_flag': True,
            'flag_reason': 'LLM call failed',
        }
    return result

# ===========================================================================
# Extraction passes  (only for regression-based papers)
# ===========================================================================

# --- Pass 1: Paper Identification + Core RQ --------------------------------

PASS1_SYSTEM = (
    'You are extracting bibliographic information and the core research question '
    'from a management research paper.\n\n'
    + CODING_RULES
)


def extract_pass1(sections: Dict[str, str]) -> Optional[Dict]:
    preamble = sections.get('preamble', '')[:3000]
    intro = get_section_text(sections, ['INTRODUCTION'], max_chars=2000)
    hyp = get_section_text(sections, ['HYPOTHES', 'THEORY', 'CONCEPTUAL'], max_chars=1500)

    prompt = (
        f'PREAMBLE (abstract, authors, keywords):\n{preamble}\n\n'
        f'INTRODUCTION:\n{intro}\n\n'
        f'THEORY / HYPOTHESES (excerpt):\n{hyp}\n\n'
        'INSTRUCTIONS:\n'
        '- authors: Last names ONLY, comma-separated, exactly as on paper\n'
        '- year: Publication year (4 digits)\n'
        '- rq_summary: ONE specific sentence about THIS paper\'s actual research question\n'
        '- primary_relationship: Use the actual variable names from the paper\n'
        '- relationship_direction: Code based on HYPOTHESIS, not empirical result\n'
        '  1=Positive, 2=Negative, 3=Curvilinear (U-shaped/inverted-U), 4=No direction\n'
        '- num_hypotheses: Count ALL numbered hypotheses (H1, H2, H2a, H2b = 4)\n'
        '- page_references: For every piece of information, note the page number where you found it. '
        'Look for page numbers in the text (e.g., "Page X", footers/headers). '
        'If page numbers are not visible, use section names (e.g., "Abstract", "Introduction").\n\n'
        'Return JSON:\n'
        '{\n'
        '  "paper_identification": {\n'
        '    "title": "<full paper title, exact>",\n'
        '    "authors": "<last names only, comma-separated>",\n'
        '    "year": "<4-digit year>",\n'
        '    "journal": "<abbreviation: SMJ, AMJ, ASQ, OS, JOM, etc.>",\n'
        '    "doi": "<DOI if found, else NR>"\n'
        '  },\n'
        '  "core_research_question": {\n'
        '    "rq_summary": "<one specific sentence>",\n'
        '    "num_hypotheses": <integer>,\n'
        '    "primary_relationship": "<actual X variable name -> actual Y variable name>",\n'
        '    "relationship_direction": "<just the number: 1, 2, 3, or 4>",\n'
        '    "page_references": {\n'
        '      "rq_location": "<page or section where RQ is stated>",\n'
        '      "hypotheses_location": "<page or section where hypotheses appear>"\n'
        '    }\n'
        '  }\n'
        '}'
    )
    return call_ollama_json(PASS1_SYSTEM, prompt)


# --- Pass 2: DV / IV / Mediators / Moderators ------------------------------

PASS2_SYSTEM = (
    'You are extracting variable information from a management research paper.\n\n'
    + CODING_RULES +
    '\nCODING SCHEMES (output ONLY the number):\n'
    'Data Source: 1=Survey, 2=Archival, 3=Content analysis, 4=Experiment, 5=Other\n'
    'Variable Type: 1=Continuous, 2=Binary, 3=Count, 4=Ordinal, 5=Categorical\n'
    'Mediation Method: 1=Baron&Kenny, 2=Sobel, 3=Bootstrap, 4=SEM, 5=Other, NA=none\n'
    'Moderation Method: 1=Interaction term, 2=Subgroup, 3=Both, 4=Other, NA=none\n'
)


def extract_pass2(sections: Dict[str, str]) -> Optional[Dict]:
    method_text = get_section_text(
        sections,
        ['METHOD', 'EMPIRICAL', 'DATA', 'VARIABLE', 'MEASURES', 'RESEARCH DESIGN'],
        max_chars=6000,
        fallback_start_frac=0.3,
        fallback_end_frac=0.65,
    )
    hyp_text = get_section_text(
        sections, ['HYPOTHES', 'THEORY', 'CONCEPTUAL'], max_chars=2000,
    )

    prompt = (
        f'METHODS / VARIABLES SECTION:\n{method_text}\n\n'
        f'HYPOTHESES SECTION (for context):\n{hyp_text}\n\n'
        'INSTRUCTIONS:\n'
        '- Extract the PRIMARY DV and IV (the main hypothesis variables)\n'
        '- dv_name / iv_name: Copy the EXACT variable name from the regression table header\n'
        '- dv_measurement / iv_measurement: Be SPECIFIC. Include formulas, data sources, scale items.\n'
        '  BAD: "firm performance"   GOOD: "ROA = Net income / Total assets, from Compustat"\n'
        '  BAD: "move quality"   GOOD: "Win probability of position evaluated by AlphaGo, range 0-1"\n'
        '- All coded fields: Output ONLY the number (e.g., "2" not "2=Archival")\n'
        '- A mediator explains HOW X affects Y (X -> M -> Y). Do NOT confuse with controls.\n'
        '- A moderator changes the STRENGTH of X->Y (interaction effect).\n'
        '- If no mediation: ALL mediator fields = "NA"\n'
        '- If no moderation: ALL moderator fields = "NA"\n'
        '- page_references: For every piece of information, note the page number where you found it. '
        'Look for page numbers in the text (e.g., "Page X", footers/headers). '
        'If page numbers are not visible, use section names (e.g., "Methods section", "Table 2").\n\n'
        'Return JSON:\n'
        '{\n'
        '  "dependent_variable": {\n'
        '    "dv_name": "<exact name from paper>",\n'
        '    "dv_construct": "<theoretical construct>",\n'
        '    "dv_measurement": "<specific operationalization with formulas/sources>",\n'
        '    "dv_source": "<number only: 1-5>",\n'
        '    "dv_type": "<number only: 1-5>",\n'
        '    "dv_num": <integer: total DVs in paper>\n'
        '  },\n'
        '  "independent_variable": {\n'
        '    "iv_name": "<exact name from paper>",\n'
        '    "iv_construct": "<theoretical construct>",\n'
        '    "iv_measurement": "<specific operationalization>",\n'
        '    "iv_source": "<number only: 1-5>",\n'
        '    "iv_type": "<number only: 1-5>",\n'
        '    "iv_num": <integer: total IVs>\n'
        '  },\n'
        '  "mediating_variables": {\n'
        '    "mediator_present": "<0 or 1>",\n'
        '    "mediator_name": "<names or NA>",\n'
        '    "mediator_construct": "<constructs or NA>",\n'
        '    "mediator_measurement": "<operationalization or NA>",\n'
        '    "mediation_method": "<number 1-5 or NA>"\n'
        '  },\n'
        '  "moderating_variables": {\n'
        '    "moderator_present": "<0 or 1>",\n'
        '    "moderator_name": "<names or NA>",\n'
        '    "moderator_construct": "<constructs or NA>",\n'
        '    "moderator_measurement": "<operationalization or NA>",\n'
        '    "moderation_method": "<number 1-4 or NA>"\n'
        '  },\n'
        '  "page_references": {\n'
        '    "dv_measurement": "<page/section where DV is defined>",\n'
        '    "iv_measurement": "<page/section where IV is defined>",\n'
        '    "mediator_info": "<page/section for mediator info, or NA>",\n'
        '    "moderator_info": "<page/section for moderator info, or NA>"\n'
        '  }\n'
        '}'
    )
    return call_ollama_json(PASS2_SYSTEM, prompt, num_ctx=8192)


# --- Pass 3: Controls + Sample/Data ----------------------------------------

PASS3_SYSTEM = (
    'You are extracting control variables and sample/data information '
    'from a management research paper.\n\n'
    + CODING_RULES +
    '\nCODING SCHEMES (output ONLY the number):\n'
    'Data Type: 1=Cross-sectional, 2=Panel, 3=Time-series, 4=Mixed\n'
    'Unit of Analysis: 1=Individual, 2=Team, 3=Firm, 4=Industry, 5=Country, 6=Dyad, 7=Other\n'
    'Control Justified: 0=No justification, 1=Partial, 2=Full\n'
)


def extract_pass3(sections: Dict[str, str]) -> Optional[Dict]:
    data_text = get_section_text(
        sections,
        ['DATA', 'SAMPLE', 'METHOD', 'EMPIRICAL', 'VARIABLE', 'CONTROL', 'SETTING'],
        max_chars=6000,
        fallback_start_frac=0.3,
        fallback_end_frac=0.65,
    )

    prompt = (
        f'DATA / METHODS SECTION:\n{data_text}\n\n'
        'INSTRUCTIONS:\n'
        '- control_list: List ALL control variable names from the regression tables\n'
        '- control_num: Must match the count of items in control_list\n'
        '- sample_size: The final N used in the MAIN regression (look in table footer or results text). Must be a number.\n'
        '- sample_context: Industry, country, and time in one phrase\n'
        '- data_source_primary: Name the actual dataset(s) used\n'
        '- All coded fields: Output ONLY the number\n'
        '- If information not found, use "NR"\n'
        '- page_references: For every piece of information, note the page number where you found it. '
        'Look for page numbers in the text (e.g., "Page X", footers/headers). '
        'If page numbers are not visible, use section names (e.g., "Methods section", "Table 2").\n\n'
        'Return JSON:\n'
        '{\n'
        '  "control_variables": {\n'
        '    "control_num": <integer>,\n'
        '    "control_list": "<all control names, comma-separated>",\n'
        '    "control_justified": "<number only: 0, 1, or 2>"\n'
        '  },\n'
        '  "sample_data": {\n'
        '    "sample_size": "<integer N from main regression>",\n'
        '    "sample_context": "<industry, country, time period>",\n'
        '    "data_type": "<number only: 1-4>",\n'
        '    "data_source_primary": "<dataset name(s)>",\n'
        '    "unit_of_analysis": "<number only: 1-7>",\n'
        '    "time_period": "<years, e.g. 2005-2018, or NR>"\n'
        '  },\n'
        '  "page_references": {\n'
        '    "sample_info": "<page/section where sample size and context are described>"\n'
        '  }\n'
        '}'
    )
    return call_ollama_json(PASS3_SYSTEM, prompt, num_ctx=8192)


# --- Pass 4: Analytical Method ----------------------------------------------

PASS4_SYSTEM = (
    'You are extracting analytical method details from a management research paper.\n\n'
    + CODING_RULES +
    '\nCODING SCHEMES (output ONLY the number):\n'
    'Model Type: 1=OLS, 2=Logit/Probit, 3=FE, 4=RE, 5=GLS, 6=GMM, 7=HLM, 8=SEM, '
    '9=Count (Poisson/NegBin), 10=Heckman, 11=Other\n'
    'Endogeneity Method: 1=IV/2SLS, 2=Heckman, 3=PSM, 4=DID, 5=RDD, 6=GMM, '
    '7=Lag DV, 8=FE, 9=Multiple methods, 10=Other, NA=not addressed\n'
)


def extract_pass4(sections: Dict[str, str]) -> Optional[Dict]:
    method_text = get_section_text(
        sections,
        ['METHOD', 'EMPIRICAL', 'ANALYS', 'ESTIMATION', 'RESULT'],
        max_chars=5000,
        fallback_start_frac=0.4,
        fallback_end_frac=0.75,
    )

    prompt = (
        f'METHODS / RESULTS SECTION:\n{method_text}\n\n'
        'INSTRUCTIONS:\n'
        '- model_type: Identify the PRIMARY model in the main regression table.\n'
        '  If multiple models, choose the one testing the main hypothesis.\n'
        '- endogeneity_addressed: 1 ONLY if authors explicitly discuss and address endogeneity\n'
        '- endogeneity_method: If endogeneity_addressed=0, set to "NA"\n'
        '- robustness_checks: COUNT the number of distinct robustness/sensitivity tests\n'
        '  (alternative specifications, different samples, placebo tests, etc.)\n'
        '- All coded fields: Output ONLY the number\n'
        '- page_references: For every piece of information, note the page number where you found it. '
        'Look for page numbers in the text (e.g., "Page X", footers/headers). '
        'If page numbers are not visible, use section names (e.g., "Methods section", "Table 2").\n\n'
        'Return JSON:\n'
        '{\n'
        '  "analytical_method": {\n'
        '    "model_type": "<number only: 1-11>",\n'
        '    "model_type_other": "<description if model_type=11, else empty string>",\n'
        '    "endogeneity_addressed": "<0 or 1>",\n'
        '    "endogeneity_method": "<number 1-10 or NA>",\n'
        '    "robustness_checks": "<integer count>",\n'
        '    "page_references": {\n'
        '      "main_results": "<page/section where main regression results appear, e.g. Table 3>"\n'
        '    }\n'
        '  }\n'
        '}'
    )
    return call_ollama_json(PASS4_SYSTEM, prompt, num_ctx=8192)


# --- Pass 5: Missing Data Handling ------------------------------------------

PASS5_SYSTEM = (
    'You are extracting information about how missing data was handled in a '
    'management research paper. THIS IS THE MOST CRITICAL PART OF THE EXTRACTION.\n\n'
    + CODING_RULES +
    '\nCODING SCHEMES (output ONLY the number):\n'
    'Missing Handling: 1=Listwise deletion, 2=Pairwise deletion, 3=Mean substitution, '
    '4=Regression imputation, 5=MI (multiple imputation), 6=FIML, 7=EM, '
    '8=Hot-deck, 9=NR (not reported at all), 10=Other\n'
    'Missing Pattern: 1=MCAR, 2=MAR, 3=MNAR, NA=not tested\n'
)


def extract_pass5(full_text: str) -> Optional[Dict]:
    # Find paragraphs mentioning missing data
    paragraphs = full_text.split('\n\n')
    keywords = [
        'missing', 'listwise', 'pairwise', 'imputation', 'imputed',
        'attrition', 'incomplete', 'non-response', 'nonresponse',
        'dropped', 'excluded due to', 'removed due to', 'eliminated',
        'sample selection', 'MCAR', 'MAR', 'MNAR', 'multiple imputation',
        'expectation maximization', 'full information maximum likelihood',
        'complete case', 'complete observations', 'available data',
    ]
    relevant = []
    for p in paragraphs:
        lower = p.lower()
        if any(kw in lower for kw in keywords):
            relevant.append(p)

    context = '\n\n'.join(relevant)[:4000]
    if not context.strip():
        context = 'NO PASSAGES MENTIONING MISSING DATA WERE FOUND IN THIS PAPER.'

    prompt = (
        f'RELEVANT PASSAGES (keyword-searched from full paper):\n{context}\n\n'
        'INSTRUCTIONS - READ CAREFULLY:\n'
        '- missing_mentioned: Set to "1" if missing data is discussed ANYWHERE, '
        'even indirectly (e.g., "we excluded cases with incomplete data"). Set to "0" '
        'only if there is truly NO mention.\n'
        '- missing_rate_reported: "1" if paper reports a specific % or number of missing obs.\n'
        '- missing_rate_value: Copy the EXACT value if reported (e.g., "15%", '
        '"varies by variable: 5-20%", "453 observations"). Use "NR" if not reported.\n'
        '- missing_variables: Which specific variables had missing data? Use "NR" if not specified.\n'
        '- missing_handling: If paper says "we dropped/excluded observations with missing data" → code as "1" (listwise). '
        'If NO mention of missing data handling at all → code as "9" (NR).\n'
        '- missing_justified: "1" only if they explain WHY they chose this approach.\n'
        '- missing_pattern_tested: "1" if they ran Little\'s MCAR test or compared missing vs complete cases.\n'
        '- missing_sensitivity: "1" if they tested whether results change with different missing data approaches.\n'
        '- All coded fields: Output ONLY the number.\n'
        '- page_references: For every piece of information, note the page number where you found it. '
        'Look for page numbers in the text (e.g., "Page X", footers/headers). '
        'If page numbers are not visible, use section names (e.g., "Methods section", "footnote 3"). '
        'If missing data is NOT mentioned anywhere, set missing_data_discussion to "Not mentioned".\n\n'
        'Return JSON:\n'
        '{\n'
        '  "missing_data_handling": {\n'
        '    "missing_mentioned": "<0 or 1>",\n'
        '    "missing_rate_reported": "<0 or 1>",\n'
        '    "missing_rate_value": "<exact value or NR>",\n'
        '    "missing_variables": "<variable names or NR>",\n'
        '    "missing_handling": "<number only: 1-10>",\n'
        '    "missing_handling_other": "<description if 10, else empty string>",\n'
        '    "missing_justified": "<0 or 1>",\n'
        '    "missing_pattern_tested": "<0 or 1>",\n'
        '    "missing_pattern_result": "<number 1-3 or NA>",\n'
        '    "missing_sensitivity": "<0 or 1>",\n'
        '    "page_references": {\n'
        '      "missing_data_discussion": "<page/section where missing data is discussed, or Not mentioned>"\n'
        '    }\n'
        '  }\n'
        '}'
    )
    return call_ollama_json(PASS5_SYSTEM, prompt)


# --- Pass 6: Replication Potential ------------------------------------------

PASS6_SYSTEM = (
    'You are assessing the replication potential of a management research paper.\n\n'
    + CODING_RULES +
    '\nCODING SCHEMES (output ONLY the number):\n'
    'Data Available: 0=No/not mentioned, 1=Open access, 2=Upon request, 3=Proprietary but accessible\n'
    'Replication Feasibility: 1=High (public data + code), 2=Medium (data available, no code), '
    '3=Low (proprietary data), 4=Not feasible\n'
)


def extract_pass6(sections: Dict[str, str], full_text: str) -> Optional[Dict]:
    da_text = get_section_text(
        sections, ['DATA AVAILABILITY', 'CONCLUSION', 'DISCUSSION'], max_chars=2000,
    )
    # Also search for replication-related keywords
    paragraphs = full_text.split('\n\n')
    extra = [
        p for p in paragraphs
        if any(kw in p.lower() for kw in [
            'data availab', 'replicat', 'proprietary', 'publicly available',
            'upon request', 'repository', 'code availab', 'supplementary',
            'stata', 'python', ' r ', 'sas ', 'spss',
        ])
    ]
    extra_text = '\n\n'.join(extra)[:1500]

    prompt = (
        f'DATA AVAILABILITY / DISCUSSION:\n{da_text}\n\n'
        f'ADDITIONAL RELEVANT PASSAGES:\n{extra_text}\n\n'
        'INSTRUCTIONS:\n'
        '- data_available: Look for a "Data Availability Statement" section. '
        'If no mention at all, code as "0".\n'
        '- code_available: "1" ONLY if authors explicitly share analysis code/scripts.\n'
        '- software_reported: "1" if the paper mentions which software was used for analysis.\n'
        '- software_name: Copy the exact name and version (e.g., "Stata 17", "R 4.2"). '
        'Use "NR" if software not mentioned.\n'
        '- replication_feasibility: Consider data access + code + documentation together.\n'
        '- All coded fields: Output ONLY the number.\n'
        '- page_references: For every piece of information, note the page number where you found it. '
        'Look for page numbers in the text (e.g., "Page X", footers/headers). '
        'If page numbers are not visible, use section names (e.g., "Data Availability section").\n\n'
        'Return JSON:\n'
        '{\n'
        '  "replication_potential": {\n'
        '    "data_available": "<number only: 0-3>",\n'
        '    "code_available": "<0 or 1>",\n'
        '    "software_reported": "<0 or 1>",\n'
        '    "software_name": "<exact name+version or NR>",\n'
        '    "replication_feasibility": "<number only: 1-4>",\n'
        '    "page_references": {\n'
        '      "software_mentioned": "<page/section where software is mentioned, or NR>"\n'
        '    }\n'
        '  }\n'
        '}'
    )
    return call_ollama_json(PASS6_SYSTEM, prompt)


# --- Basic Pass: Paper ID + RQ (for non-regression empirical papers) -------

BASIC_SYSTEM = (
    'You are extracting basic bibliographic and research information '
    'from a management research paper.\n\n'
    + CODING_RULES
)


def extract_basic(sections: Dict[str, str]) -> Optional[Dict]:
    """Lightweight extraction for non-regression papers: ID + RQ + sample basics."""
    preamble = sections.get('preamble', '')[:3000]
    intro = get_section_text(sections, ['INTRODUCTION'], max_chars=1500)
    method = get_section_text(
        sections,
        ['METHOD', 'DATA', 'SAMPLE', 'EMPIRICAL', 'RESEARCH DESIGN', 'SETTING'],
        max_chars=2000,
        fallback_start_frac=0.3,
        fallback_end_frac=0.6,
    )

    prompt = (
        f'PREAMBLE (abstract, authors, keywords):\n{preamble}\n\n'
        f'INTRODUCTION:\n{intro}\n\n'
        f'METHOD / DATA (excerpt):\n{method}\n\n'
        'Extract basic information about this paper.\n\n'
        'Return JSON:\n'
        '{\n'
        '  "paper_identification": {\n'
        '    "title": "<full paper title>",\n'
        '    "authors": "<last names only, comma-separated>",\n'
        '    "year": "<4-digit year>",\n'
        '    "journal": "<abbreviation: SMJ, AMJ, ASQ, OS, etc.>",\n'
        '    "doi": "<DOI if found, else NR>"\n'
        '  },\n'
        '  "core_research_question": {\n'
        '    "rq_summary": "<one specific sentence about the research question>",\n'
        '    "num_hypotheses": "<integer or 0 if none>",\n'
        '    "primary_relationship": "<X -> Y or NA>",\n'
        '    "relationship_direction": "<1=Positive, 2=Negative, 3=Curvilinear, 4=No direction>"\n'
        '  },\n'
        '  "sample_data": {\n'
        '    "sample_size": "<N or NR>",\n'
        '    "sample_context": "<industry, country, time or NR>",\n'
        '    "data_type": "<1=Cross-sectional, 2=Panel, 3=Time-series, 4=Mixed, or NR>",\n'
        '    "data_source_primary": "<dataset name(s) or NR>",\n'
        '    "unit_of_analysis": "<1=Individual, 2=Team, 3=Firm, 4=Industry, 5=Country, 6=Dyad, 7=Other, or NR>",\n'
        '    "time_period": "<years or NR>"\n'
        '  }\n'
        '}'
    )
    return call_ollama_json(BASIC_SYSTEM, prompt)


# ===========================================================================
# Review flag computation
# ===========================================================================

# Fields that should be populated for each paper category
_REGRESSION_FIELDS = [
    'title', 'authors', 'year', 'journal', 'doi',
    'rq_summary', 'num_hypotheses', 'primary_relationship',
    'dv_name', 'dv_construct', 'dv_measurement',
    'iv_name', 'iv_construct', 'iv_measurement',
    'sample_size', 'sample_context', 'data_type', 'data_source_primary',
    'model_type', 'missing_mentioned', 'missing_handling',
]

_EMPIRICAL_FIELDS = [
    'title', 'authors', 'year', 'journal', 'doi',
    'rq_summary', 'sample_size', 'sample_context', 'data_source_primary',
]


def compute_review_flag(flat_row: Dict, category: str) -> Tuple[bool, str]:
    """
    Compute review_flag based on how many expected fields are empty/NR.
    Returns (flag, reason).
    """
    if category == REGRESSION_CATEGORY:
        check_fields = _REGRESSION_FIELDS
        threshold = 0.25  # flag if >25% empty
    elif 'Empirical' in category:
        check_fields = _EMPIRICAL_FIELDS
        threshold = 0.30
    else:
        # Conceptual/Theory: just need title/authors/year
        check_fields = ['title', 'authors', 'year', 'journal']
        threshold = 0.50

    empty = 0
    missing_list = []
    for f in check_fields:
        val = flat_row.get(f, '')
        if val in (None, '', 'NR', 'NA'):
            empty += 1
            missing_list.append(f)

    ratio = empty / len(check_fields) if check_fields else 0
    if ratio > threshold:
        reason = f'{empty}/{len(check_fields)} key fields empty ({ratio:.0%}): {", ".join(missing_list[:5])}'
        return True, reason
    return False, ''


# ---------------------------------------------------------------------------
# Helper: Aggregate extraction notes from page references
# ---------------------------------------------------------------------------

def aggregate_extraction_notes(result: Dict) -> str:
    """Compile extraction_notes from all page_references in the result."""
    notes = []

    # Pass 1: RQ
    rq_refs = result.get('core_research_question', {}).get('page_references', {})
    if rq_refs:
        if rq_refs.get('rq_location'):
            notes.append(f"RQ: {rq_refs['rq_location']}")
        if rq_refs.get('hypotheses_location'):
            notes.append(f"Hypotheses: {rq_refs['hypotheses_location']}")

    # Pass 2: Variables
    var_refs = result.get('page_references', {})
    if var_refs.get('dv_measurement'):
        notes.append(f"DV measurement: {var_refs['dv_measurement']}")
    if var_refs.get('iv_measurement'):
        notes.append(f"IV measurement: {var_refs['iv_measurement']}")
    if var_refs.get('mediator_info') and var_refs['mediator_info'] != 'NA':
        notes.append(f"Mediators: {var_refs['mediator_info']}")
    if var_refs.get('moderator_info') and var_refs['moderator_info'] != 'NA':
        notes.append(f"Moderators: {var_refs['moderator_info']}")

    # Pass 3: Sample
    if var_refs.get('sample_info'):
        notes.append(f"Sample: {var_refs['sample_info']}")

    # Pass 4: Results
    am_refs = result.get('analytical_method', {}).get('page_references', {})
    if am_refs.get('main_results'):
        notes.append(f"Main results: {am_refs['main_results']}")

    # Pass 5: Missing Data (CRITICAL)
    md_refs = result.get('missing_data_handling', {}).get('page_references', {})
    if md_refs and md_refs.get('missing_data_discussion'):
        notes.append(f"Missing data: {md_refs['missing_data_discussion']}")
    else:
        notes.append("Missing data: Not mentioned")

    # Pass 6: Replication
    rep_refs = result.get('replication_potential', {}).get('page_references', {})
    if rep_refs:
        if rep_refs.get('software_mentioned') and rep_refs['software_mentioned'] != 'NR':
            notes.append(f"Software: {rep_refs['software_mentioned']}")

    # Add any validation warnings
    if result.get('_warnings'):
        notes.append(f"Warnings: {'; '.join(result['_warnings'][:3])}")

    return ' | '.join(notes) if notes else 'NR'


# ===========================================================================
# Orchestration
# ===========================================================================

def extract_and_clean(pdf_path: Path, cache_dir: Path) -> str:
    """Extract text from PDF, clean watermarks, use cache when available."""
    cached = cache_dir / (pdf_path.stem + '.txt')
    if cached.exists():
        raw = cached.read_text(encoding='utf-8')
    else:
        raw = read_pdf(str(pdf_path))
        raw = normalize_text(raw)
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(raw, encoding='utf-8')

    return clean_watermarks(raw)


def process_paper(
    pdf_path: Path,
    cache_dir: Path,
    extract_dir: Path,
    skip_existing: bool = True,
) -> Dict:
    """Full pipeline for one paper: classify, then extract if regression-based."""
    paper_id = pdf_path.stem[:4]
    json_path = extract_dir / f'{paper_id}_extraction.json'

    if skip_existing and json_path.exists():
        logging.info('[%s] Skipping (already extracted)', paper_id)
        with open(json_path, encoding='utf-8') as f:
            return json.load(f)

    start = time.time()
    log = {
        'paper_id': paper_id,
        'filename': pdf_path.name,
        'start_time': datetime.now().isoformat(),
    }

    # --- Text extraction ---
    logging.info('[%s] Extracting text...', paper_id)
    text = extract_and_clean(pdf_path, cache_dir)
    log['chars'] = len(text)

    if len(text) < 1000:
        logging.error('[%s] Insufficient text (%d chars)', paper_id, len(text))
        log['status'] = 'FAILED_TEXT'
        result = {'paper_id': paper_id, 'filename': pdf_path.name,
                  'status': 'FAILED_TEXT', '_log': log}
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return result

    # --- Section detection ---
    sections = detect_sections(text)
    log['sections_found'] = list(sections.keys())
    logging.info('[%s] Sections: %s', paper_id, ', '.join(sections.keys()))

    # --- Classification ---
    logging.info('[%s] Classifying...', paper_id)
    classification = classify_paper(text, sections)
    log['classification'] = classification.get('classification', 'UNKNOWN')
    log['confidence'] = classification.get('confidence', 3)
    logging.info('[%s] → %s (confidence=%s)', paper_id,
                 log['classification'], log['confidence'])

    result: Dict[str, Any] = {
        'paper_id': paper_id,
        'filename': pdf_path.name,
        'classification': classification,
    }

    # --- Full extraction (regression-based only) ---
    if classification.get('classification') == REGRESSION_CATEGORY:
        logging.info('[%s] Running full extraction (6 passes)...', paper_id)

        passes = [
            ('pass1_id_rq',        lambda: extract_pass1(sections)),
            ('pass2_variables',    lambda: extract_pass2(sections)),
            ('pass3_controls',     lambda: extract_pass3(sections)),
            ('pass4_method',       lambda: extract_pass4(sections)),
            ('pass5_missing',      lambda: extract_pass5(text)),
            ('pass6_replication',  lambda: extract_pass6(sections, text)),
        ]

        for pass_name, pass_fn in passes:
            logging.info('[%s]   %s ...', paper_id, pass_name)
            pass_result = pass_fn()
            if pass_result is None:
                log[f'{pass_name}_status'] = 'FAILED'
                logging.warning('[%s]   %s FAILED', paper_id, pass_name)
            else:
                result.update(pass_result)
                log[f'{pass_name}_status'] = 'OK'

        # Post-process: strip "1=Survey" → "1" style values
        result = clean_coded_values(result)

        result, warnings = validate_extraction(result, paper_id)
        log['warnings'] = warnings
        result['_warnings'] = warnings
        if warnings:
            logging.warning('[%s] Validation warnings: %s', paper_id, warnings)
    else:
        # Run basic extraction for non-regression empirical papers
        category = classification.get('classification', '')
        if 'Empirical' in category:
            logging.info('[%s] Running basic extraction (1 pass)...', paper_id)
            basic_result = extract_basic(sections)
            if basic_result:
                result.update(basic_result)
                result = clean_coded_values(result)
                log['pass_basic_status'] = 'OK'
            else:
                log['pass_basic_status'] = 'FAILED'
        else:
            # Conceptual/Theory: extract just title/authors from preamble
            logging.info('[%s] Running basic extraction (1 pass)...', paper_id)
            basic_result = extract_basic(sections)
            if basic_result:
                # Only keep paper_identification and core_research_question
                for key in ('paper_identification', 'core_research_question'):
                    if key in basic_result:
                        result[key] = basic_result[key]
                result = clean_coded_values(result)
                log['pass_basic_status'] = 'OK'
            else:
                log['pass_basic_status'] = 'FAILED'

    elapsed = time.time() - start
    log['elapsed_seconds'] = round(elapsed, 1)
    log['status'] = 'COMPLETED'
    result['_log'] = log
    result['extraction_notes'] = aggregate_extraction_notes(result)

    # Compute review_flag based on field completeness
    flat = flatten_to_csv_row(result)
    category = classification.get('classification', '')
    review_flag, flag_reason = compute_review_flag(flat, category)
    result['classification']['review_flag'] = review_flag
    if flag_reason:
        result['classification']['flag_reason'] = flag_reason

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logging.info('[%s] Done (%.1fs)%s', paper_id, elapsed,
                 ' [FLAGGED]' if review_flag else '')
    return result


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Extract structured data from management research papers',
    )
    parser.add_argument('--input', '-i', required=True,
                        help='Input folder with PDF papers')
    parser.add_argument('--output', '-o', default='output',
                        help='Output folder (default: output)')
    parser.add_argument('--limit', '-n', type=int, default=0,
                        help='Only process first N papers (0 = all)')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                        help='Skip papers with existing extraction JSON (default)')
    parser.add_argument('--no-skip', dest='skip_existing', action='store_false',
                        help='Re-process all papers')
    parser.add_argument('--model', default=None,
                        help='Override Ollama model (default: llama3.1:8b)')
    parser.add_argument('--num-ctx', type=int, default=None,
                        help='Override context window size (default: 8192)')
    parser.add_argument('--workers', '-w', type=int, default=1,
                        help='Number of parallel workers (default: 1)')
    parser.add_argument('--log-level', default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s %(levelname)-7s %(message)s',
        datefmt='%H:%M:%S',
    )

    global OLLAMA_MODEL, NUM_CTX
    if args.model:
        OLLAMA_MODEL = args.model
    if args.num_ctx:
        NUM_CTX = args.num_ctx

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    cache_dir = out_dir / 'processed'
    extract_dir = out_dir / 'extractions'
    cache_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(in_dir.glob('*.pdf'))
    if args.limit > 0:
        pdfs = pdfs[:args.limit]

    workers = max(1, args.workers)
    logging.info('Processing %d papers  model=%s  num_ctx=%d  workers=%d',
                 len(pdfs), OLLAMA_MODEL, NUM_CTX, workers)

    all_results: List[Dict] = []
    log_rows: List[Dict] = []

    from tqdm import tqdm

    if workers == 1:
        for pdf_path in tqdm(pdfs, desc='Papers'):
            result = process_paper(pdf_path, cache_dir, extract_dir, args.skip_existing)
            all_results.append(result)
            log_rows.append(result.get('_log', {}))
    else:
        # Parallel processing — results may arrive out of order
        futures_map: Dict = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for pdf_path in pdfs:
                fut = executor.submit(
                    process_paper, pdf_path, cache_dir, extract_dir, args.skip_existing,
                )
                futures_map[fut] = pdf_path

            with tqdm(total=len(pdfs), desc='Papers') as pbar:
                for fut in as_completed(futures_map):
                    try:
                        result = fut.result()
                    except Exception as exc:
                        pdf_path = futures_map[fut]
                        logging.error('Paper %s raised: %s', pdf_path.name, exc)
                        result = {
                            'paper_id': pdf_path.stem[:4],
                            'filename': pdf_path.name,
                            'classification': {'classification': 'EXTRACTION_FAILED',
                                               'confidence': 3, 'review_flag': True},
                            '_log': {'paper_id': pdf_path.stem[:4], 'status': 'ERROR',
                                     'error': str(exc)},
                        }
                    all_results.append(result)
                    log_rows.append(result.get('_log', {}))
                    pbar.update(1)

        # Sort by paper_id to restore order
        all_results.sort(key=lambda r: r.get('paper_id', ''))
        log_rows.sort(key=lambda r: r.get('paper_id', ''))

    # --- Classifications CSV (all papers) ---
    class_path = out_dir / 'classifications.csv'
    with open(class_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'paper_id', 'filename', 'classification', 'confidence',
            'reasoning', 'review_flag',
        ])
        writer.writeheader()
        for r in all_results:
            cls = r.get('classification', {})
            writer.writerow({
                'paper_id': r.get('paper_id', ''),
                'filename': r.get('filename', ''),
                'classification': cls.get('classification', ''),
                'confidence': cls.get('confidence', ''),
                'reasoning': cls.get('reasoning', ''),
                'review_flag': cls.get('review_flag', ''),
            })
    logging.info('Wrote %s', class_path)

    # --- Extractions CSV (all papers) ---
    regression = [
        r for r in all_results
        if r.get('classification', {}).get('classification') == REGRESSION_CATEGORY
    ]
    csv_rows = [flatten_to_csv_row(r) for r in all_results]
    if csv_rows:
        csv_path = out_dir / 'extractions.csv'
        fieldnames = list(csv_rows[0].keys())
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in csv_rows:
                writer.writerow(row)
        logging.info('Wrote %d rows to %s', len(csv_rows), csv_path)

    # --- Extraction log CSV ---
    log_path = out_dir / 'extraction_log.csv'
    if log_rows:
        all_keys: set = set()
        for row in log_rows:
            all_keys.update(row.keys())
        fieldnames_log = sorted(all_keys)
        with open(log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames_log, extrasaction='ignore')
            writer.writeheader()
            for row in log_rows:
                csv_row = {}
                for k, v in row.items():
                    csv_row[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                writer.writerow(csv_row)
    logging.info('Wrote %s', log_path)

    # --- Summary ---
    from collections import Counter
    counts = Counter(
        r.get('classification', {}).get('classification', 'UNKNOWN')
        for r in all_results
    )
    print('\n=== Classification Summary ===')
    for cls, count in counts.most_common():
        print(f'  {cls}: {count}')
    print(f'\nRegression-based papers extracted: {len(regression)}')
    print(f'Outputs in: {out_dir}')


if __name__ == '__main__':
    main()
