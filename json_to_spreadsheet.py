#!/usr/bin/env python3
"""Batch convert JSON extraction files to CSV and/or XLSX."""
import json
import csv
import argparse
from pathlib import Path

# Fields in desired column order, grouped logically
FIELDS = [
    # Identification
    'paper_id', 'filename', 'category', 'confidence', 'review_flag',
    'title', 'authors', 'year', 'journal', 'doi',
    # Core RQ
    'rq_summary', 'num_hypotheses', 'primary_relationship', 'relationship_direction',
    # DV
    'dv_name', 'dv_construct', 'dv_measurement', 'dv_source', 'dv_type', 'dv_num',
    # IV
    'iv_name', 'iv_construct', 'iv_measurement', 'iv_source', 'iv_type', 'iv_num',
    # Mediators
    'mediator_present', 'mediator_name', 'mediator_construct',
    'mediator_measurement', 'mediation_method',
    # Moderators
    'moderator_present', 'moderator_name', 'moderator_construct',
    'moderator_measurement', 'moderation_method',
    # Controls
    'control_num', 'control_list', 'control_justified',
    # Sample & Data
    'sample_size', 'sample_context', 'data_type', 'data_source_primary',
    'unit_of_analysis', 'time_period',
    # Analytical Method
    'model_type', 'model_type_other', 'endogeneity_addressed',
    'endogeneity_method', 'robustness_checks',
    # Missing Data
    'missing_mentioned', 'missing_rate_reported', 'missing_rate_value',
    'missing_variables', 'missing_handling', 'missing_handling_other',
    'missing_justified', 'missing_pattern_tested', 'missing_pattern_result',
    'missing_sensitivity',
    # Replication
    'data_available', 'code_available', 'software_reported', 'software_name',
    'replication_feasibility',
    # Notes
    'extraction_notes',
]

# Map from nested JSON paths to flat field names
SECTION_MAP = {
    'classification': {
        'classification': 'category',
        'confidence': 'confidence',
        'review_flag': 'review_flag',
    },
    'paper_identification': {
        'title': 'title', 'authors': 'authors', 'year': 'year',
        'journal': 'journal', 'doi': 'doi',
    },
    'core_research_question': {
        'rq_summary': 'rq_summary', 'num_hypotheses': 'num_hypotheses',
        'primary_relationship': 'primary_relationship',
        'relationship_direction': 'relationship_direction',
    },
    'dependent_variable': {
        'dv_name': 'dv_name', 'dv_construct': 'dv_construct',
        'dv_measurement': 'dv_measurement', 'dv_source': 'dv_source',
        'dv_type': 'dv_type', 'dv_num': 'dv_num',
    },
    'independent_variable': {
        'iv_name': 'iv_name', 'iv_construct': 'iv_construct',
        'iv_measurement': 'iv_measurement', 'iv_source': 'iv_source',
        'iv_type': 'iv_type', 'iv_num': 'iv_num',
    },
    'mediating_variables': {
        'mediator_present': 'mediator_present', 'mediator_name': 'mediator_name',
        'mediator_construct': 'mediator_construct',
        'mediator_measurement': 'mediator_measurement',
        'mediation_method': 'mediation_method',
        'meditation_method': 'mediation_method',  # handle typo in key
    },
    'moderating_variables': {
        'moderator_present': 'moderator_present', 'moderator_name': 'moderator_name',
        'moderator_construct': 'moderator_construct',
        'moderator_measurement': 'moderator_measurement',
        'moderation_method': 'moderation_method',
    },
    'control_variables': {
        'control_num': 'control_num', 'control_list': 'control_list',
        'control_justified': 'control_justified',
    },
    'sample_data': {
        'sample_size': 'sample_size', 'sample_context': 'sample_context',
        'data_type': 'data_type', 'data_source_primary': 'data_source_primary',
        'unit_of_analysis': 'unit_of_analysis', 'time_period': 'time_period',
    },
    'analytical_method': {
        'model_type': 'model_type', 'model_type_other': 'model_type_other',
        'endogeneity_addressed': 'endogeneity_addressed',
        'endogeneity_method': 'endogeneity_method',
        'robustness_checks': 'robustness_checks',
    },
    'missing_data_handling': {
        'missing_mentioned': 'missing_mentioned',
        'missing_rate_reported': 'missing_rate_reported',
        'missing_rate_value': 'missing_rate_value',
        'missing_variables': 'missing_variables',
        'missing_handling': 'missing_handling',
        'missing_handling_other': 'missing_handling_other',
        'missing_justified': 'missing_justified',
        'missing_pattern_tested': 'missing_pattern_tested',
        'missing_pattern_result': 'missing_pattern_result',
        'missing_sensitivity': 'missing_sensitivity',
    },
    'replication_potential': {
        'data_available': 'data_available', 'code_available': 'code_available',
        'software_reported': 'software_reported', 'software_name': 'software_name',
        'replication_feasibility': 'replication_feasibility',
    },
}


def flatten(data: dict) -> dict:
    """Flatten nested extraction JSON into a single-level dict."""
    row = {f: '' for f in FIELDS}
    row['paper_id'] = data.get('paper_id', '')
    row['filename'] = data.get('filename', '')
    row['extraction_notes'] = data.get('extraction_notes', '')

    for section_key, field_map in SECTION_MAP.items():
        section = data.get(section_key, {})
        if not isinstance(section, dict):
            continue
        for src_key, dst_key in field_map.items():
            val = section.get(src_key)
            if val is not None:
                if isinstance(val, (list, dict)):
                    val = json.dumps(val, ensure_ascii=False)
                row[dst_key] = val

    return row


def write_csv(rows: list, path: Path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f'  CSV: {path}  ({len(rows)} rows)')


def write_xlsx(rows: list, path: Path):
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = 'Extractions'

    # Header row
    header_font = Font(bold=True, size=10)
    header_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')
    for col, field in enumerate(FIELDS, 1):
        cell = ws.cell(row=1, column=col, value=field)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal='center')

    # Data rows
    for row_idx, row_data in enumerate(rows, 2):
        for col, field in enumerate(FIELDS, 1):
            val = row_data.get(field, '')
            ws.cell(row=row_idx, column=col, value=val)

    # Auto-fit column widths (capped at 50)
    for col, field in enumerate(FIELDS, 1):
        max_len = len(field)
        for row_idx in range(2, len(rows) + 2):
            cell_val = str(ws.cell(row=row_idx, column=col).value or '')
            max_len = max(max_len, min(len(cell_val), 50))
        ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = max_len + 2

    # Freeze header row
    ws.freeze_panes = 'A2'
    # Auto-filter
    ws.auto_filter.ref = ws.dimensions

    wb.save(path)
    print(f'  XLSX: {path}  ({len(rows)} rows)')


def main():
    parser = argparse.ArgumentParser(description='Convert JSON extractions to CSV/XLSX')
    parser.add_argument('--input', '-i', default='output/extractions',
                        help='Folder with *_extraction.json files (default: output/extractions)')
    parser.add_argument('--output', '-o', default='output',
                        help='Output folder for CSV/XLSX (default: output)')
    parser.add_argument('--format', '-f', default='both', choices=['csv', 'xlsx', 'both'],
                        help='Output format (default: both)')
    parser.add_argument('--regression-only', action='store_true',
                        help='Only include regression-based papers')
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(in_dir.glob('*_extraction.json'))
    if not json_files:
        print(f'No extraction JSON files found in {in_dir}')
        return

    rows = []
    skipped = 0
    for jf in json_files:
        with open(jf, encoding='utf-8') as f:
            data = json.load(f)

        if args.regression_only:
            cat = data.get('classification', {}).get('classification', '')
            if cat != 'Empirical Quantitative (Regression-Based)':
                skipped += 1
                continue

        rows.append(flatten(data))

    print(f'Found {len(json_files)} JSON files, converting {len(rows)}' +
          (f' (skipped {skipped} non-regression)' if skipped else ''))

    if not rows:
        print('No rows to write.')
        return

    if args.format in ('csv', 'both'):
        write_csv(rows, out_dir / 'extractions.csv')
    if args.format in ('xlsx', 'both'):
        write_xlsx(rows, out_dir / 'extractions.xlsx')

    print('Done.')


if __name__ == '__main__':
    main()
