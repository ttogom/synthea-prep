"""Render the four report tables from three saved statistics CSVs.

Run after summarize_experiment_results.py --csv-only. The combined workflow
writes experiment artifacts unless --report-dir is explicitly supplied.
Use --appendix for the midterm layouts adapted to a one-column final appendix.
Add --paper-results to place the first three tables in the two-column paper.
Use --table to select one. No statistical tests or judging are run.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys

import pandas as pd

# Direct script execution must resolve project modules before importing them.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.table_rendering import (
    render_main_results_table,
    render_generator_retrieval_gains_table,
    render_group_retrieval_gains_table,
    render_history_gains_over_others_table,
)
from scripts.analysis.table_statistics import ONE_SIDED_P_VALUE_COLUMNS


DEFAULT_ANALYSIS = ROOT / 'experiments/results_all_variants/analysis'
DEFAULT_REPORT_DIR = ROOT.parent / 'CSCI-566-Midterm-Report/figures'
TABLES = {
    'main_results': render_main_results_table,
    'generator_retrieval_gains': render_generator_retrieval_gains_table,
    'group_retrieval_gains': render_group_retrieval_gains_table,
    'history_gains_over_others': render_history_gains_over_others_table,
}

# Multiple layouts can share one statistics CSV; never duplicate computed results.
TABLE_INPUTS = {name: name for name in TABLES}
TABLE_INPUTS['history_gains_over_others'] = 'group_retrieval_gains'


# Let column tables use available space near their discussion as the text grows.
PAPER_TABLES = {'main_results': '!t', 'generator_retrieval_gains': '!htbp',
                'history_gains_over_others': '!htbp'}


def _paper_layout(snippet, name):
    """Use native paper floats with flexible placement for column tables."""
    if name == 'main_results':
        # The added agentic rows make this much taller than the midterm table.
        # Place it above subsequent column floats so table order stays intact.
        return (snippet.replace(r'\begin{table}[!htbp]', r'\begin{table*}[!t]')
                .replace(r'\end{table}', r'\end{table*}'))
    narrow = (r'\centering' + '\n'
              + r'\begin{minipage}{\dimexpr(\textwidth-\columnsep)/2\relax}'
              + '\n' + r'\centering')
    return (snippet.replace(narrow, r'\centering', 1)
            .replace(r'\end{minipage}' + '\n', '')
            .replace(r'\begin{table}[!htbp]', r'\begin{table}[' + PAPER_TABLES[name] + ']'))


def generate_tables(analysis_dir=DEFAULT_ANALYSIS, table_names=None, report_dir=None, *, combined=False,
                    appendix=False, paper_results=False):
    """Save selected TeX files, optional report copies, and byte-level provenance.

    Validate every selected CSV before changing any table. A single-table refresh
    preserves the other tables' existing export-manifest entries.
    """
    analysis_dir = Path(analysis_dir).expanduser().resolve()
    report_dir = Path(report_dir).expanduser().resolve() if report_dir is not None else None
    names = list(TABLES) if table_names is None else ([table_names] if isinstance(table_names, str) else list(table_names))
    if not names or len(set(names)) != len(names) or set(names) - set(TABLES):
        raise ValueError('Select distinct table names from: ' + ', '.join(TABLES))
    appendix = appendix or paper_results
    if appendix and not combined:
        raise ValueError('Final appendix tables require the combined protocol-2 analysis')
    statistics_path = analysis_dir / 'table_statistics_manifest.json'
    statistics_bytes = statistics_path.read_bytes() if statistics_path.exists() else None
    statistics = json.loads(statistics_bytes) if statistics_bytes else {}
    prepared = {}
    for name in names:
        input_name = 'main_summary_stats' if combined and name == 'main_results' else TABLE_INPUTS[name]
        source = analysis_dir / f'{input_name}.csv'
        snapshot = source.read_bytes()
        scores = pd.read_csv(StringIO(snapshot.decode('utf-8-sig')))
        if combined:
            if any(old in scores and new in scores for old, new in ONE_SIDED_P_VALUE_COLUMNS.items()):
                raise ValueError('Ambiguous one-sided p-value columns')
            if statistics.get('outputs_sha256', {}).get(source.name) != hashlib.sha256(snapshot).hexdigest():
                raise ValueError('Statistics CSV does not match its provenance manifest')
            scores = scores.rename(columns={new: old for old, new in ONE_SIDED_P_VALUE_COLUMNS.items()})
        snippet = (TABLES[name](scores, available_scores=True, appendix=appendix) if combined
                   else TABLES[name](scores))
        if paper_results and name in PAPER_TABLES:
            snippet = _paper_layout(snippet, name)
        if combined:
            snippet = ('% Generated; do not edit numerical cells.\n'
                       f'% Statistics CSV SHA-256: {hashlib.sha256(snapshot).hexdigest()}\n'
                       f'% Statistics manifest SHA-256: {hashlib.sha256(statistics_bytes).hexdigest()}\n'
                       f'% Dataset manifest SHA-256: {statistics.get("dataset_manifest_sha256")}\n' + snippet)
        prepared[name] = (source, snapshot, snippet.encode('utf-8'))
    if combined:
        (analysis_dir / 'figures').mkdir(parents=True, exist_ok=True)
    manifest_path = analysis_dir / 'table_exports_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    records = previous.get('tables', {})
    implementations = {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), Path(__file__).with_name('table_rendering.py'))
    }
    outputs = {}
    for name, (source, snapshot, snippet) in prepared.items():
        output_name = 'main_summary_stats' if combined and name == 'main_results' else name
        destination = analysis_dir / 'tables' / f'{output_name}.tex'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(snippet)
        record = {
            'input_csv': str(source), 'input_csv_sha256': hashlib.sha256(snapshot).hexdigest(),
            'table_path': str(destination), 'table_sha256': hashlib.sha256(snippet).hexdigest(),
            'implementation_sha256': implementations,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'layout': ('two-column paper' if paper_results and name in PAPER_TABLES
                       else 'final one-column appendix' if appendix else 'default'),
            'statistics_manifest_sha256': hashlib.sha256(statistics_bytes).hexdigest() if statistics_bytes else None,
        }
        outputs[name] = {'table': destination}
        if report_dir is not None:
            report_dir.mkdir(parents=True, exist_ok=True)
            report_copy = report_dir / f'{name}.tex'
            report_copy.write_bytes(snippet)
            record.update(report_path=str(report_copy), report_sha256=record['table_sha256'])
            outputs[name]['report'] = report_copy
        records[name] = record
    if report_dir is not None:
        main = report_dir.parent / 'main.tex'
        if main.exists():
            main.touch()
    manifest = {
        'statistics': 'Uses saved means, intervals, coverage and adjusted p-values; no statistics recomputed.',
        'tables': records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument('--table', choices=tuple(TABLES), action='append', help='Select one table; repeat to select several.')
    parser.add_argument('--report-dir', type=Path, help='Explicit report tables directory; historical exports default to midterm figures')
    parser.add_argument('--analysis-only', action='store_true', help='Write experiment TeX files without updating report copies.')
    parser.add_argument('--appendix', action='store_true', help='Preserve midterm layouts with final protocol-2 notes for a one-column appendix.')
    parser.add_argument('--paper-results', action='store_true', help='Use paper floats for main, retrieval-gain and History tables; keep condition-group results in the appendix.')
    args = parser.parse_args(argv)
    combined = (args.analysis_dir.resolve() == DEFAULT_ANALYSIS.resolve()
                or (args.analysis_dir / 'main_summary_stats.csv').exists())
    report_dir = None if args.analysis_only else (args.report_dir if combined else args.report_dir or DEFAULT_REPORT_DIR)
    outputs = generate_tables(args.analysis_dir, args.table, report_dir,
                              combined=combined, appendix=args.appendix, paper_results=args.paper_results)
    for name, paths in outputs.items():
        print(f"Saved {name}: {paths['table']}")
        if 'report' in paths:
            print(f"Updated report copy: {paths['report']}")
    return outputs


if __name__ == '__main__':
    main()
