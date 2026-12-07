"""Compare evidence sources within fixed and agentic retrieval on shared cohorts.

The 12 equal-generator and 48 individual-generator two-sided contrasts form one
Holm family. Original runs and protocol-2 judgments are validated read-only by
the existing dataset builder before any analysis artifacts are published.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version

# Direct execution must resolve project modules before importing shared helpers.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.build_analysis_dataset import build_dataset
from scripts.analysis.poster_statistics import _holm_adjust, _paired_inference, _validate_results
from scripts.analysis.summarize_experiment_results import MODEL_LABELS, load_scored_results
from scripts.plan_judge_v2.inputs import sha256_file
from scripts.plan_judge_v2.store import latest_rows


TYPES = {
    'fixed': {'patient': 'patient_retrieval', 'guidelines': 'guidelines',
              'both': 'patient_retrieval_guidelines'},
    'agentic': {'patient': 'agentic_patient_retrieval', 'guidelines': 'agentic_guidelines',
                'both': 'agentic_both'},
}
CONTRASTS = {'patient_minus_guidelines': ('patient', 'guidelines'),
             'both_minus_patient': ('both', 'patient'),
             'both_minus_guidelines': ('both', 'guidelines')}
MODELS = tuple(MODEL_LABELS) + ('model_average',)
FAMILY_SIZE = 60
STATS_NAME = 'retrieval_source_comparisons.csv'
CELLS_NAME = 'retrieval_source_table.csv'
COHORTS_NAME = 'retrieval_source_cohorts.csv'
INPUTS_NAME = 'retrieval_source_inputs.csv'
MANIFEST_NAME = 'retrieval_source_manifest.json'
DEFAULT_ANALYSIS = ROOT/'experiments/results_all_variants/analysis/source_comparisons'


def summarize_source_comparisons(results):
    """Return all 60 contrasts, shared-cohort membership, and auditable arm scores.

    One cohort per type/outcome requires all 12 scores (three sources by four
    generators). Condition examples receive equal weight. Averaging generators
    happens within records, before patient-clustered inference. Inputs are copied.
    """
    frame = _validate_results(results)
    metadata = frame.drop_duplicates('id').set_index('id').sort_index()
    comparisons, cohorts, inputs = [], [], []
    for retrieval_type, variants in TYPES.items():
        all_scores = {}
        included_by_metric = {}
        for metric in ('diagnosis', 'plan'):
            wide = frame.loc[frame.variant.isin(variants.values())].pivot(
                index='id', columns=['model', 'variant'], values=metric).reindex(metadata.index)
            eligible = pd.Series(True, index=metadata.index) if metric == 'diagnosis' else metadata.plan_eligible
            included = eligible & wide.notna().all(axis=1)
            included_by_metric[metric] = included
            all_scores[metric] = wide
            cohort_id = f'{retrieval_type}:{metric}'
            for case_id in metadata.index:
                missing = [f'{model}/{variant}' for model, variant in wide.columns
                           if pd.isna(wide.loc[case_id, (model, variant)])]
                cohorts.append(dict(cohort_id=cohort_id, retrieval_type=retrieval_type, metric=metric,
                                    id=case_id, patient_uuid=metadata.loc[case_id, 'patient_uuid'],
                                    eligible=bool(eligible.loc[case_id]), included=bool(included.loc[case_id]),
                                    missing_slots=json.dumps(sorted(missing)),
                                    exclusion_reason='' if included.loc[case_id] else
                                    'unusable_reference' if not eligible.loc[case_id] else 'missing_score'))
            observed = wide.loc[included]
            patients = metadata.loc[included, 'patient_uuid']
            for model in MODELS:
                arms = {source: (observed.xs(variant, axis=1, level='variant').reindex(columns=MODEL_LABELS).mean(axis=1)
                                 if model == 'model_average' else observed[(model, variant)])
                        for source, variant in variants.items()}
                for contrast, (a, b) in CONTRASTS.items():
                    differences = (arms[a] - arms[b]).to_numpy(dtype=float)
                    inference = _paired_inference(differences, patients)
                    if not eligible.any():
                        inference['test_status'] = 'no_eligible'
                    comparisons.append(dict(
                        retrieval_type=retrieval_type, metric=metric, model=model, contrast=contrast,
                        cohort_id=cohort_id, variant_a=variants[a], variant_b=variants[b],
                        n_eligible=int(eligible.sum()), n_pairs=len(observed), n_patients=patients.nunique(),
                        n_generators_averaged=4 if model == 'model_average' else 1,
                        mean_a=arms[a].mean(), mean_b=arms[b].mean(), mean_difference=differences.mean() if len(differences) else np.nan,
                        family_size=FAMILY_SIZE, **inference))
        for case_id in metadata.index:
            for model in MODEL_LABELS:
                record = dict(retrieval_type=retrieval_type, id=case_id, model=model,
                              patient_uuid=metadata.loc[case_id, 'patient_uuid'],
                              plan_eligible=bool(metadata.loc[case_id, 'plan_eligible']))
                for metric in ('diagnosis', 'plan'):
                    record[f'{metric}_included'] = bool(included_by_metric[metric].loc[case_id])
                    for source, variant in variants.items():
                        record[f'{metric}_{source}'] = all_scores[metric].loc[case_id, (model, variant)]
                inputs.append(record)
    summary = pd.DataFrame(comparisons)
    summary['p_value_two_sided_holm'] = _holm_adjust(summary.p_value_two_sided)
    summary['confidence_level'] = .95
    return summary, pd.DataFrame(cohorts), pd.DataFrame(inputs)


def significance_stars(probability):
    """Return the established strict .05/.01 annotation, including unavailable tests."""
    if pd.isna(probability):
        return ''
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Invalid adjusted probability')
    return '**' if probability < .01 else '*' if probability < .05 else ''


def build_table_cells(summary):
    """Validate the full family, then derive the 20 displayed cells at full precision.

    Both's Yes/No result uses means only. Its stars require BOTH positive contrasts and
    both adjusted p-values passing the threshold. No winner-selected test is used.
    """
    keys = ['retrieval_type', 'metric', 'model', 'contrast']
    expected = {(t, m, g, c) for t in TYPES for m in ('diagnosis', 'plan') for g in MODELS for c in CONTRASTS}
    required = {*keys, 'cohort_id', 'variant_a', 'variant_b', 'n_pairs', 'n_patients', 'n_eligible', 'test_df',
                'mean_a', 'mean_b', 'mean_difference', 'p_value_two_sided', 'p_value_two_sided_holm',
                'family_size', 'n_generators_averaged', 'test_status'}
    if not isinstance(summary, pd.DataFrame) or required - set(summary):
        raise ValueError('Require the complete source-comparison schema')
    summary = summary.copy()
    numeric = ['n_pairs', 'n_patients', 'n_eligible', 'test_df', 'mean_a', 'mean_b',
               'mean_difference', 'p_value_two_sided', 'p_value_two_sided_holm',
               'family_size', 'n_generators_averaged']
    try:
        summary[numeric] = summary[numeric].apply(pd.to_numeric, errors='raise')
    except (TypeError, ValueError) as error:
        raise ValueError('Statistics must be numeric') from error
    if (len(summary) != FAMILY_SIZE or summary.duplicated(keys).any() or
            set(summary[keys].itertuples(index=False, name=None)) != expected or
            not summary.family_size.eq(FAMILY_SIZE).all()):
        raise ValueError('Require the complete joint 60-test family')
    adjusted = _holm_adjust(summary.p_value_two_sided)
    if not np.allclose(adjusted, summary.p_value_two_sided_holm, equal_nan=True, rtol=1e-10, atol=1e-150):
        raise ValueError('Incorrect joint Holm adjustment')
    for row in summary.itertuples():
        a, b = CONTRASTS[row.contrast]
        if (row.variant_a, row.variant_b) != (TYPES[row.retrieval_type][a], TYPES[row.retrieval_type][b]):
            raise ValueError('Contrast variant mismatch')
        if row.n_generators_averaged != (4 if row.model == 'model_average' else 1):
            raise ValueError('Incorrect generator averaging')
        if (not np.isfinite([row.n_eligible, row.n_pairs, row.n_patients]).all() or
                any(value % 1 for value in (row.n_eligible, row.n_pairs, row.n_patients)) or
                not (0 <= row.n_patients <= row.n_pairs <= row.n_eligible)):
            raise ValueError('Invalid cohort counts')
        if row.cohort_id != f'{row.retrieval_type}:{row.metric}':
            raise ValueError('Incorrect cohort identifier')
        for p in (row.p_value_two_sided, row.p_value_two_sided_holm):
            if pd.notna(p) and (not np.isfinite(p) or not 0 <= p <= 1):
                raise ValueError('Invalid probability')
        if row.n_pairs:
            if (not np.isfinite([row.mean_a, row.mean_b, row.mean_difference]).all() or
                    not 0 <= row.mean_a <= 1 or not 0 <= row.mean_b <= 1 or
                    not np.isclose(row.mean_a-row.mean_b, row.mean_difference, atol=1e-12)):
                raise ValueError('Invalid arm means or effect')
        elif not pd.isna([row.mean_a, row.mean_b, row.mean_difference]).all():
            raise ValueError('Empty cohorts cannot have estimates')
        if row.test_status == 'tested':
            if pd.isna(row.p_value_two_sided) or row.n_patients < 2 or row.test_df != row.n_patients-1:
                raise ValueError('Invalid tested contrast')
        elif row.test_status not in ('no_pairs', 'no_eligible', 'zero_variance', 'insufficient_patients') or pd.notna(row.p_value_two_sided):
            raise ValueError('Invalid unavailable test')
    cells = []
    for (t, metric), block in summary.groupby(['retrieval_type', 'metric'], sort=False):
        if block[['n_eligible', 'n_pairs', 'n_patients']].nunique().gt(1).any():
            raise ValueError('All generators and contrasts must share a cohort')
        for model in MODELS:
            rows = block.loc[block.model.eq(model)].set_index('contrast')
            pg, bp, bg = (rows.loc[c] for c in CONTRASTS)
            if not np.allclose([pg.mean_a, pg.mean_b, bp.mean_a],
                               [bp.mean_b, bg.mean_b, bg.mean_a], equal_nan=True, rtol=1e-10, atol=1e-12):
                raise ValueError('Inconsistent source means between contrasts')
            available = bool(pg.n_pairs)
            winner = ('Unavailable' if not available else 'Sim. Patient' if pg.mean_difference > 0
                      else 'Guidelines' if pg.mean_difference < 0 else 'Tie')
            check = available and bp.mean_difference > 0 and bg.mean_difference > 0
            both_p = (max(bp.p_value_two_sided_holm, bg.p_value_two_sided_holm)
                      if pd.notna(bp.p_value_two_sided_holm) and pd.notna(bg.p_value_two_sided_holm) else np.nan)
            cells.append(dict(retrieval_type=t, metric=metric, model=model, cohort_id=pg.cohort_id,
                              n_pairs=pg.n_pairs, n_patients=pg.n_patients,
                              mean_patient=pg.mean_a, mean_guidelines=pg.mean_b, mean_both=bp.mean_a,
                              best_single_source=winner, best_single_stars=significance_stars(pg.p_value_two_sided_holm) if winner not in ('Tie', 'Unavailable') else '',
                              both_exceeds_best=bool(check), both_result='Yes' if check else 'No' if available else 'Unavailable',
                              both_stars=significance_stars(both_p) if check else '',
                              patient_vs_guidelines_p_value_two_sided_holm=pg.p_value_two_sided_holm,
                              both_vs_patient_p_value_two_sided_holm=bp.p_value_two_sided_holm,
                              both_vs_guidelines_p_value_two_sided_holm=bg.p_value_two_sided_holm))
    return pd.DataFrame(cells)


def validate_dataset_provenance(results_dir, root=ROOT):
    """Rebuild from original JSONLs/checkpoints in temporary storage and compare hashes."""
    results_dir, root = Path(results_dir).resolve(), Path(root).resolve()
    manifest_path = results_dir/'dataset_manifest.json'
    saved = json.loads(manifest_path.read_text())
    if saved.get('rank') != 1 or saved['sources'].get('protocol_version') != 2:
        raise ValueError('Require validated rank-1 protocol-2 provenance')
    with TemporaryDirectory(prefix='source-comparison-provenance-') as directory:
        rebuilt = Path(directory)
        build_dataset(saved['sources'], rebuilt, root)
        fresh = json.loads((rebuilt/'dataset_manifest.json').read_text())
        for name, fingerprint in fresh['outputs_sha256'].items():
            if saved['outputs_sha256'].get(name) != fingerprint or sha256_file(results_dir/name) != fingerprint:
                raise ValueError(f'Dataset differs from original JSONLs/checkpoints: {name}')
        if saved['inputs_sha256'] != fresh['inputs_sha256']:
            raise ValueError('Original input provenance changed')
    return saved


def attach_lineage(inputs, manifest, root=ROOT):
    """Attach original result and final protocol-2 judgment line numbers to every input row."""
    root = Path(root).resolve()
    output = inputs.copy()
    for run in manifest['runs']:
        run_dir = root/run['path']
        result_path = run_dir/'results.jsonl'
        locations = {}
        with result_path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    case = json.loads(line)['id']
                    if case in locations:
                        raise ValueError('Duplicate original result record')
                    locations[case] = line_number
        for retrieval_type, variants in TYPES.items():
            if not set(variants.values()) <= set(run['variants']):
                continue
            selected = output.retrieval_type.eq(retrieval_type)
            output.loc[selected, 'source_results_jsonl'] = str(result_path)
            output.loc[selected, 'source_results_line'] = output.loc[selected, 'id'].map(locations)
            for source, variant in variants.items():
                path = run_dir/'plan_judging_v2'/variant/'judgments.jsonl'
                with path.open() as stream:
                    numbered = [(n, json.loads(line)) for n, line in enumerate(stream, 1) if line.strip()]
                final = latest_rows([row for _, row in numbered])
                final_lines = {(row['patient_id'], row['generator_model']): n for n, row in numbered
                               if row == final[(row['patient_id'], row['generator_model'])]}
                output.loc[selected, f'plan_{source}_judgments_jsonl'] = str(path)
                output.loc[selected, f'plan_{source}_judgment_line'] = [final_lines[(row.id, row.model)]
                    for row in output.loc[selected].itertuples()]
    for column in ['source_results_line', *[f'plan_{s}_judgment_line' for s in ('patient', 'guidelines', 'both')]]:
        if column not in output or output[column].isna().any():
            raise ValueError('Incomplete original-results or judgment lineage')
        output[column] = output[column].astype(int)
    return output


def generate_source_comparisons(results_dir=ROOT/'experiments/results_all_variants', output_dir=None, root=ROOT):
    """Validate provenance, compute both analyses, and publish only their own CSVs/manifest."""
    results_dir = Path(results_dir).resolve()
    output_dir = Path(output_dir).resolve() if output_dir is not None else results_dir/'analysis/source_comparisons'
    protected = {results_dir/'experiment_results.csv', results_dir/'dataset_manifest.json', results_dir/'plan_judgments_v2.csv'}
    if any(output_dir/name in protected for name in (STATS_NAME, CELLS_NAME, COHORTS_NAME, INPUTS_NAME, MANIFEST_NAME)):
        raise ValueError('Analysis output would overwrite a source')
    source_hash = sha256_file(results_dir/'experiment_results.csv')
    dataset_hash = sha256_file(results_dir/'dataset_manifest.json')
    manifest = validate_dataset_provenance(results_dir, root)
    results = load_scored_results(results_dir/'experiment_results.csv')
    if not results.plan1_protocol_version.eq(2).all() or not results.plan1_rank.eq(1).all():
        raise ValueError('Require rank-1 protocol-2 scores')
    summary, cohorts, inputs = summarize_source_comparisons(results)
    inputs = attach_lineage(inputs, manifest, root)
    cells = build_table_cells(summary)
    for frame in (summary, cells):
        frame['source_csv_sha256'] = source_hash
        frame['dataset_manifest_sha256'] = dataset_hash
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.source-comparisons-', dir=output_dir) as directory:
        stage = Path(directory)
        for name, frame in ((STATS_NAME, summary), (CELLS_NAME, cells), (COHORTS_NAME, cohorts), (INPUTS_NAME, inputs)):
            frame.to_csv(stage/name, index=False, na_rep='')
        record = dict(
            source_csv=str(results_dir/'experiment_results.csv'), source_csv_sha256=source_hash,
            dataset_manifest=str(results_dir/'dataset_manifest.json'), dataset_manifest_sha256=dataset_hash,
            original_inputs_sha256=manifest['inputs_sha256'], original_runs=manifest['runs'],
            lineage='Input CSV links original results.jsonl and final protocol-2 judgments.jsonl line numbers; keys are id/model/variant. Diagnosis uses rank-1 diagnosis_correctness.score; treatment uses protocol-2 coverage, not the historical results.jsonl plan score.',
            original_field_paths={'diagnosis': 'variants[variant].assessment_plans[model].evaluation[rank=1].diagnosis_correctness.score',
                                  'generated_plan': 'variants[variant].assessment_plans[model].predictions[0].plan',
                                  'treatment_score': 'coverage in the final scored protocol-2 judgment; excluded when the reference is unusable'},
            cohort_policy='One complete 3-source by 4-generator cohort per retrieval type/outcome; equal condition-example and generator weights',
            inference='Two-sided patient-clustered CR1 Student-t, G-1 df; pointwise 95% intervals',
            multiplicity='One Holm family across all 60 tests, including unavailable tests',
            both_stars='Both means exceed both singles, and BOTH Holm-adjusted p-values pass .05 or .01',
            versions={'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy_version},
            implementation_sha256={str(p.relative_to(ROOT)): sha256_file(p) for p in
                (Path(__file__), ROOT/'scripts/analysis/poster_statistics.py', ROOT/'scripts/analysis/table_statistics.py',
                 ROOT/'scripts/analysis/summarize_experiment_results.py', ROOT/'scripts/analysis/build_analysis_dataset.py')},
            outputs_sha256={p.name: sha256_file(p) for p in stage.iterdir()})
        (stage/MANIFEST_NAME).write_text(json.dumps(record, indent=2)+'\n')
        if (sha256_file(results_dir/'experiment_results.csv') != source_hash or
                sha256_file(results_dir/'dataset_manifest.json') != dataset_hash or
                any(sha256_file(Path(root)/p) != digest for p, digest in manifest['inputs_sha256'].items())):
            raise RuntimeError('Source data changed during analysis')
        for name in (STATS_NAME, CELLS_NAME, COHORTS_NAME, INPUTS_NAME, MANIFEST_NAME):
            os.replace(stage/name, output_dir/name)
    for name, fingerprint in record['outputs_sha256'].items():
        if not (output_dir/name).is_file() or sha256_file(output_dir/name) != fingerprint:
            raise RuntimeError(f'Published output is missing or changed: {output_dir/name}')
    return summary, cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT/'experiments/results_all_variants')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    print('Validating original runs and protocol-2 checkpoints, then computing source contrasts...', flush=True)
    summary, cells = generate_source_comparisons(args.results_dir, args.output_dir)
    destination = args.output_dir or args.results_dir/'analysis/source_comparisons'
    print(f'Saved {len(summary)} shared-cohort contrasts and {len(cells)} table rows to {destination.resolve()}', flush=True)


if __name__ == '__main__':
    main()
