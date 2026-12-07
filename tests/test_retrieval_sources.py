"""Independent statistics, complete-cohort, lineage, and real-TeX regression tests."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

# Direct execution must resolve repository modules and sibling test fixtures.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis import compare_retrieval_sources as sources
from scripts.analysis import render_retrieval_sources as renderer
from scripts.analysis import build_analysis_dataset as builder
from test_poster_statistics import model_fixture
import test_combined_analysis as combined_fixtures


def source_fixture():
    frame = model_fixture()
    rng = np.random.default_rng(566)
    frame['diagnosis'] += rng.uniform(-.003, .003, len(frame))
    frame['plan'] += rng.uniform(-.003, .003, len(frame))
    return frame


def summary_fixture():
    frame = source_fixture()
    # Ensure Both genuinely exceeds both singles in selected fixture groups.
    for source, offset in [('patient_retrieval', .01), ('guidelines', .04), ('patient_retrieval_guidelines', .08)]:
        frame.loc[frame.variant.eq(source), 'diagnosis'] += offset
    return sources.summarize_source_comparisons(frame)[0]


def subset(frame, retrieval_type='fixed', metric='diagnosis', model='gpt_4o_mini'):
    return frame.loc[frame.retrieval_type.eq(retrieval_type) & frame.metric.eq(metric) & frame.model.eq(model)]


class SourceStatisticsTests(unittest.TestCase):
    def test_every_contrast_matches_independent_clustered_regression_and_joint_holm(self):
        frame = source_fixture()
        untouched = frame.copy(deep=True)
        output, cohorts, inputs = sources.summarize_source_comparisons(frame)
        pd.testing.assert_frame_equal(frame, untouched)
        self.assertEqual(len(output), 60)
        self.assertEqual(output.model.eq('model_average').sum(), 12)
        self.assertEqual(len(cohorts), 24*4)
        self.assertEqual(len(inputs), 24*4*2)
        self.assertTrue(cohorts.included.all())
        self.assertTrue(output.family_size.eq(60).all())
        probabilities = []
        for row in output.itertuples():
            chosen = frame.loc[frame.variant.isin(sources.TYPES[row.retrieval_type].values())]
            wide = chosen.pivot(index='id', columns=['model', 'variant'], values=row.metric).sort_index()
            if row.model == 'model_average':
                a = wide.xs(row.variant_a, axis=1, level='variant').mean(axis=1)
                b = wide.xs(row.variant_b, axis=1, level='variant').mean(axis=1)
            else:
                a, b = wide[(row.model, row.variant_a)], wide[(row.model, row.variant_b)]
            delta = a-b
            patients = frame.drop_duplicates('id').set_index('id').loc[delta.index, 'patient_uuid']
            reference = sm.OLS(delta.to_numpy(), np.ones((len(delta), 1))).fit(
                cov_type='cluster', cov_kwds={'groups': patients, 'use_correction': True}, use_t=True)
            np.testing.assert_allclose([row.mean_a, row.mean_b], [a.mean(), b.mean()], rtol=1e-12)
            np.testing.assert_allclose(row.mean_difference, reference.params[0], atol=1e-15)
            np.testing.assert_allclose(row.standard_error, reference.bse[0], rtol=1e-10)
            np.testing.assert_allclose([row.ci_low, row.ci_high], reference.conf_int()[0], rtol=1e-10)
            np.testing.assert_allclose(row.p_value_two_sided, reference.pvalues[0], rtol=1e-9)
            self.assertEqual((row.n_pairs, row.n_patients, row.test_df), (24, 12, 11))
            probabilities.append(reference.pvalues[0])
        np.testing.assert_allclose(output.p_value_two_sided_holm,
                                   multipletests(probabilities, method='holm')[1], rtol=1e-9)
        self.assertEqual([c for c in output if 'p_value' in c], ['p_value_two_sided', 'p_value_two_sided_holm'])

    def test_one_missing_slot_excludes_every_generator_and_contrast_only_in_its_type_outcome(self):
        frame = source_fixture()
        case = frame.id.iloc[0]
        frame.loc[frame.id.eq(case) & frame.model.eq('gpt_4o_mini') & frame.variant.eq('guidelines'), 'diagnosis'] = np.nan
        output, cohorts, inputs = sources.summarize_source_comparisons(frame)
        affected = output.retrieval_type.eq('fixed') & output.metric.eq('diagnosis')
        self.assertTrue(output.loc[affected, 'n_pairs'].eq(23).all())
        self.assertTrue(output.loc[~affected, 'n_pairs'].eq(24).all())
        membership = cohorts.loc[cohorts.id.eq(case) & cohorts.cohort_id.eq('fixed:diagnosis')].iloc[0]
        self.assertFalse(membership.included)
        self.assertEqual(json.loads(membership.missing_slots), ['gpt_4o_mini/guidelines'])
        used = frame.loc[~frame.id.eq(case)]
        for row in output.loc[affected].itertuples():
            if row.model != 'model_average':
                means = used.loc[used.model.eq(row.model)].groupby('variant').diagnosis.mean()
                self.assertAlmostEqual(row.mean_difference, means[row.variant_a]-means[row.variant_b])
        self.assertFalse(inputs.loc[inputs.id.eq(case) & inputs.retrieval_type.eq('fixed'), 'diagnosis_included'].any())

    def test_baseline_scores_do_not_enter_source_contrasts(self):
        frame = source_fixture()
        first = sources.summarize_source_comparisons(frame)[0]
        frame.loc[frame.variant.eq('llm_only'), ['diagnosis', 'plan']] = np.nan
        pd.testing.assert_frame_equal(first, sources.summarize_source_comparisons(frame)[0])

    def test_average_effect_is_average_of_generator_effects_not_four_independent_observations(self):
        output = sources.summarize_source_comparisons(source_fixture())[0]
        for _, block in output.groupby(['retrieval_type', 'metric', 'contrast']):
            individual = block.loc[block.model.ne('model_average')]
            average = block.loc[block.model.eq('model_average')].iloc[0]
            self.assertAlmostEqual(average.mean_difference, individual.mean_difference.mean())
            self.assertEqual(average.n_pairs, 24)
            self.assertEqual(average.n_generators_averaged, 4)
            self.assertFalse(np.isclose(average.p_value_two_sided, individual.p_value_two_sided.mean(), rtol=1e-6, atol=0))

    def test_zeros_remain_and_reference_eligibility_affects_only_plans(self):
        frame = source_fixture()
        cases = frame.id.unique()
        frame.loc[frame.id.eq(cases[0]), 'plan_eligible'] = False
        frame.loc[frame.id.eq(cases[1]), ['diagnosis', 'plan']] = 0.
        output, cohorts, inputs = sources.summarize_source_comparisons(frame)
        self.assertTrue(output.loc[output.metric.eq('plan'), 'n_pairs'].eq(23).all())
        self.assertTrue(output.loc[output.metric.eq('diagnosis'), 'n_pairs'].eq(24).all())
        self.assertTrue(inputs.loc[inputs.id.eq(cases[1]), 'plan_included'].all())
        self.assertTrue(inputs.loc[inputs.id.eq(cases[0]), ['plan_patient', 'plan_guidelines', 'plan_both']].isna().all().all())
        self.assertEqual(set(cohorts.loc[~cohorts.eligible, 'exclusion_reason']), {'unusable_reference'})

    def test_unavailable_tests_keep_their_holm_positions(self):
        frame = source_fixture()
        frame.loc[frame.variant.eq('guidelines'), 'diagnosis'] = np.nan
        output, _, _ = sources.summarize_source_comparisons(frame)
        unavailable = output.p_value_two_sided.isna()
        self.assertEqual(unavailable.sum(), 15)
        expected = multipletests(output.p_value_two_sided.fillna(1), method='holm')[1]
        np.testing.assert_allclose(output.loc[~unavailable, 'p_value_two_sided_holm'], expected[~unavailable])
        cells = sources.build_table_cells(output)
        self.assertTrue(cells.loc[cells.retrieval_type.eq('fixed') & cells.metric.eq('diagnosis'), 'best_single_source'].eq('Unavailable').all())

    def test_insufficient_patients_no_eligible_and_degenerate_variance_are_unavailable(self):
        cases = [(model_fixture().assign(patient_uuid='one'), 'insufficient_patients'),
                 (model_fixture().assign(diagnosis=.5, plan=.5), 'zero_variance')]
        for frame, expected in cases:
            output = sources.summarize_source_comparisons(frame)[0]
            self.assertTrue(output.test_status.eq(expected).all())
            self.assertTrue(output.p_value_two_sided.isna().all())
            self.assertFalse(sources.build_table_cells(output).both_stars.ne('').any())
        output = sources.summarize_source_comparisons(model_fixture().assign(plan_eligible=False))[0]
        self.assertTrue(output.loc[output.metric.eq('plan'), 'test_status'].eq('no_eligible').all())

    def test_structure_metadata_scores_and_averaging_are_validated(self):
        frame = model_fixture()
        for bad in [frame.iloc[:0], frame.iloc[1:], pd.concat([frame, frame.iloc[:1]]),
                    frame.assign(model='wrong'), frame.assign(variant='wrong'), frame.assign(diagnosis=1.1),
                    frame.assign(plan=-.1), frame.assign(diagnosis=np.inf), frame.assign(patient_uuid=''),
                    frame.assign(plan_eligible='True'), frame.drop(columns='patient_uuid')]:
            with self.subTest(rows=len(bad)):
                with self.assertRaises(ValueError):
                    sources.summarize_source_comparisons(bad)
        for first, second in zip(sources.summarize_source_comparisons(frame),
                                 sources.summarize_source_comparisons(frame.sample(frac=1, random_state=42))):
            pd.testing.assert_frame_equal(first, second)


class TableSemanticsTests(unittest.TestCase):
    def probabilities(self, pg=.002, bp=.00001, bg=.0001):
        summary = summary_fixture()
        summary['p_value_two_sided'] = 1.
        for name, value in zip(sources.CONTRASTS, (pg, bp, bg)):
            index = subset(summary).index[subset(summary).contrast.eq(name)][0]
            summary.loc[index, 'p_value_two_sided'] = value
        summary['p_value_two_sided_holm'] = multipletests(summary.p_value_two_sided, method='holm')[1]
        return summary

    def test_both_stars_require_two_significant_positive_comparisons(self):
        summary = self.probabilities()
        cells = sources.build_table_cells(summary)
        cell = subset(cells).iloc[0]
        self.assertEqual(cell.best_single_source, 'Guidelines')
        self.assertEqual(cell.best_single_stars, '')
        self.assertTrue(cell.both_exceeds_best)
        self.assertEqual(cell.both_stars, '**')
        cell = subset(sources.build_table_cells(self.probabilities(bg=.0005))).iloc[0]
        self.assertEqual(cell.both_stars, '*')
        cell = subset(sources.build_table_cells(self.probabilities(bg=.1))).iloc[0]
        self.assertTrue(cell.both_exceeds_best)
        self.assertEqual(cell.both_stars, '')

    def test_no_check_when_both_loses_to_either_single_even_if_other_test_significant(self):
        output = sources.summarize_source_comparisons(model_fixture())[0]
        cell = subset(sources.build_table_cells(output)).iloc[0]
        self.assertFalse(cell.both_exceeds_best)
        self.assertEqual(cell.both_stars, '')

    def test_exact_thresholds_and_missing_probability_never_get_extra_stars(self):
        for p, expected in [(0, '**'), (.009999, '**'), (.01, '*'), (.049999, '*'), (.05, ''), (1, ''), (np.nan, '')]:
            self.assertEqual(sources.significance_stars(p), expected)
        for p in [-.1, 1.1, np.inf]:
            with self.assertRaises(ValueError):
                sources.significance_stars(p)

    def test_ties_and_small_unrounded_differences(self):
        frame = model_fixture().assign(diagnosis=.5)
        cells = sources.build_table_cells(sources.summarize_source_comparisons(frame)[0])
        self.assertTrue(cells.loc[cells.metric.eq('diagnosis'), 'best_single_source'].eq('Tie').all())
        frame.loc[frame.variant.eq('guidelines'), 'diagnosis'] += 1e-9
        cells = sources.build_table_cells(sources.summarize_source_comparisons(frame)[0])
        self.assertTrue(cells.loc[cells.metric.eq('diagnosis') & cells.retrieval_type.eq('fixed'), 'best_single_source'].eq('Guidelines').all())

    def test_corrupt_or_partial_statistics_cannot_be_rendered(self):
        output = summary_fixture()
        cases = [output.iloc[:-1], pd.concat([output, output.iloc[:1]]), output.drop(columns='cohort_id')]
        for column, value in [('family_size', 12), ('model', 'wrong'), ('cohort_id', 'wrong'),
                              ('n_pairs', .5), ('n_patients', 999), ('n_generators_averaged', 4),
                              ('p_value_two_sided_holm', .8), ('mean_a', 1.1), ('mean_difference', .9),
                              ('variant_a', 'wrong'), ('test_df', 1), ('test_status', 'invented')]:
            bad = output.copy()
            bad[column] = bad[column].astype(object)
            bad.loc[0, column] = value
            cases.append(bad)
        for bad in cases:
            with self.assertRaises(ValueError):
                sources.build_table_cells(bad)

    def test_native_full_width_two_panel_layout_and_exact_caption(self):
        summary = self.probabilities(pg=.00001)
        tex = renderer.render_source_table(summary)
        self.assertIn(r'\begin{table*}[!t]', tex)
        self.assertEqual(tex.count(r'\begin{tabular*}{\textwidth}'), 2)
        self.assertIn('(a) Diagnosis', tex)
        self.assertIn('(b) Treatment Plan', tex)
        self.assertEqual(tex.count('Average across generators &'), 2)
        self.assertEqual(tex.count('% cell '), 20)
        self.assertEqual(tex.count(renderer.CAPTION), 1)
        self.assertIn(r'Guidelines\rlap{${}^{**}$}', tex)
        self.assertIn(r'Yes\rlap{${}^{**}$}', tex)
        self.assertNotIn(r'\checkmark', tex)
        self.assertIn(r'\label{tab:retrieval-source-comparisons}', tex)
        for line in tex.splitlines():
            if line.startswith('% cell '):
                cell = json.loads(line[len('% cell '):])
                self.assertEqual(cell['n_pairs'], 24)
        self.assertIn('twocolumn', renderer.render_preview())


class ProvenanceAndGenerationTests(unittest.TestCase):
    def setUp(self):
        fixture = combined_fixtures.CombinedExportTests('test_full_pipeline_protocol_two_and_provenance_report_copies')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        builder.build_dataset(fixture.sources, fixture.output, fixture.root)
        self.output = fixture.output/'analysis'

    def generate(self):
        return sources.generate_source_comparisons(self.fixture.output, self.output, self.fixture.root)

    def test_real_fixture_pipeline_csvs_trace_original_prediction_and_final_judgment_lines(self):
        summary, cells = self.generate()
        self.assertEqual((len(summary), len(cells)), (60, 20))
        records = pd.read_csv(self.output/sources.INPUTS_NAME)
        self.assertEqual(len(records), 12*4*2)
        for row in records.itertuples():
            original = json.loads(Path(row.source_results_jsonl).read_text().splitlines()[row.source_results_line-1])
            self.assertEqual(original['id'], row.id)
            for name, variant in sources.TYPES[row.retrieval_type].items():
                score = getattr(row, f'diagnosis_{name}')
                evaluation = original['variants'][variant]['assessment_plans'][row.model].get('evaluation') or []
                expected = evaluation[0]['diagnosis_correctness']['score'] if evaluation else np.nan
                np.testing.assert_allclose(score, expected, equal_nan=True)
                path = getattr(row, f'plan_{name}_judgments_jsonl')
                line = getattr(row, f'plan_{name}_judgment_line')
                judgment = json.loads(Path(path).read_text().splitlines()[line-1])
                self.assertEqual((judgment['patient_id'], judgment['generator_model']), (row.id, row.model))
                expected = judgment['coverage'] if judgment['status']=='scored' and row.plan_eligible else np.nan
                np.testing.assert_allclose(getattr(row, f'plan_{name}'), expected, equal_nan=True)
        for path, digest in self.fixture.originals.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        manifest = json.loads((self.output/sources.MANIFEST_NAME).read_text())
        for name, digest in manifest['outputs_sha256'].items():
            self.assertEqual(hashlib.sha256((self.output/name).read_bytes()).hexdigest(), digest)
        for name in (sources.STATS_NAME, sources.CELLS_NAME):
            frame = pd.read_csv(self.output/name)
            for column in frame:
                if 'p_value' in column:
                    self.assertRegex(column, r'p_value_two_sided(?:_holm)?$')
        first = {p.name: p.read_bytes() for p in self.output.iterdir() if p.is_file()}
        self.generate()
        self.assertEqual(first, {p.name:p.read_bytes() for p in self.output.iterdir() if p.is_file()})

    def test_tampered_combined_csv_is_rejected_before_any_output(self):
        path = self.fixture.output/'experiment_results.csv'
        frame = pd.read_csv(path)
        frame.loc[0, 'biolord_score_diagnosis1'] = .999
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'differs from original'):
            self.generate()
        self.assertFalse(self.output.exists())

    def test_default_destination_persists_after_temporary_staging_is_cleaned(self):
        summary, cells = sources.generate_source_comparisons(self.fixture.output, root=self.fixture.root)
        self.assertEqual((len(summary), len(cells)), (60, 20))
        destination = self.fixture.output/'analysis/source_comparisons'
        for name in (sources.STATS_NAME, sources.CELLS_NAME, sources.COHORTS_NAME,
                     sources.INPUTS_NAME, sources.MANIFEST_NAME):
            self.assertTrue((destination/name).is_file(), name)
        self.assertFalse(list(destination.glob('.source-comparisons-*')))

    def test_changed_original_jsonl_is_rejected_before_any_output(self):
        path = self.fixture.root/'runs/base/results.jsonl'
        path.write_text(path.read_text()+'\n')
        with self.assertRaises(ValueError):
            self.generate()
        self.assertFalse(self.output.exists())

    def test_changed_protocol_two_raw_response_is_rejected(self):
        path = self.fixture.root/'runs/base/plan_judging_v2/guidelines/judgments.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        called = next(row for row in rows if row['attempt'])
        called['raw_response'] = '{}'
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        with self.assertRaises(ValueError):
            self.generate()

    def test_source_change_during_analysis_does_not_replace_previous_artifacts(self):
        self.generate()
        before = {p.name:p.read_bytes() for p in self.output.iterdir() if p.is_file()}
        original = sources.attach_lineage
        def mutate(*args, **kwargs):
            result = original(*args, **kwargs)
            path = self.fixture.output/'experiment_results.csv'
            path.write_text(path.read_text()+'\n')
            return result
        with patch.object(sources, 'attach_lineage', side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, 'changed during'):
                self.generate()
        self.assertEqual(before, {p.name:p.read_bytes() for p in self.output.iterdir() if p.is_file()})

    def test_render_checks_saved_cells_fingerprints_and_invalidates_stale_pdf(self):
        self.generate()
        tex, pdf = renderer.generate_source_table(self.output, compile_pdf=False)
        self.assertTrue(tex.is_file())
        self.assertIsNone(pdf)
        stale = tex.with_suffix('.pdf')
        stale.write_bytes(b'stale')
        renderer.generate_source_table(self.output, compile_pdf=False)
        self.assertFalse(stale.exists())
        path = self.output/sources.CELLS_NAME
        path.write_text(path.read_text()+'\n')
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            renderer.generate_source_table(self.output, compile_pdf=False)

    def test_rehashed_forged_cells_are_rejected(self):
        self.generate()
        path = self.output/sources.CELLS_NAME
        cells = pd.read_csv(path)
        cells.loc[0, 'best_single_source'] = 'Forged'
        cells.to_csv(path, index=False)
        path_manifest = self.output/sources.MANIFEST_NAME
        manifest = json.loads(path_manifest.read_text())
        manifest['outputs_sha256'][sources.CELLS_NAME] = hashlib.sha256(path.read_bytes()).hexdigest()
        path_manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'Saved cells differ'):
            renderer.generate_source_table(self.output, compile_pdf=False)

    @unittest.skipUnless(shutil.which('pdflatex'), 'pdflatex unavailable')
    def test_actual_two_column_latex_compiles_and_records_pdf_hash(self):
        self.generate()
        tex, pdf = renderer.generate_source_table(self.output)
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF'))
        export = json.loads(tex.with_name(renderer.STEM+'_exports.json').read_text())
        self.assertEqual(export['outputs_sha256'][pdf.name], hashlib.sha256(pdf.read_bytes()).hexdigest())

    def test_compilation_failure_preserves_previous_publication(self):
        self.generate()
        tex, _ = renderer.generate_source_table(self.output, compile_pdf=False)
        before = tex.read_bytes()
        with patch.object(renderer.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1, stdout='broken')):
            with self.assertRaisesRegex(RuntimeError, 'compilation failed'):
                renderer.generate_source_table(self.output)
        self.assertEqual(before, tex.read_bytes())


class SavedResultsReferenceTests(unittest.TestCase):
    @unittest.skipUnless((sources.DEFAULT_ANALYSIS/sources.STATS_NAME).is_file(),
                         'Generate the saved real-data comparisons first')
    def test_all_saved_real_contrasts_match_independent_regressions_from_auditable_inputs(self):
        folder = sources.DEFAULT_ANALYSIS
        summary = pd.read_csv(folder/sources.STATS_NAME, float_precision='round_trip')
        inputs = pd.read_csv(folder/sources.INPUTS_NAME, float_precision='round_trip')
        probabilities = []
        self.assertEqual(len(summary), 60)
        for row in summary.itertuples():
            selected = inputs.loc[inputs.retrieval_type.eq(row.retrieval_type) & inputs[f'{row.metric}_included']]
            a, b = sources.CONTRASTS[row.contrast]
            selected = selected.assign(delta=selected[f'{row.metric}_{a}']-selected[f'{row.metric}_{b}'])
            if row.model == 'model_average':
                delta = selected.groupby('id').delta.mean()
                patients = selected.drop_duplicates('id').set_index('id').loc[delta.index, 'patient_uuid']
            else:
                selected = selected.loc[selected.model.eq(row.model)].set_index('id').sort_index()
                delta, patients = selected.delta, selected.patient_uuid
            reference = sm.OLS(delta.to_numpy(), np.ones((len(delta), 1))).fit(
                cov_type='cluster', cov_kwds={'groups': patients, 'use_correction': True}, use_t=True)
            self.assertEqual((len(delta), patients.nunique()), (row.n_pairs, row.n_patients))
            np.testing.assert_allclose([row.mean_difference, row.standard_error],
                                       [reference.params[0], reference.bse[0]], rtol=1e-9, atol=1e-14)
            np.testing.assert_allclose([row.ci_low, row.ci_high], reference.conf_int()[0], rtol=1e-9, atol=1e-14)
            np.testing.assert_allclose(row.p_value_two_sided, reference.pvalues[0], rtol=1e-8, atol=1e-300)
            probabilities.append(reference.pvalues[0])
        np.testing.assert_allclose(summary.p_value_two_sided_holm,
                                   multipletests(probabilities, method='holm')[1], rtol=1e-8, atol=1e-300)
        self.assertEqual(len(sources.build_table_cells(summary)), 20)


if __name__ == '__main__':
    unittest.main()
