"""LaTeX layouts for main results and retrieval gains by generator and group.

Renderers consume saved statistics CSV schemas; they never rescore predictions
or recompute significance. Formatting and approved captions live here.
"""

import numpy as np
import pandas as pd

from scripts.analysis.table_statistics import active_variants, VARIANT_LABELS


MODEL_LABELS = {
    "gpt_4o_mini": "GPT-4o mini", "ollama_gemma3_4b": "Gemma 3 4B",
    "ollama_llama3_2_3b": "Llama 3.2 3B", "ollama_ministral_3_3b": "Ministral 3 3B",
}


METRICS = ("diagnosis", "plan")


GROUPS = ("history", "acute", "control")


PRIMARY_NOTE = (r'Diagnosis is rank-1 BioLORD similarity; treatment is protocol-2 '
                r'reference-action coverage. Both range from 0 to 1. Missing scores are '
                r'excluded, genuine zeros retained, and unavailable treatment references excluded. '
                r'Treatment History includes hypertension only; COPD references are record artifacts. ')


def _appendix_layout(text):
    """Keep the midterm layouts at full one-column appendix width."""
    return (text.replace(r'\begin{table*}[!b]', r'\begin{table}[!htbp]')
            .replace(r'\begin{table*}[!htbp]', r'\begin{table}[!htbp]')
            .replace(r'\begin{table}[t]', r'\begin{table}[!htbp]')
            .replace(r'\end{table*}', r'\end{table}'))


ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def _tex(value):
    return "".join(ESCAPES.get(character, character) for character in str(value))


def _truth(value):
    if isinstance(value, str):
        if value.lower() in ("true", "1"):
            return True
        if value.lower() in ("false", "0"):
            return False
        raise ValueError(f"Invalid coverage_complete value: {value!r}")
    return bool(value) if pd.notna(value) else False


def _models(summary):
    present = set(summary["model"])
    return [model for model in MODEL_LABELS if model in present] + sorted(present - set(MODEL_LABELS))


def _gain(value, pvalue):
    if pd.isna(value):
        return '--'
    stars = ('**' if pvalue < 0.01 else '*' if pvalue < 0.05 else '') if value > 0 else ''
    suffix = '^{' + stars + '}' if stars else ''
    value = 0.0 if abs(value) < 0.00005 else value
    return f'${value:+.4f}{suffix}$'


def _render_average_gains(data):
    """The combined workflow has one model-average comparison per variant/outcome."""
    required = {'model', 'variant', 'metric', 'baseline_variant', 'mean_difference',
                'p_value_holm', 'family_size', 'n_generators_averaged'}
    if required - set(data) or data.empty or data.duplicated(['variant', 'metric']).any():
        raise ValueError('Require distinct model-average gain rows')
    variants = active_variants(data)[1:]
    if (set(data.variant) != set(VARIANT_LABELS) - {'llm_only'}
            or not data.model.eq('model_average').all() or not data.baseline_variant.eq('llm_only').all()
            or not set(data.metric).issubset(METRICS)
            or not data.family_size.eq(len(variants)).all()
            or not data.n_generators_averaged.eq(4).all()):
        raise ValueError('Invalid average-only comparison family')
    if set(zip(data.variant, data.metric)) != {(v, m) for v in variants for m in METRICS}:
        raise ValueError('Missing average comparison')
    if (not data.mean_difference.dropna().between(-1, 1).all()
            or not data.p_value_holm.dropna().between(0, 1).all()):
        raise ValueError('Invalid gain or p-value')
    lines = [r'\begin{table*}[t]', r'\centering', r'\small', r'\begin{tabular}{lll}',
             r'\toprule', r'Configuration & Diagnosis $\Delta$ & Treatment $\Delta$ \\', r'\midrule']
    for variant in variants:
        cells = [_tex(VARIANT_LABELS[variant])]
        for metric in METRICS:
            row = data.loc[data.variant.eq(variant) & data.metric.eq(metric)].iloc[0]
            cells.append(_gain(row.mean_difference, row.p_value_holm))
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{Equal-generator average gains over No retrieval. Average within each record before paired patient-clustered testing; incomplete pairs are excluded. Stars use one-sided Holm-adjusted improvement tests.}',
              r'\label{tab:retrieval-gains}', r'\end{table*}']
    return '\n'.join(lines) + '\n'


def _render_available_groups(data):
    """Split the seven-variant group results into one compact table per generator."""
    required = {'model', 'variant', 'metric', 'group', 'mean_baseline', 'mean_retrieval',
                'mean_difference', 'p_value_holm', 'paired_mean_baseline', 'paired_mean_retrieval'}
    if required - set(data) or data.empty or data.duplicated(['model', 'variant', 'metric', 'group']).any():
        raise ValueError('Require distinct group gain rows')
    variants = active_variants(data)
    if not set(data.group).issubset(GROUPS) or not set(data.metric).issubset(METRICS):
        raise ValueError('Unknown group/outcome')
    for column in ('mean_baseline', 'mean_retrieval', 'paired_mean_baseline',
                   'paired_mean_retrieval', 'p_value_holm'):
        if not data[column].dropna().between(0, 1).all():
            raise ValueError('Invalid group mean or p-value')
    paired = data.loc[data.mean_difference.notna()]
    if not np.allclose(paired.paired_mean_retrieval - paired.paired_mean_baseline,
                       paired.mean_difference, rtol=0, atol=1e-12):
        raise ValueError('Group differences must match paired means')
    lines = []
    for model in _models(data):
        lines += [r'\begin{table*}[t]', r'\centering', r'\scriptsize', r'\begin{tabular}{llllll}',
                  r'\toprule', r'Group & Configuration & Diagnosis & $\Delta$ & Treatment & $\Delta$ \\', r'\midrule']
        for group in GROUPS:
            for variant in variants:
                cells = [group.title(), _tex(VARIANT_LABELS[variant])]
                for metric in METRICS:
                    block = data.loc[data.model.eq(model) & data.group.eq(group) & data.metric.eq(metric)]
                    if len(block) != len(variants) - 1 or set(block.variant) != set(variants[1:]):
                        raise ValueError('Missing group comparison')
                    if block.mean_baseline.nunique(dropna=False) != 1:
                        raise ValueError('Group comparisons must share the same baseline mean')
                    row = block.iloc[0] if variant == 'llm_only' else block.loc[block.variant.eq(variant)].iloc[0]
                    mean = row.mean_baseline if variant == 'llm_only' else row.mean_retrieval
                    cells += ['--' if pd.isna(mean) else f'{mean:.4f}',
                              '--' if variant == 'llm_only' else _gain(row.mean_difference, row.p_value_holm)]
                lines.append(' & '.join(cells) + r' \\')
            lines.append(r'\midrule')
        lines += [r'\bottomrule', r'\end{tabular}',
                  r'\caption{' + _tex(MODEL_LABELS.get(model, model)) +
                  r': group means use available scores; gains use matched pairs. Stars use one-sided Holm-adjusted improvement tests.}',
                  r'\end{table*}']
    return '\n'.join(lines) + '\n'


def render_main_results_table(scores, *, available_scores=False, appendix=False):
    """Render main-results means, mean CIs, and baseline-improvement significance stars."""
    columns = {"model", "variant", "metric", "mean_score", "coverage_complete",
               "mean_ci_low", "mean_ci_high", "baseline_delta", "p_value_holm"}
    if columns - set(scores):
        raise ValueError(f"Missing score columns: {sorted(columns - set(scores))}")
    data = scores.copy()
    if data.empty or data.duplicated(["model", "variant", "metric"]).any():
        raise ValueError("Overall score identities must be present and unique.")
    data["coverage_complete"] = data["coverage_complete"].map(_truth)
    numeric = ["mean_score", "mean_ci_low", "mean_ci_high", "baseline_delta", "p_value_holm"]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    valid = data.loc[data["mean_score"].notna() if available_scores else data["coverage_complete"], "mean_score"]
    if not np.isfinite(valid).all() or not valid.between(0, 1).all():
        raise ValueError("Complete means must be finite scores in [0, 1].")
    bounds = data[["mean_ci_low", "mean_ci_high"]]
    if (bounds.isna().any(axis=1) != bounds.isna().all(axis=1)).any():
        raise ValueError("Mean CI bounds must both be available or both missing.")
    observed_bounds = bounds.dropna()
    if (not np.isfinite(observed_bounds).all().all()
            or not observed_bounds.ge(0).all().all() or not observed_bounds.le(1).all().all()
            or (observed_bounds["mean_ci_low"] > observed_bounds["mean_ci_high"]).any()):
        raise ValueError("Require ordered mean CI bounds in [0, 1].")
    if not data["p_value_holm"].dropna().between(0, 1).all():
        raise ValueError("Adjusted p-values must lie in [0, 1].")
    variants = tuple((v, VARIANT_LABELS[v]) for v in active_variants(data))
    lines = [
        r"\begin{table*}[!b]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllclc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{Generator Model} & \multirow{2}{*}{Configuration} & \multicolumn{2}{c}{Diagnoses} & \multicolumn{2}{c}{Treatment Plans} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r" & & Mean & 95\% CI & Mean & 95\% CI \\", r"\midrule",
    ]
    for model_index, model in enumerate(_models(data)):
        if model_index:
            lines.append(r"\midrule")
        best = {
            metric: data.loc[data["model"].eq(model) & data["metric"].eq(metric)
                             & (data["mean_score"].notna() if available_scores else data["coverage_complete"]), "mean_score"].max()
            for metric in METRICS
        }
        for index, (variant, label) in enumerate(variants):
            cells = [_tex(MODEL_LABELS.get(model, model)) if index == 0 else "", label]
            for metric in METRICS:
                row = data.loc[data["model"].eq(model) & data["variant"].eq(variant)
                               & data["metric"].eq(metric)]
                if len(row) != 1:
                    raise ValueError(f"Missing overall mean for {model}/{variant}/{metric}.")
                row = row.iloc[0]
                if (pd.isna(row["mean_score"]) if available_scores else not row["coverage_complete"]):
                    cells += ["--", "--"]
                    continue
                stars = ""
                if variant != "llm_only" and row["baseline_delta"] > 0:
                    pvalue = row["p_value_holm"]
                    stars = "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
                suffix = "^{" + stars + "}" if stars else ""
                mean = f"{row['mean_score']:.4f}"
                if np.isclose(row["mean_score"], best[metric], rtol=0, atol=1e-12):
                    mean = rf"\mathbf{{{mean}}}"
                cells.append(f"${mean}{suffix}$")
                cells.append(r"{\scriptsize " + f"$[{row['mean_ci_low']:.2f}, {row['mean_ci_high']:.2f}]$" + "}"
                             if pd.notna(row["mean_ci_low"]) else "--")
            lines.append(" & ".join(cells) + (r" \\[2pt]" if index == 0 else r" \\"))
    lines += [
        r"\bottomrule", r"\end{tabular*}",
        r"\captionsetup{justification=raggedright,singlelinecheck=false}",
        '\\caption{Mean diagnosis and treatment-plan scores by generator and retrieval configuration. Both scores range from 0 to 1; higher scores are better. $^{*}p<0.05$, $^{**}p<0.01$: significant improvement over "No retrieval" configuration within the same generator and outcome.}',
        r"\label{tab:main-results}",
        r"\end{table*}",
    ]
    text = "\n".join(lines) + "\n"
    if appendix:
        start, end = text.index(r'\caption{'), text.index(r'\label{')
        caption = (r'Mean diagnosis and treatment-plan scores by generator and retrieval configuration. '
                   + PRIMARY_NOTE + r'Pointwise 95\% confidence intervals use patient-cluster '
                   r'percentile bootstrap resampling. Bold marks the largest unrounded '
                   r'available-case mean per generator/outcome. $^{*}p<0.05$, $^{**}p<0.01$: '
                   r'one-sided matched-record CR1 patient-clustered Student-$t$ tests against No retrieval, '
                   r'Holm-adjusted across all six retrieval configurations within each generator/outcome. '
                   r'Intervals and means use available scores; tests use matched pairs.')
        text = text[:start] + r'\caption{' + caption + '}\n' + text[end:]
        return _appendix_layout(text)
    return text


def render_generator_retrieval_gains_table(summary, *, available_scores=False, appendix=False):
    """Render two single-column panels with equal-generator average tests.

    Accept the saved baseline-significance CSV schema. An omitted outcome or
    incomplete eligible-score coverage is displayed as --, never as zero.
    Round displayed gains only; significance uses the unrounded adjusted p-value.
    """
    if available_scores and not appendix:
        return _render_average_gains(summary.loc[summary.model.eq('model_average')])
    required = {"model", "metric", "variant", "baseline_variant", "mean_difference",
                "coverage_complete", "p_value_holm", "family_size", "n_generators_averaged"}
    if required - set(summary):
        raise ValueError(f"Missing gain columns: {sorted(required - set(summary))}")
    data = summary.copy()
    if available_scores:
        models = [model for model in _models(data) if model != 'model_average']
        expected = {(model, variant, metric) for model in [*models, 'model_average']
                    for variant in list(VARIANT_LABELS)[1:] for metric in METRICS}
        if (len(models) != 4 or set(zip(data.model, data.variant, data.metric)) != expected
                or data.duplicated(['model', 'variant', 'metric']).any()
                or not data.family_size.eq(6).all()):
            raise ValueError('Retain all six tests per generator/average before display filtering')
        data = data.loc[data.variant.isin(('patient_retrieval', 'guidelines'))].copy()
    keys = ["model", "metric", "variant"]
    if data.empty or data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Gain identities must be populated and unique.")
    if not set(data.metric).issubset(METRICS):
        raise ValueError("Unknown gain outcome.")
    variants = (("patient_retrieval", "Similar-patient retrieval"),
                ("guidelines", "Guideline retrieval"))
    if not set(data.variant).issubset(dict(variants)) or not data.baseline_variant.eq("llm_only").all():
        raise ValueError("Gains must compare the two retrieval sources with No retrieval.")
    models = [model for model in _models(data) if model != "model_average"]
    if not models:
        raise ValueError("At least one generator is required.")
    models.append("model_average")
    for metric in data.metric.unique():
        actual = set(map(tuple, data.loc[data.metric.eq(metric), ["model", "variant"]].to_numpy()))
        expected = {(model, variant) for model in models for variant, _ in variants}
        if actual != expected:
            raise ValueError("Each outcome requires both sources for every generator and their average.")
    data["coverage_complete"] = data.coverage_complete.map(_truth)
    numeric = ["mean_difference", "p_value_holm", "family_size", "n_generators_averaged"]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    valid = data.loc[data.mean_difference.notna() if available_scores else data.coverage_complete, "mean_difference"]
    if not np.isfinite(valid).all() or not valid.between(-1, 1).all():
        raise ValueError("Complete gains must be finite differences in [-1, 1].")
    if not data.p_value_holm.dropna().between(0, 1).all():
        raise ValueError("Adjusted gain p-values must lie in [0, 1].")
    family_size = 6 if available_scores else 2 * len(models)
    if not data.family_size.eq(family_size).all():
        raise ValueError("Holm family must include both sources, all generators, and their average.")
    counts = np.where(data.model.eq("model_average"), len(models) - 1, 1)
    if not data.n_generators_averaged.eq(counts).all():
        raise ValueError("Average rows must include every generator with equal weights.")
    lines = [
        "% Generated from baseline-significance CSVs; regenerate rather than editing numerical cells.",
        "% Use table* instead of table to span both columns; panel widths follow \\linewidth.",
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\textbf{Retrieval gains over No retrieval across generators}\par",
        r"\vspace{4pt}",
    ]
    for panel, (variant, label) in zip(("a", "b"), variants):
        if panel == "b":
            lines.append(r"\par\vspace{6pt}")
        lines += [
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lll@{}}", r"\toprule",
            rf"\multicolumn{{3}}{{@{{}}l}}{{\textbf{{({panel}) {label}}}}} \\[2pt]",
            r" & \multicolumn{2}{c@{}}{$\Delta$ vs. No retrieval} \\",
            r"\cmidrule(l){2-3}",
            r"Generator & Diagnosis & Treatment plan \\",
            r"\midrule",
        ]
        for model in models:
            average = model == "model_average"
            if average:
                lines.append(r"\addlinespace[3pt]")
            name = "Average across generators" if average else MODEL_LABELS.get(model, model)
            cells = [_tex(name)]
            for metric in METRICS:
                rows = data.loc[data.model.eq(model) & data.variant.eq(variant) & data.metric.eq(metric)]
                if rows.empty or (pd.isna(rows.iloc[0].mean_difference) if available_scores else not rows.iloc[0].coverage_complete):
                    cells.append("--")
                    continue
                row = rows.iloc[0]
                gain, pvalue = row.mean_difference, row.p_value_holm
                stars = ("**" if pvalue < 0.01 else "*" if pvalue < 0.05 else "") if gain > 0 else ""
                number = f"{0.0 if abs(gain) < 0.005 else gain:+.2f}"
                suffix = "^{" + stars + "}" if stars else ""
                cells.append(f"${number}{suffix}$")
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular*}"]
    caption = 'Mean changes in diagnosis and treatment-plan scores relative to "No retrieval." $^{*}p<0.05$, $^{**}p<0.01$: significant improvement in one-sided paired tests.'
    if appendix:
        caption += (' ' + PRIMARY_NOTE + r'Only fixed single-source retrieval is displayed. Gains use matched '
                    r'records and CR1 patient-clustered Student-$t$ tests. Individual-generator stars use six '
                    r'baseline comparisons within that generator/outcome; average-row stars use a separate '
                    r'six-comparison family per outcome. Holm correction precedes display filtering. '
                    r'Averages require all four generators in both arms and weight them equally within each record.')
    lines += [r"\captionsetup{justification=raggedright,singlelinecheck=false}",
              rf"\caption{{{caption}}}", r"\label{tab:retrieval-gains}", r"\end{table}"]
    text = "\n".join(lines) + "\n"
    return _appendix_layout(text) if appendix else text


def render_history_gains_over_others_table(scores, *, available_scores=False, appendix=False):
    """Render the saved direct group-gain contrasts in two one-column panels.

    Read history_contrast_* columns from group_retrieval_gains.csv. Each effect
    is History's similar-patient-minus-baseline gain minus the row group's gain.
    Preserve three decimals, left alignment, and the two outcome columns.
    Missing eligible coverage stays --; stars use unrounded one-sided Holm p.
    """
    prefix = "history_contrast_"
    required = {"model", "metric", "group", "variant", *(
        prefix + field for field in ("reference_group", "estimate", "p_value_holm",
                                    "coverage_complete", "family_size", "test_status"))}
    if required - set(scores):
        raise ValueError(f"Missing History contrast columns: {sorted(required - set(scores))}")
    data = scores.loc[scores[prefix + "reference_group"].notna()].copy()
    keys = ["model", "metric", "group"]
    if data.empty or data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("History contrast identities must be populated and unique.")
    if (not data[prefix + "reference_group"].eq("history").all()
            or not data.variant.eq("patient_retrieval").all()
            or not set(data.metric).issubset(METRICS)
            or not set(data.group).issubset(("acute", "control"))):
        raise ValueError("Require History-minus-Acute/Control similar-patient gain contrasts.")
    models = _models(data)
    for metric in data.metric.unique():
        actual = set(map(tuple, data.loc[data.metric.eq(metric), ["model", "group"]].to_numpy()))
        if actual != {(model, group) for model in models for group in ("acute", "control")}:
            raise ValueError("Each outcome requires both group comparisons for every generator.")
    numeric = [prefix + field for field in ("estimate", "p_value_holm", "family_size")]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    data[prefix + "coverage_complete"] = data[prefix + "coverage_complete"].map(_truth)
    effects = data.loc[data[prefix + "estimate"].notna() if available_scores else data[prefix + "coverage_complete"], prefix + "estimate"]
    if not np.isfinite(effects).all() or not effects.between(-2, 2).all():
        raise ValueError("Complete gain contrasts must be finite differences in [-2, 2].")
    if not data[prefix + "p_value_holm"].dropna().between(0, 1).all():
        raise ValueError("History contrast p-values must lie in [0, 1].")
    if not data[prefix + "family_size"].eq(2 * len(models)).all():
        raise ValueError("History Holm family must include both comparisons across all generators.")
    statuses = {"tested", "incomplete", "unavailable", "insufficient_patients", "zero_variance"}
    if not data[prefix + "test_status"].isin(statuses).all():
        raise ValueError("Unknown History contrast test status.")
    tested = data[prefix + "test_status"].eq("tested")
    if (tested != data[prefix + "p_value_holm"].notna()).any() or (
            tested & ~data[prefix + "coverage_complete"] & (not available_scores)).any():
        raise ValueError("Tested History contrasts require complete coverage and adjusted p-values.")
    lines = [
        "% Generated from group_retrieval_gains.csv; regenerate rather than editing numerical cells.",
        r"\begin{table}[!hbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2pt}",
        r"\textbf{Similar patient retrieval gains across condition groups}\par",
        r"\vspace{4pt}",
    ]
    for panel, group in zip(("a", "b"), ("acute", "control")):
        if panel == "b":
            lines.append(r"\par\vspace{6pt}")
        lines += [
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lll@{}}", r"\toprule",
            rf"\multicolumn{{3}}{{@{{}}l}}{{\textbf{{({panel}) History $-$ {group.title()}}}}} \\[2pt]",
            r"Generator & Diagnosis & Treatment plan \\", r"\midrule",
        ]
        for model in models:
            cells = [_tex(MODEL_LABELS.get(model, model))]
            for metric in METRICS:
                selected = data.loc[data.model.eq(model) & data.group.eq(group) & data.metric.eq(metric)]
                if selected.empty or (pd.isna(selected.iloc[0][prefix + "estimate"]) if available_scores
                                      else not selected.iloc[0][prefix + "coverage_complete"]):
                    cells.append("--")
                    continue
                row = selected.iloc[0]
                effect, pvalue = row[prefix + "estimate"], row[prefix + "p_value_holm"]
                stars = ("**" if pvalue < 0.01 else "*" if pvalue < 0.05 else "") if effect > 0 else ""
                number = f"{0.0 if abs(effect) < 0.0005 else effect:+.3f}"
                suffix = "^{" + stars + "}" if stars else ""
                cells.append(f"${number}{suffix}$")
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular*}"]
    caption = ("Differences in gains from similar-patient retrieval over No retrieval: "
               "History minus Acute (a) or Control (b). Positive values favor History, "
               "including a smaller decline. $^{*}p<0.05$, $^{**}p<0.01$: one-sided "
               "patient-clustered tests, Holm-adjusted across both comparisons and all "
               "generators per score type. Dashes indicate unavailable comparisons.")
    if appendix:
        caption += (' ' + PRIMARY_NOTE + r'Each group gain uses matched records. Direct two-group CR1 '
                    r'Student-$t$ contrasts cluster jointly by patient, including patients contributing '
                    r'to both groups. The Holm family contains all eight contrasts per outcome.')
    lines += [r"\captionsetup{justification=raggedright,singlelinecheck=false}",
              rf"\caption{{{caption}}}", r"\label{tab:history-gains-over-others}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def render_group_retrieval_gains_table(scores, *, available_scores=False, appendix=False):
    """Render group raw baseline scores and starred retrieval-minus-baseline deltas."""
    if available_scores and not appendix:
        return _render_available_groups(scores)
    variants = ("patient_retrieval", "guidelines", "patient_retrieval_guidelines")
    required = {"model", "metric", "group", "variant", "mean_baseline", "mean_retrieval",
                "mean_difference", "p_value_holm", "coverage_complete"}
    if required - set(scores):
        raise ValueError(f"Missing group score columns: {sorted(required - set(scores))}")
    data = scores.copy()
    if available_scores:
        expected = {(model, metric, group, variant) for model in MODEL_LABELS
                    for metric in METRICS for group in GROUPS for variant in list(VARIANT_LABELS)[1:]}
        if (set(zip(data.model, data.metric, data.group, data.variant)) != expected
                or data.duplicated(['model', 'metric', 'group', 'variant']).any()
                or not data.family_size.eq(18).all()):
            raise ValueError('Retain the eighteen-test group family before display filtering')
        counts = data[['n_eligible', 'n_baseline', 'n_retrieval', 'n_pairs']]
        if (not counts.ge(0).all().all() or not counts.mod(1).eq(0).all().all()
                or counts[['n_baseline', 'n_retrieval']].gt(counts.n_eligible, axis=0).any().any()
                or counts.n_pairs.gt(counts[['n_baseline', 'n_retrieval']].min(axis=1)).any()):
            raise ValueError('Invalid scored or paired group counts')
        data = data.loc[data.variant.isin(variants)].copy()
    if data.empty or data.duplicated(["model", "metric", "group", "variant"]).any():
        raise ValueError("group identities must be present and unique.")
    if (not set(data["metric"]).issubset(METRICS) or not set(data["group"]).issubset(GROUPS)
            or not set(data["variant"]).issubset(variants)):
        raise ValueError("Unknown group metric, group, or configuration.")
    data["coverage_complete"] = data["coverage_complete"].map(_truth)
    columns = ["mean_baseline", "mean_retrieval", "mean_difference", "p_value_holm"]
    data[columns] = data[columns].apply(pd.to_numeric, errors="raise")
    for column in ("mean_baseline", "mean_retrieval", "p_value_holm"):
        if not data[column].dropna().between(0, 1).all():
            raise ValueError("group raw means and p-values must lie in [0, 1].")
    complete = data.loc[data.mean_difference.notna() if available_scores else data["coverage_complete"]]
    if not np.isfinite(complete[["mean_baseline", "mean_retrieval", "mean_difference"]]).all().all():
        raise ValueError("Complete group comparisons require finite means and deltas.")
    retrieval_mean = 'paired_mean_retrieval' if available_scores else 'mean_retrieval'
    baseline_mean = 'paired_mean_baseline' if available_scores else 'mean_baseline'
    if not np.allclose(complete[retrieval_mean] - complete[baseline_mean],
                       complete["mean_difference"], rtol=0, atol=1e-12):
        raise ValueError("group deltas must equal retrieval minus baseline means.")
    retrieval_headers = (r"{\footnotesize\shortstack[l]{Sim. patient\\retrieval}} & "
                         r"{\footnotesize\shortstack[l]{Guideline\\retrieval}} & {\footnotesize Both}")
    baseline_header = r"{\footnotesize\shortstack[l]{No retrieval\\(score)}}"
    lines = [
        r"\begin{table*}[!htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l@{\hspace{2pt}}l@{\hspace{6pt}}l@{\hspace{8pt}}llll@{\hspace{8pt}}lll@{}}", r"\toprule",
        r" & & \multicolumn{4}{c}{Diagnoses} & \multicolumn{4}{c}{Treatment Plans} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r" & & & \multicolumn{3}{c}{\footnotesize $\Delta$ vs. No retrieval} & & \multicolumn{3}{c}{\footnotesize $\Delta$ vs. No retrieval} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){8-10}",
        r"\shortstack[l]{Generator\\Model} & Group & " + baseline_header + " & " + retrieval_headers + " & "
        + baseline_header + " & " + retrieval_headers + r" \\", r"\midrule",
    ]
    for model_index, model in enumerate(_models(data)):
        if model_index:
            lines.append(r"\midrule")
        for group_index, group in enumerate(GROUPS):
            cells = [_tex(MODEL_LABELS.get(model, model)) if group_index == 0 else "", group.title()]
            for metric in METRICS:
                selected = data.loc[data["model"].eq(model) & data["metric"].eq(metric) & data["group"].eq(group)]
                if len(selected) != 3 or set(selected["variant"]) != set(variants):
                    raise ValueError(f"Missing group configurations for {model}/{metric}/{group}.")
                selected = selected.set_index("variant").loc[list(variants)]
                baseline = selected["mean_baseline"]
                if baseline.nunique(dropna=False) != 1:
                    raise ValueError("group configurations must share the same baseline mean.")
                means = [baseline.iloc[0], *selected["mean_retrieval"].tolist()]
                best = max((value for value in means if pd.notna(value)), default=np.nan)
                for index, raw_mean in enumerate(means):
                    row = selected.iloc[index - 1] if index else None
                    value = (row["mean_difference"] if available_scores or row["coverage_complete"] else np.nan) if index else raw_mean
                    if pd.isna(value):
                        cells.append(r"{\footnotesize --}")
                        continue
                    mean = (f"{0.0 if abs(value) < 0.005 else value:+.2f}" if index
                            else f"{value:.2f}")
                    if np.isclose(raw_mean, best, rtol=0, atol=1e-12):
                        mean = rf"\mathbf{{{mean}}}"
                    stars = ""
                    if index:
                        if (available_scores or row["coverage_complete"]) and row["mean_difference"] > 0:
                            pvalue = row["p_value_holm"]
                            stars = "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
                    suffix = "^{" + stars + "}" if stars else ""
                    cell = r"{\footnotesize " + f"${mean}{suffix}$" + "}"
                    if appendix:
                        count = int(row.n_pairs) if index else int(selected.iloc[0].n_baseline)
                        cell = r'\shortstack[l]{' + cell + r'\\{\scriptsize $n=' + str(count) + '$}}'
                    cells.append(cell)
            lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular*}",
        r"\captionsetup{justification=raggedright,singlelinecheck=false}",
        '\\caption{Diagnosis and treatment-plan results by condition group. $^{*}p<0.05$, $^{**}p<0.01$: significant improvement over "No retrieval" in one-sided paired tests. Bold marks the best configuration within each group; raw scores range from 0 to 1.}',
        r"\label{tab:group-retrieval-gains}", r"\end{table*}",
    ]
    text = "\n".join(lines) + "\n"
    if appendix:
        start, end = text.index(r'\caption{'), text.index(r'\label{')
        caption = (r'Diagnosis and treatment-plan results by condition group for fixed retrieval. '
                   + PRIMARY_NOTE + r'Baseline cells show available-case scores and scored counts; '
                   r'retrieval cells show matched-record gains and pair counts. Because cohorts can differ, '
                   r'adding a gain to the displayed baseline need not equal the raw retrieval mean. '
                   r'Bold identifies the largest unrounded available-case arm mean among the four fixed '
                   r'configurations in each generator/group/outcome. $^{*}p<0.05$, $^{**}p<0.01$: '
                   r'one-sided CR1 patient-clustered Student-$t$ improvement tests. Holm adjustment retains '
                   r'all eighteen comparisons (six retrieval variants by three groups) within each '
                   r'generator/outcome before selecting the fixed variants shown here.')
        text = text[:start] + r'\caption{' + caption + '}\n' + text[end:]
        return _appendix_layout(text)
    return text
