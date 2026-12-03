"""Postprocess saved bootstrap coefficients. No fitting, resampling, or source-file writes.

Run: .venv-basal-ganglia/Scripts/python.exe basal_ganglia_sensitivity/analyze_sensitivity.py
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'basal_ganglia_diagnosis_outputs'
THRESHOLDS = [.00, .05, .10, .15, .20]
DISPLAY = .5
GROUPS = ['HCP', '1', '2', '3', '4']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short(feature):
    text = feature.split(' ', 1)[1]
    return 'Ventral DC' if text == 'ventral DC' else text.capitalize()


def reference_pair(a, b):
    return frozenset((a.split(' ', 1)[1], b.split(' ', 1)[1])) in {
        frozenset(('striatum', 'pallidum')), frozenset(('pallidum', 'thalamus')),
        frozenset(('pallidum', 'ventral DC')),
    }


def figures(directed, pairs):
    (OUT / 'figures').mkdir(exist_ok=True)
    for pathway in ('direct', 'indirect'):
        for side in ('left', 'right'):
            d = directed[(directed.pathway == pathway) & (directed.hemisphere == side)]
            a = pairs[(pairs.pathway == pathway) & (pairs.hemisphere == side)]
            fig, axes = plt.subplots(1, 5, figsize=(20, 9), constrained_layout=True)
            for ax, group in zip(axes, GROUPS):
                part = d[d.group == group]
                edges = list(dict.fromkeys(zip(part.source, part.target)))
                matrix = np.array([[part[(part.source == s) & (part.target == t) & (part.threshold == cutoff)].selection_frequency.iloc[0]
                                    for cutoff in THRESHOLDS] for s, t in edges])
                im = ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues', aspect='auto')
                labels = [f'{short(s)} → {short(t)}' + (' *' if not reference_pair(s, t) else '') for s, t in edges]
                ax.set_yticks(range(len(edges)), labels, fontsize=8)
                ax.set_xticks(range(len(THRESHOLDS)), [f'{v:.2f}' for v in THRESHOLDS])
                n = int(part.n_subjects.iloc[0])
                ax.set_title(f'{group}: n={n}' + (' [small]' if n < 30 else ''))
                ax.set_xlabel('Absolute coefficient threshold')
                for i, j in itertools.product(range(len(edges)), range(len(THRESHOLDS))):
                    ax.text(j, i, f'{matrix[i,j]:.0%}', ha='center', va='center', fontsize=8,
                            color='white' if matrix[i,j] > .6 else 'black')
            fig.colorbar(im, ax=list(axes), shrink=.65, label='Directed-edge selection frequency')
            fig.suptitle(f'{pathway.capitalize()}, {side}: threshold sensitivity\n* Outside reduced proposed pathway adjacencies; not necessarily biologically false', fontsize=12)
            fig.savefig(OUT / 'figures' / f'{pathway}_{side}_thresholds.png', dpi=160)
            plt.close(fig)
            fig, axes = plt.subplots(len(GROUPS), len(THRESHOLDS), figsize=(25, 17), constrained_layout=True)
            colors = ['#1878a8', '#e89d28', '#d5d5d5']
            for row, group in enumerate(GROUPS):
                for col, cutoff in enumerate(THRESHOLDS):
                    ax = axes[row, col]
                    part = a[(a.group == group) & (a.threshold == cutoff)]
                    y = np.arange(len(part))
                    left = np.zeros(len(part))
                    for field, color in zip(['a_to_b_frequency', 'b_to_a_frequency', 'no_edge_frequency'], colors):
                        values = part[field].to_numpy()
                        ax.barh(y, values, left=left, color=color, height=.7)
                        for yy, xx, value in zip(y, left, values):
                            if value >= .12:
                                ax.text(xx + value / 2, yy, f'{value:.0%}', ha='center', va='center', fontsize=8)
                        left += values
                    labels = [f'{short(r.feature_a)} / {short(r.feature_b)}' for r in part.itertuples()]
                    ax.set_yticks(y, labels if col == 0 else [''] * len(y), fontsize=8)
                    ax.invert_yaxis()
                    ax.set_xlim(0, 1)
                    ax.set_xticks([0, .5, 1], ['0%', '50%', '100%'])
                    n = int(part.n_subjects.iloc[0])
                    ax.set_title(f'{group} (n={n}): threshold {cutoff:.2f}' + (' [small]' if n < 30 else ''), fontsize=10)
            fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors,
                       ['A → B (first → second named structure)', 'B → A', 'No edge above threshold'])],
                       loc='outside lower center', ncol=3)
            fig.suptitle(f'{pathway.capitalize()}, {side}: direction versus adjacency stability\nEach bar includes all 100 replicates; the three states sum to 100%.', fontsize=13)
            fig.savefig(OUT / 'figures' / f'{pathway}_{side}_direction_states.png', dpi=160)
            plt.close(fig)


def main():
    report = json.loads((SOURCE / 'run_metadata.json').read_text())
    directional, adjacency, samples, manifest = [], [], [], []
    participant_sets = {}
    for info in report['configurations']:
        group, pathway, side = info['group'], info['pathway'], info['hemisphere']
        folder = SOURCE / group / f'{pathway}_{side}'
        path = folder / 'bootstrap_unthresholded.npz'
        inputs_path, excluded_path = folder / 'model_input.csv', folder / 'excluded_participants.csv'
        with np.load(path) as saved:
            weights = saved['coefficients'].copy()
            features = list(saved['features'])
        if weights.shape[0] != 100 or not np.isfinite(weights).all():
            raise ValueError(f'{folder}: expected 100 finite successful replicates')
        # A DAG cannot contain both directions; enforce the mutually exclusive three-state definition.
        nonzero = abs(weights) > 0
        if np.any(nonzero & nonzero.transpose(0, 2, 1)):
            raise ValueError(f'{folder}: bidirectional pair encountered')
        inputs, excluded = pd.read_csv(inputs_path), pd.read_csv(excluded_path)
        participants = frozenset(inputs.subject.astype(str))
        if len(participants) != len(inputs) or len(inputs) != info['subjects']:
            raise ValueError('Duplicate subjects or inconsistent sample count')
        if group in participant_sets and participants != participant_sets[group]:
            raise ValueError(f'{group}: configurations use different participants')
        participant_sets[group] = participants
        included_258 = inputs.subject.astype(str).str.match(r'^258(?:_anat)?_t1[.]nii$').any()
        excluded_258 = excluded.subject.astype(str).str.match(r'^258(?:_anat)?_t1[.]nii$').any()
        if group == '1' and (included_258 or not excluded_258):
            raise ValueError('Expected participant 258 exclusion in every diagnosis-1 configuration')
        shared = {'group': group, 'pathway': pathway, 'hemisphere': side, 'n_subjects': len(inputs)}
        samples.append({**shared, 'same_participants_within_group': True,
                        'small_sample_flag_n_lt_30': len(inputs) < 30,
                        'participant_258_excluded': bool(excluded_258) if group == '1' else None,
                        'participant_set_sha256': hashlib.sha256('\n'.join(sorted(participants)).encode()).hexdigest()})
        manifest.append({**shared, 'coefficient_file': str(path), 'coefficient_sha256': digest(path),
                         'input_sha256': digest(inputs_path), 'exclusions_sha256': digest(excluded_path)})
        for threshold in THRESHOLDS:
            selected = abs(weights) > threshold
            freq = selected.mean(axis=0)
            for i, j in itertools.permutations(range(len(features)), 2):
                directional.append({**shared, 'threshold': threshold, 'source': features[i], 'target': features[j],
                    'selected_count': int(selected[:, i, j].sum()), 'replicates': 100,
                    'selection_frequency': freq[i, j], 'stable_ge_50pct': bool(freq[i, j] >= DISPLAY),
                    'expected_reduced_pathway_adjacency': reference_pair(features[i], features[j])})
            for i, j in itertools.combinations(range(len(features)), 2):
                ab, ba = selected[:, i, j], selected[:, j, i]
                if (ab & ba).any():
                    raise ValueError('Two selected directions in one replicate')
                adjacency_freq = (ab | ba).mean()
                conditional = ab.mean() / adjacency_freq if adjacency_freq > 0 else np.nan
                adjacency.append({**shared, 'threshold': threshold, 'feature_a': features[i], 'feature_b': features[j],
                    'a_to_b_count': int(ab.sum()), 'b_to_a_count': int(ba.sum()), 'no_edge_count': int((~(ab | ba)).sum()),
                    'replicates': 100, 'a_to_b_frequency': ab.mean(), 'b_to_a_frequency': ba.mean(),
                    'no_edge_frequency': (~(ab | ba)).mean(), 'adjacency_frequency': adjacency_freq,
                    'a_to_b_given_adjacency': conditional,
                    'direction_consistency_given_adjacency': max(conditional, 1 - conditional) if adjacency_freq > 0 else np.nan,
                    'stable_adjacency_ge_50pct': bool(adjacency_freq >= DISPLAY),
                    'expected_reduced_pathway_adjacency': reference_pair(features[i], features[j])})
    directed, pairs = pd.DataFrame(directional), pd.DataFrame(adjacency)
    summaries = []
    for (group, pathway, side), part in directed.groupby(['group', 'pathway', 'hemisphere'], sort=False):
        stable_sets = {t: set(zip(part[(part.threshold == t) & part.stable_ge_50pct].source,
                                 part[(part.threshold == t) & part.stable_ge_50pct].target)) for t in THRESHOLDS}
        base = stable_sets[.1]
        for threshold in THRESHOLDS:
            chosen = part[part.threshold == threshold]
            selected_pairs = pairs[(pairs.group == group) & (pairs.pathway == pathway) &
                                   (pairs.hemisphere == side) & (pairs.threshold == threshold)]
            expected = selected_pairs.expected_reduced_pathway_adjacency
            stable = selected_pairs.stable_adjacency_ge_50pct
            summaries.append({'group': group, 'pathway': pathway, 'hemisphere': side,
                'n_subjects': int(chosen.n_subjects.iloc[0]), 'threshold': threshold,
                'stable_directed_edges_ge_50pct': len(stable_sets[threshold]),
                'stable_adjacencies_ge_50pct': int(stable.sum()),
                'stable_expected_adjacencies': int((stable & expected).sum()),
                'stable_additional_adjacencies': int((stable & ~expected).sum()),
                'baseline_0_10_stable_directed_edges_retained': len(stable_sets[threshold] & base),
                'baseline_0_10_stable_directed_edges_lost': len(base - stable_sets[threshold]),
                'mean_selected_directed_edges_per_replicate': chosen.selection_frequency.sum()})
    summary = pd.DataFrame(summaries)
    # Validate the baseline against the published analysis, not only recomputed values.
    old = pd.read_csv(SOURCE / 'all_directed_edge_frequencies.csv', dtype={'group': str})
    baseline = directed[directed.threshold == .1]
    joined = baseline.merge(old, on=['group', 'pathway', 'hemisphere', 'source', 'target'], validate='one_to_one')
    if len(joined) != 180:
        raise ValueError('Incomplete baseline comparison')
    np.testing.assert_allclose(joined.selection_frequency_x, joined.selection_frequency_y, atol=1e-12)
    for config, part in directed.groupby(['group', 'pathway', 'hemisphere', 'source', 'target']):
        assert (np.diff(part.sort_values('threshold').selection_frequency) <= 0).all(), config
    np.testing.assert_allclose(pairs.a_to_b_frequency + pairs.b_to_a_frequency + pairs.no_edge_frequency, 1)
    assert len(directed) == 180 * len(THRESHOLDS) and len(pairs) == 90 * len(THRESHOLDS) and len(summary) == 20 * len(THRESHOLDS)
    directed.to_csv(OUT / 'directed_edge_frequencies.csv', index=False)
    pairs.to_csv(OUT / 'adjacency_direction_frequencies.csv', index=False)
    summary.to_csv(OUT / 'threshold_summary.csv', index=False)
    pd.DataFrame(samples).to_csv(OUT / 'participant_consistency.csv', index=False)
    pd.DataFrame(manifest).to_csv(OUT / 'source_manifest.csv', index=False)
    figures(directed, pairs)
    # Check that rendering/postprocessing did not change any input artifacts.
    for entry in manifest:
        path = Path(entry['coefficient_file'])
        assert digest(path) == entry['coefficient_sha256']
        assert digest(path.parent / 'model_input.csv') == entry['input_sha256']
        assert digest(path.parent / 'excluded_participants.csv') == entry['exclusions_sha256']
    start = summary[summary.threshold == .00]
    end = summary[summary.threshold == .2]
    baseline_summary = summary[summary.threshold == .1]
    retained = int(end.baseline_0_10_stable_directed_edges_retained.sum())
    base_count = int(baseline_summary.stable_directed_edges_ge_50pct.sum())
    lines = []
    for t in THRESHOLDS:
        s = summary[summary.threshold == t]
        lines.append(f'{t:.2f}: {s.stable_directed_edges_ge_50pct.sum()} stable directed edges; '
                     f'{s.stable_adjacencies_ge_50pct.sum()} stable adjacencies; '
                     f'{s.stable_additional_adjacencies.sum()} stable additional adjacencies across 20 configurations.')
    readme = f'''THRESHOLD SENSITIVITY AND DIRECTION STABILITY

Postprocessing only: no participants resampled and no DirectLiNGAM fits rerun.
All 20 revised configurations (five groups x two hemispheres x two pathways)
use their existing 100 successful bootstrap replicates. Original files retained.
Direct: striatum, pallidum, thalamus. Indirect adds ventral DC; no cortex.
Original preprocessing: caudate+putamen summed, ICV-normalized, then standardized
within each bootstrap resample. Thresholds apply to absolute standardized
coefficients, strictly greater than 0.00, 0.05, 0.10, 0.15, or 0.20.
At threshold zero, every exactly nonzero fitted coefficient is counted, including
tiny floating-point values. No numerical-zero tolerance is added. Coefficients
estimated as exactly zero by DirectLiNGAM remain absent.

KEY RESULTS
{chr(10).join(lines)}
At threshold 0.20, {retained}/{base_count} baseline (0.10) stable directed edges remain
stable. Stability here means selection frequency >=50%; it is a descriptive
display cutoff, not a significance test. Increasing the threshold can only
decrease selection; this was checked for every directed pair.

FILES
directed_edge_frequencies.csv: all 180 possible directed pairs at five thresholds,
including zero-frequency edges, counts and frequencies (900 rows).
adjacency_direction_frequencies.csv: each unordered pair at five thresholds,
with A->B, B->A and no-edge counts/frequencies (450 rows). The three states sum
to 100%. Adjacency frequency = either direction. Conditional direction measures
use only replicates with a selected adjacency; undefined when none is selected.
threshold_summary.csv: 20 configurations x five thresholds, including stable
edge counts, additional adjacencies, and retention relative to the 0.10 baseline.
participant_consistency.csv: 20 sample/identity checks without participant IDs.
source_manifest.csv: input artifact paths and SHA-256 hashes.
figures/: four threshold heatmaps and four direction-state summaries, organized
by pathway and hemisphere; each includes HCP and diagnosis codes 1-4.
analyze_sensitivity.py: reproducible postprocessing and plotting script.

ADDITIONAL CONNECTIONS
The reduced reference adjacencies are striatum-pallidum and pallidum-thalamus;
indirect models also include pallidum-ventral DC. Other pairs are termed
additional, not biologically false. No direction is imposed on these reference
adjacencies. Removing cortex and merging pallidum limit pathway interpretation.
Full frequencies are retained even for connections below the display cutoff.

PARTICIPANT CONSISTENCY
Counts: HCP 928, diagnosis 1: 223, diagnosis 2: 82, diagnosis 3: 21, diagnosis 4: 11.
Confirmed identical participants across all four configurations within each group.
Participant 258 is excluded from diagnosis 1 in BOTH hemispheres and BOTH pathways.
Small groups 3 and 4 remain flagged; bootstrap replicates are not new participants.
Source hashes were unchanged after analysis; the 0.10 frequency results reproduce
all 180 previously reported directed pairs.

MICODAG COMPARISON
Pending matching MICODAG three- and four-node outputs; no identifiable matching
MICODAG files were found in the workspace. No inter-method agreement is claimed.
For that comparison, use the same participants (including exclusion of 258),
feature definitions, preprocessing, and documented matrix conventions. Obtain
both single-fit matrices and bootstrap edge states/frequencies (or replicate
matrices) before comparing skeleton, directions, and stability. Do not interpret
these within-DirectLiNGAM threshold tables as a comparison with MICODAG.

Reproduce from workspace root:
.venv-basal-ganglia/Scripts/python.exe basal_ganglia_sensitivity/analyze_sensitivity.py
'''
    (OUT / 'README.txt').write_text(readme, encoding='utf-8')
    print('\n'.join(lines))
    print(f'At 0.20, {retained}/{base_count} baseline stable directed edges retained.')
    print('PASS: baseline reproduction, mutually exclusive states, monotonicity, participant checks, source preservation.')


if __name__ == '__main__':
    main()
