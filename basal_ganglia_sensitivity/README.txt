THRESHOLD SENSITIVITY AND DIRECTION STABILITY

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
0.00: 61 stable directed edges; 76 stable adjacencies; 32 stable additional adjacencies across 20 configurations.
0.05: 61 stable directed edges; 76 stable adjacencies; 32 stable additional adjacencies across 20 configurations.
0.10: 61 stable directed edges; 76 stable adjacencies; 32 stable additional adjacencies across 20 configurations.
0.15: 59 stable directed edges; 74 stable adjacencies; 32 stable additional adjacencies across 20 configurations.
0.20: 57 stable directed edges; 73 stable adjacencies; 31 stable additional adjacencies across 20 configurations.
At threshold 0.20, 57/61 baseline (0.10) stable directed edges remain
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
