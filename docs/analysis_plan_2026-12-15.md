# Analysis plan — value of EEG and EMG beyond the task record

> Note (December 28, 2026): the model was renamed after this plan was written. CMFA-Net below is TEEM in the paper and the code, and "physical exertion" (Borg CR10) is reported as physical fatigue. The plan itself is unchanged.

Fixed: December 15, 2026, before any of the comparisons below were computed. Model version: v14 final run (final_v2), unchanged; no retraining.

## Outcomes and pairs
- Outcomes: within-participant z-scored VAS (mental fatigue) and Borg CR10 (physical exertion), as in v14.
- Pairs: two trials of the same participant whose ratings differ by at least 0.6 SD of the full rating distribution. Each outcome has its own pairs and its own orientation. Rating ties are excluded, and score ties count 1/2.
- Metric: per-participant share of correctly ordered pairs (pairwise concordance; the v14 "AUROC"), averaged over participants with at least 3 pairs.
- Uncertainty: participant bootstrap (10,000 resamples) of paired per-participant differences; two-sided Wilcoxon signed-rank test.

## Models compared (all from saved held-out scores)
- Order rule: the later trial has the higher rating.
- Linear task-context model: least squares on activity × exoskeleton, repetition, position, elapsed time, session half and time since the previous trial, fitted on the other 25 participants.
- Context-only network (A).
- EEG + context (B).
- EMG + context (C).
- Concatenation (D).
- CMFA-Net on the same five seeds (E).
- CMFA-Net on all ten seeds.
- Signals-only network.
- Average of the two arms.
- Exploratory: linear context plus signals-only score, and linear context plus features (ridge).

## Primary contrasts (all pairs; Holm-adjusted within each outcome)
1. E − A: sensors beyond the task record, same network.
2. E − linear task context.
3. A − linear task context: does the network make the task record more useful than a simple model?
4. E − B: adding EMG to EEG plus context.
5. E − C: adding EEG to EMG plus context.
6. E − D: cross-modal attention versus concatenation.

## Descriptive pair-type splits (not adjusted)
- Different activities.
- Same activity and exoskeleton condition (repetitions), overall and separately without and with the exoskeleton.
- Same activity, different exoskeleton condition: all pairs, and pairs with the same repetition number.

## Rating patterns
For repetitions of one block, counts of later-higher, tied and later-lower ratings for each outcome and exoskeleton condition.

## Results already seen before this plan
- Overall AUROC of every v14 configuration: Tables 2, 3, S5.
- The context-only network: 0.722 / 0.736.
- The linear task-context reference in the earlier final/ run: 0.731 / 0.738.
- The same-block results: CMFA-Net 0.895 / 0.866; context-only network vs CMFA-Net on the same seeds, 0.906 vs 0.893 and 0.891 vs 0.876.

Any later analysis is exploratory.
