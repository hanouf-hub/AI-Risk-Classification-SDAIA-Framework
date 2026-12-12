# Annotation agreement

Each file lists, for every case, the risk level given by each annotator and the final label used in the dataset.

| File | Cases | Agreement | Cohen's kappa |
|---|---|---|---|
| agreement_batch1.csv | 300 | 82.7% | 0.74 |
| agreement_batch2.csv | 114 | 82.5% | 0.65 |

- In both batches, the two annotators labeled each case separately.
- Agreement was computed on all submitted cases, before exclusions. Excluded cases are marked `Excluded` in `Final_Label`.
- Disagreements were resolved by team discussion.
- Batch 3 was labeled jointly by two annotators through consensus, and the labels of the synthetic cases were reviewed by two annotators through consensus, so no agreement score applies.

Run:

```
python compute_agreement.py
```
