import pandas as pd
from sklearn.metrics import cohen_kappa_score

# حساب الاتفاق لكل دفعة
for f in ["agreement_batch1.csv", "agreement_batch2.csv"]:
    d = pd.read_csv(f)
    a, b = d["Annotator_1"], d["Annotator_2"]
    agree = (a == b).mean()
    kappa = cohen_kappa_score(a, b)
    print(f, "| cases:", len(d), "| agreement:", round(agree * 100, 1), "% | kappa:", round(kappa, 2))
