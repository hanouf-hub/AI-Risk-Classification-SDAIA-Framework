import io, zipfile
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

# مقارنة النموذجين على الاختبار الحقيقي
LABELS = ["High", "Limited", "Minimal or No Risk"]
svm_zip = zipfile.ZipFile("../SVM_Results_Complete.zip")
rng = np.random.default_rng(20261209)

for e in ["E1", "E2", "E3", "E4"]:
    s = pd.read_csv(io.BytesIO(svm_zip.read(f"content/svm_outputs/Test_Predictions_{e}_Real.csv")), encoding="utf-8-sig")
    x = pd.read_csv(f"../xlmr_results/test_predictions_{e}_Real.csv", encoding="utf-8-sig")
    m = s[["Case_ID", "True_Label", "Predicted_Label"]].merge(x[["Case_ID", "Predicted_Label"]], on="Case_ID", suffixes=("_svm", "_xlmr"))
    y, a, b = m.True_Label.values, m.Predicted_Label_svm.values, m.Predicted_Label_xlmr.values
    f = lambda t, p: f1_score(t, p, labels=LABELS, average="macro", zero_division=0)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f(y[i], b[i]) - f(y[i], a[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(e, "| SVM:", round(f(y, a), 3), "| XLM-R:", round(f(y, b), 3), "| diff 95% CI:", round(lo, 3), "to", round(hi, 3))
