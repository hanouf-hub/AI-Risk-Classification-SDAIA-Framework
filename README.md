# Bilingual AI System Risk Classification Based on SDAIA's AI Ethics Principles

**A Comparison of Linear SVM and XLM-RoBERTa**  
CPCS 433 – Machine Learning, Fall 2026 | King Abdulaziz University

## 1. Project overview

This research prototype predicts one risk level and zero or more of seven risk types from an Arabic or English description of an AI system. It compares TF-IDF + Linear SVM with a fine-tuned, two-head XLM-RoBERTa Base model. The operational labels are based on SDAIA's AI Ethics Principles and National AI Risk Management Framework. The predictions support preliminary human screening; they are not official regulatory or legal determinations.

## 2. Files and downloads

XLM-R model checkpoints are too large for GitHub and are stored in the `xlmr_outputs` folder on [Google Drive](https://drive.google.com/drive/folders/1r7837P9rjIU35Ew8X1Itfl7B0kBqRWvT).

| File or directory | Purpose |
| --- | --- |
| `AI_Risk_Dataset.zip` | Reviewed data archive; contains training, validation, test and master data. |
| `svm_level_types_with_test.ipynb` | TF-IDF + Linear SVM training and evaluation. |
| `xlmr_level_types.ipynb` | XLM-RoBERTa training and evaluation. |
| `SVM_Results_Complete.zip` | Archived SVM models, validation/test predictions, summaries and reports. |
| `xlmr_results/` | XLM-R test results, validation and test predictions. |
| `annotation_agreement/` | Per-case labels from both annotators for batches 1 and 2, with a script that reproduces the agreement scores. |
| `Annotation_Guidelines.pdf` | Labeling rules used by the annotators. |
| `analysis/` | Paper analyses from the released predictions: `recompute_metrics.py` recomputes all reported metrics, per-type and seven-column scores and paired errors; `bootstrap_compare.py` compares the two models; `xlmr_epoch_history.csv` records the XLM-R training curves. |
| `requirements.txt` | Python dependency manifest. |
| `README.md` | This guide. |

The notebook files are the cleaned reproducibility versions. The archived predictions and checkpoints are the evidence for the results reported in the paper. Keep these original exports unchanged when rerunning experiments.

## 3. Dataset

The dataset contains 593 paired cases (469 real, 124 synthetic), corresponding to 1,186 Arabic and English descriptions. The fixed split is 423 training, 85 validation and 85 test cases, with separate real and synthetic test subsets. Real cases originate from the 2024 U.S. Federal AI Use Case Inventory. All 60 Unacceptable cases are synthetic. There are 18 retained cases without risk-type annotations; they are excluded from type loss and type metrics, not risk-level evaluation. `Master.csv` lists 608 cases: the 593 used in the experiments and 15 real cases excluded during review (marked `Excluded` in the `Split` column).

Labeling: batches 1 and 2 were labeled separately by two annotators (Cohen's kappa 0.74 on 300 cases and 0.65 on 114 cases, computed before exclusions), and disagreements were resolved by team discussion. Batch 3 was labeled jointly by two annotators through consensus; the labels of the synthetic cases were reviewed by two annotators through consensus. Arabic descriptions are machine translations reviewed by the team.

Download `AI_Risk_Dataset.zip` and keep its exact filename. The notebooks extract it into the current working directory:

```text
Train_Val_Data/
  README.txt
  Train_Mixed_EN.csv / Train_Mixed_AR.csv
  Train_Real_EN.csv / Train_Real_AR.csv
  Validation_Mixed_EN.csv / Validation_Mixed_AR.csv
  Validation_Real_EN.csv / Validation_Real_AR.csv
  Validation_Synthetic_EN.csv / Validation_Synthetic_AR.csv
Test_Data/
  Master.csv
  Test_Real_EN.csv / Test_Real_AR.csv
  Test_Synthetic_EN.csv / Test_Synthetic_AR.csv
```

Only the `Text` field is used as the model input. Use the supplied split without reshuffling or merging the test set into training.

| Experiment | Language | Training data | Train | Validation |
| --- | --- | --- | ---: | ---: |
| E1 | English | Real + synthetic | 423 | 85 |
| E2 | Arabic | Real + synthetic | 423 | 85 |
| E3 | English | Real only | 335 | 67 |
| E4 | Arabic | Real only | 335 | 67 |

Each experiment is tested on 67 real and 18 synthetic cases in its corresponding language. Real-only training cannot predict the Unacceptable class.

## 4. Environment and setup

Google Colab with Python 3 is the intended notebook environment. Use a CPU runtime for SVM and a CUDA-enabled GPU runtime for XLM-R. Internet access is required to obtain Python packages and the `FacebookAI/xlm-roberta-base` pretrained checkpoint. Keep sufficient disk space for model files (four XLM-R weights total approximately 4.5 GB, plus tokenizer files, caches and any optional archive). A CPU PyTorch installation is not sufficient for reproducing the recorded GPU training setup.

1. Download both notebooks, the dataset ZIP and `requirements.txt` from this repository.
2. Open the relevant notebook in Colab using **File > Upload notebook**.
3. Upload the dataset ZIP and `requirements.txt` using the Files panel, in the notebook's working directory (normally `/content`).
4. Before running the notebook, install the dependencies in a new code cell:

   ```python
   %pip install -r requirements.txt
   ```

   Colab normally provides PyTorch. Verify CUDA availability for XLM-R; if using a local environment, install the appropriate CUDA-enabled PyTorch build for the system. Restart the runtime if requested, then verify that the uploaded files are still available.
5. Run the notebook cells in order. The built-in dataset setup also prompts for the ZIP if it is missing. Select only the dataset ZIP when prompted.

The saved SVM artifacts identify scikit-learn 1.6.1; the original versions of the other packages were not recorded. The manifest therefore does not claim to be a historical lockfile. A separate SVM verification run using scikit-learn 1.9.1 reproduced the archived case-level predictions. For archived SVM model loading, use the original 1.6.1 version; never load untrusted Joblib files. For new runs, record the installed versions and environment, for example:

```python
import sys, torch
print(sys.version)
print(torch.__version__, torch.cuda.is_available())
```

```python
%pip freeze > environment_versions.txt
```

## 5. Run SVM

1. Open `svm_level_types_with_test.ipynb` and follow the setup above.
2. Run all cells in order. The notebook trains all four experiments and selects level and type C separately on validation macro-F1 from {0.1, 1, 10}.
3. The models use word unigram/bigram TF-IDF, balanced LinearSVC classifiers and seed 20261209. The vectorizer is fitted only on training data.
4. The notebook runs the final held-out evaluations and exports results under `svm_outputs/`:
   - `svm_E1.joblib` through `svm_E4.joblib`
   - `validation_results.csv` and `predictions_E*.csv`
   - `final_test_results.csv`
   - `Test_Predictions_E*_{Real,Synthetic}.csv`
   - `Confusion_Matrix_E*_{Real,Synthetic}.csv` and `Classification_Report_E*_{Real,Synthetic}.csv`
5. The last cell creates `SVM_Results_Complete_reproduced.zip`. Download or save the new archive separately from the original.

To use a trusted archived SVM model without retraining, extract the original archive and place its `content/svm_outputs/` directory at `svm_outputs/` in the notebook's working directory. Run the setup/import, class-definition and metric-definition cells before the saved-model prediction or test cells, skipping the training cell. The notebook defines the `LevelTypesSVM` class required by Joblib deserialization.

## 6. Run XLM-RoBERTa

1. Open `xlmr_level_types.ipynb`. Select **Runtime > Change runtime type > GPU**, and follow the setup above. Check that the notebook prints `device: cuda`.
2. Run all cells in order to train E1–E4 from the base checkpoint. Each experiment uses full fine-tuning, two classification heads, seed 20261209, maximum length 256, batch size 8, dropout 0.1, AdamW learning rate 2e-5, linear warm-up over 10% of scheduled steps, linear decay, and at most 10 epochs. Early stopping uses patience 3 and selects the best mean validation level/type macro-F1. The type threshold is strictly greater than 0.5.
3. The notebook saves each best checkpoint in `xlmr_outputs/xlmr_E*/` (`model.pt`, `setup.json` and tokenizer files), and writes `validation_results.csv`, `predictions_E*.csv`, `test_results.csv`, and `test_predictions_E*_{Real,Synthetic}.csv` to `xlmr_outputs/`.
4. Download or copy the outputs to persistent storage. The final optional ZIP cell is disabled by default to avoid a large additional archive.

For inference without retraining, download the complete archived `xlmr_E1`–`xlmr_E4` directories from Google Drive into `xlmr_outputs/`, preserving each directory's contents. Run the setup/import, data/model/metric definitions and saved-model loader cells, skipping training and any validation-output cells that require files you have not downloaded. Then run the final test cells. The loader initializes the base architecture and loads the saved state dictionary. GPU reruns may produce different results depending on package versions, hardware and numerical behavior.

## 7. Evaluation and reference results

Use risk-level accuracy and macro-F1, risk-type macro-F1 and micro-F1, and the high-to-minimal error count. Type metrics in the primary paper evaluation exclude rows without type labels and include only type columns with positive reference support in the evaluated subset.

Archived real-test risk-level accuracy (%):

| Experiment | SVM | XLM-R |
| --- | ---: | ---: |
| E1 | 67.16 | 71.64 |
| E2 | 70.15 | 62.69 |
| E3 | 73.13 | 70.15 |
| E4 | 70.15 | 71.64 |

The best single real-test level accuracy and macro-F1 are SVM E3 (73.13% and 73.42%). The highest real-test type micro-F1 is SVM E1 (78.07%). XLM-R exceeds SVM on real-test risk level in E1 and E4 and reduces high-to-minimal errors in three experiments, tying in E1. All hyperparameters were selected on the validation set; the test set was held out from training. For real-test macro-F1, the 95% bootstrap confidence interval of the difference between the two models includes zero in all four experiments, so neither model is clearly better on this test set. Run `python bootstrap_compare.py` from the `analysis/` directory to reproduce this check.

## 8. Verification and limitations

The SVM reproduction run matched the archived case-level predictions for all eight held-out experiment/subset combinations. Both Linear SVM and XLM-RoBERTa were trained and evaluated across all four experimental configurations (E1–E4). The archived trained checkpoints, validation and test predictions, and recorded metrics, including the best epoch and validation scores for each experiment, support the reported results. The archived results are the reference for the paper; the accompanying notebooks provide the training and evaluation procedures for reproduction. The real cases come from U.S. federal agencies, so the dataset does not represent AI deployments in Saudi Arabia. Human review remains necessary.

## 9. Sources

- Saudi Data and Artificial Intelligence Authority (SDAIA), *AI Ethics Principles* (2025), Arabic edition, p. 9.
- SDAIA, *National Artificial Intelligence Risk Management Framework* (2026), Arabic edition, pp. 18–20.
- Office of the Federal Chief Information Officer, *2024 Federal AI Use Case Inventory*, V1, https://doi.org/10.3886/E220361V1.
- Office of Management and Budget, updated inventory: https://github.com/ombegov/2024-Federal-AI-Use-Case-Inventory.
- A. Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020, https://doi.org/10.18653/v1/2020.acl-main.747.
- The full bibliography and experimental details are provided in the project paper.
