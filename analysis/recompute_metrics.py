"""Recompute the reported metrics from the archived case-level prediction exports.
No model training, checkpoint inference, or source-dataset validation is performed.
Run: python analysis/recompute_metrics.py
Dependencies: pandas, numpy, scikit-learn.
"""
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
A = Path(__file__).resolve().parent
L = ['Unacceptable','High','Limited','Minimal or No Risk']
T = [f'R{i:02}' for i in range(1,8)]
rows=[]; val=[]; per=[]; fixed=[]; paired=[]; shared=[]
for e in ['E1','E2','E3','E4']:
    for split in ['Validation','Real','Synthetic']:
        frames=[]
        for model in ['SVM','XLM-R']:
            p=pd.read_csv(A/'predictions'/f'{model}_{e}_{split}.csv').set_index('Case_ID')
            assert p.index.is_unique
            frames.append(p)
            mask=p.Has_Types==1
            y=p.loc[mask,['True_'+t for t in T]].to_numpy()
            yh=p.loc[mask,['Pred_'+t for t in T]].to_numpy()
            present=y.sum(0)>0
            cm=confusion_matrix(p.True_Label,p.Predicted_Label,labels=L)
            r=dict(model=model,experiment=e,split=split,n=len(p),type_labeled=int(mask.sum()),accuracy=accuracy_score(p.True_Label,p.Predicted_Label),level_macro_f1=f1_score(p.True_Label,p.Predicted_Label,labels=L[1:] if split=='Real' else L if split=='Synthetic' else None,average='macro',zero_division=0),types_macro_f1=f1_score(y[:,present],yh[:,present],average='macro',zero_division=0),types_micro_f1=f1_score(y[:,present],yh[:,present],average='micro',zero_division=0))
            if split=='Validation': val.append(r)
            else:
                r.update(high_to_minimal=int(cm[1,3]),high_total=int(cm[1,:].sum()),unacceptable_predicted=int(cm[:,0].sum()),types_micro_f1_all7=f1_score(y,yh,average='micro',zero_division=0));rows.append(r)
                fixed.append(dict(model=model,experiment=e,split=split,macro_all7=f1_score(y,yh,average='macro',zero_division=0),micro_all7=f1_score(y,yh,average='micro',zero_division=0),false_positives_absent=int(yh[:,~present].sum())))
                for i,t in enumerate(T):per.append(dict(model=model,experiment=e,split=split,type=t,support=int(y[:,i].sum()),predicted_positive=int(yh[:,i].sum()),f1=f1_score(y[:,i],yh[:,i],zero_division=0)))
        p,q=frames
        assert set(p.index)==set(q.index)
        q=q.loc[p.index]; cols=['True_Label','Has_Types']+['True_'+t for t in T]
        assert p[cols].equals(q[cols])
        if split!='Validation':
            x=p.True_Label==p.Predicted_Label;y=q.True_Label==q.Predicted_Label
            paired.append(dict(experiment=e,split=split,both_correct=int((x&y).sum()),svm_only=int((x&~y).sum()),xlmr_only=int((~x&y).sum()),both_wrong=int((~x&~y).sum())))
            for id in p.index[~x&~y]:shared.append(dict(experiment=e,split=split,Case_ID=id,reference=p.loc[id,'True_Label'],svm=p.loc[id,'Predicted_Label'],xlmr=q.loc[id,'Predicted_Label']))
for name,data in [('test_metrics_verified',rows),('validation_metrics_verified',val),('per_type_metrics',per),('fixed_seven_type_metrics',fixed),('paired_errors',paired),('shared_errors',shared)]:
    pd.DataFrame(data).to_csv(A/f'{name}.csv',index=False)
print('Recomputed 8 validation and 16 test rows; matched IDs, labels and masks across models.')
