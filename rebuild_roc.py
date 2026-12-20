"""프로젝트 루트에서 실행하여 노트북 02 최종 검증용 ROC와 혼동행렬을 재생성한다."""
import joblib
import numpy as np
import pandas as pd
import features as F
from pathlib import Path
OUT=Path('outputs')
# 실제 관측을 기업·연도순으로 정렬하고 부도기업의 마지막 관측에만 1을 준다.
art=joblib.load(OUT/'model.joblib')
raw=pd.read_csv('data/american_bankruptcy.csv').rename(columns=F.NAMES).sort_values(['company_name','year']).reset_index(drop=True)
raw['target']=((raw.status_label=='failed') & raw.year.eq(raw.groupby('company_name').year.transform('max'))).astype(int)
D=F.apply_winsor(F.make_ratios(raw),art['lims'])
D['target']=raw.target
part=F.split_part(raw.year)
TR,VA,TE=[D[part==k] for k in ['훈련용','판별용','최종 검증용']]
# 로지스틱 회귀와 랜덤포레스트는 학습된 모델을 사용한다. 나머지는 노트북의 표본 추출과 모델 설정을 재현한다.

import json
from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
pos=TR[TR.target==1]
dd=pd.concat([TR]+[pos]*19).sample(frac=1,random_state=42)
dt=pd.concat([pos,TR[TR.target==0].sample(len(pos),random_state=42)])
tree=make_pipeline(SimpleImputer(strategy='median'),DecisionTreeClassifier(max_depth=3,min_samples_leaf=50,random_state=42)).fit(dt[F.FEAT],dt.target)
def score(m,d):return m.predict_proba(d[F.FEAT])[:,1]
def mlp(h,a):
 m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),MLPClassifier(hidden_layer_sizes=(h,),alpha=a,max_iter=300,early_stopping=True,random_state=42)).fit(dd[F.FEAT],dd.target)
 return roc_auc_score(VA.target,score(m,VA)),m
_,nn=max([mlp(h,a) for h in (8,32) for a in (.001,.1)],key=lambda x:x[0])
print(nn,art['logit'],flush=True)
out={}
# 이름과 원본 재무 수치 없이 구간별 점수와 정답만 저장한다. 기준은 판별용에서만 선택한다.
art['model'][-1].set_params(n_jobs=1)
scores=dict(validation=VA.target.to_numpy(),test=TE.target.to_numpy())
# 지표와 일치하지 않는 결과는 저장하지 않는다.
metrics=pd.read_csv(OUT/'metrics.csv')
for name,m in zip(pd.read_csv(OUT/'metrics.csv').모델.unique(),[art['logit'],tree,art['model'],nn]):
 v=score(m,VA)
 _,ty,_=F.best_thresholds(v,VA.target.values,**F.DEFAULT_COST)
 z=score(m,TE)
 scores[name+"_va"]=v
 scores[name+"_te"]=z
 auc=roc_auc_score(TE.target,z)
 f,t,_=roc_curve(TE.target,z)
 cm=confusion_matrix(TE.target,z>=ty)
 print(name,auc,ty,cm.tolist(),flush=True)
 tn,fp,fn,tp=cm.ravel()
 ref=metrics[(metrics['모델']==name)&(metrics['구간']=='최종 검증용')].iloc[0]
 np.testing.assert_allclose([auc,(tn+tp)/cm.sum(),tp/max(1,tp+fp),tp/(tp+fn),2*tp/max(1,2*tp+fp+fn)],ref[['ROC-AUC','정확도','정밀도','재현율','F1']].astype(float),atol=1e-10)
 out[name]=dict(fpr=f.tolist(),tpr=t.tolist(),auc=auc,cut=ty,cm=cm.tolist(),fixed=confusion_matrix(TE.target,z>=.5).tolist())
(OUT/'roc.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
np.savez_compressed(OUT/'policy_scores.npz',**scores)
