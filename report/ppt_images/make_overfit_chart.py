# PPT '과적합 확인' 장 그래프: 최종 모델(랜덤포레스트) 구간별 ROC-AUC와 재현율 (outputs/metrics.csv에서 읽음, 저장소 폴더에서 실행)
import pandas as pd, matplotlib.pyplot as plt, numpy as np
plt.rcParams['font.family'] = 'Malgun Gothic'
m = pd.read_csv('outputs/metrics.csv').query("모델 == '랜덤포레스트'").set_index('구간').loc[['훈련용', '판별용', '최종 검증용']]
x = np.arange(3); w = 0.36
fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
b1 = ax.bar(x - w/2, m['ROC-AUC'], w, color='#1B2A59', label='ROC-AUC (순위 능력)')
b2 = ax.bar(x + w/2, m['재현율'], w, color='#3568D4', label='재현율 (경보 = 노랑 이상)')
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f'{b.get_height():.2f}', ha='center', fontsize=20, fontweight='bold', color='#1B2A59')
ax.set_xticks(x, ['훈련용\n1999~2009', '판별용 (선택에 사용)\n2010~2013', '최종 검증용 (마지막 1회)\n2014~2018'], fontsize=15)
ax.set_ylim(0, 1.08); ax.set_yticks([]); ax.spines[['top', 'right', 'left']].set_visible(False)
ax.legend(fontsize=15, frameon=False, loc='upper right', ncol=2, bbox_to_anchor=(1, 1.08))
plt.tight_layout(); plt.savefig('report/ppt_images/overfit_rf.png'); print(m[['ROC-AUC', '재현율']].round(4))
