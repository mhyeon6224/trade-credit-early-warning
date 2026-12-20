"""거래처 부도 조기경보 — 중소기업 사장님을 위한 외상·어음 거래 판단 도우미 (Streamlit)

실행: streamlit run app.py
필요 파일: data/american_bankruptcy.csv, outputs/(02_모델링.ipynb 실행 결과), features.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import features as F

st.set_page_config(page_title='거래처 부도 조기경보', page_icon='🚦', layout='wide')
OUT = Path('outputs')
LIGHT = {'green': ('🟢', '거래 진행', '모델 위험도가 낮은 구간이에요. 일반 외상 거래를 해도 좋은 수준이에요.'),
         'yellow': ('🟡', '조건부 거래', '모델 위험도가 중간인 구간이에요. 부도가 확실하다는 뜻이 아니라, '
                    '손실을 줄이도록 선금 일부·담보·보증 또는 외상 한도 축소를 권해요.'),
         'red': ('🔴', '거래 보류', '모델 위험도가 가장 높은 구간이에요. 현금 거래만 하거나 거래를 미루세요.')}


# ---------------- 0. 비밀번호 ----------------
def expected_password():
    # 배포 시 Streamlit secrets에 APP_PASSWORD를 두면 그 값을, 없으면 과제 지정 비밀번호를 쓴다
    try:
        return st.secrets['APP_PASSWORD']
    except Exception:
        return 'kmis'


def check_password():
    if st.session_state.get('ok'):
        return True
    st.title('🚦 거래처 부도 조기경보')
    pw = st.text_input('비밀번호', type='password')
    if pw:
        if pw == expected_password():
            st.session_state['ok'] = True
            st.rerun()
        st.error('비밀번호가 맞지 않아요.')
    return False


if not check_password():
    st.stop()


# ---------------- 1. 모델·데이터 불러오기 (노트북과 같은 전처리) ----------------
@st.cache_resource
def load():
    art = joblib.load(OUT / 'model.joblib')
    raw = pd.read_csv('data/american_bankruptcy.csv').rename(columns=F.NAMES)
    raw = raw.sort_values(['company_name', 'year']).reset_index(drop=True)
    last = raw.groupby('company_name')['year'].transform('max')
    raw['target'] = ((raw['status_label'] == 'failed') & (raw['year'] == last)).astype(int)
    Rw = F.apply_winsor(F.make_ratios(raw), art['lims'])
    D = pd.concat([raw, Rw], axis=1)
    D['구간'] = F.split_part(D['year'])   # 6:2:2 목표, 연도 단위 경계
    D['위험점수'] = art['model'].predict_proba(D[art['features']])[:, 1]
    D['위험점수_비상장'] = art['model_unlisted'].predict_proba(D[art['features_unlisted']])[:, 1]
    q = pd.read_csv(OUT / 'train_quantiles.csv', index_col=0)
    return art, D, q


art, D, Q = load()
VA, TE = D[D['구간'] == '판별용'], D[D['구간'] == '최종 검증용']

# ---------------- 2. 사이드바: 비용 가정 ----------------
st.sidebar.header('💰 비용 가정 (내 사업에 맞게)')
st.sidebar.caption('마진은 근거 범위(3%~23.6%) 안에서 정한 값이고, 외상 금액·손실률·🟡 효과는 근거를 찾지 못한 가정값이에요. 바꾸면 신호등 기준과 정책 비교가 다시 계산돼요.')
cost = dict(
    amount=st.sidebar.number_input('외상 거래 1건 금액 (만 원)', 100, 100000, 1000, step=100),
    loss_rate=st.sidebar.slider('상대 부도 시 못 받는 비율', 0.1, 1.0, 0.8, 0.05),
    margin=st.sidebar.slider('거래 1건 이익률(마진)', 0.01, 0.5, 0.10, 0.01,
                             help='근거 범위 3%~23.6% (한국은행 2024 기업경영분석: 중소기업 매출액영업이익률 3.0% ~ 전산업 매출총이익률 23.6%). '
                                  '거래를 거절해도 고정비는 줄지 않아 잃는 돈은 영업이익보다 매출총이익에 가까워서, 기본 10%는 그 사이 값으로 둔 가정이에요.'),
    yellow_loss_cut=st.sidebar.slider('🟡 선금·담보로 줄어드는 손실 비율', 0.0, 1.0, 0.5, 0.05),
    yellow_churn=st.sidebar.slider('🟡 조건 때문에 떠나는 정상 거래처 비율', 0.0, 1.0, 0.3, 0.05),
)


@st.cache_data
def thresholds_for(cost_items, col='위험점수'):
    # 판별용(2010~2013)에서 지금 비용 가정의 총이익이 최대인 기준값 -> 최종 검증용에는 그대로 적용
    c = dict(cost_items)
    _, ty, tr = F.best_thresholds(VA[col].values, VA['target'].values, **c)
    return float(ty), float(tr)


T_Y, T_R = thresholds_for(tuple(cost.items()))
def risk_pct(v):   # 위험점수(0~1)를 % 표기로: 0.0425 -> '4.25%'
    return F.fmt(v * 100) + '%'
TU_Y, TU_R = thresholds_for(tuple(cost.items()), '위험점수_비상장')
st.sidebar.markdown(f'**현재 기준값** (판별용 2010~2013에서 이익 최대)\n\n'
                    f'- 🟡 노랑: 모델이 본 부도 위험 ≥ {risk_pct(T_Y)} (전체 기업 중 위험도 상위 {F.fmt((VA["위험점수"] >= T_Y).mean()*100)}%)\n'
                    f'- 🔴 빨강: 모델이 본 부도 위험 ≥ {risk_pct(T_R)} (전체 기업 중 위험도 상위 {F.fmt((VA["위험점수"] >= T_R).mean()*100)}%)')


TR = D[D['구간'] == '훈련용']
PROFIT_DEFAULT_SHARE = TR.loc[TR['target'] == 1, '흑자여부'].mean() * 100
_pd = (TE['target'] == 1) & (TE['흑자여부'] == 1)
PD_N = int(_pd.sum()); PD_HIT = int((F.decide(TE.loc[_pd, '위험점수'].values, T_Y, T_R) != 'green').sum())


def pct(var, v):
    """훈련용(1999~2009) 기업 중 몇 % 위치인가 (낮은 쪽부터)."""
    if pd.isna(v):
        return np.nan
    return float(np.interp(v, Q[var].values, Q.index.values * 100))


# 낮을수록 위험한 지표 / 높을수록 위험한 지표
LOW_BAD = ['유동비율', '당좌비율', '자기자본비율', '총자산순이익률(ROA)', '이익잉여금/총자산', 'EBITDA/총부채', '매출액증가율']
HIGH_BAD = ['부채비율']          # 모델 입력은 아니고 사장님에게 익숙한 참고 지표


def explain(row, unlisted=False):
    """로지스틱 회귀 기준, 이 기업의 위험을 가장 많이 올린 지표 3개."""
    lg = art['logit_unlisted' if unlisted else 'logit']
    feats = list(lg.feature_names_in_)
    x = lg[:-1].transform(row[feats].to_frame().T.astype(float))[0]
    contrib = pd.Series(lg[-1].coef_[0] * x, index=feats).sort_values(ascending=False)
    return contrib[contrib > 0].head(3)


def diagnose(row, unlisted=False):
    m = art['model_unlisted' if unlisted else 'model']
    s = float(m.predict_proba(row[list(m.feature_names_in_)].to_frame().T.astype(float))[:, 1][0])
    ty, tr = (TU_Y, TU_R) if unlisted else (T_Y, T_R)
    d = F.decide(np.array([s]), ty, tr)[0]
    icon, title, msg = LIGHT[d]
    rank = (VA['위험점수_비상장' if unlisted else '위험점수'] >= s).mean() * 100
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f'<div style="font-size:72px;text-align:center">{icon}</div>', unsafe_allow_html=True)
        st.markdown(f'<h3 style="text-align:center">{title}</h3>', unsafe_allow_html=True)
        st.caption(f'모델이 본 부도 위험 {risk_pct(s)} · 전체 기업 중 위험도 상위 {F.fmt(rank)}% (2010~2013 상장사 기준)')
        if unlisted:
            st.caption('시가총액 없이 14개 지표로 진단했어요(시가총액 제외 모델, 판별 성능이 15개 모델보다 낮아요). 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.')
    with c2:
        st.write(msg)
        weak = row['당좌비율'] < 100 or row['자기자본비율'] < 30
        if row.get('흑자여부', 0) == 1 and (d != 'green' or weak):
            # 판정에는 반영하지 않는 참고 안내 (규칙을 판정에 넣으면 정상 기업도 많이 노랑이 되어 이익이 줄었음, 02 노트북 7-5)
            st.warning('**참고: 흑자 기업이에요.** 순이익만 보고 안심하지 마세요. '
                       f'훈련용(1999~2009) 부도 직전 기업의 {PROFIT_DEFAULT_SHARE:.0f}%가 흑자였어요. '
                       f'이 기업은 당좌비율 {row["당좌비율"]:,.0f}%, 자기자본비율 {row["자기자본비율"]:,.0f}%예요. '
                       f'모델은 흑자인데 부도한 기업을 잘 잡지 못해요(최종 검증용 {PD_N}곳 중 {PD_HIT}곳). 이 안내는 판정에 반영되지 않아요.')
        n_bad = sum((pct(k, row[k]) < 20) if k in LOW_BAD else (pct(k, row[k]) > 80) for k in LOW_BAD + HIGH_BAD)
        if d == 'green' and (n_bad or row.get('자본잠식', 0) == 1):
            st.info(f'판정은 초록이지만 아래 표에 위험 구간 지표가 {n_bad}개 있어요'
                    f'{" (자본잠식 상태)" if row.get("자본잠식", 0) == 1 else ""}. 외상 한도를 작게 시작하세요.')
        top = explain(row)
        if len(top):
            st.markdown('**위험을 가장 많이 올린 지표** (로지스틱 회귀 기준)')
            for k in top.index:
                st.markdown(f'- **{k}** {F.fmt(row[k])} → 훈련용 기업 중 하위 {pct(k, row[k]):.0f}% 위치 · {F.QUESTIONS[k]}')
        pt = F.payoff_table(**cost)
        st.caption(f'이 판정의 근거 비용: 정상 거래 1건 이익 {pt[("green", 0)]:,.0f}만 원, '
                   f'부도 거래처에 외상 시 손실 {-pt[("green", 1)]:,.0f}만 원')
    # 핵심 지표의 위치
    rows = []
    for k in LOW_BAD + HIGH_BAD:
        p = pct(k, row[k])
        bad = (p < 20) if k in LOW_BAD else (p > 80)
        if k == '부채비율' and pd.isna(row[k]):
            rows.append({'지표': '부채비율 (참고)', '값': '-', '전체 기업 중 위치(하위 %)': np.nan,
                         '상태': '⚠️ 계산 불능: 자기자본 0 이하(자본잠식)', '답하는 질문': '자기 돈 대비 빚이 얼마나 되나'})
            continue
        rows.append({'지표': k + (' (참고)' if k in HIGH_BAD else ''), '값': F.fmt(row[k]), '전체 기업 중 위치(하위 %)': p,
                     '상태': '⚠️ 위험 구간' if bad else '보통',
                     '답하는 질문': F.QUESTIONS.get(k, '자기 돈 대비 빚이 얼마나 되나 (모델 입력 아님)')})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch',
                 column_config={'전체 기업 중 위치(하위 %)': st.column_config.ProgressColumn(min_value=0, max_value=100, format='%.0f%%')})


# ---------------- 3. 화면 ----------------
st.title('🚦 거래처 부도 조기경보')
st.caption('외상·어음 거래 전에, 상대 기업의 재무 안정성으로 부도 위험을 보고 거래 조건을 정하세요.')
tab1, tab2, tab3, tab4 = st.tabs(['① 서비스 소개', '② 거래처 진단', '③ 정책 비교 (비용 시뮬레이션)', '④ 모델 성과와 한계'])

with tab1:
    st.subheader('왜 필요한가')
    st.markdown("""
- 중소기업은 납품 후 대금을 나중에 받는 **외상·어음 거래**가 많아요. 외상은 사실상 상대에게 **돈을 빌려주는 것**이에요.
- 상대가 부도나면 대금을 못 받아요. 그렇다고 모든 거래처에 선금을 요구하면 좋은 거래처를 놓쳐요.
- 신용조회 보고서는 비싸고 어렵고, **순이익 흑자**만 보고 안심하기 쉬워요.

**이 서비스는** 상대 기업의 재무제표 숫자로 부도 직전 재무 상태와 얼마나 닮았는지(부도 위험)를 점수화하고,
**내 사업의 비용 가정**(외상 금액, 마진, 손실률)에 맞춰 🟢 거래 / 🟡 조건부 / 🔴 보류 를 권해요.
""")
    c = st.columns(3)
    for col, k in zip(c, ['green', 'yellow', 'red']):
        col.info(f'{LIGHT[k][0]} **{LIGHT[k][1]}**\n\n{LIGHT[k][2]}')
    st.subheader('외상 전에 확인할 질문과 지표')
    st.markdown(F.rowspan_table(['질문', '지표', '이 지표가 답하는 것'],
                                [(q, [[k, F.QUESTIONS[k]] for k in ks]) for q, ks in F.QUESTION_GROUPS.items()]),
                unsafe_allow_html=True)
    st.subheader('어떻게 만들었나')
    st.markdown(f"""
- 데이터: 미국 NYSE·NASDAQ 상장사 8,971곳, 1999~2018년 재무제표 78,682건 (Kaggle *US Company Bankruptcy Prediction*, CC0)
- 정답: **부도 직전 재무 상태** (부도 기업이 낸 마지막 재무제표 = 1). 원본 라벨이 기업의 모든 연도에 붙어 있던 문제를 직접 고쳤어요. 실제 파산 신청 연도는 파일에 없어 '대리 지표'예요.
- 입력: 외상 전에 확인할 **질문 5가지**에 답하는 공식 재무지표 15개 (한국은행 기업경영분석 11개 + Altman 3개 + Beaver 1개)
- 검증: 훈련용(1999~2009)으로 학습 → 판별용(2010~2013)으로 모델·기준값 선택 → 최종 검증용(2014~2018)으로 한 번만 확인
- 최종 모델: **{art['final_name']}**, 기준값은 오분류 비용(못 받는 손실 vs 놓친 이익)으로 정함
""")

with tab2:
    mode = st.radio('진단 방법', ['예시 기업 고르기', '재무제표 숫자 직접 입력'], horizontal=True)
    if mode == '예시 기업 고르기':
        ex = pd.read_csv(OUT / 'sample_companies.csv').sample(frac=1, random_state=1)   # 신호등이 섞이게
        ex['이름'] = ex['company_name'] + ' · ' + ex['year'].astype(str) + '년'
        pick = st.selectbox('거래처 (기업명은 데이터에서 익명 처리됨, 2014~2018 최종 검증용 기업)', ex['이름'])
        r = D[(D['company_name'] == pick.split(' · ')[0]) & (D['year'] == int(pick.split(' · ')[1][:4]))].iloc[0]
        diagnose(r)
        with st.expander('정답 확인 (시연용)'):
            if r['target'] == 1:
                st.write('이 기업은 **부도기업**으로 분류되었고, 선택한 연도는 그 기업의 **마지막(부도 직전) 재무제표** 관측연도예요. '
                         '실제 파산 신청 연도는 데이터에 없어요.')
            elif r['status_label'] == 'failed':
                st.write('이 기업은 부도기업으로 분류되었지만, 선택한 연도는 마지막 재무제표가 아니라서 정답은 **0**이에요.')
            else:
                st.write('이 기업은 데이터 기간(1999~2018)에 부도기업으로 분류되지 **않았어요**(정답 0).')
    else:
        st.caption('같은 단위(예: 백만 원)로 입력하세요. 전년 값을 비워 두면 평균·증가율이 필요한 지표는 훈련용 중앙값으로 채워요.')
        unlisted = st.checkbox('시가총액을 몰라요 → 시가총액 제외 모델(14개 지표)로 진단', value=False,
                               help='상장사가 아니거나 시가총액을 모를 때 써요. 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.')
        st.markdown('**올해 재무제표**')
        cols = st.columns(4)
        fields = ['유동자산', '재고자산', '유동부채', '총자산', '총부채', '순매출', '순이익', 'EBITDA', 'EBIT',
                  '이익잉여금', '매출채권'] + ([] if unlisted else ['시가총액'])
        defaults = [500, 100, 400, 2000, 1500, 1800, 20, 120, 60, -100, 250, 800]
        vals = {f: cols[i % 4].number_input(f, value=float(v)) for i, (f, v) in enumerate(zip(fields, defaults))}
        vals['매출원가'] = np.nan                      # 최종 15개에는 쓰지 않는 항목
        if unlisted:
            vals['시가총액'] = np.nan
        st.markdown('**전년 재무제표 (선택)** — 평균 총자산·평균 매출채권, 매출액·총자산 증가율 계산에 써요')
        pc = st.columns(4)
        prev = {f: pc[i % 4].number_input(f'전년 {f}', value=None) for i, f in enumerate(['총자산', '총부채', '순매출', '매출채권'])}
        prev = pd.DataFrame([{k: (np.nan if v is None else float(v)) for k, v in prev.items()}])
        r = F.apply_winsor(F.make_ratios(pd.DataFrame([vals]), prev=prev), art['lims']).iloc[0]
        diagnose(r, unlisted=unlisted)

with tab3:
    st.subheader('같은 비용 가정에서 정책별 총이익 비교 — 최종 검증용(2014~2018) 상장사 전체에 적용했다면')
    st.caption('기준값은 판별용(2010~2013)에서 정하고, 최종 검증용에 그대로 적용했어요. 사이드바 가정을 바꿔 보세요.')

    def row(name, dec, d):
        dec = pd.Series(dec, index=d.index)
        return {'정책': name, '총이익(만 원)': F.total_profit(dec, d['target'], **cost),
                '🟢 거래(%)': (dec == 'green').mean() * 100, '🟡 조건부(%)': (dec == 'yellow').mean() * 100,
                '🔴 보류(%)': (dec == 'red').mean() * 100,
                '놓친 부도(건)': int(((dec == 'green') & (d['target'] == 1)).sum()),
                '거절한 정상(건)': int(((dec == 'red') & (d['target'] == 0)).sum())}

    tbl = pd.DataFrame([
        row('전부 거래', np.repeat('green', len(TE)), TE),
        row('전부 보류', np.repeat('red', len(TE)), TE),
        row('규칙: 당좌비율 < 100% 이면 보류', np.where(TE['당좌비율'] < 100, 'red', 'green'), TE),
        row('AI 신호등 시가총액 제외 모델(14개)', F.decide(TE['위험점수_비상장'].values, TU_Y, TU_R), TE),
        row(f'AI 신호등 ({art["final_name"]}, 15개)', F.decide(TE['위험점수'].values, T_Y, T_R), TE),
    ]).set_index('정책')
    tbl['전부 거래 대비(만 원)'] = tbl['총이익(만 원)'] - tbl.loc['전부 거래', '총이익(만 원)']
    st.dataframe(tbl.style.format(F.fmt).format('{:,.0f}', subset=['총이익(만 원)', '전부 거래 대비(만 원)',
                                                                      '놓친 부도(건)', '거절한 정상(건)']),
                 width='stretch')
    ai = tbl.iloc[-1]; allg = tbl.loc['전부 거래']
    m1, m2, m3 = st.columns(3)
    m1.metric('AI 신호등 vs 전부 거래 (총이익)', f'{ai["총이익(만 원)"]:,.0f}만 원', f'{ai["전부 거래 대비(만 원)"]:+,.0f}만 원')
    m2.metric('놓친 부도 (외상 줬다가 못 받는 거래처)', f'{ai["놓친 부도(건)"]:,.0f}건',
              f'{ai["놓친 부도(건)"] - allg["놓친 부도(건)"]:+,.0f}건', delta_color='inverse')
    m3.metric('거절한 정상 거래처', f'{ai["거절한 정상(건)"]:,.0f}건', f'{ai["거절한 정상(건)"]:+,.0f}건', delta_color='inverse')
    # 전부 보류는 손실이 너무 커서 그래프 눈금을 망가뜨리므로 표에만 둔다
    st.bar_chart(tbl.drop(index='전부 보류')['전부 거래 대비(만 원)'], horizontal=True)
    st.caption('그래프: 전부 거래할 때보다 총이익이 얼마나 늘었나(+) 줄었나(−). 전부 보류는 표 참고.')
    n = len(TE)
    st.caption(f'최종 검증용 {n:,}건(기업-연도)에 거래 1건씩 했다고 가정. 실제 부도 직전 재무제표 {TE["target"].sum()}건.')

    st.subheader('컷오프를 왜 0.50으로 두지 않나 — 판별용(2010~2013) 컷오프별 총이익')
    pt = F.payoff_table(**cost)
    st.markdown(f'지금 비용 가정에서 **놓친 부도 1건은 {-pt[("green", 1)]:,.0f}만 원 손실**이에요. '
                f'**잘못 막은 정상 거래처 1건은 {pt[("green", 0)]:,.0f}만 원 기회손실**이에요. '
                '두 실수의 비용이 다르니, 컷오프는 0.50이 아니라 총이익이 가장 큰 곳으로 정해요(거래/보류 2단계 기준 곡선).')
    grid = np.unique(np.round(np.r_[np.linspace(0.002, 0.1, 50), np.linspace(0.1, 0.99, 90), 0.5], 4))   # 이익 최대 지점이 0.1 아래라 그 구간을 촘촘히
    base = F.total_profit(np.repeat('green', len(VA)), VA['target'], **cost)
    curve = pd.DataFrame({'컷오프': grid, '전부 거래 대비 총이익(만 원)': [
        F.total_profit(np.where(VA['위험점수'] >= c, 'red', 'green'), VA['target'], **cost) - base for c in grid]}).set_index('컷오프')
    st.dataframe(pd.DataFrame({'🟢 거래': [pt[('green', 0)], pt[('green', 1)]], '🟡 조건부': [pt[('yellow', 0)], pt[('yellow', 1)]],
                               '🔴 보류': [pt[('red', 0)], pt[('red', 1)]]}, index=['실제 정상', '실제 부도'])
                 .style.format('{:+,.0f}'), width='content')
    st.caption('지금 비용 가정의 거래 1건당 손익(만 원). 사이드바를 바꾸면 이 표와 아래 곡선, 신호등 기준점이 함께 바뀌어요.')
    import altair as alt
    marks = pd.DataFrame({'컷오프': [0.5, T_Y, T_R], '선': ['0.50 (쓰지 않음)', f'노랑 기준 {risk_pct(T_Y)}', f'빨강 기준 {risk_pct(T_R)}']})
    line = alt.Chart(curve.reset_index()).mark_line().encode(
        x=alt.X('컷오프:Q', title='컷오프 (모델이 본 부도 위험 ≥ 컷오프면 보류, 0.05 = 5%, 로그 눈금)', scale=alt.Scale(type='log')),
        # 낮은 컷오프 쪽은 손해가 매우 커서 최댓값 근처가 안 보이므로 아래쪽을 잘라 보여준다 (정확한 값은 아래 캡션)
        y=alt.Y('전부 거래 대비 총이익(만 원):Q', title='전부 거래 대비 총이익 (만 원)',
                scale=alt.Scale(domain=[-60000, max(5000.0, float(curve.max().iloc[0]) * 1.3)], clamp=True)))
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(strokeDash=[2, 2], color='gray').encode(y='y:Q')
    rules = alt.Chart(marks).mark_rule(strokeWidth=2).encode(
        x='컷오프:Q', color=alt.Color('선:N', title='기준선', scale=alt.Scale(range=['black', 'orange', 'red'])))
    st.altair_chart(line + zero + rules, width='stretch')   # 2단계 이익 곡선 + 0.50·노랑·빨강 기준선
    best_c = curve.idxmax().iloc[0]
    st.caption(f'컷오프 0.50: {curve.loc[0.5].iloc[0]:+,.0f}만 원 · 이익 최대 컷오프 약 {risk_pct(best_c)}: {curve.max().iloc[0]:+,.0f}만 원. '
               f'신호등은 같은 방법으로 노랑 {risk_pct(T_Y)}·빨강 {risk_pct(T_R)} 두 값을 찾아요(사이드바).')

    st.markdown('**컷오프를 올리면 무엇을 얻고 잃나** (판별용, 최종 모델)')
    yv = VA['target'].values == 1; sv = VA['위험점수'].values
    rps = pd.DataFrame({'컷오프': grid,
                        '재현율(부도 중 경보)': [((sv >= c) & yv).sum() / yv.sum() for c in grid],
                        '정밀도(경보 중 실제 부도)': [((sv >= c) & yv).sum() / max(1, (sv >= c).sum()) for c in grid],
                        '특이도(정상 중 거래)': [((sv < c) & ~yv).sum() / (~yv).sum() for c in grid]}).melt('컷오프', var_name='지표', value_name='비율')
    st.altair_chart(alt.Chart(rps).mark_line().encode(x=alt.X('컷오프:Q', title='컷오프 (로그 눈금)', scale=alt.Scale(type='log')), y=alt.Y('비율:Q', title='비율'),
                                                       color=alt.Color('지표:N', title='지표')) + rules, width='stretch')

    st.markdown('**비용 가정에 따라 AI 신호등이 더 버는 금액** (판별용, 조합마다 기준점을 다시 찾음, 나머지 가정은 사이드바 값)')

    @st.cache_data
    def cost_grid(cost_items):
        c0 = dict(cost_items); rows = []
        for lr in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            for mg in [0.05, 0.10, 0.15, 0.20, 0.30]:
                c = dict(c0, loss_rate=lr, margin=mg)
                p, ty, _ = F.best_thresholds(VA['위험점수'].values, VA['target'].values, **c)
                rows.append({'부도 시 손실률': f'{lr:.0%}', '거래 마진율': f'{mg:.0%}', '노랑 기준': ty,
                             '전부 거래 대비(만 원)': p - F.total_profit(np.repeat('green', len(VA)), VA['target'], **c)})
        return pd.DataFrame(rows)
    cg = cost_grid(tuple(cost.items()))
    st.altair_chart(alt.Chart(cg).mark_rect().encode(
        x=alt.X('부도 시 손실률:O', title='부도 시 손실률'), y=alt.Y('거래 마진율:O', title='거래 마진율'),
        color=alt.Color('전부 거래 대비(만 원):Q', scale=alt.Scale(scheme='redyellowgreen', domainMid=0), title='전부 거래 대비(만 원)'),
        tooltip=['부도 시 손실률', '거래 마진율', alt.Tooltip('노랑 기준:Q', format='.2f'), alt.Tooltip('전부 거래 대비(만 원):Q', format=',.0f')]),
        width='stretch')
    st.caption('초록일수록 AI 신호등이 전부 거래보다 더 벌어요. 떼일 때 손실이 크고 마진이 얇을수록 기준점이 낮아지고 이 도구의 가치가 커져요.')

with tab4:
    pt_now = F.payoff_table(**cost)
    st.subheader('모델 성과 (🟡 노랑 이상 = 경보 = 양성, 기본 비용 가정의 기준값)')
    st.caption('훈련용 1999~2009 · 판별용 2010~2013(모델·기준값 선택) · 최종 검증용 2014~2018(마지막에 한 번만 확인)')
    m = pd.read_csv(OUT / 'metrics.csv')
    st.dataframe(m.pivot(index='모델', columns='구간', values=['재현율', '정밀도', 'F1', '정확도', 'ROC-AUC']).map(F.fmt),
                 width='stretch')
    st.subheader(f'최종 모델 혼동행렬 — 최종 검증용 2014~2018, 신호등 3단계 (현재 비용 가정)')
    dec_te = F.decide(TE['위험점수'].values, T_Y, T_R); y_te = TE['target'].values
    cm = pd.DataFrame({(lab, k): [int(((dec_te == g) & (y_te == v)).sum()) if k == '건수'
                                  else ((dec_te == g) & (y_te == v)).sum() * pt_now[(g, v)] for g in ['green', 'yellow', 'red']]
                       for v, lab in [(0, '실제 정상'), (1, '실제 부도')] for k in ['건수', '금액(만 원)']},
                      index=['🟢 거래', '🟡 조건부', '🔴 보류'])
    st.dataframe(cm.style.format('{:,.0f}'), width='stretch')
    st.caption('금액 = 건수 × 1건당 결과. 🟢인데 실제 부도 = 놓친 부도(외상 손실). 🔴인데 실제 정상 = 잘못 막은 정상 거래처(금액 0, 마진 기회손실). '
               f'🟡는 손실을 {cost["yellow_loss_cut"]:.0%} 줄이는 대신 정상 거래처 {cost["yellow_churn"]:.0%}가 떠나요.')
    if (OUT / 'figures' / '05_혼동행렬_모델별.png').exists():
        with st.expander('모델 4종 혼동행렬: 컷오프 0.50 vs 판별용 컷오프 (노트북 02, 기본 비용 가정)'):
            st.image(str(OUT / 'figures' / '05_혼동행렬_모델별.png'))
    # 최종 15개 vs 시가총액 제외 모델(14개) — 같은 절차(훈련용 학습, 판별용 기준값), 현재 비용 가정
    from sklearn.metrics import roc_auc_score
    cmp15 = []
    for nm, col, ty in [('최종 15개', '위험점수', T_Y), ('시가총액 제외 모델(14개)', '위험점수_비상장', TU_Y)]:
        for part, d in [('판별용', VA), ('최종 검증용', TE)]:
            alarm = d[col] >= ty
            cmp15.append({'모델': nm, '구간': part, 'ROC-AUC': roc_auc_score(d['target'], d[col]),
                          '재현율(노랑 이상)': alarm[d['target'] == 1].mean(), '정밀도(노랑 이상)': d['target'][alarm].mean()})
    st.markdown('**시가총액 제외 시 성능 변화: 최종 15개 vs 시가총액 제외 모델(14개)** (같은 랜덤포레스트 절차, 현재 사이드바 비용 가정의 기준값)')
    st.dataframe(pd.DataFrame(cmp15).pivot(index='모델', columns='구간').map(F.fmt), width='stretch')
    st.caption('시가총액/총부채를 빼면 ROC-AUC와 정책 이익(③ 탭)이 낮아져요. 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.')
    if (OUT / 'figures' / '03_ROC_평가구간.png').exists():
        st.image(str(OUT / 'figures' / '03_ROC_평가구간.png'), width=480)
    st.subheader('어떤 지표가 위험을 올리나 (로지스틱 회귀 표준화 계수)')
    st.dataframe(pd.read_csv(OUT / 'logit_coef.csv').style.format(F.fmt), hide_index=True, width='stretch')
    st.subheader('한계')
    st.markdown(f"""
- **미국 상장사** 데이터예요. 한국 중소기업 거래처에 그대로 쓰려면 한국 데이터로 다시 학습해야 해요.
- 기업명이 익명이고, 이자비용·현금흐름 항목이 없어 이자보상배율 대신 EBITDA/총부채(Beaver 근사)를 썼어요.
- 정상 기업의 약 68%(전체 기준)는 2018년 전에 데이터가 끝나요(인수합병·상장폐지 등). 일부 부도가 정상에 섞였을 수 있어요.
- '모델이 본 부도 위험(%)'은 실제 부도 확률과 딱 맞지 않아요(예: 5% 이상 구간의 실제 부도 비율은 약 20%). 그래서 '확률'이 아니라 **순위**로 해석해요.
- 불균형(부도 0.70%)은 언더샘플링이나 학습 가중치 대신 **비용 기준 컷오프**로 다뤄요. 판별용 비교에서 그쪽 이익이 가장 컸어요(노트북 02 3-3).
- 비용(외상 금액·손실률·마진·이탈률)은 모두 가정이에요. 마진이 크고 손실률이 낮으면 '전부 거래'보다 못할 수 있어요(③ 탭에서 확인).
- 정답은 '부도 기업의 마지막 재무제표'예요. 실제 파산 신청 연도는 파일에 없어서 **대리 지표**예요.
- **흑자인데 부도한 기업**을 잘 잡지 못해요(최종 검증용 {PD_N}곳 중 {PD_HIT}곳, 현재 기준값). 흑자 기업 안내는 참고용이에요.
- **시가총액/총부채는 상장사만 계산할 수 있어요.** 시가총액 정보가 없는 거래처는 시가총액 제외 모델(14개)로 진단하는데, 판별 성능이 15개 모델보다 낮아요(④ 탭 비교). 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.
- 부채비율은 자기자본이 0 이하면 계산할 수 없어 모델 입력에서 뺐고, 화면에는 참고 지표로만 보여요.

**다음 단계**: 한국 기업 사업보고서 + 재무제표 **주석 텍스트**(소송·담보·우발부채, KOSELF 감성사전)를 더해
'숫자에 보이지 않는 위험'까지 잡기.
""")
