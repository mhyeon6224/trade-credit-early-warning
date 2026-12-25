"""거래처 부도 조기경보 시스템 — 중소기업 사장님을 위한 외상·어음 거래 판단 도우미 (Streamlit)

실행: streamlit run app.py
필요 파일: data/american_bankruptcy.csv, outputs/(02_모델링.ipynb 실행 결과), features.py
흐름: 🏠 시작 → ①–⑫ 분석 과정(기말 필기 순서) → ⑬–⑯ 내 거래처 적용 → ⑰ 기대효과·한계 (단계 값은 st.session_state로 유지)
"""
import base64
import html
import io
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import features as F
import builder_views as B
import mascot
import dashboard_views as views

st.set_page_config(page_title='거래처 부도 조기경보 시스템', page_icon='assets/favicon.png' if Path('assets/favicon.png').exists() else '🐷', layout='wide', initial_sidebar_state='expanded')
OUT = Path('outputs')
NAVY, BLUE, GREEN, YELLOW, RED = '#1B2A59', '#3568D4', '#16A34A', '#EAB308', '#DC2626'
LIGHT = {'green': ('🟢', '거래 진행', '모델 위험도가 낮은 구간이에요. 일반 외상 거래를 해도 좋은 수준이에요.'),
         'yellow': ('🟡', '조건부 거래', '모델 위험도가 중간인 구간이에요. 부도가 확실하다는 뜻이 아니라, '
                    '손실을 줄이도록 선금 일부·담보·보증 또는 외상 한도 축소를 권해요.'),
         'red': ('🔴', '거래 보류', '모델 위험도가 가장 높은 구간이에요. 현금 거래만 하거나 거래를 미루세요.')}
COLOR = {'green': GREEN, 'yellow': YELLOW, 'red': RED}

# ---------------- 화면 스타일 (카드형 레이아웃) ----------------
st.markdown(f"""<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css');
.stApp, .stApp button, .stApp input, .stApp textarea {{font-family: 'Pretendard Variable', Pretendard, 'Noto Sans KR', 'Malgun Gothic', sans-serif;}}
.stApp {{background: linear-gradient(180deg, #F3F7FF 0%, #FFFCF5 100%) fixed;}}
.stApp :is(h1, h2, h3, h4) {{font-weight: 800; letter-spacing: -.01em;}}
.block-container {{padding-top: 2.2rem; max-width: 1200px;}}
button[data-baseweb="tab"] p {{font-size: 1.02rem; font-weight: 600;}}
/* 탭: 알약 모양 */
[data-baseweb="tab-list"] {{gap: 6px; background: #EAF1FD; padding: 5px; border-radius: 999px;}}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{display: none;}}
button[data-baseweb="tab"] {{border-radius: 999px; padding: 6px 16px; transition: background .15s;}}
button[data-baseweb="tab"]:hover {{background: rgba(255,255,255,.7);}}
button[data-baseweb="tab"][aria-selected="true"] {{background: #fff; box-shadow: 0 2px 8px rgba(27,42,89,.12);}}
button[data-baseweb="tab"][aria-selected="true"] p {{color: {NAVY}; font-weight: 800;}}
/* 단계 이동: 묶음 탭(shadcn/ui Tabs 모양, 위 탭과 같은 색) + 같은 너비 격자로 줄 맞춘 단계 버튼 */
.st-key-grp [data-baseweb="button-group"] {{background: #EAF1FD; padding: 5px; border-radius: 999px; gap: 4px; flex-wrap: nowrap;}}
.st-key-grp [data-baseweb="button-group"] button {{flex: 1 1 auto; min-width: 0; border: 0; border-radius: 999px; background: transparent; padding: 7px 10px; transition: background .15s;}}
.st-key-grp [data-baseweb="button-group"] button:hover {{background: rgba(255,255,255,.7);}}
.st-key-grp button[kind="segmented_controlActive"] {{background: #fff !important; box-shadow: 0 2px 8px rgba(27,42,89,.12);}}
.st-key-grp button p {{font-weight: 600; color: #4B5563; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}}
.st-key-grp button[kind="segmented_controlActive"] p {{color: {NAVY}; font-weight: 800;}}
.st-key-nav [data-baseweb="button-group"] {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;}}
@media (min-width: 1400px) {{.st-key-nav [data-baseweb="button-group"]:has(> :nth-child(5)) {{grid-template-columns: repeat(6, 1fr);}}}}
@media (max-width: 640px) {{.st-key-nav [data-baseweb="button-group"] {{grid-template-columns: repeat(2, 1fr);}}}}
.st-key-nav [data-baseweb="button-group"] button {{width: 100%; padding: 7px 6px;}}
.st-key-nav button p {{font-size: .85rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}}
.st-key-nav button[kind="pillsActive"] p {{font-weight: 800;}}
[class*="st-key-quick_go_"] button {{padding: .45rem .3rem;}}
[class*="st-key-quick_go_"] button p {{white-space: nowrap;}}
@media (max-width: 640px) {{.st-key-grp button [data-testid="stIconEmoji"] {{display: none;}}}}
/* 버튼: 둥글게 + 호버 */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{border-radius: 999px; padding: .45rem 1.2rem; font-weight: 700; transition: transform .12s, box-shadow .12s;}}
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {{transform: translateY(-1px); box-shadow: 0 6px 16px rgba(53,104,212,.22);}}
/* 카드형 묶음 */
[data-testid="stExpander"] details {{border-radius: 16px; background: #fff; box-shadow: 0 2px 10px rgba(27,42,89,.05);}}
[data-testid="stMetric"] {{background: #fff; border: 1px solid #E3E8F4; border-radius: 16px; padding: 12px 16px; box-shadow: 0 2px 10px rgba(27,42,89,.05);}}
[data-testid="stSidebar"] {{border-right: 1px solid #DCE5F5;}}
[data-testid="stSidebar"] .stButton button {{border-radius: 14px; padding: .3rem .5rem;}}
[data-testid="stSidebar"] hr {{margin: .8rem 0; border-color: #D5E0F3;}}
.hero {{position: relative; overflow: hidden; background: linear-gradient(135deg, {NAVY} 0%, {BLUE} 100%); color: #fff; padding: 28px 32px; border-radius: 22px; margin-bottom: 14px; box-shadow: 0 10px 26px rgba(27,42,89,.18);}}
.flow {{background: #fff; border: 1px solid #DCE5F5; border-radius: 999px; padding: 8px 18px; margin: 4px 0 10px; font-weight: 600; color: {NAVY}; font-size: .92rem; box-shadow: 0 2px 8px rgba(27,42,89,.06);}}
[class*="st-key-mycard"] {{background: #FFF7FB; border-color: #F9C6DD !important;}}
.hero .pig {{position: absolute; right: 18px; bottom: 6px; opacity: .97;}}
@media (max-width: 900px) {{.hero .pig {{display: none;}}}}
.hero::after {{content: none; position: absolute; right: 26px; top: 20px; font-size: 1.15rem; letter-spacing: 3px; background: rgba(255,255,255,.16); padding: 5px 12px; border-radius: 999px;}}
.hero h1 {{color: #fff; margin: 0; font-size: 2.1rem; line-height: 1.25;}}
.hero p {{color: #DCE5FA; margin: .45rem 0 0; font-size: 1.05rem;}}
.hero .tag {{display: inline-block; background: rgba(255,255,255,.16); padding: 3px 12px; border-radius: 999px; font-size: .82rem; margin-bottom: 10px;}}
.card {{background: #fff; border: 1px solid #E3E8F4; border-radius: 16px; padding: 16px 18px; box-shadow: 0 4px 14px rgba(27,42,89,.07); height: 100%; transition: transform .15s, box-shadow .15s;}}
.card:hover {{transform: translateY(-2px); box-shadow: 0 8px 20px rgba(27,42,89,.12);}}
.card h4 {{margin: .15rem 0 .35rem; color: {NAVY}; font-size: 1.05rem;}}
.card p {{margin: 0; color: #4B5563; font-size: .92rem;}}
.step {{font-size: .74rem; font-weight: 800; color: {BLUE}; letter-spacing: .08em;}}
.pill {{display: inline-block; padding: 2px 11px; border-radius: 999px; font-weight: 700; font-size: .8rem; color: #fff;}}
.verdict {{border-radius: 18px; padding: 22px 18px; text-align: center;}}
.verdict .big {{font-size: 2.1rem; font-weight: 800; margin: 4px 0;}}
.who {{background: #EEF2FA; border-radius: 12px; padding: 10px 16px; margin-bottom: 12px; color: {NAVY};}}
.small {{font-size: .85rem; color: #6B7280;}}
/* 차분한 요약 띠·표·소개 (⑮ 전략, 시작 화면): 그림자와 호버 없이 가는 선으로만 나눈다 */
.sheet, .lead {{display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); background: #fff; border: 1px solid #D5DCEA; border-radius: 10px; overflow: hidden; margin: .25rem 0 1rem;}}
.lead {{grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));}}
.sheet > div, .lead > div {{padding: 14px 18px; border-left: 1px solid #E4E9F2; border-top: 1px solid #E4E9F2; margin: -1px 0 0 -1px;}}
.lead > div {{padding: 20px 24px;}}
.sheet .k, .lead .k {{font-size: .78rem; font-weight: 700; color: {BLUE}; letter-spacing: .02em;}}
.sheet .v {{font-size: 1.28rem; font-weight: 800; color: {NAVY}; font-variant-numeric: tabular-nums; margin: .2rem 0 .1rem; line-height: 1.3;}}
.lead .v {{font-size: 1.32rem; font-weight: 800; color: {NAVY}; margin: .35rem 0 .5rem; line-height: 1.35; word-break: keep-all;}}
.sheet .n {{font-size: .86rem; color: #4B5563;}}
.lead p {{margin: 0; color: #374151; font-size: .95rem; line-height: 1.6; word-break: keep-all;}}
.spec {{background: #fff; border: 1px solid #D5DCEA; border-radius: 10px; margin: .25rem 0 1rem;}}
.spec table {{width: 100%; border-collapse: collapse; margin: 0;}}
.spec th {{text-align: left; font-size: .8rem; font-weight: 700; color: #4B5563; background: #F5F7FB; padding: 9px 16px; border: 0; border-bottom: 1px solid #D5DCEA;}}
.spec td {{padding: 11px 16px; border: 0; border-top: 1px solid #E4E9F2; font-size: .93rem; color: #374151; vertical-align: top; word-break: keep-all;}}
.spec tr:first-child td {{border-top: 0;}}
.spec td:first-child {{font-weight: 700; color: {NAVY}; white-space: nowrap;}}
.spec {{overflow-x: auto;}}
.spec .bar {{display: inline-block; width: 56px; height: 6px; border-radius: 3px; background: #E4E9F2; vertical-align: middle; margin-right: 8px; overflow: hidden;}}
.spec .bar i {{display: block; height: 100%; background: {NAVY};}}
.spec .nw {{white-space: nowrap;}}
.spec .sub {{font-weight: 400; font-size: .82rem; color: #6B7280; white-space: normal; min-width: 190px; margin-top: 2px;}}
/* 숫자 카드: 좁은 화면에서 "500.0…"처럼 잘리지 않게 줄바꿈을 허용하고, ⑮에서는 글자를 조금 줄인다 */
[data-testid="stMetricValue"] div {{white-space: normal; overflow: visible; text-overflow: clip; word-break: keep-all;}}
.st-key-pro [data-testid="stMetricValue"] {{font-size: 1.45rem;}}
</style>""", unsafe_allow_html=True)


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
    st.markdown('<div class="hero"><span class="tag">AI Business Challenge 2027</span>'
                '<h1>🚦 거래처 부도 조기경보 시스템</h1>'
                '<p>재무건전성 분석과 오분류 비용을 활용한 중소기업 외상거래 의사결정 지원 서비스</p></div>', unsafe_allow_html=True)
    pw = st.text_input('비밀번호', type='password')
    if pw:
        if pw == expected_password():
            st.session_state['ok'] = True
            st.rerun()
        st.error('비밀번호가 맞지 않아요.')
    return False


views.appearance()
INK = '#9bc4ff' if st.session_state.get('dark_mode') else NAVY
if not check_password():
    st.stop()


# ---------------- 1. 모델·데이터 불러오기 (노트북과 같은 전처리) ----------------
@st.cache_resource
def load():
    art = joblib.load(OUT / 'model.joblib')
    # 트리 예측을 고정 순서로 합산해 일괄·개별 점수의 부동소수점 오차를 줄인다.
    for key in ('model', 'model_unlisted'):
        if hasattr(art[key][-1], 'n_jobs'):
            art[key][-1].set_params(n_jobs=1)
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
    return art, D, q, F.make_ratios(raw)


art, D, Q, original = load()
VA, TE = D[D['구간'] == '판별용'], D[D['구간'] == '최종 검증용']
TR = D[D['구간'] == '훈련용']

# ---------------- 2. 사이드바: 비용 가정 ----------------
st.sidebar.header('💰 비용 가정 (내 사업에 맞게)')
st.sidebar.info('🐷 이 값을 바꾸면 신호등 기준(노랑·빨강)이 **내 사업에 맞게** 다시 계산돼요. 모르면 기본값 그대로 두세요.')
st.sidebar.caption('마진은 근거 범위(3%–23.6%) 안에서 정한 값이고, 외상 금액·손실률·🟡 효과는 근거를 찾지 못한 가정값이에요. 바꾸면 신호등 기준·기대손익·정책 비교가 다시 계산돼요.')
# 비용 조건을 한 번에 지정해 같은 시나리오를 다시 검증할 수 있게 한다.
def set_case(loss, margin, reduction, churn):
    for key, value in zip(('loss', 'margin', 'reduction', 'churn'), (loss, margin, reduction, churn)):
        st.session_state[key] = value


if 'loss' not in st.session_state:
    set_case(.8, .10, .50, .30)
st.sidebar.markdown('**⚡ 빠른 설정** — 내 사업과 비슷한 경우를 누르면 아래 값이 한 번에 맞춰져요 (거래 금액은 그대로).')
for label, rates, tip in [('🐷 기본 (마진 10%)', (.8, .10, .50, .30), '02_모델링 파일의 기본 가정'),
                          ('🥖 마진이 얇은 업종 (5%)', (.8, .05, .50, .30), '도매·유통처럼 한 건당 남는 돈이 적은 경우 → 경보를 더 일찍'),
                          ('💎 마진이 두꺼운 업종 (20%)', (.8, .20, .50, .30), '한 건당 남는 돈이 커서 거래를 놓치는 비용이 큰 경우 → 경보를 덜')]:
    st.sidebar.button(label, on_click=set_case, args=rates, help=tip + ' · 손실률 80% · 🟡 손실 감소 50% · 🟡 이탈 30%은 같아요.', use_container_width=True)
cost = dict(
    amount=st.sidebar.number_input('외상 거래 1건 금액 (만 원)', 100, 100000, 1000, step=100),
    loss_rate=st.sidebar.slider('상대 부도 시 못 받는 비율', 0.1, 1.0, step=.05, key='loss'),
    margin=st.sidebar.slider('거래 1건 이익률(마진)', 0.01, 0.5, step=.01, key='margin',
                             help='근거 범위 3%–23.6% (한국은행 2024 기업경영분석: 중소기업 매출액영업이익률 3.0% ~ 전산업 매출총이익률 23.6%). '
                                  '거래를 거절해도 고정비는 줄지 않아 잃는 돈은 영업이익보다 매출총이익에 가까워서, 기본 10%는 그 사이 값으로 둔 가정이에요.'),
    yellow_loss_cut=st.sidebar.slider('🟡 선금·담보로 줄어드는 손실 비율', 0.0, 1.0, step=.05, key='reduction'),
    yellow_churn=st.sidebar.slider('🟡 조건 때문에 떠나는 정상 거래처 비율', 0.0, 1.0, step=.05, key='churn'),
)


def thresholds_for(cost_items, col='위험점수'):
    # 판별용(2010–2013)에서 지금 비용 가정의 총이익이 최대인 기준값 -> 최종 검증용에는 그대로 적용
    c = dict(cost_items)
    _, ty, tr = F.best_thresholds(VA[col].values, VA['target'].values, **c)
    return float(ty), float(tr)


T_Y, T_R = thresholds_for(tuple(cost.items()))
TU_Y, TU_R = thresholds_for(tuple(cost.items()), '위험점수_비상장')
PT = F.payoff_table(**cost)


def risk_pct(v):   # 위험점수(0–1)를 % 표기로: 0.0425 -> '4.25%'
    return F.fmt(v * 100) + '%'


st.sidebar.caption('적용값 · ' + ' / '.join(f'{k} {cost[v]:.0%}' for k, v in
                   [('손실률','loss_rate'), ('마진','margin'), ('손실 감소','yellow_loss_cut'), ('이탈률','yellow_churn')]))
st.sidebar.markdown(f'**추천 모델 · 시가총액 포함 기준값** (판별용 2010–2013에서 이익 최대)\n\n'
                    f'- 🟡 노랑: 모델 위험점수 ≥ {risk_pct(T_Y)} (판별용 표본 중 위험도 상위 {F.fmt((VA["위험점수"] >= T_Y).mean()*100)}%)\n'
                    f'- 🔴 빨강: 모델 위험점수 ≥ {risk_pct(T_R)} (판별용 표본 중 위험도 상위 {F.fmt((VA["위험점수"] >= T_R).mean()*100)}%)')

st.sidebar.write(f'시가총액 제외 · 🟡 {risk_pct(TU_Y)} / 🔴 {risk_pct(TU_R)}')
if T_Y == T_R:
    st.sidebar.info('이 조건에서는 시가총액 포함 모델의 최대 이익 정책에 노랑 구간이 없습니다.')
PROFIT_DEFAULT_SHARE = TR.loc[TR['target'] == 1, '흑자여부'].mean() * 100
_pd = (TE['target'] == 1) & (TE['흑자여부'] == 1)
PD_N = int(_pd.sum()); PD_HIT = int((F.decide(TE.loc[_pd, '위험점수'].values, T_Y, T_R) != 'green').sum())

# ---------------- 3. 지표 해석 도구 ----------------
HIGH_BAD = ['비유동장기적합률', '부채비율']   # 높을수록 위험한 지표 (나머지 지표는 낮을수록 위험)
SHOW = F.FEAT + ['부채비율']                   # 부채비율은 모델 입력이 아닌, 사장님에게 익숙한 참고 지표
GROUP_OF = {k: q for q, ks in F.QUESTION_GROUPS.items() for k in ks}
SHORT = {'① 당장 갚을 현금이 있는가': '현금', '② 빚을 버틸 자본이 있는가': '자본', '③ 본업에서 돈을 버는가': '수익',
         '④ 외상값을 잘 회수하고 매출이 도는가': '회수·회전', '⑤ 회사가 커지는가 줄어드는가': '성장'}
# 훈련용(1999–2009)에서 정상 기업과 부도 직전 기업의 중앙값 (비교 기준)
MED = pd.DataFrame({'정상': TR.loc[TR['target'] == 0, SHOW].median(), '부도 직전': TR.loc[TR['target'] == 1, SHOW].median()})


def pct(var, v):
    """훈련용(1999–2009) 기업 중 몇 % 위치인가 (낮은 쪽부터)."""
    if pd.isna(v):
        return np.nan
    return float(np.interp(v, Q[var].values, Q.index.values * 100))


def safe_pos(var, v):
    """안전도 위치: 0 = 가장 위험한 쪽, 100 = 가장 안전한 쪽 (지표 방향을 맞춘 훈련용 백분위)."""
    p = pct(var, v)
    return 100 - p if (var in HIGH_BAD and pd.notna(p)) else p


def status(pos):
    if pd.isna(pos):
        return '계산 불가'
    return '위험 구간' if pos < 20 else ('주의' if pos < 40 else '양호')


# 정상 기업·부도 직전 기업 중앙값의 질문별 안전도 (화면 레이더와 보고서가 같은 값을 쓴다)
GROUP_REF = {lab: pd.Series({k: safe_pos(k, MED.loc[k, lab]) for k in F.FEAT}).groupby(GROUP_OF).mean().reindex(list(F.QUESTION_GROUPS))
       for lab in ['정상', '부도 직전']}


def radar_svg(g):
    """보고서용 오각형 그림. HTML과 PDF가 같은 SVG를 쓴다 (색은 화면 모드와 무관하게 인쇄용 고정)."""
    import math
    cx, cy, R = 160, 132, 92
    xy = lambda i, v: (cx + R * v / 100 * math.cos(math.radians(72 * i - 90)), cy + R * v / 100 * math.sin(math.radians(72 * i - 90)))
    ring = lambda vals: ' '.join('%.1f,%.1f' % xy(i, v) for i, v in enumerate(vals))
    out = [f'<polygon points="{ring([t] * 5)}" fill="none" stroke="#D7DEEC" stroke-width="1"/>' for t in (20, 40, 60, 80, 100)]
    for i, q in enumerate(F.QUESTION_GROUPS):
        (x, y), (lx, ly) = xy(i, 100), xy(i, 120)
        out.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#D7DEEC" stroke-width="1"/>'
                   f'<text x="{lx:.1f}" y="{ly + 4:.1f}" font-size="11" text-anchor="middle" fill="#1F2937">{q[:1]} {SHORT[q]}</text>')
    series = [('정상 기업 중앙값', GROUP_REF['정상'], GREEN), ('부도 직전 중앙값', GROUP_REF['부도 직전'], RED), ('이 거래처', pd.Series(g), NAVY)]
    for n, (lab, vals, clr) in enumerate(series):
        mine = lab == '이 거래처'
        out.append(f'<polygon points="{ring(vals.fillna(50))}" fill="{clr}" fill-opacity="{.22 if mine else 0}" stroke="{clr}" stroke-width="{3 if mine else 1.5}"/>'
                   f'<line x1="330" y1="{96 + 24 * n}" x2="356" y2="{96 + 24 * n}" stroke="{clr}" stroke-width="{3 if mine else 1.5}"/>'
                   f'<text x="364" y="{100 + 24 * n}" font-size="11" fill="#1F2937">{lab}</text>')
    out.append('<text x="330" y="182" font-size="10" fill="#6B7280">바깥쪽일수록 안전 (0–100)</text>')
    return '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="262" viewBox="0 0 500 262">' + ''.join(out) + '</svg>'


def ai_detail(a):
    """Gemini에 보내는 분석 요약. 기업명·금액·위험점수 없이 질문별 안전도 백분위와 지표 이름만 담는다."""
    f = lambda v: '-' if pd.isna(v) else f'{v:.0f}'
    groups = '; '.join(f'{q} {f(v)}({status(v)}, 정상 기업 중앙값 {f(GROUP_REF["정상"][q])}, 부도 직전 중앙값 {f(GROUP_REF["부도 직전"][q])})' for q, v in a['groups'].items())
    low = a['ind'][a['ind']['상태'].isin(['위험 구간', '주의'])]
    return (f'질문별 안전도(0 가장 위험, 100 가장 안전, 20 미만 위험 구간, 40 미만 주의): {groups}. '
            f'위험을 가장 많이 올린 지표: {", ".join(a["top"].index) or "없음"}. '
            f'위험 구간·주의 지표: {", ".join(low["지표"] + " " + low["상태"]) or "없음"}.')


def explain(row, unlisted=False):
    """로지스틱 회귀 기준, 이 기업의 위험을 가장 많이 올린 지표 3개."""
    lg = art['logit_unlisted' if unlisted else 'logit']
    feats = list(lg.feature_names_in_)
    x = lg[:-1].transform(row[feats].to_frame().T.astype(float))[0]
    contrib = pd.Series(lg[-1].coef_[0] * x, index=feats).sort_values(ascending=False)
    return contrib[contrib > 0].head(3)


def analyze(e):
    """거래처 하나의 판정·위험도·지표 위치·기대손익을 한 번에 계산한다."""
    r, unl = e['row'], e['unlisted']
    m = art['model_unlisted' if unl else 'model']; col = '위험점수_비상장' if unl else '위험점수'
    s = e["batch_score"] if "batch_score" in e else float(m.predict_proba(r[list(m.feature_names_in_)].to_frame().T.astype(float))[:, 1][0])
    ty, tr = (TU_Y, TU_R) if unl else (T_Y, T_R)
    d = F.decide(np.array([s]), ty, tr)[0]
    # 모델 점수는 실제 확률과 딱 맞지 않으므로, 같은 신호등 구간에 든 판별용(2010–2013) 기업의 실제 부도 비율을 기대손익에 쓴다
    zone = F.decide(VA[col].values, ty, tr) == d
    if zone.sum() >= 20:
        p_real = float(VA['target'].values[zone].mean())
    else:   # 구간이 거의 비면(극단적인 비용 가정) 점수가 가장 비슷한 400곳으로 대신한다
        p_real = float(VA['target'].values[np.argsort(np.abs(VA[col].values - s))[:400]].mean())
    ind = []
    for k in SHOW:
        v = r.get(k, np.nan)
        pos = safe_pos(k, v)
        ind.append({'질문': GROUP_OF.get(k, '② 빚을 버틸 자본이 있는가'), '지표': k + (' (참고)' if k not in F.FEAT else ''),
                    '값': v, '안전도 위치': pos, '정상 중앙값': MED.loc[k, '정상'], '부도 직전 중앙값': MED.loc[k, '부도 직전'],
                    '상태': status(pos) if not (k == '부채비율' and pd.isna(v)) else '계산 불능(자본잠식)',
                    '답하는 질문': F.QUESTIONS.get(k, '자기 돈 대비 빚이 얼마나 되나 (모델 입력 아님)')})
    ind = pd.DataFrame(ind)
    model_ind = ind[ind['지표'].isin(F.FEAT)]
    groups = model_ind.groupby('질문', sort=False)['안전도 위치'].mean().reindex(list(F.QUESTION_GROUPS))
    ev = {a: (1 - p_real) * PT[(a, 0)] + p_real * PT[(a, 1)] for a in ['green', 'yellow', 'red']}
    return dict(score=s, decision=d, ty=ty, tr=tr, rank=(VA[col] >= s).mean() * 100, p_real=p_real,
                top=explain(r, unl), ind=ind, groups=groups, ev=ev,
                n_bad=int((model_ind['상태'] == '위험 구간').sum()))


# ---------------- 4. 거래 전략 (규칙 기반 참고 의견) ----------------
GROUP_ACTION = {
    '① 당장 갚을 현금이 있는가': ('결제기한 단축·분할 청구', '단기 지급 여력이 약해요. 대금을 짧은 주기로 나눠 받으면 한 번에 떼일 금액이 줄어요.'),
    '② 빚을 버틸 자본이 있는가': ('담보·지급보증서·매출채권보험', '자본 완충이 얇아요. 손실을 대신 메워 줄 장치(신용보증기금 매출채권보험 등)를 검토하세요.'),
    '③ 본업에서 돈을 버는가': ('소량·반복 주문으로 시작', '본업 이익이 약해요. 큰 물량을 한 번에 외상으로 주기보다 작게 시작해 실적을 확인하세요.'),
    '④ 외상값을 잘 회수하고 매출이 도는가': ('연체 시 출하 중지 조건', '이 회사도 자기 거래처에게서 돈을 늦게 받아요. 계약서에 연체 시 추가 출하를 멈추는 조건을 넣으세요.'),
    '⑤ 회사가 커지는가 줄어드는가': ('거래 규모 유지·축소', '매출이나 자산이 줄고 있어요. 거래 규모를 늘리지 말고 지금 수준에서 지켜보세요.'),
}


def strategy(e, a):
    """판정과 약한 질문 묶음에 따라 거래 조건을 제안한다."""
    d = a['decision']; r = e['row']
    cut, amt = cost['yellow_loss_cut'], cost['amount']
    if d == 'green':
        caution = a['n_bad'] > 0 or r.get('자본잠식', 0) == 1
        headline = '일반 외상 거래를 진행하세요' + (' — 다만 한도는 작게 시작하세요' if caution else '')
        terms = [('결제 조건', '일반 외상 (업계 표준 결제기한)', '위험점수가 노랑 기준보다 낮습니다.'),
                 ('외상 한도', f'평소 수준 (거래 1건 {amt:,.0f}만 원 기준)' if not caution else f'평소의 50–70%로 시작 → 3–6개월 결제 이력 확인 후 늘리기',
                  '위험 구간에 해당하는 지표가 없습니다.' if not caution else f'판정은 초록이지만 위험 구간 지표가 {a["n_bad"]}개 있습니다.'),
                 ('담보·보증', '필요 없음', '현재 비용 가정에 따른 일반 거래 권고입니다.'),
                 ('재점검 주기', '6개월' if caution else '1년 (다음 결산 재무제표가 나오면)', '새 재무제표로 다시 평가하십시오.')]
    elif d == 'yellow':
        headline = '조건부로 거래하세요 — 선금·담보로 떼일 금액을 줄이세요'
        terms = [('선금', f'거래 금액의 30–50% ({amt * 0.3:,.0f}–{amt * 0.5:,.0f}만 원)', f'선금·담보가 손실을 {cut:.0%} 줄인다는 가정(사이드바)으로 기준값을 정했습니다.'),
                 ('담보·보증', '지급보증서 또는 매출채권보험 가입 검토', '미회수 손실을 줄이는 데 도움이 됩니다.'),
                 ('외상 한도', '평소의 50% 이하', '거래처별 위험 집중을 줄입니다.'),
                 ('결제기한', '30일 이내로 단축, 분할 납품·분할 청구', '회수 기간을 단축합니다.'),
                 ('재점검 주기', '분기마다', '조건부 판정 이후의 변화를 확인합니다.'),
                 ('추가 확인', '유료 신용보고서 KR2(14,000원) 조회', '검토 우선순위에 따라 조회비를 관리합니다.')]
    else:
        headline = '외상 거래를 보류하세요 — 현금 거래만 권해요'
        terms = [('결제 조건', '현금 또는 선금 100%', '위험점수가 빨강 기준 이상입니다.'),
                 ('신규 외상', '중단', f'부도 시 거래 1건에 {-PT[("green", 1)]:,.0f}만 원의 손실을 가정합니다.'),
                 ('기존 매출채권', '회수 우선, 추가 출하 보류', '기존 채권 회수를 우선합니다.'),
                 ('재검토 조건', '정밀 신용보고서 KR1(49,000원) 확인 또는 다음 재무제표에서 개선 확인', '거래 재개 전 추가 근거가 필요합니다.'),
                 ('재점검 주기', '매월', '상환 능력의 변화를 확인합니다.')]
    weak = [(q, *GROUP_ACTION[q]) for q, v in a['groups'].items() if pd.notna(v) and v < 25]
    notes = []
    if r.get('흑자여부', 0) == 1 and (d != 'green' or a['n_bad']):
        notes.append(f'흑자 기업이지만 순이익만 보고 안심하지 마세요. 훈련용 부도 직전 기업의 {PROFIT_DEFAULT_SHARE:.0f}%가 흑자였어요.')
    if a.get('cap_note'):
        notes.append(a['cap_note'])
    elif e['unlisted'] and not a.get('model'):
        notes.append('시가총액 없이 시가총액 제외 모델(14개)로 진단해서 15개 모델보다 덜 정확해요. 유료 보고서로 한 번 더 확인하세요.')
    return dict(headline=headline, terms=terms, weak=weak, notes=notes)


# ---------------- 5. 거래처 목록 (탭 사이에 유지) ----------------
FIELDS = ['유동자산', '재고자산', '유동부채', '총자산', '총부채', '순매출', '순이익', 'EBITDA', 'EBIT', '이익잉여금', '매출채권', '시가총액']
PREV_FIELDS = ['총자산', '총부채', '순매출', '매출채권']
NONNEG = ['유동자산', '재고자산', '유동부채', '총자산', '총부채', '순매출', '매출채권', '시가총액']
DEFAULTS = dict(zip(FIELDS, [500, 100, 400, 2000, 1500, 1800, 20, 120, 60, -100, 250, 800]))
EX = pd.read_csv(OUT / 'sample_companies.csv').sample(frac=1, random_state=1)   # 신호등이 섞이게
EX['이름'] = EX['company_name'] + ' · ' + EX['year'].astype(str) + '년'


def validate(v):
    """입력 금액 점검 -> 오류 문장 목록 (비어 있으면 통과)."""
    errs = []
    for k in FIELDS:
        if k != '시가총액' and pd.isna(v.get(k)):
            errs.append(f'{k} 값이 비어 있어요.')
    if errs:
        return errs
    errs += [f'{k}은(는) 0 이상이어야 해요.' for k in NONNEG if pd.notna(v.get(k)) and v[k] < 0]
    if v['총자산'] <= 0:
        errs.append('총자산은 0보다 커야 해요(대부분 비율의 분모예요).')
    if v['유동부채'] <= 0:
        errs.append('유동부채가 0이면 유동비율·당좌비율을 계산할 수 없어요.')
    if v['재고자산'] > v['유동자산']:
        errs.append('재고자산은 유동자산의 일부라 유동자산보다 클 수 없어요.')
    if v['유동자산'] > v['총자산']:
        errs.append('유동자산은 총자산보다 클 수 없어요.')
    if v['유동부채'] > v['총부채']:
        errs.append('유동부채는 총부채의 일부라 총부채보다 클 수 없어요.')
    return errs


def entry_from_amounts(name, vals, prev, source):
    unl = pd.isna(vals.get('시가총액'))
    v = {**vals, '매출원가': np.nan}                 # 매출원가는 최종 15개에 쓰지 않는 항목
    prev_df = pd.DataFrame([{k: prev.get(k, np.nan) for k in PREV_FIELDS}])
    r0 = F.make_ratios(pd.DataFrame([v]), prev=prev_df).iloc[0]   # 경계 적용 전 (내 모델은 자기 경계만 적용)
    r = F.apply_winsor(r0.to_frame().T, art['lims']).iloc[0]
    return dict(name=name, row=r, raw=r0, unlisted=unl, source=source, amounts=vals, prev=prev, truth=None)


def entry_from_example(label):
    c, y = label.split(' · ')[0], int(label.split(' · ')[1][:4])
    r = D[(D['company_name'] == c) & (D['year'] == y)].iloc[0]
    if r['target'] == 1:
        truth = '이 기업은 부도기업으로 분류되었고, 선택한 연도는 그 기업의 마지막(부도 직전) 재무제표 관측연도예요. 실제 파산 신청 연도는 데이터에 없어요.'
    elif r['status_label'] == 'failed':
        truth = '이 기업은 부도기업으로 분류되었지만, 선택한 연도는 마지막 재무제표가 아니라서 정답은 0이에요.'
    else:
        truth = '이 기업은 데이터 기간(1999–2018)에 부도기업으로 분류되지 않았어요(정답 0).'
    return dict(name=label, row=r, raw=original.loc[r.name], unlisted=False, source='예시 기업', amounts={k: r[k] for k in FIELDS}, prev={}, truth=truth)


def remove_entries(clear=False):
    """고른 거래처(또는 전부)를 지운다. 비면 예시 기업 하나로 다시 시작하고, 지운 거래처를 가리키던 선택은 정리한다."""
    comp = st.session_state['companies']
    for n in (list(comp) if clear else st.session_state.get('del_pick', [])):
        comp.pop(n, None)
    st.session_state['del_pick'] = []
    for k in ('my_firm', 'partner'):
        if st.session_state.get(k) not in comp:
            st.session_state.pop(k, None)
    if not comp:
        add_entries([entry_from_example(EX['이름'].iloc[0])])
    elif st.session_state.get('sel') not in comp:
        st.session_state['sel'] = next(iter(comp))


def add_entries(entries):
    for e in entries:
        st.session_state['companies'][e['name']] = e
    st.session_state['sel'] = entries[0]['name']


if 'companies' not in st.session_state:       # 처음 들어오면 예시 기업 하나로 시작
    st.session_state['companies'] = {}
    add_entries([entry_from_example(EX['이름'].iloc[0])])


def on_example():
    if st.session_state.get('ex_pick'):   # 선택을 지우면 None이 들어와 오류가 나므로 건너뛴다
        add_entries([entry_from_example(st.session_state['ex_pick'])])


def on_form():
    vals = {k: st.session_state[f'in_{k}'] for k in FIELDS}
    if st.session_state['in_unl']:
        vals['시가총액'] = np.nan
    vals = {k: (np.nan if v is None else float(v)) for k, v in vals.items()}
    prev = {k: (np.nan if st.session_state[f'prev_{k}'] is None else float(st.session_state[f'prev_{k}'])) for k in PREV_FIELDS}
    errs = validate(vals)
    st.session_state['form_errs'] = errs
    if not errs:
        name = (st.session_state['in_name'] or '').strip() or '직접 입력 거래처'
        add_entries([entry_from_amounts(name, vals, prev, '직접 입력')])


def template_csv():
    cols = ['거래처명'] + FIELDS + [f'전년_{k}' for k in PREV_FIELDS]
    rows = [['예시상사', 500, 100, 400, 2000, 1500, 1800, 20, 120, 60, -100, 250, '', 1900, 1400, 1700, 240],
            ['샘플산업', 900, 150, 300, 3000, 1200, 2600, 180, 320, 240, 600, 300, 1500, 2800, 1100, 2400, 280]]
    return pd.DataFrame(rows, columns=cols).to_csv(index=False).encode('utf-8-sig')


def read_upload(file):
    # 같은 세션 안에서 마지막 파일만 재사용한다. 비용이 바뀌면 아래에서 판정을 새로 계산한다.
    import hashlib
    data = file.getvalue()
    excel = file.name.lower().endswith('.xlsx')
    key = (excel, hashlib.sha256(data).digest(), id(art))
    cached = st.session_state.get('latest_batch')
    if cached and cached[0] == key:
        return cached[1]
    bar = st.progress(0, text='파일 확인 중')
    try:
        if excel:
            df = pd.read_excel(io.BytesIO(data), engine='openpyxl', nrows=301)
        else:
            try:
                df = pd.read_csv(io.BytesIO(data), encoding='utf-8-sig', nrows=301)
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(data), encoding='cp949', nrows=301)
        if len(df) > 300 or df.empty:
            raise ValueError('파일당 1–300행만 가능합니다. 300행이 넘으면 파일을 나눠 주세요.')
        df.columns = df.columns.astype(str).str.strip()
        ren, rows_, notes_ = F.match_columns(df.columns, ['거래처명'] + FIELDS + [f'전년_{k}' for k in PREV_FIELDS])
        df = df[list(ren)].rename(columns=ren)
        st.session_state['upload_map'] = (rows_, notes_)
        missing = [k for k in ['거래처명'] + FIELDS if k != '시가총액' and k not in df]
        if missing or not df.columns.is_unique:
            dup_cols = df.columns[df.columns.duplicated()].tolist()
            raise ValueError('필요한 열이 없어서 진단할 수 없어요. '
                             + (f'빠진 열 {len(missing)}개: ' + ', '.join(missing) + '. ' if missing else '')
                             + ('이름이 겹치는 열: ' + ', '.join(dup_cols) + '. ' if dup_cols else '')
                             + '위의 "📥 양식 CSV 내려받기"로 받은 양식의 열 이름을 그대로 써 주세요 (시가총액·전년_ 열은 비워도 돼요).')
        df = df.replace(r'^\s*$', np.nan, regex=True)
        df['거래처명'] = df['거래처명'].fillna('').astype(str).str.strip()
        dup = df['거래처명'].duplicated(keep=False) & df['거래처명'].ne('')
        entries, bad = [], []
        bar.progress(25, text='중복 이름과 재무 항목 점검 중')
        for i, row in df.iterrows():
            errors = []
            def num(k):
                v = row.get(k)
                if pd.isna(v):
                    return np.nan
                x = pd.to_numeric(str(v).replace(',', ''), errors='coerce')
                if not np.isfinite(x):
                    errors.append(k + ' 숫자 형식 오류')
                    return np.nan
                return float(x)
            vals = {k: num(k) for k in FIELDS}
            prev = {k: num(f'전년_{k}') for k in PREV_FIELDS}
            name = row['거래처명']
            if not name or dup[i]:
                errors.append('거래처명 누락 또는 중복')
            errors.extend(validate(vals))
            if errors:
                bad.append({'행': i+2, '거래처명': name, '문제': ' / '.join(errors)})
            else:
                entries.append(dict(name=name, amounts=vals, prev=prev, unlisted=pd.isna(vals['시가총액']),
                                    source='엑셀 업로드' if excel else 'CSV 업로드', truth=None))
        bar.progress(60, text='재무비율 계산 및 모델별 일괄 예측 중')
        if entries:
            now = pd.DataFrame([e['amounts'] for e in entries]).assign(매출원가=np.nan)
            prev_df = pd.DataFrame([e['prev'] for e in entries])
            ratios0 = F.make_ratios(now, prev=prev_df)
            ratios = F.apply_winsor(ratios0, art['lims'])
            for unl, model in [(False, art['model']), (True, art['model_unlisted'])]:
                idx = [i for i,e in enumerate(entries) if e['unlisted'] == unl]
                if idx:
                    scores = model.predict_proba(ratios.loc[idx, list(model.feature_names_in_)])[:,1]
                    for i, score in zip(idx, scores):
                        r = ratios.iloc[i]
                        entries[i].update(row=r, raw=ratios0.iloc[i], batch_score=float(score),
                                          n_bad=sum(safe_pos(k, r[k]) < 20 for k in F.FEAT))
        result = entries, pd.DataFrame(bad), df, int(dup.sum())
        st.session_state['latest_batch'] = key, result
        bar.progress(100, text='진단 완료')
        return result
    finally:
        bar.empty()


def summary(e):
    # 보고서 목록에는 개별 기업의 상세 설명을 만들지 않고 저장한 점수에 현재 기준을 적용한다.
    if 'batch_score' not in e:
        return analyze(e)
    score = e['batch_score']
    ty, tr, col = (TU_Y, TU_R, '위험점수_비상장') if e['unlisted'] else (T_Y, T_R, '위험점수')
    return dict(score=score, decision=F.decide(np.array([score]), ty, tr)[0], groups={},
                n_bad=e['n_bad'], rank=(VA[col].values >= score).mean()*100)


st.sidebar.divider()
st.sidebar.selectbox('📌 지금 분석 중인 거래처', list(st.session_state['companies']), key='sel',
                     help='② 데이터 불러오기에서 넣은 거래처 목록이에요. 여기서 바꾸면 ⑬–⑯ 단계가 모두 바뀌어요.')
st.sidebar.button('➕ 거래처 추가 (② 데이터 불러오기로)', key='side_add', on_click=lambda: goto(2), use_container_width=True)
E = st.session_state['companies'][st.session_state['sel']]
A0 = A = analyze(E)   # A0 = 우리 추천 모델 판정 (나란히 보기용으로 남긴다)
MY0 = B.active(cost)
OURS = '⭐ 우리 추천 모델 (랜덤포레스트)'
JUDGE = [OURS] + (['🛠️ 내가 학습한 모델'] if MY0 else [])   # 이름을 넣지 않아 ⑨에서 모델을 바꿔도 선택이 유지된다
if st.session_state.get('judge') not in JUDGE:
    st.session_state['judge'] = OURS
USE_MY = st.session_state['judge'] != OURS


def my_analysis(a, my, e=None):
    """재무 분석(지표·질문 묶음)은 그대로, 위험점수·판정·기대손익만 내 모델 기준으로 바꾼다."""
    entry = E if e is None else e
    note = ''
    if entry['unlisted']:
        note = ('시가총액/총부채 결측값은 훈련용 ' + my['fill'] + '으로 대체합니다.'
                if '시가총액/총부채' in my['feats'] else '선택 모델은 시가총액을 사용하지 않습니다.')
    a = dict(a, model=f'내 모델: {my["name"]} · 입력 {len(my["feats"])}개',
             validation=my['validation'], cap_note=note)
    s_ = my['score'](E if e is None else e)
    d_ = F.decide(np.array([s_]), my['ty'], my['tr'])[0]
    zone = F.decide(my['va_s'], my['ty'], my['tr']) == d_
    p_ = float(my['va_y'][zone].mean()) if zone.sum() >= 20 else float(my['va_y'][np.argsort(np.abs(my['va_s'] - s_))[:400]].mean())
    a.update(score=s_, decision=d_, ty=my['ty'], tr=my['tr'], rank=(my['va_s'] >= s_).mean() * 100, p_real=p_,
             ev={k: (1 - p_) * PT[(k, 0)] + p_ * PT[(k, 1)] for k in ['green', 'yellow', 'red']})
    return a


def judge(e):
    """⑬–⑯에서 고른 판정 모델로 거래처 하나를 판정한다 (지금 거래처는 이미 계산한 A를 쓴다)."""
    if e is E:
        return A
    a = analyze(e)
    return my_analysis(a, MY0, e) if USE_MY else a


def model_name(e, a):
    return a.get('model') or ('우리 추천: 시가총액 제외 모델(14개)' if e['unlisted'] else '우리 추천: 랜덤포레스트 15개')


if USE_MY:
    A = my_analysis(A0, MY0)
S = strategy(E, A)


PIG_TEXT = {'green': '튼튼한 저금통 — 마음 놓고 거래', 'yellow': '자물쇠 보물상자 — 선금·담보로 잠그고 거래', 'red': '금 간 저금통 — 우산으로 손실을 막아요'}   # 신호등별 돼지저금통 설명


def show_png(path, width=None):
    """그림을 base64로 바로 넣는다 (펼침 상자·숨은 단계 안에서도 깨지지 않게)."""
    if not Path(path).exists():
        st.caption(f'그림 파일이 없어요: {Path(path).name}')
        return
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:{f"{width}px" if width else "100%"};max-width:100%;border-radius:8px" alt="{Path(path).stem}">',
                unsafe_allow_html=True)


def who():
    icon = LIGHT[A['decision']][0]
    st.markdown(f'<div class="who">📌 <b>{html.escape(E["name"])}</b> · {E["source"]} · {icon} {LIGHT[A["decision"]][1]}'
                f' · 판정 모델 {html.escape(model_name(E, A))} · 위험점수 {risk_pct(A["score"])}</div>', unsafe_allow_html=True)
    if USE_MY:
        st.caption(A['validation'] + ' ' + A['cap_note'])


def card(step, title, body):
    return f'<div class="card"><div class="step">{step}</div><h4>{title}</h4><p>{body}</p></div>'


# ---------------- 6. 보고서 (자체 완결 HTML, 브라우저에서 인쇄하면 PDF) ----------------
def review_reasons(a):
    """훈련 표본에서 상대적으로 취약한 지표를 실제 수치와 함께 표시한다."""
    return [
        f"{row['지표']} {F.fmt(row['값'])} · 정상 중앙값 {F.fmt(row['정상 중앙값'])} · 안전도 {F.fmt(row['안전도 위치'])}/100"
        for _, row in review_rows(a).iterrows()
    ]


def ind_table(df):
    """지표 표. 화면 모드를 따르도록 HTML로 그리고 안전도는 막대와 숫자로 함께 보여준다 (20 미만은 빨강)."""
    bar = lambda v: '–' if pd.isna(v) else f'<span class="nw"><span class="bar"><i style="width:{v:.0f}%{";background:" + RED if v < 20 else ""}"></i></span>{v:.0f}</span>'
    return views.spec(['지표 · 이 지표가 답하는 것', '값', '정상 중앙값', '부도 직전 중앙값', '안전도 (0–100)'],
                      [(f"{r['지표']}<div class=\"sub\">{r['답하는 질문']}</div>", F.fmt(r['값']), F.fmt(r['정상 중앙값']), F.fmt(r['부도 직전 중앙값']), bar(r['안전도 위치']))
                       for _, r in df.iterrows()])


def review_rows(a):
    """안전도 20 미만인 모델 입력 지표 중 가장 낮은 3개."""
    data = a['ind']
    return data[data['지표'].isin(F.FEAT) & (data['안전도 위치'] < 20)].nsmallest(3, '안전도 위치')


@st.cache_data(show_spinner=False, max_entries=16)
def pdf_report(report):
    """같은 진단 내용을 한글 글꼴을 지원하는 A4 문서로 출력한다."""
    import io
    import re
    import pymupdf

    body = report.split('</button>', 1)[1].split('</body>', 1)[0]
    for icon in ('🟢', '🟡', '🔴'):
        body = body.replace(icon, '')
    css = """
    body {font-size: 10pt; line-height: 1.45; color: #253453;}
    h1, h2 {color: #193968;}
    h1 {font-size: 19pt;}
    h2 {font-size: 13pt; margin-top: 14pt;}
    h3 {font-size: 10.5pt; color: #193968; margin-top: 8pt;}
    table {width: 100%; border-collapse: collapse; font-size: 9pt;}
    th, td {padding: 4pt; border: 0.5pt solid #ced9e8;}
    th {background-color: #193968; color: white;}
    .verdict {background-color: #edf4fc; padding: 9pt;}
    """

    def pieces(section):
        # 문단·표 단위로 나눈다. 제목은 바로 뒤 내용과 한 묶음으로 두고, 긴 표는 20행씩 나눠 머리줄을 다시 붙인다.
        blocks = []
        for part in re.split(r'(?=<(?:h1|h2|h3|p|div|table|ul)[ >])', section):
            if not part.strip():
                continue
            parts = [part]
            rows = re.findall(r'<tr>.*?</tr>', part, flags=re.S)
            if part.startswith('<table') and len(rows) > 21:
                tail = part.split('</table>', 1)[1]
                parts = ['<table>' + rows[0] + ''.join(rows[i:i + 20]) + '</table>' for i in range(1, len(rows), 20)]
                parts[-1] += tail
            for piece in parts:
                if blocks and blocks[-1][1]:
                    blocks[-1] = [blocks[-1][0] + piece, piece.startswith('<h')]
                else:
                    blocks.append([piece, piece.startswith('<h')])
        return [block for block, _ in blocks]

    stream = io.BytesIO()
    writer = pymupdf.DocumentWriter(stream)
    page = pymupdf.paper_rect('a4')
    area = page + (34, 35, -34, -35)
    # 위험을 올린 지표·재무지표 상세(3–4번)와 거래 전략은 각각 새 페이지에서 시작한다. 1쪽은 판정과 오각형 그림이 채운다.
    for section in body.replace('<h2>3.', '<!--page--><h2>3.').replace('<h2>5.', '<!--page--><h2>5.').replace('<h2>7.', '<!--page--><h2>7.').split('<!--page-->'):
        blocks = pieces(section)
        if not blocks:
            continue
        # 배경색이 있는 표가 쪽을 넘어가면 PyMuPDF가 앞쪽의 남색 머리줄을 다음 쪽에 다시 그려 빈 쪽이 생겼다.
        # 그래서 묶음마다 따로 배치하고, 남은 자리에 다 안 들어가는 묶음은 다음 쪽에서 시작한다.
        device = writer.begin_page(page)
        top = area.y0
        for block in blocks:
            story = pymupdf.Story(html=block, user_css=css)
            if top > area.y1 - 40:
                writer.end_page()
                device = writer.begin_page(page)
                top = area.y0
            more, filled = story.place(pymupdf.Rect(area.x0, top, area.x1, area.y1))
            if more and top > area.y0:
                writer.end_page()
                device = writer.begin_page(page)
                top = area.y0
                story = pymupdf.Story(html=block, user_css=css)
                more, filled = story.place(area)
            story.draw(device)
            while more:
                writer.end_page()
                device = writer.begin_page(page)
                more, filled = story.place(area)
                story.draw(device)
            top = filled[3] + 4
        writer.end_page()
    writer.close()
    # 글자가 하나도 없는 쪽은 뺀다.
    with pymupdf.open(stream=stream.getvalue(), filetype='pdf') as document:
        blank = [i for i, p in enumerate(document) if not p.get_text().strip()]
        if blank and len(blank) < len(document):
            document.delete_pages(blank)
            return document.tobytes(garbage=4, deflate=True)
    return stream.getvalue()


def combine_reports(diagnosis, strategy):
    # 인쇄용 PDF 두 개를 순서대로 결합한다. 원본의 한글 글꼴과 표 배치를 그대로 보존한다.
    import pymupdf
    with pymupdf.open() as document:
        toc=[]
        for title, source in [('거래처 진단 보고서',diagnosis),('거래 전략 보고서',strategy)]:
            toc.append([1,title,len(document)+1])
            with pymupdf.open(stream=source,filetype='pdf') as part:
                document.insert_pdf(part)
        document.set_toc(toc)
        return document.tobytes(garbage=4,deflate=True)


def report_html(e, a, s):
    esc = html.escape
    icon, title, msg = LIGHT[a['decision']]
    col = COLOR[a['decision']]
    fmtv = lambda v: '-' if pd.isna(v) else F.fmt(v)
    grows = ''.join(f'<tr><td>{esc(q)}</td><td><b>{fmtv(v)}</b></td><td>{fmtv(GROUP_REF["정상"][q])}</td><td>{fmtv(GROUP_REF["부도 직전"][q])}</td><td>{status(v)}</td></tr>'
                    for q, v in a['groups'].items())
    irows = ''.join(f'<tr><td>{esc(r["질문"][:1])}</td><td>{esc(r["지표"])}</td><td>{fmtv(r["값"])}</td><td>{fmtv(r["안전도 위치"])}</td>'
                    f'<td>{fmtv(r["정상 중앙값"])}</td><td>{fmtv(r["부도 직전 중앙값"])}</td><td>{esc(r["상태"])}</td></tr>' for _, r in a['ind'].iterrows())
    top = ''.join(f'<li><b>{esc(k)}</b> {fmtv(e["row"][k])} — {esc(F.QUESTIONS[k])}</li>' for k in a['top'].index) or '<li>위험을 올린 지표가 없어요.</li>'
    terms = ''.join(f'<tr><td><b>{esc(t)}</b></td><td>{esc(p)}</td><td>{esc(w)}</td></tr>' for t, p, w in s['terms'])
    weak = ''.join(f'<li><b>{esc(t)}</b> ({esc(q)}) — {esc(w)}</li>' for q, t, w in s['weak']) or '<li>질문 묶음 중 특히 약한 곳은 없어요.</li>'
    notes = ''.join(f'<li>{esc(n)}</li>' for n in s['notes'])
    names = {'green': '🟢 일반 외상 거래', 'yellow': '🟡 조건부 거래', 'red': '🔴 거래 보류'}
    best = max(a['ev'], key=a['ev'].get)
    evrows = ''.join(f'<tr><td>{names[k]}{" (기대손익 최대)" if k == best else ""}</td><td>{v:+,.0f}</td></tr>' for k, v in a['ev'].items())
    amts = ''.join(f'<tr><td>{k}</td><td>{fmtv(e["amounts"].get(k))}</td></tr>' for k in FIELDS)
    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>거래처 진단 보고서 — {esc(e['name'])}</title>
<style>
body{{font-family:"Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif;color:#1F2937;max-width:900px;margin:24px auto;padding:0 20px;line-height:1.55}}
h1{{color:{NAVY};margin-bottom:4px}} h2{{color:{NAVY};border-bottom:2px solid #E3E8F4;padding-bottom:4px;margin-top:28px}}
.sub{{color:#6B7280}} .verdict{{border-left:10px solid {col};background:#F7F9FD;padding:14px 18px;border-radius:8px}}
.verdict b{{font-size:1.4rem}} table{{border-collapse:collapse;width:100%;margin:8px 0;font-size:.92rem}}
th,td{{border:1px solid #D7DEEC;padding:6px 8px;text-align:left}} th{{background:{NAVY};color:#fff}}
.btn{{background:{BLUE};color:#fff;border:0;padding:8px 16px;border-radius:8px;font-size:1rem;cursor:pointer}}
.note{{font-size:.85rem;color:#6B7280}} @media print{{.btn{{display:none}} body{{margin:0}}}}
</style></head><body>
<button class="btn" onclick="window.print()">인쇄 / PDF로 저장</button>
<h1>거래처 진단 보고서</h1>
<div class="sub">{esc(e['name'])} · 입력 방식: {esc(e['source'])} · 작성일 {date.today():%Y-%m-%d} · 거래처 부도 조기경보 시스템</div>
<h2>1. 판정</h2>
<div class="verdict"><b>{icon} {title}</b><br>{esc(msg)}<br>
{html.escape(model_name(e, a))} · {html.escape(a.get('validation','판별용 2010–2013'))}<br>
모델 위험점수 <b>{risk_pct(a['score'])}</b> · 판별용 위험도 상위 {F.fmt(a['rank'])}% ·
기준값 노랑 {risk_pct(a['ty'])} / 빨강 {risk_pct(a['tr'])}</div>
<h2>2. 질문 5가지로 본 재무 상태</h2>
<p class="note">안전도 위치: 0 = 가장 위험한 쪽, 100 = 가장 안전한 쪽 (공통 비교용 1999–2009 상장사 기준 백분위, 질문 묶음 평균)</p>
<table><tr><th>질문</th><th>이 거래처</th><th>정상 기업 중앙값</th><th>부도 직전 중앙값</th><th>상태</th></tr>{grows}</table>
<p class="note">아래 오각형은 위 표를 그린 것이에요. 이 거래처(남색)가 정상 기업 중앙값(초록)에 가까울수록 안전하고, 부도 직전 중앙값(빨강)에 가까울수록 위험해요.</p>
<div style="text-align:center">{radar_svg(a['groups'])}</div>
<h2>3. 위험을 가장 많이 올린 지표 (로지스틱 회귀 기준)</h2><ul>{top}</ul>
<h2>4. 공통 참고 지표 15개 상세</h2>
<table><tr><th>질문</th><th>지표</th><th>값</th><th>안전도 위치</th><th>정상 중앙값</th><th>부도 직전 중앙값</th><th>상태</th></tr>{irows}</table>
<h2>5. 추천 거래 전략</h2>
<p>우선 확인할 지표 (훈련 표본 안전도 20 미만)</p>
<ul>{''.join('<li>' + esc(reason) + '</li>' for reason in review_reasons(a)) or '<li>해당 지표 없음</li>'}</ul>
<p><b>{esc(s['headline'])}</b></p>
<table><tr><th>항목</th><th>제안</th><th>근거</th></tr>{terms}</table>
<p><b>약한 질문 묶음에 맞춘 추가 조치</b></p><ul>{weak}</ul>
{'<ul>' + notes + '</ul>' if notes else ''}
<h2>6. 거래 1건 기대손익 (만 원)</h2>
<p class="note">판별용 표본에서 추정한 부도 비율 {a['p_real']:.2%}를 썼어요. 비용 가정: 외상 {cost['amount']:,.0f}만 원, 손실률 {cost['loss_rate']:.0%}, 마진 {cost['margin']:.0%}, 🟡 손실 감소 {cost['yellow_loss_cut']:.0%}, 🟡 이탈 {cost['yellow_churn']:.0%}</p>
<table><tr><th>선택</th><th>기대손익</th></tr>{evrows}</table>
<h2>7. 입력한 재무제표 금액</h2><table><tr><th>항목</th><th>금액</th></tr>{amts}</table>
<h2>유의사항</h2>
<ul class="note"><li>미국 상장사(1999–2018) 데이터로 학습한 모델이에요. 한국 중소기업에는 재학습이 필요하고, 비상장기업에서의 성능은 확인되지 않았어요.</li>
<li>정답은 부도 직전(마지막) 재무제표라는 대리 지표예요. 시가총액 포함 모델의 기본 비용 기준 부도 재현율은 31.58%로, 유료 신용조회를 대신하지 않는 보조 도구예요.</li>
<li>거래 전략은 판정과 약한 지표에 따른 규칙 기반 참고 의견이에요. 최종 결정은 거래 이력·현장 정보와 함께 내리세요.</li></ul>
</body></html>"""


# ---------------- 7. 화면 ----------------
st.markdown('<div class="hero"><span class="tag">AI Business Challenge 2027 · 경영학과 202543177 문지현</span>'
            '<h1>🚦 거래처 부도 조기경보 시스템</h1>'
            '<p>외상·어음 거래 전에, 거래처 재무제표로 부도 위험을 보고 거래 조건까지 정하세요.<br>'
            '🐷🛡️ <b>튼튼 저금통</b>이 부도 1건 손실(외상의 80%)을 막아 내 돈을 지켜요.</p>'
            f'<div class="pig">{mascot.img("hero", 105)}</div></div>', unsafe_allow_html=True)
# 하나의 흐름: 시작 -> 분석 과정(00_목표설정 -> 01_데이터탐색 -> 02_모델링 파일 순서) -> 내 거래처 적용 -> 마무리. 현재 단계만 보이고, 버튼으로 다음 단계로 넘어간다.
STEPS = ['🏠 시작', '① 문제와 목표', '② 데이터 불러오기 (내 거래처)', '③ 목표변수 재정의', '④ 데이터 분할', '⑤ 훈련용 탐색', '⑥ 변수 선정',
         '⑦ 전처리', '⑧ 모델 학습', '⑨ 성과 비교·과적합', '⑩ 비용·컷오프', '⑪ 최종 검증 성과', '⑫ 변수 중요도·해석',
         '⑬ 재무 분석', '⑭ 신호등 결과', '⑮ 거래 전략', '⑯ 보고서', '⑰ 기대효과·한계']
st.session_state.setdefault('step', 0)
st.session_state.setdefault('nav', 0)


def goto(i):
    st.session_state['step'] = st.session_state['nav'] = i
    st.session_state['scroll_top'] = True


def on_nav():
    if st.session_state['nav'] is None:          # 같은 단계를 다시 누르면 선택이 풀리므로 되돌린다
        st.session_state['nav'] = st.session_state['step']
    goto(st.session_state["nav"])

# 빠른 진단과 전체 단계가 같은 이동 함수를 사용해 거래처와 비용 설정을 유지한다.
with st.container(border=True):
    st.markdown('**빠른 진단** · 거래처를 입력한 뒤 원하는 결과를 바로 확인하세요.')
    route = [(2, '② 입력'), (13, '⑬ 분석'), (14, '⑭ 신호등'), (15, '⑮ 전략'), (16, '⑯ 보고서')]
    for col, (num, label) in zip(st.columns(5), route):
        current = st.session_state['step']
        col.button(label, key=f'quick_go_{num}', on_click=goto, args=(num,),
                   type='primary' if num == (current or 2) else 'secondary', use_container_width=True)
# 17단계를 묶음 탭 4개로 나누고, 고른 묶음의 단계만 같은 너비 격자로 보여 준다 (shadcn/ui의 Tabs 구성).
GROUPS = {'🏠 시작': [0], '📊 분석 ①–⑫': list(range(1, 13)), '🚦 진단 ⑬–⑯': list(range(13, 17)), '🎯 마무리 ⑰': [17]}
STEP = st.session_state['step']
# 다음 단계·빠른 진단 버튼으로 옮겨도 탭과 단계 표시가 따라오도록 매번 지금 단계에 맞춘다.
st.session_state['grp'] = next(g for g, steps in GROUPS.items() if STEP in steps)
st.session_state['nav'] = STEP
with st.container(key='stepnav'):
    st.segmented_control('단계 묶음', list(GROUPS), key='grp', required=True, label_visibility='collapsed', width='stretch',
                         on_change=lambda: goto(GROUPS[st.session_state['grp']][0]))
    if len(GROUPS[st.session_state['grp']]) > 1:
        st.pills('진행 단계', GROUPS[st.session_state['grp']], format_func=lambda i: STEPS[i].replace(' (내 거래처)', ''), key='nav', on_change=on_nav,
                 required=True, label_visibility='collapsed', width='stretch')
st.caption('위 탭에서 묶음을 고르고 단계를 눌러 이동하거나, 아래 "다음 단계" 버튼을 누르세요. 분석 과정은 00_목표설정 → 01_데이터탐색 → 02_모델링 파일 순서예요.')
KEEP = ('b_upload', 'b_html', 'b_pdf')   # 파일 업로드·다운로드 버튼 값은 다시 넣을 수 없다
for k_ in [k for k in st.session_state if (k.startswith('b_') and k not in KEEP) or k.startswith('advance_') or k in ('judge', 'ex_pick', 'my_firm', 'partner', 'in_name', 'in_unl')]:
    st.session_state[k_] = st.session_state[k_]   # 지금 그리지 않는 단계의 설정도 유지
if st.session_state.pop('scroll_top', False):
    import streamlit.components.v1 as components
    components.html(f"<script>/*{np.random.rand()}*/ const d = window.parent.document;"
                    "(d.querySelector('[data-testid=\"stMain\"]') || d.documentElement).scrollTo(0, 0); window.parent.scrollTo(0, 0);</script>", height=0)
# 지금 단계 하나만 만든다 (다른 단계의 화면·버튼은 만들지 않아 버튼 반응이 빠르다)
PANE, MYCARD = {}, {}
with st.container(key=f'pane{STEP}'):
    MYCARD[STEP] = st.container()
    PANE[STEP] = st.container()
    st.write('')
    l_, m_, r_ = st.columns([1, 2, 1.4])
    if STEP > 0:
        l_.button(f'← {STEPS[STEP - 1]}', key=f'prev{STEP}', on_click=goto, args=(STEP - 1,), use_container_width=True)
    if STEP < len(STEPS) - 1:
        r_.button(f'다음 단계: {STEPS[STEP + 1]} →', key=f'next{STEP}', on_click=goto, args=(STEP + 1,), type='primary', use_container_width=True)
    else:
        r_.button('🏠 처음으로', key='home_end', on_click=goto, args=(0,), use_container_width=True)


def facts(items):
    """긴 글 위에 핵심 숫자를 카드로 한 줄 보여준다 (라벨, 값, 설명)."""
    for col_, (label, value, note) in zip(st.columns(len(items)), items):
        col_.markdown(f'<div class="card"><div class="step">{label}</div><h4 style="font-size:1.35rem">{value}</h4><p>{note}</p></div>', unsafe_allow_html=True)
    st.write('')


def two(a='🛠️ 직접 해보기', b='⭐ 추천 설정과 근거', saved_first=False):
    with PANE[STEP]:
        if saved_first and not st.session_state.get('b_result'):   # 학습 전에는 저장된 우리 모델 결과를 먼저 보여 준다
            t2, t1 = st.tabs([b, a])
            return t1, t2
        return st.tabs([a, b])


start = problem = tab0 = tab_in = b1 = method = target_pane = split_pane = b2 = eda = feat_pane = b3 = prep = None
b4 = b4_why = b5 = compare = b6 = tab_policy = my_final = tab_perf = final_ = tab_why = None
tab_an = tab_pair = tab_res = b7 = tab_st = tab_rep = effect = limits = None
P_ = PANE[STEP]
if STEP == 0:
    start = P_
elif STEP == 1:
    problem = tab0 = P_
elif STEP == 2:
    with P_:
        tab_in, b1, method = st.tabs(['📥 내 거래처 넣기', '📊 모델이 배운 공개 데이터 (Kaggle)', '⭐ 추천 설정과 근거'])
elif STEP == 3:
    target_pane = P_
elif STEP == 4:
    split_pane = P_
elif STEP == 5:
    b2, eda = two()
elif STEP == 6:
    feat_pane = P_
elif STEP == 7:
    b3, prep = two()
elif STEP == 8:
    b4, b4_why = two()
elif STEP == 9:
    b5, compare = two('🛠️ 내가 학습한 모델', '⭐ 저장된 우리 최종 모델', saved_first=True)
elif STEP == 10:
    b6, tab_policy = two('🛠️ 내가 학습한 모델', '⭐ 우리 최종 모델 기준', saved_first=True)
elif STEP == 11:
    with P_:
        my_final, tab_perf = st.container(), st.container()
elif STEP == 12:
    with P_:
        final_, tab_why = st.tabs(['📊 변수 중요도와 해석', '⭐ 우리가 정한 설정과 이유'])
elif STEP == 13:
    with P_:
        with st.expander('➕ 거래처 추가·변경 (모델을 다 본 뒤 여기서 넣어도 돼요)'):
            st.caption('지금 보는 거래처는 왼쪽 사이드바 "지금 분석 중인 거래처"에서 바꿀 수 있어요. 직접 입력·CSV·엑셀 업로드는 ② 데이터 불러오기에서 해요.')
            st.selectbox('예시 기업 바로 추가', EX['이름'], key='ex_pick2', index=None, placeholder='예시 기업을 고르면 바로 분석 대상에 들어가요',
                         on_change=lambda: st.session_state.get('ex_pick2') and add_entries([entry_from_example(st.session_state['ex_pick2'])]))
            st.button('📥 재무제표 직접 입력·파일 업로드하러 가기 (② 데이터 불러오기)', key='goto_input', on_click=goto, args=(2,))
        tab_an, tab_pair = st.tabs(['재무 분석', '기업 비교 (우리 기업 vs 거래처)'])
elif STEP == 14:
    with P_:
        tab_res, b7 = st.container(), st.container()
elif STEP == 15:
    tab_st = P_
elif STEP == 16:
    tab_rep = P_
else:
    with P_:
        effect, limits = st.container(), st.container()
ON = {'start': 0, 'tab0': 1, 'problem': 1, 'tab_in': 2, 'b1': 2, 'method': 2, 'target_pane': 3, 'split_pane': 4, 'b2': 5, 'eda': 5, 'feat_pane': 6, 'b3': 7, 'prep': 7, 'b4': 8, 'b4_why': 8, 'b5': 9, 'compare': 9, 'b6': 10, 'tab_policy': 10, 'my_final': 11, 'tab_perf': 11, 'final_': 12, 'tab_why': 12, 'tab_an': 13, 'tab_pair': 13, 'tab_res': 14, 'b7': 14, 'tab_st': 15, 'tab_rep': 16, 'effect': 17, 'limits': 17}   # 화면 묶음 -> 단계 번호 (지금 단계만 계산해 버튼 반응을 빠르게)

if STEP == ON['method']:
    with method:
        st.subheader('거래 기준을 어떻게 정했나요?')
        st.write('미국 상장기업 8,971곳의 재무제표 78,682건을 연도순으로 나눴습니다.')
        st.info('부도기업의 마지막 관측연도 609건을 부실 사례로 정의했습니다. 실제 파산 신청일과 외상대금 회수 기록은 자료에 없습니다.')
        st.dataframe(pd.DataFrame([
            ['훈련', '1999–2009', '48,789건', '재무비율 계산, 극단값과 결측치 처리 기준 설정, 모델 학습'],
            ['판별', '2010–2013', '14,107건', '모델 4종과 불균형 처리 방식 비교, 거래 손익을 기준으로 경계값 선택'],
            ['최종 검증', '2014–2018', '15,786건', '선택한 정책과 전부 거래했을 때의 모의 손익 비교']
        ], columns=['단계', '회계연도', '관측치', '분석 내용']), hide_index=True, width='stretch')
        st.markdown('#### 원자료 미리보기')
        st.caption('한 행은 한 기업의 한 회계연도입니다. 원본의 failed는 기업 단위 표시입니다. 마지막 관측연도에만 target을 1로 두었습니다.')
        st.dataframe(D.loc[:, ['company_name','year','status_label','target'] + FIELDS].head(10), hide_index=True)
        st.caption('아래 탐색은 미국 상장기업 훈련 자료를 이용합니다. 직접 올린 자료는 거래처 진단 → 데이터 입력에서 확인하세요.')
@st.cache_data(show_spinner=False)
def train_stats():
    train = original.loc[TR.index, F.FEAT]
    stats = train.describe().T
    stats.columns = ['유효 건수','평균','표준편차','최솟값','25%','중앙값','75%','최댓값']
    stats.insert(0, '결측률(%)', train.isna().mean()*100)
    stats.insert(0, '결측 건수', train.isna().sum())
    stats.insert(0, '고유값 수', train.nunique())
    return stats


@st.cache_data(show_spinner=False)
def train_corr():
    return TR[F.FEAT].corr(method='spearman')


@st.cache_data(show_spinner=False, max_entries=16)
def profit_curve(grid, cost_items):
    c = dict(cost_items)
    base = F.total_profit(np.repeat('green', len(VA)), VA['target'], **c)
    return pd.DataFrame({'컷오프': grid, '전부 거래 대비 총이익(만 원)': [
        F.total_profit(np.where(VA['위험점수'] >= g, 'red', 'green'), VA['target'], **c) - base for g in grid]}).set_index('컷오프')


if STEP == ON['eda']:
    with eda:
        st.subheader('훈련용 데이터 탐색 · 1999–2009')
        # 검증 기간의 정보가 변수 탐색에 섞이지 않도록 훈련용 원본 비율만 사용한다.
        train = original.loc[TR.index,F.FEAT]
        c1, c2, c3 = st.columns(3)
        c1.metric('기업 수', f'{TR.company_name.nunique():,}곳')
        c2.metric('기업·연도', f'{len(TR):,}건')
        c3.metric('부실 표시 비율', f'{TR.target.mean()*100:,.2f}%')
        stats = train_stats()
        st.markdown('#### 지표별 기초 통계 · 극단값 조정 전')
        st.dataframe(stats.style.format({k:'{:,.0f}' if k.endswith(('건수','값 수')) else '{:,.2f}' for k in stats}))
        var = st.selectbox('정상과 부실 사례를 비교할 지표', F.FEAT)
        fig = go.Figure()
        for value, label in [(0,'정상'),(1,'부도기업 마지막 관측')]:
            fig.add_box(y=TR.loc[TR.target==value,var].dropna(), name=label, marker_color='lightblue',
                        line_color='#4C78A8',marker_symbol='circle-open',boxpoints='outliers')
        fig.update_layout(title='정상·부실 집단별 분포', yaxis_title=var, yaxis_tickformat=',.2f', showlegend=False)
        views.chart(fig)
        st.caption('집단 비교는 극단값 조정 후 결측을 제외했습니다. 상자 안의 선은 중앙값입니다.')
        st.markdown('#### 다른 지표와의 상관관계')
        corr = train_corr()[var].drop(var).sort_values(ascending=False)
        st.dataframe(corr.to_frame('스피어만 순위상관계수').style.format('{:,.2f}'))
        views.explore(train, TR, TR.target)
if STEP == ON['compare']:
    with compare:
        st.markdown('**모델별 비교** · 질문을 선택하면 해당 지표의 최종 검증 결과를 볼 수 있습니다.')
        question = st.selectbox('평가 기준', ['위험 순위를 잘 구분했나요?', '부실 사례를 얼마나 잡았나요?', '경보 중 부실 사례는 얼마나 되나요?'])
        measure = {'위험 순위를 잘 구분했나요?': 'ROC-AUC', '부실 사례를 얼마나 잡았나요?': '재현율',
                   '경보 중 부실 사례는 얼마나 되나요?': '정밀도'}[question]
        results = pd.read_csv(OUT / 'metrics.csv')
        views.evaluation(results,cost,measure)
if STEP == ON['prep']:
    with prep:
        st.write('당년과 전년 재무제표로 비율을 계산합니다. 전년 자료가 없거나 분모가 0인 경우 등 계산할 수 없는 값은 결측으로 남깁니다. 훈련 자료에서 정한 한계값과 중앙값을 이후 기간에도 적용합니다.')
        with st.expander('전처리 전후 비교 · 훈련용 재무비율', expanded=True):
            k = st.selectbox('비교할 재무지표', F.FEAT)
            before, after = original.loc[TR.index,k], TR[k]
            median = art['model'][0].statistics_[list(art['model'].feature_names_in_).index(k)]
            st.write(f'극단값 조정 {((before != after) & before.notna()).sum():,}건 · 결측 {after.isna().sum():,}건 · 대체 중앙값 {median:,.2f}')
            causes = pd.read_csv(OUT / '계산불가_사유_요약.csv')
            causes = causes.loc[(causes['구간']=='훈련용') & (causes['지표']==k),['사유','건수','구간 대비(%)']]
            if not causes.empty:
                st.markdown('**원본 비율을 계산할 수 없는 이유 · 훈련용**')
                st.dataframe(causes.style.format({'건수':'{:,.0f}','구간 대비(%)':'{:,.2f}'}),hide_index=True)
            lo,hi = art['lims'].loc[[.01,.99],k]
            st.write(f'훈련용 1백분위 {lo:,.2f} · 99백분위 {hi:,.2f} · 하한 미만 {(before<lo).sum():,}건 · 상한 초과 {(before>hi).sum():,}건')
            st.caption('극단값은 행을 삭제하지 않고 양쪽 경계로 제한합니다. 아래 중앙값은 최종 랜덤포레스트에 저장된 값입니다.')
            stage = pd.DataFrame({'원본':before,'경계 적용':after,'중앙값 대체':after.fillna(median)})
            stats = stage.describe().T
            stats.columns=['유효 건수','평균','표준편차','최소','25%','중앙값','75%','최대']
            stats.insert(0,'결측 건수',stage.isna().sum())
            st.dataframe(stats.style.format({c:'{:,.0f}' if c.endswith('건수') else '{:,.2f}' for c in stats}))
            with st.expander('값이 변경된 사례 보기'):
                changed=stage.loc[before.isna() | before.ne(after)].head(20)
                st.dataframe(TR.loc[changed.index,['company_name','year']].join(changed).style.format(
                    {col:'{:,.2f}' for col in stage},na_rep='결측'),hide_index=True)
            fig = go.Figure()
            for label, values in [('원본', before), ('극단값 조정', after), ('중앙값 대체', after.fillna(median))]:
                fig.add_box(y=values.dropna(), name=label, marker_color='lightblue', line_color='#4C78A8',
                            marker_symbol='circle-open', boxpoints='outliers')
            fig.update_layout(title='훈련 데이터 전처리 단계별 분포', yaxis_title=k, yaxis_tickformat=',.2f', showlegend=False)
            views.chart(fig)
if STEP == ON['final_']:
    with final_:
        with st.expander('랜덤포레스트 변수 중요도 · 시가총액 포함'):
            # 전체 트리에서 분할에 기여한 비중을 원래 정밀도로 정렬하고 표시할 때만 반올림한다.
            model = art['model']
            importance = pd.Series(model[-1].feature_importances_*100, index=model.feature_names_in_).sort_values()
            fig = go.Figure(go.Bar(x=importance.values,y=importance.index,orientation='h',marker_color='#4C78A8',
                                   text=[f'{v:,.2f}%' for v in importance],textposition='outside',
                                   name='불순도 감소 기반 중요도',showlegend=True))
            fig.update_layout(height=550, xaxis_title='변수 중요도(%)',xaxis_tickformat=',.2f',
                              xaxis_range=[0,importance.max()*1.35],legend=dict(x=1,y=0,xanchor='right'))
            views.chart(fig)
            st.caption('모델 전체에서 분할에 기여한 비중입니다. 개별 거래처의 위험 방향이나 인과관계는 알 수 없습니다.')

if STEP == ON['start']:
    with start:
        st.subheader('이 앱은 무엇인가요?')
        st.markdown('<div class="lead">'
                    '<div><div class="k">WHO · 누구를 위한 앱</div><div class="v">외상 거래가 많은 중소기업 영업·재무 담당자</div>'
                    '<p>비싼 신용보고서를 모든 거래처에 살 수 없는 회사.</p></div>'
                    '<div><div class="k">WHY · 무엇을 위한 앱</div><div class="v">거래처의 부도 위험을 미리 보고 외상 거래 조건을 정합니다</div>'
                    '<p>외상·어음으로 물건을 파는 <b>중소기업 사장님</b>이 거래처의 재무제표 숫자만으로 <b>부도 위험</b>을 보고, '
                    '내 사업의 마진·손실률에 맞춰 <b>🟢 거래 / 🟡 조건부 / 🔴 보류</b>와 거래 조건까지 정하도록 돕는 AI 조기경보 서비스예요.</p></div></div>',
                    unsafe_allow_html=True)
        st.markdown(views.spec(['구분', '내용'],
                               [('HOW · 어떻게 판단하나', '미국 상장사 78,682건으로 학습한 AI가 부도 직전 재무제표와 얼마나 닮았는지 점수를 내고, 비용 기준으로 신호등을 정해요.'),
                                ('GET · 무엇을 얻나', '신호등 판정, 약한 재무 영역, 선금·담보·한도 같은 거래 전략, 내려받는 PDF 보고서.')]), unsafe_allow_html=True)
        st.markdown('**판정은 세 가지 신호등으로 나와요**')
        c = st.columns(3)
        for col_, k in zip(c, ['green', 'yellow', 'red']):
            col_.markdown(f'<div class="card" style="text-align:center">{mascot.img(k, 110)}<h4>{LIGHT[k][0]} {LIGHT[k][1]}</h4>'
                          f'<p><b>{PIG_TEXT[k]}</b><br>{LIGHT[k][2]}</p></div>', unsafe_allow_html=True)
        st.subheader('이렇게 진행돼요')
        st.markdown('<div class="lead">' + ''.join(f'<div><div class="k">{stp}</div><div class="v">{t}</div><p>{b}</p></div>' for stp, t, b in [
            ('①–⑫', '분석 과정', '문제와 목표 → 데이터(내 거래처 넣기) → 목표변수 → 분할 → 훈련용 탐색 → 변수 선정 → 전처리 → 모델 학습 → 과적합 → 비용·컷오프 → 최종 검증 → 해석. ⭐ 추천 설정이 기본이고, 직접 바꿔 학습할 수도 있어요.'),
            ('⑬–⑯', '내 거래처 적용', '② 에서 넣은 내 거래처로 재무 분석 → 신호등 결과 → 거래 전략 → 보고서 내려받기.'),
            ('⑰', '마무리', '기대효과(비용 절감·비즈니스 전략)와 한계.')]) + '</div>', unsafe_allow_html=True)
        st.write('')
        l_, r_ = st.columns(2)
        l_.button('📚 처음부터 단계별로 보기 (① 문제와 목표부터)', key='start_full', on_click=goto, args=(1,), type='primary', use_container_width=True)
        r_.button('🚦 내 거래처 넣고 바로 진단하기 (② 데이터 불러오기로)', key='start_quick', on_click=goto, args=(2,), use_container_width=True)
        st.caption('왼쪽 사이드바의 비용 가정(외상 금액·손실률·마진 등)은 어느 단계에서든 바꿀 수 있고, 신호등 기준이 바로 다시 계산돼요.')

if STEP == ON['tab0']:
    with tab0:
        st.markdown('#### ① 문제와 목표 정의')
        st.caption('탭을 눌러 주제별로 읽어 보세요. 내용은 네 탭에 나눠 담았어요.')
        why_, ask_, how_, goal_ = st.tabs(['❓ 왜 필요한가', '📋 질문·지표', '🛠️ 어떻게 만들었나', '🎯 목표·비용 가정'])
        with why_:
            for col_, (n, t, b) in zip(st.columns(3), [
                    ('문제 1', '외상은 돈을 빌려주는 것', '중소기업은 납품 후 대금을 나중에 받는 <b>외상·어음 거래</b>가 많아요. 외상은 사실상 상대에게 <b>돈을 빌려주는 것</b>이에요.'),
                    ('문제 2', '전부 선금을 받을 수도 없어요', '상대가 부도나면 대금을 못 받아요. 그렇다고 모든 거래처에 선금을 요구하면 좋은 거래처를 놓쳐요.'),
                    ('문제 3', '흑자만 보고 안심하기 쉬워요', '신용조회 보고서는 비싸고 어렵고, <b>순이익 흑자</b>만 보고 안심하기 쉬워요.')]):
                col_.markdown(f'<div class="card"><div class="step">{n}</div><h4>{t}</h4><p>{b}</p></div>', unsafe_allow_html=True)
            st.write('')
            st.info('**이 서비스는** 상대 기업의 재무제표 숫자로 부도 직전 재무 상태와 얼마나 닮았는지(부도 위험)를 점수화하고, '
                    '**내 사업의 비용 가정**(외상 금액, 마진, 손실률)에 맞춰 🟢 거래 / 🟡 조건부 / 🔴 보류 를 권해요.')
            c = st.columns(3)
            for col_, k in zip(c, ['green', 'yellow', 'red']):
                col_.markdown(f'<div class="card" style="text-align:center">{mascot.img(k, 110)}<h4>{LIGHT[k][0]} {LIGHT[k][1]}</h4>'
                              f'<p><b>{PIG_TEXT[k]}</b><br>{LIGHT[k][2]}</p></div>', unsafe_allow_html=True)
        with ask_:
            st.subheader('외상 전에 확인할 질문과 지표')
            st.markdown(F.rowspan_table(['질문', '지표', '이 지표가 답하는 것'],
                                        [(q, [[k, F.QUESTIONS[k]] for k in ks]) for q, ks in F.QUESTION_GROUPS.items()]),
                        unsafe_allow_html=True)
        with how_:
            st.subheader('어떻게 만들었나')
            facts([('학습한 기업', '8,971곳', 'NYSE·NASDAQ 상장사'), ('재무제표', '78,682건', '1999–2018년'),
                   ('입력 지표', '15개', '질문 5가지에 답함'), ('데이터 분할', '6:2:2', '연도 단위 시간순')])
            for n, (t, b) in enumerate([
                    ('📦 데이터 — 미국 상장사 8,971곳 · 78,682건', '미국 NYSE·NASDAQ 상장사 8,971곳, 1999–2018년 재무제표 78,682건 (Kaggle *US Company Bankruptcy Prediction*, CC0)'),
                    ('🎯 정답 — 부도 직전(마지막) 재무제표', "**부도 직전(마지막) 재무제표** (부도 기업이 낸 마지막 재무제표 = 1). 원본 라벨이 기업의 모든 연도에 붙어 있던 문제를 직접 고쳤어요. 실제 파산 신청 연도는 파일에 없어 '대리 지표'예요."),
                    ('📐 입력 — 질문 5가지에 답하는 재무지표 15개', '외상 전에 확인할 **질문 5가지**에 답하는 공식 재무지표 15개 (한국은행 기업경영분석 11개 + Altman 3개 + Beaver 1개)'),
                    ('🧪 검증 — 시간순 6:2:2 분할', '6:2:2 목표로 연도 단위 시간순 분할 — 훈련용(1999–2009)으로 학습 → 판별용(2010–2013)으로 모델·기준값 선택 → 최종 검증용(2014–2018)으로 한 번만 확인'),
                    (f"🌲 최종 모델 — {art['final_name']}", f"**{art['final_name']}**, 기준값은 오분류 비용(못 받는 손실 vs 놓친 이익)으로 정함")]):
                with st.expander(t, expanded=n == 0):
                    st.markdown(b)
        with goal_:
            st.subheader('목표변수와 비용 가정')
            st.markdown('- **목표변수(y)**: 부도 기업의 **부도 직전(마지막) 재무제표 = 1**, 나머지 = 0.\n'
                        '- **목표**: 정확도가 아니라 **거래 총이익**이 가장 큰 판정. 부도를 놓치면 외상값의 손실률만큼 잃고, 정상 거래처를 막으면 마진만큼 기회를 잃어요.')
            pt0 = F.payoff_table(**cost)
            st.dataframe(pd.DataFrame({'🟢 거래': [pt0[('green', 0)], pt0[('green', 1)]], '🟡 조건부': [pt0[('yellow', 0)], pt0[('yellow', 1)]],
                                       '🔴 보류': [pt0[('red', 0)], pt0[('red', 1)]]}, index=['실제 정상', '실제 부도']).style.format('{:+,.2f}'))
            st.caption('거래 1건의 결과(만 원), 왼쪽 사이드바 비용 가정 기준. 두 실수의 비용이 달라서 컷오프를 0.50으로 두지 않아요(⑩ 비용·컷오프).')

if STEP == ON['tab_in']:
    with tab_in:
        st.markdown('#### ② 내 거래처 데이터 넣기')
        st.info('🐷 거래처 한두 곳으로는 모델을 학습할 수 없어요. 그래서 **공개 데이터(미국 상장사 78,682건)로 학습한 모델에 내 거래처를 넣어** 판정해요. '
                '넣은 거래처는 ③–⑫ 분석 과정과 같은 규칙(재무비율 계산 → 극단값 조정 → 결측 대체 → 모델 점수 → 비용 기준 신호등)으로 처리되고, '
                '단계마다 위쪽 **📌 내 거래처는 지금** 카드에서 어떻게 처리되는지 볼 수 있어요.')
        if E['source'] == '예시 기업':
            st.caption(f'지금은 예시 기업 "{E["name"]}"으로 보는 중이에요. 아래에서 내 거래처를 넣으면 바뀌어요.')
        st.button('🚦 분석 과정은 건너뛰고 결과만 바로 보기 (⑭ 신호등 결과)', key='jump_result', on_click=goto, args=(14,))
        with st.expander('📖 입력 항목 설명 — 각 칸이 무엇이고 재무제표 어디에 있나요?'):
            st.dataframe(pd.DataFrame([[k, a, b] for k, (a, b) in F.FIELD_HELP.items()] + [[f'전년_{k}', F.PREV_HELP, '성장률·평균값'] for k in PREV_FIELDS],
                                      columns=['항목', '뜻과 찾는 곳', '쓰이는 지표']), hide_index=True, width='stretch')
            st.caption('단위는 모두 같게만 맞추면 돼요(예: 모두 백만 원). 비율로 계산하므로 단위 자체는 결과에 영향이 없어요. 파일 열 이름은 한국어 이름·X 코드 모두 가능해요.')
        mode = st.radio('입력 방법', ['예시 기업 고르기', '재무제표 직접 입력', 'CSV·엑셀 업로드 (여러 거래처)'], horizontal=True)
        if mode == '예시 기업 고르기':
            st.selectbox('거래처 (기업명은 데이터에서 익명 처리됨, 2014–2018 최종 검증용 기업)', EX['이름'], key='ex_pick',
                         index=None, placeholder='예시 기업을 고르면 바로 분석 대상에 들어가요', on_change=on_example)
            st.caption('실제 부도기업의 마지막 재무제표가 섞여 있어요. 결과는 ⑭ 신호등 결과 탭의 "정답 확인"에서 볼 수 있어요.')
        elif mode == '재무제표 직접 입력':
            with st.form('direct'):
                st.session_state.setdefault('in_name', '우리 거래처')
                st.text_input('거래처 이름', key='in_name')
                st.caption('같은 단위(예: 백만 원)로 입력하세요. 순이익·EBITDA·EBIT·이익잉여금은 음수도 돼요.')
                st.checkbox('시가총액을 몰라요 (추천 모델은 14개 지표 사용)', key='in_unl',
                            help='상장사가 아니거나 시가총액을 모를 때 써요. 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.')
                st.markdown('**올해 재무제표**')
                cols = st.columns(4)
                for i, k in enumerate(FIELDS):
                    cols[i % 4].number_input(k, value=float(DEFAULTS[k]), key=f'in_{k}', help=' · '.join(F.FIELD_HELP[k]) if k in F.FIELD_HELP else None)
                st.markdown('**전년 재무제표 (선택)** — 평균 총자산·평균 매출채권, 매출액·총자산 증가율 계산에 써요. 비우면 훈련용 중앙값으로 채워요.')
                pc = st.columns(4)
                for i, k in enumerate(PREV_FIELDS):
                    pc[i % 4].number_input(f'전년 {k}', value=None, key=f'prev_{k}', help=F.PREV_HELP)
                st.form_submit_button('🔍 이 거래처 분석하기', type='primary', on_click=on_form)
            for msg in st.session_state.get('form_errs', []):
                st.error(msg)
            if st.session_state.get('form_errs') == []:
                st.success(f'"{E["name"]}" 분석을 마쳤어요. ⑬ 재무 분석 → ⑭ 신호등 결과 탭으로 넘어가세요.')
        else:
            c1, c2 = st.columns([2, 1])
            c1.markdown('양식 CSV에 거래처를 한 줄씩 적어 올리면 한 번에 진단해요. **시가총액 칸을 비우면** 추천 모델은 시가총액 제외 모델(14개)로 진단하고, '
                        '`전년_` 열은 비워도 돼요. 최대 300행.')
            c2.download_button('📥 양식 CSV 내려받기', template_csv(), '거래처_입력양식.csv', 'text/csv')
            st.caption('열 이름은 양식의 한국어 이름, X 코드(X1, X10 …), 흔한 이름(매출액, 당기순이익, 자산총계, total assets 등) 모두 알아서 맞춰요. 괄호 단위 표기도 괜찮아요.')
            up = st.file_uploader('CSV 또는 엑셀(.xlsx 첫 시트)', type=['csv','xlsx'])
            if up is not None:
                try:
                    ents, bad, preview, duplicates = read_upload(up)
                except Exception as exc:
                    st.error(str(exc) if isinstance(exc, ValueError) else '파일을 읽지 못했습니다. CSV 또는 XLSX 양식을 확인하세요.')
                    ents, bad = [], []
                rows_, notes_ = st.session_state.get('upload_map', ([], []))
                for n_ in notes_:
                    st.warning(n_)
                if rows_:
                    with st.expander('🔗 올린 열 이름 → 인식한 항목', expanded=any('무시' in r[1] for r in rows_)):
                        st.dataframe(pd.DataFrame(rows_, columns=['올린 열 이름', '인식한 항목']), hide_index=True, width='stretch')
                else:
                    st.caption(f'{len(preview):,}행 · {len(preview.columns):,}열 · 빈칸 {preview.isna().sum().sum():,}개(선택 항목 포함) · 이름 중복 {duplicates:,}행')
                    with st.expander('입력 자료 미리보기 · 첫 10행'):
                        st.dataframe(preview.head(10), hide_index=True)
                if len(bad):
                    st.warning(f'{len(bad)}개 행은 값에 문제가 있어 빼고 진단해요.')
                    st.dataframe(bad, hide_index=True, width='stretch')
                if ents:
                    res = []
                    for e_ in ents:
                        a_ = summary(e_)
                        res.append({'거래처명': e_['name'], '판정': LIGHT[a_['decision']][0] + ' ' + LIGHT[a_['decision']][1],
                                    '모델이 본 부도 위험(%)': a_['score'] * 100, '위험도 상위(%)': a_['rank'],
                                    '모델': '시가총액 제외(14개)' if e_['unlisted'] else '최종 15개', '위험 구간 지표 수': a_['n_bad']})
                    res = pd.DataFrame(res)
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric('진단한 거래처', f'{len(res)}곳')
                    for kk, (lab, key) in zip([k2, k3, k4], [('🟢 거래', '거래 진행'), ('🟡 조건부', '조건부 거래'), ('🔴 보류', '거래 보류')]):
                        kk.metric(lab, f'{res["판정"].str.contains(key).sum()}곳')
                    st.dataframe(res.sort_values('모델이 본 부도 위험(%)', ascending=False), hide_index=True, width='stretch',
                                 column_config={'모델이 본 부도 위험(%)': st.column_config.NumberColumn(format='%.2f'),
                                                '위험도 상위(%)': st.column_config.NumberColumn(format='%.1f')})
                    st.markdown('#### 거래처별 재무지표 비교')
                    left, right = st.columns(2)
                    x = left.selectbox('가로축', F.FEAT)
                    y = right.selectbox('세로축', [k for k in F.FEAT if k != x], index=1)
                    fig = go.Figure()
                    for d, color in zip(['green','yellow','red'], ['#11835C','#D99600','#D64C48']):
                        pts = [(e['name'],e['row'][x],e['row'][y]) for e, label in zip(ents,res['판정'])
                               if label.startswith(LIGHT[d][0]) and pd.notna(e['row'][x]) and pd.notna(e['row'][y])]
                        if pts:
                            names, xs, ys = zip(*pts)
                            fig.add_scatter(x=xs,y=ys,text=names,mode='markers',name=LIGHT[d][1],
                                            marker=dict(color=color,size=10,opacity=.75),
                                            hovertemplate='%{text}<br>%{x:,.2f} / %{y:,.2f}')
                    fig.update_layout(xaxis_title=x,yaxis_title=y,xaxis_tickformat=',.2f',yaxis_tickformat=',.2f')
                    st.caption('극단값 조정 후 두 값이 모두 있는 거래처만 표시합니다. 같은 위치의 점은 겹칠 수 있습니다.')
                    views.chart(fig)
                    if any(e['name'] in st.session_state['companies'] for e in ents):
                        st.warning('추가하면 목록에 이미 있는 같은 이름의 거래처가 갱신됩니다.')
                    b1, b2 = st.columns(2)
                    b1.button('➕ 이 거래처들을 분석 목록에 추가', type='primary', on_click=add_entries, args=(ents,))
                    b2.download_button('📥 일괄 진단 결과 CSV', res.to_csv(index=False).encode('utf-8-sig'), '일괄_진단결과.csv', 'text/csv')
        st.divider()
        st.markdown('**지금 분석 목록**')
        lst = pd.DataFrame([{'거래처': n, '입력 방식': e_['source'], '시가총액': '없음' if e_['unlisted'] else '있음'}
                            for n, e_ in st.session_state['companies'].items()])
        st.dataframe(lst, hide_index=True, width='stretch')
        d1_, d2_, d3_ = st.columns([2.2, 1, 1])
        d1_.multiselect('지울 거래처', list(st.session_state['companies']), key='del_pick', placeholder='지울 거래처를 고르세요', label_visibility='collapsed')
        d2_.button('🗑️ 선택한 거래처 삭제', key='del_btn', on_click=remove_entries, disabled=not st.session_state.get('del_pick'), use_container_width=True)
        d3_.button('🧹 전체 비우기', key='del_all', on_click=remove_entries, args=(True,), use_container_width=True)
        st.info('두 곳 이상이면 **기업 비교**에서 우리 기업과 거래처를 비교하세요. **⑬ 재무 분석** 탭에서 질문 5가지로 재무 상태를 보고, **⑭ 신호등 결과** 탭에서 판정을 확인하세요.')

def select_partner():
    # 비교한 상대방을 사이드바의 분석 대상으로 지정하면 전략과 보고서도 함께 바뀐다.
    st.session_state['sel'] = st.session_state['partner']


if STEP == ON['tab_pair']:
    with tab_pair:
        st.subheader('우리 기업과 거래처 비교')
        st.caption('② 데이터 불러오기에서 우리 기업과 거래처를 서로 다른 이름으로 추가하세요. 예시 기업으로도 비교할 수 있습니다.')
        companies = st.session_state['companies']
        if len(companies) < 2:
            st.info('현재 목록에 한 곳이 있습니다. 한 곳 더 입력하면 비교표가 열립니다.')
        else:
            left, right = st.columns(2)
            names = list(companies)
            mine = left.selectbox('우리 기업', names, index=None, placeholder='기준으로 삼을 기업을 선택하세요', key='my_firm')
            if mine:
                others = [n for n in names if n != mine]
                partner = right.selectbox('비교할 거래처', others, key='partner',
                                          index=others.index(E['name']) if E['name'] in others else 0)
                pair = [companies[mine], companies[partner]]
                analyses = [judge(e) for e in pair]
                for pane, entry, result in zip([left,right], pair, analyses):
                    icon, verdict, _ = LIGHT[result['decision']]
                    pane.metric(icon + ' ' + verdict, risk_pct(result['score']))
                    pane.caption('판정 모델 · ' + model_name(entry, result))
                    pane.caption(result.get('validation', '판별용 2010–2013') + ' · ' + entry['source'] + ' ' + result.get('cap_note', ''))
                    pane.write(strategy(entry,result)['headline'])
                st.caption('두 회사가 각각 외상을 받는다고 가정한 판정입니다. 적용 모델이 다르면 점수 차이만으로 순위를 정하지 마세요.')
                st.button('이 거래처로 재무 분석·신호등·전략·보고서 연결', on_click=select_partner)
                st.write('현재 상세 분석 대상', E['name'])
                # 같은 훈련용 분포로 산출한 안전도 위치를 비교한다. 결측 지표는 평균에서 제외한다.
                fig = go.Figure()
                for entry, result, color in zip(pair, analyses, ['#4C78A8','#F28E2B']):
                    fig.add_bar(name=entry['name'],x=list(SHORT.values()),y=result['groups'].values,
                                marker_color=color,texttemplate='%{y:,.2f}',textposition='outside')
                fig.update_layout(title='다섯 영역별 안전도 비교',barmode='group',yaxis_range=[0,112],
                                  yaxis_title='안전도 위치(백분위)',yaxis_tickformat=',.2f',legend=dict(orientation='h',y=-.2))
                views.chart(fig)
                st.caption('높을수록 안전한 방향입니다. 계산할 수 없는 지표는 평균에서 제외합니다.')
                comparison = pd.DataFrame({'우리 기업':pair[0]['row'][SHOW], '거래처':pair[1]['row'][SHOW],
                                           '훈련용 정상 중앙값':MED['정상']})
                st.dataframe(comparison.style.format('{:,.2f}',na_rep='계산 불가'),height=600)

if STEP == ON['tab_an']:
    with tab_an:
        who()
        st.markdown('#### ⑬ 질문 5가지로 본 재무 상태')
        g = A['groups']
        gc = st.columns(5)
        for col_, (q, v) in zip(gc, g.items()):
            stt = status(v); clr = {'위험 구간': RED, '주의': YELLOW, '양호': GREEN}.get(stt, '#9CA3AF')
            col_.markdown(f'<div class="card"><div class="step">{q[:1]} {SHORT[q]}</div><h4>{q[2:]}</h4>'
                          f'<p><span class="pill" style="background:{clr}">{stt}</span> 안전도 {"-" if pd.isna(v) else F.fmt(v)}</p></div>',
                          unsafe_allow_html=True)
        st.caption('안전도 위치: 0 = 가장 위험한 쪽, 100 = 가장 안전한 쪽 (공통 비교용 1999–2009 상장사 기준 백분위, 질문 묶음 평균). 20 미만이면 위험 구간.')
        c1, c2 = st.columns([1, 1.3])
        with c1:
            # 레이더 차트: 이 거래처 vs 정상 기업 중앙값 vs 부도 직전 중앙값
            theta = [SHORT[q] for q in F.QUESTION_GROUPS] + [SHORT[list(F.QUESTION_GROUPS)[0]]]
            fig = go.Figure()
            for lab, vals, clr in [('정상 기업 중앙값', GROUP_REF['정상'], GREEN), ('부도 직전 중앙값', GROUP_REF['부도 직전'], RED),
                                   ('이 거래처', g, INK)]:
                v = list(vals.fillna(50)) + [vals.fillna(50).iloc[0]]
                fig.add_trace(go.Scatterpolar(r=v, theta=theta, name=lab, line=dict(color=clr, width=3 if lab == '이 거래처' else 1.5),
                                              fill='toself' if lab == '이 거래처' else None, opacity=.85,
                                              hovertemplate='%{theta}: 안전도 %{r:.0f}<extra>' + lab + '</extra>'))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickfont=dict(size=10))), height=380,
                              margin=dict(t=30, b=30, l=40, r=40), legend=dict(orientation='h', y=-0.12))
            views.chart(fig, config={'displayModeBar': False})
        with c2:
            st.markdown('**위험을 가장 많이 올린 지표** (로지스틱 회귀 기준)')
            if len(A['top']):
                for k in A['top'].index:
                    st.markdown(f'- **{k}** {F.fmt(E["row"][k])} → 안전도 위치 {F.fmt(safe_pos(k, E["row"][k]))} · {F.QUESTIONS[k]}')
            else:
                st.markdown('- 위험을 올린 지표가 없어요.')
            weak = [q for q, v in g.items() if pd.notna(v) and v < 25]
            st.markdown('**한 줄 요약**')
            st.info(('가장 약한 곳: ' + ', '.join(SHORT[q] for q in weak) + '. ⑮ 거래 전략 탭에서 맞춤 조치를 확인하세요.') if weak
                    else '질문 5가지 중 특히 약한 곳은 없어요.')
        st.markdown('#### 공통 참고 지표 15개 위치 — 점에 마우스를 올리면 값이 보여요')
        ind = A['ind'][A['ind']['안전도 위치'].notna()].copy()
        order = list(ind['지표'])
        long = pd.concat([
            pd.DataFrame({'지표': ind['지표'], '질문': ind['질문'], '구분': '이 거래처', '안전도': ind['안전도 위치'], '값': ind['값'].map(F.fmt)}),
            pd.DataFrame({'지표': ind['지표'], '질문': ind['질문'], '구분': '정상 기업 중앙값',
                          '안전도': [safe_pos(k.replace(' (참고)', ''), v) for k, v in zip(ind['지표'], ind['정상 중앙값'])], '값': ind['정상 중앙값'].map(F.fmt)}),
            pd.DataFrame({'지표': ind['지표'], '질문': ind['질문'], '구분': '부도 직전 중앙값',
                          '안전도': [safe_pos(k.replace(' (참고)', ''), v) for k, v in zip(ind['지표'], ind['부도 직전 중앙값'])], '값': ind['부도 직전 중앙값'].map(F.fmt)})])
        band = alt.Chart(pd.DataFrame({'x': [0], 'x2': [20]})).mark_rect(color=RED, opacity=.08).encode(x='x:Q', x2='x2:Q')
        pts = alt.Chart(long).mark_point(filled=True, opacity=.95).encode(
            y=alt.Y('지표:N', sort=order, title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X('안전도:Q', scale=alt.Scale(domain=[0, 100]), title='안전도 위치 (0 = 가장 위험한 쪽 · 100 = 가장 안전한 쪽, 빨간 띠 = 위험 구간)'),
            color=alt.Color('구분:N', scale=alt.Scale(domain=['이 거래처', '정상 기업 중앙값', '부도 직전 중앙값'], range=[INK, GREEN, RED]), legend=alt.Legend(orient='top', title=None)),
            shape=alt.Shape('구분:N', scale=alt.Scale(domain=['이 거래처', '정상 기업 중앙값', '부도 직전 중앙값'], range=['circle', 'triangle-up', 'diamond']), legend=None),
            size=alt.condition(alt.datum.구분 == '이 거래처', alt.value(260), alt.value(90)),
            tooltip=['지표', '질문', '구분', '값', alt.Tooltip('안전도:Q', format='.0f')])
        views.vega((band + pts).properties(height=32 * len(order)), width='stretch')
        with st.expander('지표 표로 보기'):
            st.dataframe(A['ind'].drop(columns=['답하는 질문']), hide_index=True, width='stretch',
                         column_config={'안전도 위치': st.column_config.ProgressColumn(min_value=0, max_value=100, format='%.0f'),
                                        '값': st.column_config.NumberColumn(format='%.2f'),
                                        '정상 중앙값': st.column_config.NumberColumn(format='%.2f'),
                                        '부도 직전 중앙값': st.column_config.NumberColumn(format='%.2f')})
        if E['unlisted']:
            st.caption('시가총액/총부채는 시가총액을 입력하지 않아 계산하지 않았어요.')

if STEP == ON['tab_res']:
    with tab_res:
        who()
        # 같은 위험점수를 기본 비용과 현재 비용으로 각각 판정해 정책 변화만 비교한다.
        base_cost = tuple(dict(amount=1000, loss_rate=.8, margin=.10, yellow_loss_cut=.50, yellow_churn=.30).items())
        base_y, base_r = MY0['cut'](base_cost) if USE_MY else thresholds_for(base_cost, '위험점수_비상장' if E['unlisted'] else '위험점수')
        previous = F.decide(np.array([A['score']]),base_y,base_r)[0]
        st.markdown(f"**기본 조건 {LIGHT[previous][1]} → 현재 조건 {LIGHT[A['decision']][1]}**")
        st.write(f"외상 {cost['amount']:,}만 원 · 마진 {cost['margin']:.2%} · 정상 거래 이익 {PT['green',0]:,.2f}만 원 · 부도 시 손실 {-PT['green',1]:,.2f}만 원")
        st.caption(f"노랑 / 빨강 기준 · 기본 {risk_pct(base_y)} / {risk_pct(base_r)} → 현재 {risk_pct(A['ty'])} / {risk_pct(A['tr'])}")
        st.caption('왼쪽 비용 가정을 바꾸면 같은 위험점수로 판별용 총이익이 가장 큰 기준을 다시 찾습니다. 거래 금액만 바꾸면 이익과 손실이 같은 비율로 변해 판정이 유지됩니다.')
        d = A['decision']; icon, title, msg = LIGHT[d]
        c1, c2 = st.columns([1, 1.4])
        with c1:
            bg, fg = {'green': ('#DCFCE7', '#14532D'), 'yellow': ('#FEF9C3', '#713F12'), 'red': ('#FEE2E2', '#7F1D1D')}[d]   # 신호등 색의 옅은 배경 + 진한 글자
            st.markdown(f'<div class="verdict" style="background:{bg};color:{fg};border:2px solid {COLOR[d]}">{mascot.img(d, 150)}<div style="font-size:2.2rem">{icon}</div>'
                        f'<div class="big">{title}</div><div>모델 위험점수 <b>{risk_pct(A["score"])}</b></div>'
                        f'<div>판별용 표본 중 위험도 상위 {F.fmt(A["rank"])}%</div></div>', unsafe_allow_html=True)
            st.write('')
            st.write(msg)
        with c2:
            mx = max(A['tr'] * 100 * 3, A['score'] * 100 * 1.25, 15)
            fig = go.Figure(go.Indicator(
                mode='gauge+number', value=A['score'] * 100, number={'suffix': '%', 'valueformat': '.2f'},
                title={'text': f'위험점수 게이지 — 노랑 {risk_pct(A["ty"])} · 빨강 {risk_pct(A["tr"])}', 'font': {'size': 15}},
                gauge={'axis': {'range': [0, mx]}, 'bar': {'color': NAVY, 'thickness': 0.28},
                       'steps': [{'range': [0, A['ty'] * 100], 'color': '#DCFCE7'}, {'range': [A['ty'] * 100, A['tr'] * 100], 'color': '#FEF08A'},
                                 {'range': [A['tr'] * 100, mx], 'color': '#FEE2E2'}],
                       'threshold': {'line': {'color': RED, 'width': 3}, 'value': A['tr'] * 100}}))
            fig.update_layout(height=290, margin=dict(t=60, b=10, l=30, r=30))
            views.chart(fig, config={'displayModeBar': False})
        if E['unlisted'] and not USE_MY:
            st.caption('시가총액 없이 14개 지표로 진단했어요(시가총액 제외 모델, 판별 성능이 15개 모델보다 낮아요). 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.')
        if E['row'].get('흑자여부', 0) == 1 and (d != 'green' or A['n_bad']):
            # 판정에는 반영하지 않는 참고 안내 (규칙을 판정에 넣으면 정상 기업도 많이 노랑이 되어 이익이 줄었음, 02_모델링 파일 7-6)
            st.warning('**참고: 흑자 기업이에요.** 순이익만 보고 안심하지 마세요. '
                       f'훈련용(1999–2009) 부도 직전 기업의 {PROFIT_DEFAULT_SHARE:.0f}%가 흑자였어요. '
                       f'모델은 흑자인데 부도한 기업을 잘 잡지 못해요(최종 검증용 {PD_N}곳 중 {PD_HIT}곳). 이 안내는 판정에 반영되지 않아요.')
        if d == 'green' and (A['n_bad'] or E['row'].get('자본잠식', 0) == 1):
            st.info(f'판정은 초록이지만 위험 구간 지표가 {A["n_bad"]}개 있어요'
                    f'{" (자본잠식 상태)" if E["row"].get("자본잠식", 0) == 1 else ""}. 외상 한도를 작게 시작하세요.')

        st.markdown('#### 거래 1건 기대손익 — 사이드바 비용 가정을 바꾸면 바로 다시 계산돼요')
        gain, loss = PT[('green', 0)], -PT[('green', 1)]
        be_gr = gain / (gain + loss)                                         # 거래 vs 보류 손익분기 부도 확률
        y0, y1 = PT[('yellow', 0)], PT[('yellow', 1)]
        be_gy = (gain - y0) / ((gain - y0) + (y1 + loss)) if (gain - y0) + (y1 + loss) > 0 else np.nan   # 거래 vs 조건부
        ev = A['ev']; best = max(ev, key=ev.get)
        names = {'green': '🟢 일반 외상', 'yellow': '🟡 조건부', 'red': '🔴 보류'}
        m1, m2, m3, m4 = st.columns(4)
        for mm, k in zip([m1, m2, m3], ['green', 'yellow', 'red']):
            mm.metric(names[k] + (' ★' if k == best else ''), f'{ev[k]:+,.0f}만 원')
        m4.metric('판별용 표본 부도 비율', f'{A["p_real"]:.2%}', help=A.get('validation','판별용 2010–2013') + ' · 같은 신호등 구간이 20건 미만이면 가까운 점수를 사용합니다.')
        pgrid = np.linspace(0, max(0.3, A['p_real'] * 1.5), 61)
        evc = pd.DataFrame({'부도 확률': np.r_[pgrid, pgrid, pgrid],
                            '선택': np.repeat([names['green'], names['yellow'], names['red']], len(pgrid)),
                            '기대손익(만 원)': np.r_[[(1 - p) * PT[('green', 0)] + p * PT[('green', 1)] for p in pgrid],
                                                  [(1 - p) * y0 + p * y1 for p in pgrid], [0.0] * len(pgrid)]})
        lines = alt.Chart(evc).mark_line(strokeWidth=3).encode(
            x=alt.X('부도 확률:Q', axis=alt.Axis(format='%'), title='거래처의 실제 부도 확률'), y=alt.Y('기대손익(만 원):Q'),
            color=alt.Color('선택:N', scale=alt.Scale(domain=list(names.values()), range=[GREEN, YELLOW, RED]), legend=alt.Legend(orient='top', title=None)),
            tooltip=['선택', alt.Tooltip('부도 확률:Q', format='.1%'), alt.Tooltip('기대손익(만 원):Q', format='+,.0f')])
        now = alt.Chart(pd.DataFrame({'p': [A['p_real']]})).mark_rule(color=INK, strokeDash=[5, 4], strokeWidth=2).encode(x='p:Q')
        views.vega((lines + now).properties(height=300), width='stretch')
        st.caption(f'점선 = 이 거래처(같은 신호등 구간 판별용 기업의 실제 부도 비율 {A["p_real"]:.1%}). 손익분기: 부도 확률이 '
                   f'{be_gr:.1%}를 넘으면 외상보다 보류가 낫고'
                   f'{"" if pd.isna(be_gy) else f", {be_gy:.1%}를 넘으면 외상보다 조건부가 나아요"}. '
                   '세 선 중 가장 위에 있는 선택이 그 확률에서 기대손익이 가장 커요.')
        if E['truth']:
            with st.expander('정답 확인 (시연용)'):
                st.write(E['truth'])

if STEP == ON['tab_st']:
    with tab_st, st.container(key='pro'):   # 이 화면의 숫자 카드 글자 크기를 따로 잡는다
        who()
        st.markdown(f'#### ⑮ 추천 거래 전략 — {S["headline"]}')
        reasons = review_reasons(A)
        names_ev = {'green': '🟢 일반 외상', 'yellow': '🟡 조건부 (선금·담보)', 'red': '🔴 보류 (현금 거래)'}
        best_ = max(A['ev'], key=A['ev'].get)
        st.markdown(views.sheet([('위험점수', risk_pct(A['score']), f'기준값 노랑 {risk_pct(A["ty"])} / 빨강 {risk_pct(A["tr"])}'),
                                 ('기대손익이 가장 큰 선택', names_ev[best_], f'거래 1건 {A["ev"][best_]:+,.0f}만 원'),
                                 ('먼저 살필 곳', f'지표 {len(reasons)}개 · 질문 묶음 {len(S["weak"])}개', '안전도가 낮은 지표와 약한 질문 묶음')]),
                    unsafe_allow_html=True)
        t_terms, t_check, t_ev, t_sim, t_plan = st.tabs(['권고 조건', '확인·추가 조치', '기대손익', '시뮬레이션', '실행 계획'],
                                                        key='strategy_tab', on_change='rerun')   # 질문을 고르거나 슬라이더를 움직여도 보던 탭이 유지되게 상태를 기억한다
        with t_terms:
            st.markdown(views.spec(['항목', '권고 조건', '판단 근거'], S['terms']), unsafe_allow_html=True)
        with t_check:
            st.markdown('**거래 조건을 정하기 전에 확인할 지표**')
            st.caption('훈련 표본에서 안전도 20 미만인 지표 중 최대 3개입니다. 값과 중앙값은 재무 분석 탭과 같은 단위입니다.')
            if reasons:
                st.markdown(ind_table(review_rows(A)), unsafe_allow_html=True)
            else:
                st.write('안전도 20 미만인 지표는 없어요.')
            st.markdown('**약한 질문 묶음에 맞춘 추가 조치**')
            g_ = A['groups']
            weak_q = {q: (t, w) for q, t, w in S['weak']}
            st.write('약한 질문 묶음(안전도 25 미만): ' + ', '.join(q[:1] + ' ' + SHORT[q] for q in weak_q) + '. 아래에서 질문을 누르면 조치와 지표가 보여요.'
                     if weak_q else '질문 5가지 중 특히 약한 곳(안전도 25 미만)은 없어요. 아래에서 질문을 눌러 영역별 수치를 확인할 수 있어요.')
            pick = st.segmented_control('질문 고르기', list(F.QUESTION_GROUPS), key='check_q', required=True, label_visibility='collapsed', width='stretch',
                                        default=g_.fillna(101).idxmin(),   # 처음에는 가장 약한 질문을 펼쳐 둔다
                                        format_func=lambda q: f'{q[:1]} {SHORT[q]}' + ('' if pd.isna(g_[q]) else f' {g_[q]:.0f}') + (' · 약함' if q in weak_q else ''))
            st.markdown(f'##### {pick}')
            st.markdown(views.sheet([('이 거래처 안전도', F.fmt(g_[pick]), status(g_[pick])),
                                     ('정상 기업 중앙값', F.fmt(GROUP_REF['정상'][pick]), '훈련용 정상 기업'),
                                     ('부도 직전 중앙값', F.fmt(GROUP_REF['부도 직전'][pick]), '훈련용 부도 직전 기업')]), unsafe_allow_html=True)
            act_, why_ = GROUP_ACTION[pick]
            if pick in weak_q:
                st.warning(f'**권고 조치 · {act_}** — {why_}')
            else:
                st.info(f'안전도 25 이상이라 추가 조치 대상이 아니에요. 이 영역이 약해지면 권하는 조치: **{act_}** — {why_}')
            st.markdown(ind_table(A['ind'][A['ind']['질문'] == pick]), unsafe_allow_html=True)
            for n in S['notes']:
                st.warning(n)
        with t_ev:
            st.markdown('**선택별 기대손익 비교 (거래 1건, 만 원)**')
            evdf = pd.DataFrame({'선택': list(names_ev.values()), '기대손익(만 원)': [A['ev'][k] for k in names_ev]})
            views.vega(alt.Chart(evdf).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X('기대손익(만 원):Q'), y=alt.Y('선택:N', sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color('선택:N', scale=alt.Scale(domain=list(evdf['선택']), range=[GREEN, YELLOW, RED]), legend=None),
                tooltip=['선택', alt.Tooltip('기대손익(만 원):Q', format='+,.0f')]).properties(height=170), width='stretch')
            if USE_MY:
                cases = MY0['te_s'][MY0['te_y'] == 1]
            else:
                cases = TE.loc[TE['target']==1, '위험점수_비상장' if E['unlisted'] else '위험점수'].values
            hits = int((cases >= A['ty']).sum())
            st.write(f'판정 모델({model_name(E, A)}) · 최종 검증용 부도 {len(cases):,}건 중 {hits:,}건 경보 · 재현율 {hits/max(1, len(cases)):.2%}')
            st.caption('전략은 판정과 약한 지표에 따른 **규칙 기반 참고 의견**이에요. 위 재현율처럼 부도를 다 잡지 못하는 보조 도구라, '
                       '최종 결정은 거래 이력·현장 정보·유료 신용조회와 함께 내리세요.')

        strategy_rep = views.strategy_document(E,A,S,cost,LIGHT[A['decision']][1],reasons,detail=ai_detail(A),panes=(t_sim, t_plan))

if STEP == ON['tab_rep']:
    with tab_rep:
        who()
        st.markdown('#### ⑯ 분석 내용과 전략을 보고서로 내려받기')
        rep = report_html(E, A, S)
        if USE_MY:
            rep = rep.replace('</button>', f'</button><div style="border:2px solid #3568D4;border-radius:10px;padding:8px 12px;margin:8px 0">'
                              f'<b>사용자가 학습한 모델로 판정한 보고서</b> — {html.escape(MY0["name"])} · 노랑 {risk_pct(MY0["ty"])} / 빨강 {risk_pct(MY0["tr"])}</div>', 1)
        ph_ = st.empty()
        with ph_.container():   # 전략 문서만 만들고 ⑮ 화면은 지운다 (선금 슬라이더 값은 유지)
            strategy_rep = views.strategy_document(E,A,S,cost,LIGHT[A['decision']][1],review_reasons(A),wait=True,detail=ai_detail(A))
        ph_.empty()
        strategy_pdf = pdf_report(strategy_rep)
        # 통합 PDF에는 AI 추가 전략이 전략 보고서 쪽에 한 번만 들어가도록, 진단 보고서에 붙이기 전에 합친다.
        st.download_button('진단과 거래 전략 함께 받기 (통합 PDF)', combine_reports(pdf_report(rep),strategy_pdf),
                           f'거래처_통합보고서_{E["name"]}.pdf', 'application/pdf', type='primary', on_click='ignore')
        # 따로 받는 진단 보고서에도 같은 AI 추가 분석을 5번 거래 전략 뒤에 넣는다.
        ai_part = strategy_rep.partition('<h2>Gemini')[2].partition('<h2>판단 시')[0]
        if ai_part:
            rep = rep.replace('<h2>6.', '<h2>Gemini' + ai_part + '<h2>6.', 1)
        diagnosis_pdf = pdf_report(rep)
        c1, c2 = st.columns(2)
        c1.download_button('📄 진단 보고서 내려받기 (HTML)', rep.encode('utf-8'), f'거래처진단_{E["name"]}.html', 'text/html', type='primary')
        c2.download_button('진단 보고서 내려받기 (PDF)', diagnosis_pdf,
                           f'거래처진단_{E["name"]}.pdf', 'application/pdf', on_click='ignore')
        c1.download_button('거래 전략 보고서 내려받기 (HTML)',strategy_rep.encode('utf-8'),f'거래전략_{E["name"]}.html','text/html',on_click='ignore')
        c2.download_button('거래 전략 보고서 내려받기 (PDF)',strategy_pdf,f'거래전략_{E["name"]}.pdf','application/pdf',on_click='ignore')
        allrows = []
        for n_, e_ in st.session_state['companies'].items():
            a_ = judge(e_) if USE_MY else summary(e_)
            allrows.append({'거래처명': n_, '입력 방식': e_['source'], '판정 모델': model_name(e_, a_), '판별 기준': a_.get('validation','판별용 2010–2013'), '시가총액 처리': a_.get('cap_note',''), '판정': LIGHT[a_['decision']][1],
                            '모델이 본 부도 위험(%)': round(a_['score'] * 100, 2), '위험도 상위(%)': round(a_['rank'], 2),
                            '추천 전략': strategy(e_, a_)['headline']})
        st.download_button('📥 분석 목록 전체 요약 (CSV)', pd.DataFrame(allrows).to_csv(index=False).encode('utf-8-sig'),
                           '거래처_진단요약.csv', 'text/csv')
        st.markdown('**미리보기**')
        show_strategy=st.radio('미리보기 문서',['진단 보고서','거래 전략 보고서'],horizontal=True)
        st.iframe(strategy_rep if show_strategy=='거래 전략 보고서' else rep, height=720)

if STEP == ON['tab_policy']:
    with tab_policy:
        st.subheader('같은 비용 가정에서 정책별 총이익 비교 — 최종 검증용(2014–2018) 상장사 전체에 적용했다면')
        st.caption('기준값은 판별용(2010–2013)에서 정하고, 최종 검증용에 그대로 적용했어요. 사이드바 가정을 바꿔 보세요.')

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

        st.subheader('컷오프를 왜 0.50으로 두지 않나 — 판별용(2010–2013) 컷오프별 총이익')
        pt = F.payoff_table(**cost)
        st.markdown(f'지금 비용 가정에서 **놓친 부도 1건은 {-pt[("green", 1)]:,.0f}만 원 손실**이에요. '
                    f'**잘못 막은 정상 거래처 1건은 {pt[("green", 0)]:,.0f}만 원 기회손실**이에요. '
                    '두 실수의 비용이 다르니, 컷오프는 0.50이 아니라 총이익이 가장 큰 곳으로 정해요(거래/보류 2단계 기준 곡선).')
        grid = np.unique(np.round(np.r_[np.linspace(0.002, 0.1, 50), np.linspace(0.1, 0.99, 90), 0.5], 4))   # 이익 최대 지점이 0.1 아래라 그 구간을 촘촘히
        curve = profit_curve(tuple(grid), tuple(cost.items()))
        st.dataframe(pd.DataFrame({'🟢 거래': [pt[('green', 0)], pt[('green', 1)]], '🟡 조건부': [pt[('yellow', 0)], pt[('yellow', 1)]],
                                   '🔴 보류': [pt[('red', 0)], pt[('red', 1)]]}, index=['실제 정상', '실제 부도'])
                     .style.format('{:+,.0f}'), width='content')
        st.caption('지금 비용 가정의 거래 1건당 손익(만 원). 사이드바를 바꾸면 이 표와 아래 곡선, 신호등 기준점이 함께 바뀌어요.')
        import altair as alt
        marks = pd.DataFrame({'컷오프': [0.5, T_Y, T_R], '선': ['0.50 (쓰지 않음)', f'노랑 기준 {risk_pct(T_Y)}', f'빨강 기준 {risk_pct(T_R)}']})
        line = alt.Chart(curve.reset_index()).mark_line().encode(
            x=alt.X('컷오프:Q', title='컷오프 (모델 위험점수 ≥ 컷오프면 보류, 0.05 = 5%, 로그 눈금)', scale=alt.Scale(type='log')),
            # 낮은 컷오프 쪽은 손해가 매우 커서 최댓값 근처가 안 보이므로 아래쪽을 잘라 보여준다 (정확한 값은 아래 캡션)
            y=alt.Y('전부 거래 대비 총이익(만 원):Q', title='전부 거래 대비 총이익 (만 원)',
                    scale=alt.Scale(domain=[-60000, max(5000.0, float(curve.max().iloc[0]) * 1.3)], clamp=True)))
        zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(strokeDash=[2, 2], color='gray').encode(y='y:Q')
        rules = alt.Chart(marks).mark_rule(strokeWidth=2).encode(
            x='컷오프:Q', color=alt.Color('선:N', title='기준선', scale=alt.Scale(range=['black', 'orange', 'red'])))
        views.vega(line + zero + rules, width='stretch')   # 2단계 이익 곡선 + 0.50·노랑·빨강 기준선
        best_c = curve.idxmax().iloc[0]
        st.caption(f'컷오프 0.50: {curve.loc[0.5].iloc[0]:+,.0f}만 원 · 이익 최대 컷오프 약 {risk_pct(best_c)}: {curve.max().iloc[0]:+,.0f}만 원. '
                   f'신호등은 같은 방법으로 노랑 {risk_pct(T_Y)}·빨강 {risk_pct(T_R)} 두 값을 찾아요(사이드바).')

        st.markdown('**컷오프를 올리면 무엇을 얻고 잃나** (판별용, 최종 모델)')
        yv = VA['target'].values == 1; sv = VA['위험점수'].values
        rps = pd.DataFrame({'컷오프': grid,
                            '재현율(부도 중 경보)': [((sv >= c) & yv).sum() / yv.sum() for c in grid],
                            '정밀도(경보 중 실제 부도)': [((sv >= c) & yv).sum() / max(1, (sv >= c).sum()) for c in grid],
                            '특이도(정상 중 거래)': [((sv < c) & ~yv).sum() / (~yv).sum() for c in grid]}).melt('컷오프', var_name='지표', value_name='비율')
        views.vega(alt.Chart(rps).mark_line().encode(x=alt.X('컷오프:Q', title='컷오프 (로그 눈금)', scale=alt.Scale(type='log')), y=alt.Y('비율:Q', title='비율'),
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
        views.vega(alt.Chart(cg).mark_rect().encode(
            x=alt.X('부도 시 손실률:O', title='부도 시 손실률'), y=alt.Y('거래 마진율:O', title='거래 마진율'),
            color=alt.Color('전부 거래 대비(만 원):Q', scale=alt.Scale(scheme='redyellowgreen', domainMid=0), title='전부 거래 대비(만 원)'),
            tooltip=['부도 시 손실률', '거래 마진율', alt.Tooltip('노랑 기준:Q', format='.2f'), alt.Tooltip('전부 거래 대비(만 원):Q', format=',.0f')]),
            width='stretch')
        st.caption('초록일수록 AI 신호등이 전부 거래보다 더 벌어요. 떼일 때 손실이 크고 마진이 얇을수록 기준점이 낮아지고 이 도구의 가치가 커져요.')

if STEP == ON['tab_perf']:
    with tab_perf:
        pt_now = F.payoff_table(**cost)
        st.subheader('모델 성과 (🟡 노랑 이상 = 경보 = 양성, 기본 비용 가정의 기준값)')
        st.caption('훈련용 1999–2009 · 판별용 2010–2013(모델·기준값 선택) · 최종 검증용 2014–2018(마지막에 한 번만 확인)')
        m = pd.read_csv(OUT / 'metrics.csv')
        st.dataframe(m.pivot(index='모델', columns='구간', values=['재현율', '정밀도', 'F1', '정확도', 'ROC-AUC']).map(F.fmt),
                     width='stretch')
        st.subheader(f'최종 모델 혼동행렬 — 최종 검증용 2014–2018, 신호등 3단계 (현재 비용 가정)')
        dec_te = F.decide(TE['위험점수'].values, T_Y, T_R); y_te = TE['target'].values
        cm = pd.DataFrame({(lab, k): [int(((dec_te == g) & (y_te == v)).sum()) if k == '건수'
                                      else ((dec_te == g) & (y_te == v)).sum() * pt_now[(g, v)] for g in ['green', 'yellow', 'red']]
                           for v, lab in [(0, '실제 정상'), (1, '실제 부도')] for k in ['건수', '금액(만 원)']},
                          index=['🟢 거래', '🟡 조건부', '🔴 보류'])
        st.dataframe(cm.style.format('{:,.0f}'), width='stretch')
        st.caption('금액 = 건수 × 1건당 결과. 🟢인데 실제 부도 = 놓친 부도(외상 손실). 🔴인데 실제 정상 = 잘못 막은 정상 거래처(금액 0, 마진 기회손실). '
                   f'🟡는 손실을 {cost["yellow_loss_cut"]:.0%} 줄이는 대신 정상 거래처 {cost["yellow_churn"]:.0%}가 떠나요.')
        if (OUT / 'figures' / '05_혼동행렬_모델별.png').exists():
            with st.expander('모델 4종 혼동행렬: 컷오프 0.50 vs 판별용 컷오프 (02_모델링 파일 7-3, 기본 비용 가정)'):
                show_png(OUT / 'figures' / '05_혼동행렬_모델별.png')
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
        st.caption('시가총액/총부채를 빼면 ROC-AUC와 정책 이익(⑩ 비용·컷오프)이 낮아져요. 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.')
        if (OUT / 'figures' / '03_ROC_평가구간.png').exists():
            show_png(OUT / 'figures' / '03_ROC_평가구간.png', 480)
if STEP == ON['final_']:
    with final_:
        st.subheader('어떤 지표가 위험을 올리나 (로지스틱 회귀 표준화 계수)')
        st.dataframe(pd.read_csv(OUT / 'logit_coef.csv').style.format(F.fmt), hide_index=True, width='stretch')
if STEP == ON['limits']:
    with limits:
        st.subheader('한계')
        facts([('부도 직전 비율', '0.70%', '불균형 → 비용 기준 컷오프'), ('흑자인데 부도한 기업 경보', f'{PD_HIT} / {PD_N}곳', '최종 검증용, 현재 기준값'),
               ('2018년 전에 끝나는 정상 기업', '약 68%', '일부 부도가 섞였을 수 있음')])
        LIMITS = {
            '🗂️ 데이터 한계 (4)': [
                ('🌎 미국 상장사 데이터예요', '**미국 상장사** 데이터예요. 한국 중소기업 거래처에 그대로 쓰려면 한국 데이터로 다시 학습해야 해요.'),
                ('🕶️ 기업명이 익명이고 이자비용·현금흐름 항목이 없어요', '기업명이 익명이고, 이자비용·현금흐름 항목이 없어 이자보상배율 대신 EBITDA/총부채(Beaver 근사)를 썼어요.'),
                ('📉 정상 기업의 약 68%는 2018년 전에 데이터가 끝나요', '정상 기업의 약 68%(전체 기준)는 2018년 전에 데이터가 끝나요(인수합병·상장폐지 등). 일부 부도가 정상에 섞였을 수 있어요.'),
                ('🎯 정답은 대리 지표예요', "정답은 '부도 기업의 마지막 재무제표'예요. 실제 파산 신청 연도는 파일에 없어서 **대리 지표**예요.")],
            '🛠️ 모델·비용 한계 (6)': [
                ('📊 위험점수는 확률이 아니라 순위로 읽어요', "'모델이 본 부도 위험(%)'은 실제 부도 확률과 딱 맞지 않아요(예: 5% 이상 구간의 실제 부도 비율은 약 20%). 그래서 '확률'이 아니라 **순위**로 해석해요."),
                ('⚖️ 불균형은 비용 기준 컷오프로 다뤄요', '불균형(부도 0.70%)은 언더샘플링이나 학습 가중치 대신 **비용 기준 컷오프**로 다뤄요. 판별용 비교에서 그쪽 이익이 가장 컸어요(02_모델링 파일 3-3).'),
                ('🧮 비용은 모두 가정이에요', "비용(외상 금액·손실률·마진·이탈률)은 모두 가정이에요. 마진이 크고 손실률이 낮으면 '전부 거래'보다 못할 수 있어요(⑩ 비용·컷오프에서 확인)."),
                ('💸 흑자인데 부도한 기업을 잘 잡지 못해요', f'**흑자인데 부도한 기업**을 잘 잡지 못해요(최종 검증용 {PD_N}곳 중 {PD_HIT}곳, 현재 기준값). 흑자 기업 안내는 참고용이에요.'),
                ('🏷️ 시가총액/총부채는 상장사만 계산할 수 있어요', '**시가총액/총부채는 상장사만 계산할 수 있어요.** 추천 모델에서 시가총액 정보가 없는 거래처는 시가총액 제외 모델(14개)로 진단하는데, 판별 성능이 15개 모델보다 낮아요(⑪ 최종 검증 성과 비교). 두 모델 모두 미국 상장기업 데이터로 학습해서, 실제 비상장기업에서의 성능은 확인되지 않았어요.'),
                ('➗ 부채비율은 참고 지표로만 보여요', '부채비율은 자기자본이 0 이하면 계산할 수 없어 모델 입력에서 뺐고, 화면에는 참고 지표로만 보여요.')]}
        tabs_ = st.tabs(list(LIMITS) + ['🚀 다음 단계'])
        for pane_, items_ in zip(tabs_, LIMITS.values()):
            with pane_:
                for n, (t, b) in enumerate(items_):
                    with st.expander(t, expanded=n == 0):
                        st.markdown(b)
        with tabs_[-1]:
            st.info("**다음 단계**: 한국 기업 사업보고서 + 재무제표 **주석 텍스트**(소송·담보·우발부채, KOSELF 감성사전)를 더해 "
                    "'숫자에 보이지 않는 위험'까지 잡기.")


# ---------------- 8. 직접 분석 (단계별 설정 -> 내 모델 학습 -> 진단·전략·보고서) ----------------
@st.cache_resource
def builder_data():
    raw = pd.read_csv('data/american_bankruptcy.csv')
    return raw, B.to_ratios(raw)


B.init()
RAW0, BASE0 = builder_data()
b_raw, b_base, b_token = B.source(RAW0, BASE0)
st.session_state['b_token_now'] = b_token
REF = {p: (d['위험점수'].values, d['target'].values) for p, d in [('훈련용', TR), ('판별용', VA), ('최종 검증용', TE)]}
REF['cut'] = (T_Y, T_R)
if STEP == ON['b1']:
    with b1:
        B.step_data(RAW0, BASE0)
if STEP == ON['b2']:
    with b2:
        B.step_eda(b_base, b_token)
if STEP == ON['split_pane']:
    with split_pane:
        B.step_split(b_base, b_token)
if STEP == ON['b3']:
    with b3:
        B.step_prep(b_base, b_token)
        st.info('표준화(StandardScaler)는 거리·크기에 민감한 로지스틱 회귀와 신경망에만 모델 안에서 적용해요. 나무 모델은 크기와 상관없이 순서로 나눠서 필요 없어요. '
                '중복 행(같은 기업·같은 연도)은 0건이고, 범주형 입력이 없어 더미화도 필요 없어요.')
if STEP == ON['feat_pane']:
    with feat_pane:
        B.step_features(b_base, b_token)
if STEP == ON['b4']:
    with b4:
        B.step_train(b_base, b_token)
if STEP == ON['b4_why']:
    with b4_why:
        st.markdown('**모델별 추천 하이퍼파라미터와 불균형 대응** (02_모델링 파일 3-2·3-3, 판별용 기준)')
        st.dataframe(pd.DataFrame({'추천 설정': ['C=0.01 · 가중치 balanced', '깊이 3 · 잎 50 · 언더샘플링 1:1',
                                             '나무 300 · 깊이 6 · 잎 20 · 처리 없음', '은닉 8 · alpha 0.001 · 부도 행 20배 복제'],
                                   '고른 이유': [B.WHY_MODEL[m] for m in B.MODELS]}, index=B.MODELS))
        imb = OUT / '불균형_대응방식_비교_판별용.csv'
        if imb.exists():
            with st.expander('불균형 대응 방식별 판별용 결과 (표)'):
                st.dataframe(pd.read_csv(imb).style.format(F.fmt), hide_index=True)
        for f_, cap_ in [('03a_하이퍼파라미터_비교.png', '하이퍼파라미터별 판별용 ROC-AUC'), ('03c_불균형_대응방식_비교.png', '불균형 대응 방식 비교'),
                         ('03d_과적합_훈련용_vs_판별용.png', '과적합 확인: 훈련용 vs 판별용')]:
            if (OUT / 'figures' / f_).exists():
                with st.expander(cap_):
                    show_png(OUT / 'figures' / f_)
        st.info('오버샘플링·언더샘플링은 훈련용에만 적용했어요. 판별용·최종 검증용은 실제 부도 비율 그대로 평가했고, '
                '최종 랜덤포레스트는 샘플링 없이 비용 기준 컷오프(노랑 4.25%·빨강 4.87%, 기본 비용)만 써요.')
if STEP == ON['b5']:
    with b5:
        B.step_results(cost, REF)
if STEP == ON['b6']:
    with b6:
        B.step_policy(b_base, b_token, cost)

if STEP == ON['b7']:
    with b7:
        MY = B.active(cost)
        if MY is not None:
            st.divider()
            st.markdown('#### 🛠️ 내가 학습한 모델로도 진단하기 (⑧ 모델 학습에서 학습한 모델)')
            who()
            st.caption('추천 모델과 내 모델의 판정을 나란히 봐요. 거래처는 ② 데이터 불러오기에서 넣은 목록(왼쪽 사이드바에서 선택)이에요.')
            a_my = my_analysis(A0, MY)
            s_my, d_my = a_my['score'], a_my['decision']
            S_my = strategy(E, a_my)
            sv = st.session_state['b_result']['settings']
            setting = (f"분할 {'시간순 ~' + str(sv['b_train_end']) + ' / ~' + str(sv['b_valid_end']) if sv['b_split'] == B.SPLIT_TIME else '무작위 ' + sv['b_ratio']}"
                       f" · 변수 {len(sv['b_feats'])}개 · 모델 {MY['name']} · 노랑 {risk_pct(MY['ty'])} / 빨강 {risk_pct(MY['tr'])}")
            c1, c2 = st.columns(2)
            for col_, lab_, sc_, dd_ in [(c1, '⭐ 추천 모델 (우리 설정)' + (' · 지금 판정' if not USE_MY else ''), A0['score'], A0['decision']), (c2, '🛠️ 내 모델 (사용자 설정)' + (' · 지금 판정' if USE_MY else ''), s_my, d_my)]:
                bg, fg = {'green': ('#DCFCE7', '#14532D'), 'yellow': ('#FEF9C3', '#713F12'), 'red': ('#FEE2E2', '#7F1D1D')}[dd_]
                col_.markdown(f'<div class="verdict" style="background:{bg};color:{fg};border:2px solid {COLOR[dd_]}"><div>{lab_}</div>'
                              f'{mascot.img(dd_, 110)}<div style="font-size:2rem">{LIGHT[dd_][0]}</div><div class="big">{LIGHT[dd_][1]}</div>'
                              f'<div>위험점수 <b>{risk_pct(sc_)}</b></div></div>', unsafe_allow_html=True)
            st.caption('내 모델 설정: ' + setting)
            if not USE_MY:
                st.info('위의 "🧭 ⑬–⑯에 쓸 모델"에서 내 모델을 고르면 ⑬ 재무 분석부터 ⑯ 보고서까지 모두 내 모델 기준으로 바뀌어요.')
            with st.expander('🧭 내 모델 기준 거래 전략 미리 보기'):
                st.markdown(f"**{S_my['headline']}**")
                st.dataframe(pd.DataFrame(S_my['terms'], columns=['항목', '권고', '이유']), hide_index=True)
                for q_, t_, w_ in S_my['weak']:
                    st.write(f'- **{t_}** ({q_}) — {w_}')
                names_ = {'green': '🟢 일반 외상', 'yellow': '🟡 조건부', 'red': '🔴 보류'}
                st.dataframe(pd.DataFrame({'기대손익(만 원)': {names_[k]: v for k, v in a_my['ev'].items()}}).style.format('{:+,.0f}'))
            banner = (f'<div style="border:2px solid #3568D4;border-radius:10px;padding:8px 12px;margin:8px 0">'
                      f'<b>사용자 설정 모델로 만든 보고서</b> — {html.escape(setting)}</div>')
            rep_my = report_html(E, a_my, S_my).replace('</button>', '</button>' + banner, 1)
            d1, d2 = st.columns(2)
            d1.download_button('📄 내 모델 진단·전략 보고서 (PDF)', pdf_report(rep_my), f'내모델_진단보고서_{E["name"]}.pdf', 'application/pdf',
                               type='primary', on_click='ignore', key='b_pdf')
            d2.download_button('내 모델 진단·전략 보고서 (HTML)', rep_my.encode('utf-8'), f'내모델_진단보고서_{E["name"]}.html', 'text/html',
                               on_click='ignore', key='b_html')

if STEP == ON['effect']:
    with effect:
        st.markdown('#### ⑰ 기대효과 — 비용 절감과 비즈니스 전략')
        dec_ = F.decide(TE['위험점수'].values, T_Y, T_R); y_ = TE['target'].values
        gain_ = F.total_profit(dec_, y_, **cost) - F.total_profit(np.repeat('green', len(y_)), y_, **cost)
        c = st.columns(3)
        c[0].metric('전부 거래 대비 모의 추가 이익', f'{gain_:+,.0f}만 원', '최종 검증용, 현재 비용 가정', delta_color='off')
        c[1].metric('미리 경보한 부도', f'{int(((dec_ != "green") & (y_ == 1)).sum())} / {int(y_.sum())}곳')
        c[2].metric('추가 확인이 필요한 거래처', f'{(dec_ != "green").mean() * 100:,.2f}%', '🟡+🔴만 신용보고서 확인', delta_color='off')
        with st.expander('💰 비용 절감', expanded=True):
            st.markdown('- 모든 거래처에 유료 신용보고서를 사는 대신, **경보(🟡·🔴)가 뜬 거래처만** 추가로 확인해 조회비와 검토 시간을 줄여요.\n'
                        '- 떼일 위험이 큰 거래처는 선금·담보·보류로 손실을 미리 줄여, 위 **모의 추가 이익**만큼 손익이 좋아져요(가정 기반 추정).')
        with st.expander('🧭 비즈니스 전략'):
            st.markdown('- **신호등별 거래 조건 차등**: 🟢 일반 외상 / 🟡 선금 30–50%·담보·짧은 결제기한 / 🔴 현금 거래.\n'
                        '- **내 회사 숫자에 맞춘 기준**: 사이드바에서 마진·손실률을 바꾸면 기준값이 다시 계산돼요(예: 마진 9%면 노랑 기준 3.38%로 내려가 더 일찍 경보).\n'
                        '- **정기 재점검**: 새 결산 재무제표가 나오면 다시 진단하고, 🟡는 분기·🔴는 매월 확인해요.')

if STEP == ON['tab_why']:
    with tab_why:
        st.markdown('#### 우리가 정한 설정과 이유')
        st.caption('②–⑩ 단계의 ⭐ 추천 버튼으로 같은 설정을 불러와 직접 바꿔 볼 수 있어요.')
        met_ = pd.read_csv(OUT / 'metrics.csv')
        rf_ = met_[met_['모델'] == art['final_name']].set_index('구간')
        for t_, body_ in [
            ('🎯 정답 정의', '부도 기업(failed)의 **부도 직전(마지막) 재무제표 = 1**, 나머지 = 0. 원래 라벨은 모든 연도에 같은 값이라 다시 정의했어요.'),
            ('📅 데이터 분할 — 시간순 6:2:2', '훈련용 1999–2009 · 판별용 2010–2013 · 최종 검증용 2014–2018. 과거로 배워 미래를 맞히는 실제 상황과 같게, 연도 단위로 나눴어요.'),
            ('📐 지표 15개', '한국은행 「기업경영분석」 11개 + 선행연구(Altman 3·Beaver 1) 4개. 외상 전 확인할 질문 5가지(현금·자본·수익·회수·성장)에 답하도록 골랐어요.'),
            ('🧹 전처리', '이상치는 훈련용 상·하위 1% 경계로 자르는 **윈저라이징**(행 삭제 없음), 계산할 수 없는 값은 **훈련용 중앙값**으로 대체했어요. 원자료는 모두 수치형이라 형 변환·인코딩은 필요 없어요.'),
            ('⚖️ 불균형 대응', '부도 직전 비율이 약 0.7%예요. 샘플링은 훈련용에만 비교했고, 최종 랜덤포레스트는 **처리 없음**이 판별용 이익 1위였어요. 드문 부도는 비용 기준 컷오프로 다뤄요.'),
            ('🌲 모델 선택 — 랜덤포레스트', f"모델 4종 중 판별용 이익이 가장 컸어요. ROC-AUC 훈련용 {rf_.loc['훈련용', 'ROC-AUC']:.2f} · 판별용 {rf_.loc['판별용', 'ROC-AUC']:.2f} · 최종 검증용 {rf_.loc['최종 검증용', 'ROC-AUC']:.2f}."),
            ('🚦 신호등 기준값', f'놓친 부도 1건 손실({-PT[("green", 1)]:,.0f}만 원)이 잘못 막은 정상 1건({PT[("green", 0)]:,.0f}만 원)보다 커서 0.50 대신 판별용 이익 최대 지점을 써요. 지금 비용 가정: 노랑 {risk_pct(T_Y)} · 빨강 {risk_pct(T_R)} (기본 4.25% · 4.87%).'),
            ('📈 최종 검증 성과', f"최종 검증용에서 경보 재현율 {rf_.loc['최종 검증용', '재현율']:.2f} · 정밀도 {rf_.loc['최종 검증용', '정밀도']:.2f}. 전부 거래 대비 모의 추가 이익은 ⑰ 기대효과에서 현재 비용으로 확인해요."),
            ('💡 기대효과', '경보 거래처만 추가 확인해 조회비·검토 시간을 줄이고, 신호등별로 선금·담보·현금 거래를 나눠 떼일 손실을 줄여요.'),
            ('⚠️ 한계', '미국 상장사 데이터라 한국 중소기업에는 재학습이 필요해요. 비용은 가정이고, 위험점수는 확률이 아니라 순위로 읽어요.'),
        ]:
            with st.expander(t_):
                st.markdown(body_)

if STEP == ON['target_pane']:
    with target_pane:
        st.markdown('#### ③ 목표변수 확인과 재정의 (01_데이터탐색 파일 3장)')
        c = st.columns(3)
        c[0].metric('원래 failed 표시 행', f'{int((D["status_label"] == "failed").sum()):,}건', '부도 기업의 모든 연도', delta_color='off')
        c[1].metric('재정의한 target = 1', f'{int(D["target"].sum()):,}건', '부도 기업의 마지막 재무제표', delta_color='off')
        c[2].metric('부도 직전 비율', f'{D["target"].mean() * 100:,.2f}%', '극심한 불균형', delta_color='off')
        st.markdown('- 원래 라벨 `status_label`은 부도 기업의 **모든 연도**에 failed가 붙어 있어, 10년 전 건강하던 해도 "부도"로 배우게 돼요.\n'
                    '- 그래서 **부도 기업의 마지막(부도 직전) 재무제표 = 1, 나머지 = 0**으로 다시 정했어요. 이전 연도를 0으로 두는 A안을 판별용 비교로 골랐어요(02_모델링 파일 4장).\n'
                    '- 실제 파산 신청 연도는 파일에 없어서 마지막 재무제표는 **대리 지표**예요.')
        yr = D.groupby('year')['target'].agg(['sum', 'mean']).reset_index()
        fig = go.Figure(go.Bar(x=yr['year'], y=yr['sum'], name='부도 직전 건수', marker_color='#DC2626'))
        fig.add_scatter(x=yr['year'], y=yr['mean'] * 100, name='부도 직전 비율(%)', yaxis='y2', line=dict(color='#3568D4'))
        fig.update_layout(height=360, title='연도별 부도 직전 재무제표', yaxis_title='건수', legend=dict(orientation='h', y=-.2),
                          yaxis2=dict(overlaying='y', side='right', title='비율(%)', tickformat=',.2f'))
        views.chart(fig)

if STEP == ON['compare']:
    with compare:
        if (OUT / 'figures' / '03d_과적합_훈련용_vs_판별용.png').exists():
            st.markdown('**과적합 확인 — 훈련용 vs 판별용 (02_모델링 파일 4-3, 비용·컷오프를 정하기 전)**')
            show_png(OUT / 'figures' / '03d_과적합_훈련용_vs_판별용.png')
if STEP == ON['tab_policy']:
    with tab_policy:
        if (OUT / 'figures' / '04c_비용가정별_기준점.png').exists():
            with st.expander('민감도 — 비용 가정이 바뀌면 기준값이 어떻게 움직이나 (02_모델링 파일 6장)'):
                show_png(OUT / 'figures' / '04c_비용가정별_기준점.png')
if STEP == ON['final_']:
    with final_:
        if (OUT / 'figures' / '07c_의사결정나무_변수중요도.png').exists():
            with st.expander('의사결정나무 변수 중요도 (02_모델링 파일 8-3)'):
                show_png(OUT / 'figures' / '07c_의사결정나무_변수중요도.png')

if STEP == ON['my_final']:
    with my_final:
        B.final_compare(cost, REF)

# ---------------- 9. 단계마다 '📌 내 거래처는 지금' — 넣은 거래처가 분석 과정을 어떻게 지나가는지 ----------------
_ind = A['ind'][A['ind']['지표'].isin(F.FEAT)]
_lims = art['lims']
_clip = [k for k in F.FEAT if k in _lims and pd.notna(E['row'].get(k)) and E['row'][k] in (_lims.loc[0.01, k], _lims.loc[0.99, k])]
_nan = [k for k in F.FEAT if pd.isna(E['row'].get(k))]
_MY = B.active(cost)
_verdict = f"{LIGHT[A['decision']][0]} **{LIGHT[A['decision']][1]}**"
_cards = {
    3: f'정답이 없는 **새 재무제표**예요. 모델은 이 재무제표가 "부도 직전 재무제표"와 얼마나 닮았는지를 위험점수로 봐요.',
    4: '미래의 새 거래처라 **최종 검증용처럼** 다뤄요. 기준은 훈련용·판별용에서 정한 값을 그대로 적용해요.',
    5: '훈련용 분포에서 안전도 위치가 가장 낮은 지표: ' + ', '.join(f"**{r['지표']}** {F.fmt(r['안전도 위치'])}%" for _, r in _ind.nsmallest(3, '안전도 위치').iterrows()) +
       ' (0%에 가까울수록 위험 쪽)',
    6: f'공통 참고 지표 15개 중 **위험 구간 {A["n_bad"]}개**. 아래 표에서 값과 위치를 확인하세요.',
    7: f'추천 모델 전처리 · 계산 불가 {len(_nan)}개' + (f' ({", ".join(_nan)}) → 훈련용 중앙값으로 대체' if _nan else '') +
       f' · 1%·99% 경계로 조정된 지표 {len(_clip)}개' + (f' ({", ".join(_clip)})' if _clip else ''),
    8: f'{model_name(E, A0)} 위험점수 **{risk_pct(A0["score"])}**' + (f' · 내 모델({_MY["name"]}) **{risk_pct(_MY["score"](E))}**' if _MY else ' · ⑧에서 학습하면 내 모델 점수도 나와요'),
    9: f'위험점수 {risk_pct(A["score"])} → 판별용 기업 중 위험도 상위 **{F.fmt(A["rank"])}%**',
    10: f'노랑 기준 {risk_pct(A["ty"])} · 빨강 기준 {risk_pct(A["tr"])} vs 내 거래처 **{risk_pct(A["score"])}** → {_verdict}',
    11: f'이 성과로 검증된 모델이 내 거래처를 {_verdict}으로 판정했어요.',
    12: '참고용 로지스틱 회귀에서 위험을 올린 지표: ' + (', '.join(f'**{k}**' for k in A['top'].index) or '없음'),
}
if STEP in (13, 14, 15, 16):
    with MYCARD[STEP]:
        with st.container(border=True, key='judge_box'):
            st.radio('🧭 ⑬–⑯ 재무 분석·신호등·전략·보고서에 쓸 모델', JUDGE, key='judge', horizontal=True,
                     help='고른 모델의 위험점수와, 그 모델의 판별용에서 찾은 노랑·빨강 기준으로 판정해요. 질문 5가지 재무지표 분석은 모델과 상관없이 같아요.')
            if MY0 and not USE_MY:
                st.caption(f'내 모델 = {MY0["name"]} (⑨ 성과 비교에서 바꿀 수 있어요)')
            if MY0 and MY0['stale']:
                st.warning('⚠️ 내 모델은 **이전 설정으로 학습한 모델**이에요 (지금 ②–⑧ 설정과 달라요). ⑧에서 다시 학습하면 지금 설정이 반영돼요. 비용 가정만 바꾼 경우엔 재학습 없이 기준값만 다시 계산해요.')
            if not MY0:
                st.caption('⑧ 모델 학습에서 직접 모델을 학습하면 여기서 내 모델을 고를 수 있어요.')
            elif USE_MY:
                st.caption(f'내 모델 = **{MY0["name"]}** (⑨ 성과 비교에서 바꿀 수 있어요) · 노랑 {risk_pct(MY0["ty"])} / 빨강 {risk_pct(MY0["tr"])} · '
                           '"위험을 올린 지표"는 별도 로지스틱 회귀 기준 설명을 참고로 보여 줘요.')
for i_, text_ in _cards.items():
    if i_ != STEP:
        continue
    with MYCARD[i_]:
        with st.container(border=True, key=f'mycard{i_}'):
            st.markdown(f'📌 **내 거래처는 지금** — {html.escape(E["name"])}' + (' (예시 기업)' if E['source'] == '예시 기업' else '') + f'  \n{text_}')
            if i_ == 6:
                with st.expander('내 거래처의 지표 15개 보기'):
                    st.dataframe(_ind[['지표', '값', '안전도 위치', '상태']].style.format({'값': F.fmt, '안전도 위치': F.fmt}), hide_index=True)
