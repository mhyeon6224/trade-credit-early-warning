"""직접 모델 만들기: 데이터 -> 탐색 -> 전처리 -> 변수 선정 -> 데이터 분할 -> 모델 학습 -> 결과 분석.

추천 설정은 02_모델링 파일에서 판별용으로 고른 값과 같다. 추천 설정 그대로 학습하면 우리 최종 모델과 같은 결과가 나온다.
"""
import hashlib
import io
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import features as F
from dashboard_views import chart

SEED = 42
LR, DT, RF, NN = '로지스틱 회귀', '의사결정나무', '랜덤포레스트', '신경망(MLP, 은닉층 1개)'
MODELS = [LR, DT, RF, NN]
SHORT = {LR: 'lr', DT: 'dt', RF: 'rf', NN: 'nn'}
PARTS = ['훈련용', '판별용', '최종 검증용']
CAND = list(F.RATIOS) + list(F.FLAGS)          # 변수 후보: 재무비율 21개 + 0/1 표시 2개
RAW_COLS = ['company_name', 'status_label', 'year'] + [f'X{i}' for i in range(1, 19)]

SPLIT_TIME, SPLIT_RANDOM = '시간순 (추천)', '무작위 층화 (비교용)'
MISS = ['중앙값 대체 (추천)', '평균 대체', '결측 행 삭제 (훈련용만)']
OUTL = ['윈저라이징 1%·99% (추천)', '백분위 직접 지정', 'IQR 기준', '처리 안 함']
OTREAT = ['경계값으로 자르기 (추천)', '훈련용에서 행 삭제']
IMB_ALL = ['처리 없음', '가중치 balanced', '언더샘플링 10:1', '언더샘플링 1:1', '부도 행 복제']
IMB_OPTS = {LR: IMB_ALL[:4], DT: IMB_ALL[:4], RF: IMB_ALL[:4], NN: ['처리 없음', '언더샘플링 10:1', '언더샘플링 1:1', '부도 행 복제']}

# 02_모델링 파일 3-2(하이퍼파라미터)·3-3(불균형 대응)·4-2(학습셋)에서 판별용으로 고른 값
REC = {
    'b_split': SPLIT_TIME, 'b_train_end': 2009, 'b_valid_end': 2013, 'b_ratio': '6:2:2', 'b_seed': 42,
    'b_miss': MISS[0], 'b_outl': OUTL[0], 'b_lo': 1.0, 'b_hi': 99.0, 'b_iqr': 1.5, 'b_otreat': OTREAT[0],
    'b_feats': list(F.FEAT),
    'b_use_lr': True, 'b_lr_C': 0.01, 'b_lr_imb': '가중치 balanced',
    'b_use_dt': True, 'b_dt_depth': 3, 'b_dt_leaf': 50, 'b_dt_imb': '언더샘플링 1:1',
    'b_use_rf': True, 'b_rf_n': 300, 'b_rf_depth': 6, 'b_rf_leaf': 20, 'b_rf_imb': '처리 없음',
    'b_use_nn': True, 'b_nn_h': 8, 'b_nn_a': 0.001, 'b_nn_imb': '부도 행 복제', 'b_nn_ratio': 20,
}
WHY_MODEL = {
    LR: '판별용 ROC-AUC가 C 0.01·0.1·1에서 모두 0.84로 같아, 규제가 가장 강한(단순한) C=0.01을 골랐어요. '
        '불균형 대응은 가중치 balanced가 판별용 ROC-AUC 0.841로 가장 높았어요. 해석용 기본 모형이에요.',
    DT: '깊이 3·5·7의 판별용 ROC-AUC가 0.87·0.86·0.72로, 깊을수록 과적합돼 깊이 3을 골랐어요(잎당 최소 50건). '
        '불균형 대응은 정상:부도 1:1 언더샘플링의 판별용 이익이 +6,870만 원으로 가장 컸어요.',
    RF: '깊이 6과 10의 판별용 ROC-AUC가 0.91로 같아 더 단순한 깊이 6을 골랐어요(나무 300개, 잎당 최소 20건). '
        '불균형 대응은 처리 없음(+13,790만 원)이 가중치(+7,960)·언더샘플링보다 이익이 컸어요. 판별용 이익 1위라 최종 모델이에요.',
    NN: '은닉층 1개(8·32개 노드)와 alpha 0.001·0.1의 판별용 ROC-AUC가 모두 0.87로 같아 가장 작은 (8, 0.001)을 골랐어요. '
        'MLP는 가중치 옵션이 없어 부도 행을 복제했고, 복제 배수는 판별용 이익으로 20배를 골랐어요. 처리 없음은 ROC-AUC 0.50으로 학습이 안 됐어요.',
}


def init():
    for k, v in REC.items():
        st.session_state.setdefault(k, v)


def recommend(keys):
    for k in keys:
        st.session_state[k] = REC[k]


def rec_button(label, keys, key):
    st.button(f'⭐ {label}', key=key, on_click=recommend, args=(keys,), help='02_모델링 파일에서 판별용으로 고른 값으로 되돌려요.')


def settings():
    return {k: (tuple(st.session_state[k]) if isinstance(st.session_state[k], list) else st.session_state[k]) for k in REC}


# ---------------- 데이터 ----------------
@st.cache_data(show_spinner=False, max_entries=3)   # 파일 내용(바이트)으로 캐시
def from_upload(data, name):
    """올린 파일을 Kaggle 파일과 같은 형식으로 읽는다. 열 이름은 X 코드·한국어 이름 모두 인식하고,
    숫자인데 글자로 저장된 값(1,000 / 13.5% / ₩)은 숫자로 바꾼다."""
    df = pd.read_excel(io.BytesIO(data)) if name.lower().endswith(('xlsx', 'xls')) else pd.read_csv(io.BytesIO(data))
    ren, rows, notes = F.match_columns(df.columns, RAW_COLS)
    df = df[list(ren)].rename(columns=ren)
    miss = [c for c in RAW_COLS if c not in df]
    if miss:
        raise ValueError(f'필요한 열 {len(miss)}개가 없어요: ' + ', '.join(f'{c}({F.NAMES[c]})' if c in F.NAMES else c for c in miss))
    conv = {}
    for c in RAW_COLS[2:]:
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(r'[^0-9.\-eE]', '', regex=True), errors='coerce')
            conv[c] = int(df[c].notna().sum())
    df = df[RAW_COLS].dropna(subset=['company_name', 'status_label', 'year'])
    df['status_label'] = df['status_label'].astype(str).str.strip().str.lower()
    df['status_label'] = df['status_label'].replace({'정상': 'alive', '부도': 'failed', '0': 'alive', '1': 'failed'})
    bad = sorted(set(df['status_label']) - {'alive', 'failed'})
    if bad:   # 모르는 라벨을 정상(0)으로 넣지 않는다
        raise ValueError('status_label은 alive(정상) / failed(부도)만 쓸 수 있어요. 모르는 값: ' + ', '.join(bad[:5]))
    dup = int(df.duplicated(['company_name', 'year']).sum())
    if dup:
        df = df.drop_duplicates(['company_name', 'year'], keep='last')
        notes = notes + [f'같은 기업·연도가 {dup:,}행 겹쳐서 마지막 행만 남겼어요.']
    return df, conv, (rows, notes)


@st.cache_data(show_spinner=False, max_entries=3)
def to_ratios(raw):
    raw = raw.rename(columns=F.NAMES).sort_values(['company_name', 'year']).reset_index(drop=True)
    last = raw.groupby('company_name')['year'].transform('max')
    raw['target'] = ((raw['status_label'] == 'failed') & (raw['year'] == last)).astype(int)
    return pd.concat([raw[['company_name', 'year', 'status_label', 'target']], F.make_ratios(raw)], axis=1)


def upload_token(data):
    # 파일명과 용량이 같아도 내용이 다르면 분할·전처리 캐시를 따로 사용한다.
    return 'csv:' + hashlib.sha256(data).hexdigest()


def source(default_raw, default_base):
    """선택한 데이터 -> (원자료, 비율 데이터, 이름표)."""
    if st.session_state.get('b_source', '기본') == '기본':
        return default_raw, default_base, 'kaggle'
    up = st.session_state.get('b_upload')
    if up is not None:   # 다른 단계로 가면 업로드 위젯 값이 사라지므로 내용을 따로 보관
        st.session_state['up_file'] = (up.getvalue(), up.name)
    if 'up_file' not in st.session_state:
        return default_raw, default_base, 'kaggle'
    data, name = st.session_state['up_file']
    try:
        raw, _, _ = from_upload(data, name)
        return raw, to_ratios(raw), upload_token(data)
    except Exception:
        return default_raw, default_base, 'kaggle'


# ---------------- 분할·전처리 (훈련용으로만 기준을 정한다) ----------------
@st.cache_data(show_spinner=False, max_entries=8)
def split(_base, token, s):
    year, y = _base['year'].values, _base['target'].values
    if s['b_split'] == SPLIT_TIME:
        return np.select([year <= s['b_train_end'], year <= s['b_valid_end']], PARTS[:2], PARTS[2])
    a, b, _ = [float(v) for v in s['b_ratio'].split(':')]
    idx = np.arange(len(_base))
    tr, rest = train_test_split(idx, train_size=a / 10, stratify=y, random_state=int(s['b_seed']))
    va, te = train_test_split(rest, train_size=b / (10 - a), stratify=y[rest], random_state=int(s['b_seed']))
    part = np.empty(len(_base), dtype=object)
    part[tr], part[va], part[te] = PARTS
    return part


def bounds_of(Xtr, s):
    if s['b_outl'] == OUTL[3]:
        return None
    if s['b_outl'] == OUTL[0]:
        return F.winsor_limits(Xtr).rename(index={0.01: 'lo', 0.99: 'hi'})          # 노트북과 같은 함수
    cols = [k for k in F.RATIOS if k in Xtr]
    if s['b_outl'] == OUTL[1]:
        q = Xtr[cols].quantile([s['b_lo'] / 100, s['b_hi'] / 100])
    else:
        q1, q3 = Xtr[cols].quantile(.25), Xtr[cols].quantile(.75)
        q = pd.DataFrame([q1 - s['b_iqr'] * (q3 - q1), q3 + s['b_iqr'] * (q3 - q1)])
    q.index = ['lo', 'hi']
    return q


@st.cache_data(show_spinner=False, max_entries=8)
def prepare(_base, token, s):
    """분할 -> 훈련용으로 이상치 경계 계산 -> 적용. 결측 대체는 모델 파이프라인 안에서 훈련용 값으로 한다."""
    part = split(_base, token, s)
    X = _base[CAND].astype(float)
    b = bounds_of(X[part == '훈련용'], s)
    keep = part == '훈련용'
    if b is not None:
        c = list(b.columns)
        if s['b_otreat'] == OTREAT[0]:
            X[c] = X[c].clip(lower=b.loc['lo'], upper=b.loc['hi'], axis=1)
        else:
            out = ((X[c] < b.loc['lo']) | (X[c] > b.loc['hi'])).any(axis=1).values
            keep &= ~out
    if s['b_miss'] == MISS[2]:
        keep &= X[list(s['b_feats'])].notna().all(axis=1).values
    return dict(part=part, X=X, y=_base['target'].values, bounds=b, keep=keep)


def make_model(name, s):
    imp = 'mean' if s['b_miss'] == MISS[1] else 'median'
    k = SHORT[name]
    w = 'balanced' if s[f'b_{k}_imb'] == '가중치 balanced' else None
    if name == LR:
        est, scale = LogisticRegression(C=s['b_lr_C'], class_weight=w, max_iter=2000), True
    elif name == DT:
        est, scale = DecisionTreeClassifier(max_depth=int(s['b_dt_depth']), min_samples_leaf=int(s['b_dt_leaf']),
                                            class_weight=w, random_state=SEED), False
    elif name == RF:
        est, scale = RandomForestClassifier(n_estimators=int(s['b_rf_n']), max_depth=int(s['b_rf_depth']),
                                            min_samples_leaf=int(s['b_rf_leaf']), class_weight=w, n_jobs=-1, random_state=SEED), False
    else:
        est, scale = MLPClassifier(hidden_layer_sizes=(int(s['b_nn_h']),), alpha=s['b_nn_a'], max_iter=300,
                                   early_stopping=True, random_state=SEED), True
    return make_pipeline(*[SimpleImputer(strategy=imp)] + ([StandardScaler()] if scale else []) + [est])


def resample(d, how, ratio):
    """불균형 대응 — 훈련용에만 적용한다. 판별용·최종 검증용은 실제 비율 그대로 평가한다."""
    pos, neg = d[d['target'] == 1], d[d['target'] == 0]
    if how.startswith('언더샘플링'):
        k = 10 if '10:1' in how else 1
        return pd.concat([pos, neg.sample(min(len(neg), len(pos) * k), random_state=SEED)])
    if how == '부도 행 복제':
        return pd.concat([d] + [pos] * (int(ratio) - 1)).sample(frac=1, random_state=SEED)
    return d


def train(base, token, s):
    P = prepare(base, token, s)
    feats = list(s['b_feats'])
    D = P['X'][feats].assign(target=P['y'])
    trn = D[P['keep']]
    res = dict(models={}, scores={}, y={p: P['y'][P['part'] == p] for p in PARTS}, feats=feats, bounds=P['bounds'],
               settings=s, token=token, n_train=len(trn), sec={})
    for name in MODELS:
        k = SHORT[name]
        if not s[f'b_use_{k}']:
            continue
        t0 = time.time()
        d = resample(trn, s[f'b_{k}_imb'], s.get('b_nn_ratio', 20))
        m = make_model(name, s).fit(d[feats], d['target'])
        res['models'][name] = m
        res['scores'][name] = {p: m.predict_proba(D.loc[P['part'] == p, feats])[:, 1] for p in PARTS}
        res['sec'][name] = time.time() - t0
    res['stamp'] = time.time()
    return res


def metrics(y, s, cut, red, cost):
    alert = s >= cut
    tp, fp = int((alert & (y == 1)).sum()), int((alert & (y == 0)).sum())
    fn, tn = int((~alert & (y == 1)).sum()), int((~alert & (y == 0)).sum())
    n = len(y)
    allg = F.total_profit(np.repeat('green', n), y, **cost)
    return {'정확도': (tp + tn) / n, '정밀도': tp / max(1, tp + fp), '재현율': tp / max(1, tp + fn),
            'F1': 2 * tp / max(1, 2 * tp + fp + fn), 'ROC-AUC': roc_auc_score(y, s) if 0 < y.sum() < n else np.nan,
            'PR-AUC': average_precision_score(y, s) if y.sum() else np.nan,
            '전부 거래 대비 이익(만 원)': F.total_profit(F.decide(s, cut, red), y, **cost) - allg,
            '경보 기준(%)': cut * 100, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp}


@st.cache_data(show_spinner=False, max_entries=64)
def thresholds(stamp, name, cost_items, _va_s, _va_y):
    _, ty, tr = F.best_thresholds(_va_s, _va_y, **dict(cost_items))
    return ty, tr


def active(cost):
    """⑭ 신호등 결과에 쓸 내 모델. 학습 전이면 None (우리 추천 모델을 쓴다)."""
    R = st.session_state.get('b_result')
    if not R or not R['models']:
        return None
    name = st.session_state.get('b_pick') if st.session_state.get('b_pick') in R['models'] else best_model(R, cost)
    va_s, va_y = R['scores'][name]['판별용'], R['y']['판별용']
    ty, tr = thresholds(R['stamp'], name, tuple(cost.items()), va_s, va_y)
    m, feats, b = R['models'][name], R['feats'], R['bounds']

    def score(e):
        row = e['raw'] if 'raw' in e else e['row']   # 경계 적용 전 비율에 내 모델의 경계만 적용
        x = row.reindex(feats).astype(float).to_frame().T
        if b is not None:
            c = [k for k in feats if k in b]
            x[c] = x[c].clip(lower=b.loc['lo', c], upper=b.loc['hi', c], axis=1)
        return float(m.predict_proba(x)[:, 1][0])
    def cut(cost_items):   # 다른 비용 가정에서의 노랑·빨강 기준 (재학습 없이)
        return thresholds(R['stamp'], name, tuple(cost_items), va_s, va_y)
    stale = R['settings'] != settings() or R.get('token') != st.session_state.get('b_token_now', R.get('token'))
    # 화면에서 바꾼 미학습 설정과 구분하기 위해 마지막 학습 때 저장한 값을 읽는다.
    s = R['settings']
    period = (f"{s['b_train_end'] + 1}–{s['b_valid_end']}" if s['b_split'] == SPLIT_TIME
              else f"층화 무작위 {s['b_ratio']} · 시드 {s['b_seed']}")
    source_label = '기본 데이터' if R['token'] == 'kaggle' else '업로드 데이터'
    validation = f"{source_label} · 판별용 {period} · {len(va_y):,}건"
    return dict(validation=validation, fill='평균' if s['b_miss'] == MISS[1] else '중앙값',
                name=name, score=score, ty=ty, tr=tr, va_s=va_s, va_y=va_y, feats=feats, cut=cut, stale=stale,
                te_s=R['scores'][name]['최종 검증용'], te_y=np.asarray(R['y']['최종 검증용']))


def best_model(R, cost):
    prof = {}
    for n, sc in R['scores'].items():
        ty, tr = thresholds(R['stamp'], n, tuple(cost.items()), sc['판별용'], R['y']['판별용'])
        prof[n] = F.total_profit(F.decide(sc['판별용'], ty, tr), R['y']['판별용'], **cost)
    return max(prof, key=prof.get)


# ---------------- 화면 ----------------
def why(text):
    with st.expander('💡 우리가 이렇게 정한 근거'):
        st.markdown(text)


def need_train():
    st.info('⑧ 모델 학습에서 **🚀 모델 학습** 버튼을 누르면 내 모델 결과가 여기에 나와요. 학습 전에는 옆 ⭐ 탭에서 저장된 우리 최종 모델 결과를 보세요.')


def step_data(default_raw, default_base):
    st.markdown('#### ② 데이터 불러오기·기초 탐색')
    st.caption('분석에 쓸 데이터를 고르고, 잘 들어왔는지 먼저 확인해요. 이후 모든 단계가 이 데이터를 기준으로 진행돼요.')
    st.radio('데이터', ['기본', '업로드'], key='b_source', horizontal=True,
             format_func=lambda v: {'기본': 'Kaggle 미국 상장사 부도 데이터 (기본, CC0)', '업로드': '내 파일 올리기 (같은 형식의 CSV·엑셀)'}[v])
    if st.session_state['b_source'] == '업로드':
        up = st.file_uploader('CSV·XLSX 파일 (열: company_name, status_label, year, X1~X18)', type=['csv', 'xlsx', 'xls'], key='b_upload')
        if up is not None:
            try:
                _, conv, (rows_m, notes_m) = from_upload(up.getvalue(), up.name)
                st.session_state['b_upload_map'] = (rows_m, notes_m)
                st.success(f'{up.name} 불러오기 완료' + (f' · 글자로 저장된 숫자 열 {len(conv)}개를 숫자로 바꿨어요' if conv else ''))
            except Exception as exc:
                st.session_state['b_upload_map'] = ([], [])
                st.error(f'파일을 읽지 못했어요: {exc}. **지금은 기본 데이터(Kaggle)를 쓰는 중**이에요.')
            rows, notes = st.session_state.get('b_upload_map', ([], []))
            for n in notes:
                st.warning(n)
            if rows:
                with st.expander('🔗 올린 열 이름 → 인식한 항목'):
                    st.dataframe(pd.DataFrame(rows, columns=['올린 열 이름', '인식한 항목']), hide_index=True)
        else:
            st.info('파일을 올리기 전에는 기본 데이터로 보여 줘요.')
    raw, base, _ = source(default_raw, default_base)
    c = st.columns(5)
    for col, (k, v) in zip(c, [('총 행 수', f'{len(raw):,}'), ('총 열 수', f'{raw.shape[1]:,}'), ('결측치 수', f'{int(raw.isna().sum().sum()):,}'),
                               ('기업 수', f'{raw["company_name"].nunique():,}'), ('부도 직전 행', f'{int(base["target"].sum()):,}')]):
        col.metric(k, v)
    with st.expander('📖 각 열의 뜻 (공개 데이터 열 이름 X1~X18)'):
        st.dataframe(pd.DataFrame([[c, '', F.RAW_HELP[c]] for c in ['company_name', 'year', 'status_label']]
                                  + [[x, k, F.RAW_MEANING.get(k, '')] for x, k in F.NAMES.items()]
                                  + [['target', '', F.RAW_HELP['target']]], columns=['열', '한국어 이름', '뜻']), hide_index=True, width='stretch')
        st.caption('재무 항목 단위는 백만 달러로 추정돼요(데이터 설명에 단위 표기가 없어요). 내 파일을 올릴 때는 X 코드·한국어 이름 모두 써도 돼요.')
    with st.expander('🔎 데이터 미리보기 (앞 10행)', expanded=True):
        st.dataframe(raw.head(10), hide_index=True)
    with st.expander('📐 기술 통계량 (재무 항목, 단위: 백만 달러)'):
        st.dataframe(raw.select_dtypes('number').drop(columns='year', errors='ignore').describe().T.style.format('{:,.2f}'))
    with st.expander('🎯 목표변수(Y) 만들기 — 부도 직전(마지막) 재무제표 = 1'):
        st.markdown('원래 라벨 `status_label`은 한 기업의 모든 연도에 같은 값(failed/alive)이 붙어 있어요. '
                    '그래서 **부도 기업(failed)의 마지막 관측연도 = 1, 나머지 = 0**으로 다시 정의했어요(01_데이터탐색 파일 3-2).')
        st.dataframe(pd.DataFrame({'행 수': base['target'].value_counts().rename({0: '0 (정상·부도 이전 연도)', 1: '1 (부도 직전 재무제표)'})}))


@st.cache_data(show_spinner=False, max_entries=8)
def eda_tables(_d, key):
    info = pd.DataFrame({'자료형': _d.dtypes.astype(str), '결측 수': _d.isna().sum(), '결측 비율(%)': _d.isna().mean() * 100,
                         '고유값 수': _d.nunique()})
    info['구분'] = np.where(info['자료형'].str.contains('int|float'), '수치형', '범주형(식별자·라벨)')
    return info, int(_d[CAND].isna().sum().sum()), int(_d.duplicated(['company_name', 'year']).sum())


@st.cache_data(show_spinner=False, max_entries=16)
def corr_of(_d, key, cols, meth):
    return _d[list(cols)].corr(method=meth)


def step_eda(base, token):
    s = settings()
    part = split(base, token, s)
    st.markdown('#### ⑤ 훈련용 탐색·시각화')
    scope = st.radio('탐색 범위', ['훈련용만 (추천)', '전체'], key='b_eda_scope', horizontal=True,
                     help='모델 평가에 쓰는 판별용·최종 검증용을 미리 보면 정보가 새어요. 그래서 기준은 훈련용만 봐요.')
    d = base[part == '훈련용'] if scope.startswith('훈련') else base
    key = (token, s['b_split'], s['b_train_end'], s['b_valid_end'], s['b_ratio'], s['b_seed'], scope)
    info, n_miss, n_dup = eda_tables(d, key)
    c = st.columns(4)
    for col, (k, v) in zip(c, [('행 수', len(d)), ('변수 수', len(CAND)), ('결측치(계산 불가) 수', n_miss),
                               ('중복 행(같은 기업·연도)', n_dup)]):
        col.metric(k, f'{v:,}')
    with st.expander('📋 변수 목록과 자료형', expanded=True):
        l, r = st.columns([1.6, 1])
        l.dataframe(info.style.format({'결측 비율(%)': '{:,.2f}', '결측 수': '{:,.0f}', '고유값 수': '{:,.0f}'}), height=330)
        fig = px.pie(info, names='구분', title='변수 유형 분포', color_discrete_sequence=['#3568D4', '#EAB308'])
        chart(fig, pane=r)
        st.caption('재무비율은 모두 수치형이에요. 범주형은 기업 식별자(company_name)와 원래 라벨(status_label)뿐이라 모델 입력에 쓰지 않아요.')
    with st.expander('📊 내가 고르는 그래프', expanded=True):
        a, b, c3, d4 = st.columns(4)
        kind = a.selectbox('그래프 유형', ['히스토그램', '상자그림', '산점도', '막대그래프(집단 평균)', '선그래프(연도별 중앙값)'], key='b_eda_kind')
        for k_, v_ in [('b_eda_x', '자기자본비율'), ('b_eda_y', '총자산순이익률(ROA)'), ('b_eda_color', True)]:
            st.session_state.setdefault(k_, v_)   # 기본값은 상태에 두어 단계를 오가도 유지
        x = b.selectbox('X 변수', CAND, key='b_eda_x')
        y = c3.selectbox('Y 변수 (산점도)', CAND, key='b_eda_y', disabled=kind != '산점도')
        by = d4.toggle('정상 vs 부도 직전 색 구분', key='b_eda_color')
        v = d[['year', 'target', x, y]].copy()
        lo, hi = v[x].quantile([.01, .99])
        v = v[v[x].between(lo, hi) | v[x].isna()]
        v['집단'] = v['target'].map({0: '정상', 1: '부도 직전'})
        col = '집단' if by else None
        cmap = {'정상': '#3568D4', '부도 직전': '#DC2626'}
        if kind == '히스토그램':
            fig = px.histogram(v, x=x, color=col, barmode='overlay', histnorm='percent', nbins=60, color_discrete_map=cmap)
        elif kind == '상자그림':
            fig = px.box(v, x=col, y=x, color=col, color_discrete_map=cmap, points=False)
        elif kind == '산점도':
            w = v.dropna(subset=[x, y])
            w = pd.concat([w[w['target'] == 0].sample(min(4000, (w['target'] == 0).sum()), random_state=1), w[w['target'] == 1]])
            fig = px.scatter(w, x=x, y=y, color=col, opacity=.55, color_discrete_map=cmap)
        elif kind.startswith('막대'):
            g = v.groupby('집단', as_index=False)[x].median()
            fig = px.bar(g, x='집단', y=x, color='집단', color_discrete_map=cmap, text_auto='.2f', title='집단별 중앙값')
        else:
            g = v.groupby(['year', '집단'] if by else ['year'], as_index=False)[x].median()
            fig = px.line(g, x='year', y=x, color=col, markers=True, color_discrete_map=cmap)
        fig.update_layout(height=420, legend_title=None)
        chart(fig)
        st.caption('보기 쉽게 X 변수의 1%~99% 범위만 그렸어요. 산점도는 정상 기업 4,000곳을 무작위로 뽑고 부도 직전 기업은 모두 그렸어요.')
    with st.expander('🧩 상관관계 히트맵'):
        meth = st.radio('상관계수', ['spearman', 'pearson'], key='b_eda_corr', horizontal=True,
                        format_func=lambda m: {'spearman': '스피어만 순위상관 (추천: 분포가 치우쳐 있어 순위로 봄)', 'pearson': '피어슨 상관'}[m])
        cols = list(st.session_state['b_feats']) + ['target']
        cm = corr_of(d, key, tuple(cols), meth)
        fig = px.imshow(cm, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1, aspect='auto')
        fig.update_layout(height=620)
        chart(fig)
        st.caption('⑥ 변수 선정에서 고른 변수와 target의 상관이에요. 서로 0.9 넘게 붙은 변수는 같은 정보를 두 번 넣는 셈이에요.')


def step_prep(base, token):
    s = settings()
    P = prepare(base, token, s)
    tr = P['part'] == '훈련용'
    st.markdown('#### ⑦ 전처리')
    st.caption('경계값·대체값은 **④ 데이터 분할의 훈련용**에서만 계산하고 같은 값을 판별용·최종 검증용에 그대로 써요(정보 누수 방지).')
    t1, t2, t3 = st.tabs(['결측치 처리', '이상치 처리', '수치형 변환·인코딩 점검'])
    with t1:
        st.radio('결측치(계산할 수 없는 비율) 처리', MISS, key='b_miss', horizontal=True)
        miss = pd.DataFrame({'결측 수': base.loc[tr, CAND].isna().sum(), '결측 비율(%)': base.loc[tr, CAND].isna().mean() * 100,
                             '부도 직전 기업의 결측 비율(%)': base.loc[tr & (base['target'] == 1), CAND].isna().mean() * 100})
        st.dataframe(miss.loc[list(s['b_feats'])].style.format({'결측 수': '{:,.0f}', '결측 비율(%)': '{:,.2f}', '부도 직전 기업의 결측 비율(%)': '{:,.2f}'}))
        lost = base.loc[tr, list(s['b_feats'])].isna().any(axis=1)
        st.write(f'결측 행을 지우면 훈련용 {lost.sum():,}행(부도 직전 {int(base.loc[tr, "target"][lost].sum())}곳 / 전체 {int(base.loc[tr, "target"].sum())}곳)을 잃어요.')
        why('- 분모가 0이거나 음수(자본잠식)여서 **계산할 수 없는 값**이 결측이에요. 이런 값은 위험한 기업에 몰려 있어 행을 지우면 부도 사례를 많이 잃어요.\n'
            '- 그래서 행은 모두 남기고 **훈련용 중앙값**으로 채웠어요. 비율 분포가 한쪽으로 크게 치우쳐 있어 평균보다 중앙값이 대표값으로 안정적이에요.')
        rec_button('추천 설정으로', ['b_miss'], 'btn_rec_miss')
    with t2:
        o = st.radio('이상치 기준', OUTL, key='b_outl', horizontal=True)
        a, b, c = st.columns(3)
        if o == OUTL[1]:
            a.number_input('하위 경계 (%)', 0.0, 20.0, step=.5, key='b_lo')
            b.number_input('상위 경계 (%)', 80.0, 100.0, step=.5, key='b_hi')
        if o == OUTL[2]:
            a.slider('IQR 배수', 0.5, 5.0, step=.5, key='b_iqr')
        if o != OUTL[3]:
            c.radio('처리 방식', OTREAT, key='b_otreat')
        bd = P['bounds']
        if bd is not None:
            X0 = base.loc[tr, list(bd.columns)]
            tab = pd.DataFrame({'하한': bd.loc['lo'], '상한': bd.loc['hi'], '하한 미만': (X0 < bd.loc['lo']).sum(), '상한 초과': (X0 > bd.loc['hi']).sum()})
            tab['이상치 비율(%)'] = (tab['하한 미만'] + tab['상한 초과']) / tr.sum() * 100
            st.dataframe(tab.loc[[k for k in s['b_feats'] if k in tab.index]].style.format('{:,.2f}').format('{:,.0f}', subset=['하한 미만', '상한 초과']))
            k = st.selectbox('전처리 전후 분포 비교', [f for f in s['b_feats'] if f in bd.columns], key='b_prep_var')
            fig = go.Figure()
            for lab, vals in [('원본', base.loc[tr, k]), ('처리 후', P['X'].loc[tr & P['keep'], k])]:
                fig.add_box(y=vals.dropna(), name=lab, boxpoints=False, marker_color='#3568D4')
            fig.update_layout(height=360, title=f'{k} — 훈련용', showlegend=False)
            chart(fig)
            if s['b_otreat'] == OTREAT[1]:
                st.warning(f'훈련용 {int(tr.sum() - (P["keep"] & tr).sum()):,}행을 지워요(부도 직전 {int(base.loc[tr & ~P["keep"], "target"].sum())}곳 포함).')
        why('- 분모가 0에 가까운 기업 때문에 최솟값·최댓값이 사분위수의 수천 배인 비율이 많았어요(01_데이터탐색 파일 6-0).\n'
            '- **윈저라이징**: 훈련용 상·하위 1% 값을 경계로 정하고 그 밖의 값을 경계값으로 바꿔요. 행을 지우지 않아 드문 부도 사례를 지켜요.\n'
            '- IQR 1.5배는 이 데이터에서 정상 기업까지 너무 많이 이상치로 잡아요(위 표에서 비율을 비교해 보세요).')
        rec_button('추천 설정으로', ['b_outl', 'b_lo', 'b_hi', 'b_iqr', 'b_otreat'], 'btn_rec_outl')
    with t3:
        raw_types = pd.DataFrame({'열': RAW_COLS, '자료형': ['문자', '문자', '정수'] + ['실수'] * 18,
                                  '쓰임': ['기업 식별자 → 모델 입력 아님 (같은 기업 묶기·분할에만 사용)',
                                         '원래 라벨(failed/alive) → 목표변수 target(0/1)로 변환',
                                         '회계연도 → 시간순 분할 기준'] + ['재무 항목 → 재무비율 계산'] * 18})
        st.dataframe(raw_types, hide_index=True, height=250)
        st.success('결론: 모델 입력(재무비율)은 **모두 수치형**이라 수치형 변환과 인코딩이 필요 없어요. '
                   '범주형 두 열은 입력이 아니고, status_label은 이미 target(0/1)으로 바꿨어요.')
        st.caption('파일을 올릴 때 "1,000", "13.5%", "₩250000"처럼 글자로 저장된 숫자가 있으면 ② 데이터 불러오기에서 자동으로 숫자로 바꿔요.')


@st.cache_data(show_spinner=False, max_entries=8)
def uni_auc(_base, token, s):
    part = split(_base, token, s)
    d = _base[part == '훈련용']
    out = {}
    for k in CAND:
        x = d[k].fillna(d[k].median())
        a = roc_auc_score(d['target'], x) if d['target'].nunique() == 2 else np.nan
        out[k] = max(a, 1 - a)
    return pd.Series(out)


def source_of(k):
    if k in F.ADDED:
        return F.ADDED[k]
    if k in F.FEAT:
        return '한국은행 「기업경영분석」 지표 — 1차 선정부터 유지'
    if k in F.DROPPED:
        return '1차 선정에서 뺌: ' + F.DROPPED[k]
    if k in F.FLAGS:
        return '0/1 표시: ' + F.FLAGS[k] + ' (참고용)'
    return '한국은행 「기업경영분석」 후보 지표'


def step_features(base, token):
    st.markdown('#### ⑥ 변수 선정')
    st.caption('외상을 주기 전 사장님이 확인할 질문 다섯 가지에서 출발해, 공식 자료(한국은행·Altman·Beaver)로 15개를 추천해요. 추가·제외는 자유예요.')
    st.selectbox('종속변수 (Y)', ['target — 부도 직전(마지막) 재무제표 = 1'], disabled=True)
    a, b, c = st.columns(3)
    a.button('⭐ 추천 15개 (한국은행 11 + Altman 3 + Beaver 1)', key='btn_feat_rec', on_click=recommend, args=(['b_feats'],), type='primary')
    b.button('1차 선정 15개 (한국은행 14 + SEC 1)', key='btn_feat_first',
             on_click=lambda: st.session_state.update(b_feats=list(F.FEATURE_SETS['1차 선정 15개 (한국은행 14 + SEC 1)'])))
    c.button('후보 전체 23개', key='btn_feat_all', on_click=lambda: st.session_state.update(b_feats=list(CAND)))
    st.multiselect('독립변수 (X) — 눌러서 빼고, 목록에서 골라 더하세요', CAND, key='b_feats')
    feats = st.session_state['b_feats']
    if not feats:
        st.error('변수를 하나 이상 고르세요.')
        return
    auc = uni_auc(base, token, settings())
    tab = pd.DataFrame({'추천 15개': ['⭐' if k in F.FEAT else '' for k in CAND],
                        '답하는 질문': [next((q for q, ks in F.QUESTION_GROUPS.items() if k in ks), '-') for k in CAND],
                        '훈련용 단변량 ROC-AUC': auc.reindex(CAND).values, '근거': [source_of(k) for k in CAND]}, index=CAND)
    st.markdown(f'**선택한 변수 {len(feats)}개** (추천 15개 중 {sum(k in F.FEAT for k in feats)}개 포함)')
    st.dataframe(tab.loc[feats].style.format({'훈련용 단변량 ROC-AUC': '{:,.2f}'}), height=420)
    out = [k for k in F.FEAT if k not in feats]
    if out:
        st.warning('추천 15개 중 뺀 변수: ' + ', '.join(out))
    with st.expander('📚 추천 15개를 고른 과정과 뺀 변수의 이유'):
        st.markdown('1. **1차 선정 15개**: 한국은행 「기업경영분석」 지표 14개 + SEC 재고자산회전율 1개 — 사장님에게 익숙한 국내 표준 체계.\n'
                    '2. **자료 조사**: Altman(1968) Z-score에서 이익잉여금/총자산·EBIT/총자산·시가총액/총부채, Beaver(1966)의 현금흐름/총부채(EBITDA/총부채로 근사), '
                    '한국은행 원문의 당좌비율·매출채권회전율을 더했어요.\n'
                    '3. **데이터 점검**: 자본잠식 기업에서 계산이 안 되거나(부채비율·유동부채비율·ROE) 결측이 많고 구분력이 약한 지표 6개를 뺐어요.\n'
                    '4. 수업에서 비즈니스 관점의 변수 수로 안내받은 **15개**로 맞췄어요. 지표 하나만으로 구분하는 힘은 위 표의 단변량 ROC-AUC로 바로 확인할 수 있어요.')
        st.dataframe(pd.DataFrame({'뺀 이유': F.DROPPED}), height=250)


def step_split(base, token):
    st.markdown('#### ④ 데이터 분할')
    st.radio('분할 방식', [SPLIT_TIME, SPLIT_RANDOM], key='b_split', horizontal=True)
    if st.session_state['b_split'] == SPLIT_TIME:
        a, b = st.columns(2)
        a.slider('훈련용 마지막 연도', 2001, 2015, key='b_train_end')
        if st.session_state['b_valid_end'] <= st.session_state['b_train_end']:
            st.session_state['b_valid_end'] = st.session_state['b_train_end'] + 1
        b.slider('판별용 마지막 연도 (그 뒤는 최종 검증용)', st.session_state['b_train_end'] + 1, 2017, key='b_valid_end')
        cum = base['year'].value_counts().sort_index().cumsum() / len(base)
        near = lambda q: int((cum - q).abs().idxmin())
        p = st.columns(3)
        for col, (lab, a1, a2) in zip(p, [('6:2:2 (추천)', .6, .8), ('7:1.5:1.5', .7, .85), ('5:2.5:2.5', .5, .75)]):
            col.button(f'비율 {lab} → {near(a1)} / {near(a2)}년', key=f'btn_ratio_{lab}',
                       on_click=lambda x=near(a1), z=near(a2): st.session_state.update(b_train_end=x, b_valid_end=max(z, x + 1)))
    else:
        a, b = st.columns(2)
        a.radio('훈련용 : 판별용 : 최종 검증용', ['6:2:2', '7:1.5:1.5', '8:1:1'], key='b_ratio', horizontal=True)
        b.number_input('random seed', 0, 9999, key='b_seed')
        st.warning('무작위 분할은 같은 기업의 앞뒤 연도가 훈련용과 평가용에 섞여 성능이 실제보다 좋게 나올 수 있어요. 비교용으로만 쓰세요.')
    rec_button('추천 분할로 (1999–2009 / 2010–2013 / 2014–2018)', ['b_split', 'b_train_end', 'b_valid_end'], 'btn_rec_split')
    part = split(base, token, settings())
    t = pd.DataFrame({'구간': part, 'target': base['target'], 'year': base['year']})
    g = t.groupby('구간').agg(연도=('year', lambda v: f'{v.min()}–{v.max()}'), 행수=('target', 'size'), 부도직전=('target', 'sum')).reindex(PARTS)
    g['비율(%)'] = g['행수'] / len(t) * 100
    g['부도율(%)'] = g['부도직전'] / g['행수'] * 100
    c = st.columns(3)
    for col, p in zip(c, PARTS):
        col.metric(p, f'{int(g.loc[p, "행수"]):,}행', f'부도 직전 {int(g.loc[p, "부도직전"])}곳 · {g.loc[p, "부도율(%)"]:.2f}%', delta_color='off')
    yc = t.groupby(['year', '구간']).size().reset_index(name='행 수')
    fig = px.bar(yc, x='year', y='행 수', color='구간', category_orders={'구간': PARTS},
                 color_discrete_map={'훈련용': '#3568D4', '판별용': '#EAB308', '최종 검증용': '#16A34A'})
    fig.update_layout(height=320, legend_title=None)
    chart(fig)
    st.dataframe(g.style.format({'행수': '{:,.0f}', '부도직전': '{:,.0f}', '비율(%)': '{:,.2f}', '부도율(%)': '{:,.2f}'}))
    why('- **왜 시간순인가**: 실제로는 과거 재무제표로 배운 모델을 미래 거래처에 써요. 그래서 과거(훈련용)로 배우고, 그다음 시기(판별용)로 모델·기준값을 고르고, '
        '가장 최근 시기(최종 검증용)로 마지막에 한 번만 평가해요. 교차검증처럼 섞으면 미래 정보가 학습에 들어가요.\n'
        '- **왜 2009·2013인가**: 6:2:2를 목표로 하되 한 연도가 쪼개지지 않게, 누적 행 비율이 60%·80%에 가장 가까운 해(2009년 62%, 2013년 79.90%)에서 나눴어요(01_데이터탐색 파일 4-0).\n'
        '- **역할**: 훈련용 = 학습·전처리 기준 / 판별용 = 하이퍼파라미터·불균형 대응·모델·신호등 기준값 선택 / 최종 검증용 = 모든 선택을 고정한 뒤 한 번.')


def model_box(name):
    k = SHORT[name]
    with st.expander(f'{"⭐ " if name == RF else ""}{name}', expanded=name == RF):
        st.checkbox('이 모델 학습하기', key=f'b_use_{k}')
        c = st.columns(4)
        if name == LR:
            c[0].select_slider('C (작을수록 규제 강함)', [0.001, 0.01, 0.1, 1.0, 10.0], key='b_lr_C')
        elif name == DT:
            c[0].slider('최대 깊이', 2, 12, key='b_dt_depth')
            c[1].slider('잎당 최소 표본', 5, 200, step=5, key='b_dt_leaf')
        elif name == RF:
            c[0].select_slider('나무 수', [50, 100, 200, 300, 500], key='b_rf_n')
            c[1].slider('최대 깊이', 2, 16, key='b_rf_depth')
            c[2].slider('잎당 최소 표본', 1, 100, key='b_rf_leaf')
        else:
            c[0].select_slider('은닉층 노드 수', [4, 8, 16, 32, 64], key='b_nn_h')
            c[1].select_slider('alpha (L2 규제)', [0.0001, 0.001, 0.01, 0.1, 1.0], key='b_nn_a')
            c[2].slider('부도 행 복제 배수', 2, 50, key='b_nn_ratio', disabled=st.session_state['b_nn_imb'] != '부도 행 복제')
        c[3].selectbox('불균형 대응 (훈련용에만)', IMB_OPTS[name], key=f'b_{k}_imb')
        st.caption('💡 추천 근거 — ' + WHY_MODEL[name])


def step_train(base, token):
    st.markdown('#### ⑧ 모델 학습')
    st.caption('추천 설정 그대로 학습하면 우리 최종 모델과 같은 결과가 나와요. 값을 바꿔 학습하면 ⑨ 성과 비교·과적합과 ⑪ 최종 검증 성과에서 추천 설정과 비교할 수 있어요.')
    s = settings()
    keys = [k for k in REC if k[2:4] in ('lr', 'dt', 'rf', 'nn') or k.startswith('b_use_')]
    a, b = st.columns([1, 1])
    a.button('⭐ 모든 모델을 추천 설정으로', key='btn_rec_models', on_click=recommend, args=(keys,))
    for name in MODELS:
        model_box(name)
    st.info('불균형 대응(가중치·언더샘플링·복제)은 **훈련용에만** 적용하고, 판별용·최종 검증용은 실제 부도 비율(약 1%) 그대로 평가해요. '
            '드문 부도는 결국 **비용 기준 컷오프**(판별용에서 이익이 가장 큰 노랑·빨강 기준)로 다뤄요.')
    s = settings()
    if not any(s[f'b_use_{SHORT[n]}'] for n in MODELS):
        st.error('학습할 모델을 하나 이상 고르세요.')
        return
    if not s['b_feats']:
        st.error('⑥ 변수 선정에서 변수를 하나 이상 고르세요.')
        return
    if b.button('🚀 모델 학습', type='primary', key='btn_train', use_container_width=True):
        with st.spinner('훈련용으로 학습하고 판별용·최종 검증용 점수를 계산하는 중이에요 (30초~1분)'):
            st.session_state['b_result'] = train(base, token, s)
            st.session_state.pop('b_pick', None)
    R = st.session_state.get('b_result')
    if R:
        same = R['settings'] == s and R['token'] == token
        (st.success if same else st.warning)(
            f'학습 완료 · 훈련용 {R["n_train"]:,}행 · 변수 {len(R["feats"])}개 · ' +
            ' / '.join(f'{n.split("(")[0].strip()} {t:.1f}초' for n, t in R['sec'].items()) +
            ('' if same else ' — 학습 뒤에 설정이 바뀌었어요. 바뀐 설정을 쓰려면 다시 학습하세요.'))


def step_results(cost, ref):
    st.markdown('#### ⑨ 성과 비교·과적합 — 내가 학습한 모델')
    R = st.session_state.get('b_result')
    if not R or not R['models']:
        need_train()
        return
    a, b = st.columns(2)
    part = a.radio('평가 구간', PARTS[1:] + PARTS[:1], key='b_res_part', horizontal=True,
                   help='모델 선택은 판별용으로 해요. 최종 검증용은 선택을 끝낸 뒤 마지막에 한 번 보는 성적표예요.')
    crit = b.radio('경보 기준', ['비용 기준 신호등 (추천)', '컷오프 0.50 고정'], key='b_res_crit', horizontal=True)
    y = R['y'][part]
    rows = {}
    for n, sc in R['scores'].items():
        ty, tr = thresholds(R['stamp'], n, tuple(cost.items()), sc['판별용'], R['y']['판별용'])
        if crit.startswith('컷오프'):
            ty = tr = 0.5
        rows[n] = metrics(y, sc[part], ty, tr, cost)
    rs, ry = ref[part]
    same_split = len(ry) == len(y) and (ry == y).all()      # 우리와 같은 분할일 때만 저장본과 나란히 비교
    if same_split:
        ty, tr = ref['cut']
        if crit.startswith('컷오프'):
            ty = tr = 0.5
        rows['⭐ 우리 최종 모델 (랜덤포레스트, 저장본)'] = metrics(ry, rs, ty, tr, cost)
    T = pd.DataFrame(rows).T
    best = best_model(R, cost)
    st.caption(f'{part} {len(y):,}건 · 실제 부도 직전 {int(y.sum())}곳 · 경보 = 🟡 노랑 이상. 판별용 이익 1위: **{best}**')
    show = ['정확도', '정밀도', '재현율', 'F1', 'ROC-AUC', 'PR-AUC', '전부 거래 대비 이익(만 원)', '경보 기준(%)']
    st.dataframe(T[show].style.format('{:,.2f}').format('{:+,.0f}', subset=['전부 거래 대비 이익(만 원)'])
                 .highlight_max(subset=['ROC-AUC', '재현율', 'F1', '전부 거래 대비 이익(만 원)'], color='#DCFCE7'))
    st.download_button('📥 성능 비교표 CSV', T.to_csv().encode('utf-8-sig'), f'내모델_성능비교_{part}.csv', 'text/csv', key='btn_res_csv')
    st.caption('⭐ 행은 저장된 우리 최종 모델이에요. 추천 설정으로 학습하면 내 랜덤포레스트 행과 같은 숫자가 나와요.' if same_split else
               '분할을 바꿔 평가 대상이 달라져서 저장된 우리 모델(⭐)과는 같은 표에 놓지 않았어요. 추천 분할로 학습하면 나란히 비교돼요.')
    t1, t2, t3, t4, t5 = st.tabs(['성능 막대그래프', 'ROC 곡선', '혼동행렬', '변수 중요도', '과적합 확인'])
    with t5:
        fit = pd.DataFrame({n: {'훈련용 ROC-AUC': roc_auc_score(R['y']['훈련용'], sc['훈련용']),
                                '판별용 ROC-AUC': roc_auc_score(R['y']['판별용'], sc['판별용'])} for n, sc in R['scores'].items()}).T
        fit['차이 (훈련용 − 판별용)'] = fit['훈련용 ROC-AUC'] - fit['판별용 ROC-AUC']
        st.dataframe(fit.style.format('{:,.2f}'))
        st.caption('차이가 0.05보다 크면 훈련용에만 맞춘(과적합) 신호로 봐요. 깊이·잎 크기를 바꿔 학습하면서 이 차이를 비교해 보세요.')
    with t1:
        st.session_state.setdefault('b_res_ms', ['정밀도', '재현율', 'F1', 'ROC-AUC'])
        ms = st.multiselect('지표', show[:6], key='b_res_ms')
        long = T[ms].reset_index(names='모델').melt('모델', var_name='지표', value_name='값')
        fig = px.bar(long, x='지표', y='값', color='모델', barmode='group', text_auto='.2f')
        fig.update_layout(height=420, yaxis_range=[0, 1.1], legend=dict(orientation='h', y=-.2))
        chart(fig)
    with t2:
        fig = go.Figure()
        for n, sc in list(R['scores'].items()) + ([('⭐ 우리 최종 모델', {part: rs})] if same_split else []):
            fpr, tpr, _ = roc_curve(y, sc[part])
            fig.add_scatter(x=fpr, y=tpr, mode='lines', name=f'{n} · AUC {roc_auc_score(y, sc[part]):.2f}')
        fig.add_scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), showlegend=False)
        fig.update_layout(height=460, xaxis_title='거짓 경보율 (정상인데 경보)', yaxis_title='재현율 (부도를 잡은 비율)', legend=dict(orientation='h', y=-.2))
        chart(fig)
        st.caption('ROC 곡선은 기준값과 상관없이 점수 순위만 봐요. 그래서 비용 가정을 바꿔도 그대로예요.')
    with t3:
        cols = st.columns(2)
        for i, n in enumerate(T.index):
            r = T.loc[n]
            cm = np.array([[r['TN'], r['FP']], [r['FN'], r['TP']]], dtype=int)
            fig = go.Figure(go.Heatmap(z=cm, x=['거래 (경보 없음)', '경보 (🟡 이상)'], y=['실제 정상', '실제 부도 직전'], texttemplate='%{z:,d}건',
                                       colorscale='Blues', showscale=False))
            fig.update_layout(title=n, height=300, yaxis_autorange='reversed', margin=dict(t=50, b=10))
            chart(fig, pane=cols[i % 2], key=f'b_cm_{n}')
    with t4:
        if st.session_state.get('b_imp_model') not in R['models']:
            st.session_state['b_imp_model'] = best
        n = st.selectbox('모델', list(R['models']), key='b_imp_model')
        est = R['models'][n][-1]
        if hasattr(est, 'feature_importances_'):
            v = pd.Series(est.feature_importances_ * 100, index=R['feats']).sort_values()
            title, note = '변수 중요도 (%) — 분할에 기여한 비중', '높을수록 그 변수로 많이 나눴다는 뜻이에요. 위험 방향은 알려 주지 않아요.'
        elif hasattr(est, 'coef_'):
            v = pd.Series(est.coef_[0], index=R['feats']).sort_values()
            title, note = '표준화 계수 — 1 표준편차 증가 시 부도 로그오즈 변화', '양수(오른쪽)는 값이 클수록 위험, 음수는 값이 클수록 안전해요.'
        else:
            v, title, note = None, '', '신경망은 내부 가중치로 변수별 영향을 바로 읽기 어려워요. 로지스틱 회귀 계수나 나무 모델 중요도를 함께 보세요.'
        if v is not None:
            fig = go.Figure(go.Bar(x=v.values, y=v.index, orientation='h', marker_color=np.where(v.values >= 0, '#3568D4', '#DC2626'),
                                   texttemplate='%{x:.2f}', textposition='outside'))
            fig.update_layout(title=title, height=max(360, 28 * len(v)))
            chart(fig)
        st.caption(note)
    st.divider()
    if st.session_state.get('b_pick') not in R['models']:
        st.session_state['b_pick'] = best
    st.selectbox('⑭ 신호등 결과에서 함께 볼 내 모델', list(R['models']), key='b_pick',
                 help='기본은 판별용 이익이 가장 큰 모델이에요(우리 방법과 같은 선택 기준).')
    st.success('⑭ 신호등 결과에서 추천 모델과 이 모델의 판정을 나란히 보고, 이 모델 기준 전략·보고서도 내려받을 수 있어요.')


def step_policy(base, token, cost):
    st.markdown('#### ⑩ 비용·컷오프 — 내가 학습한 모델의 비대칭 비용과 컷오프')
    R = st.session_state.get('b_result')
    if not R or not R['models']:
        need_train()
        return
    M = active(cost)
    st.caption(f'진단 모델: **{M["name"]}** (⑨ 성과 비교·과적합에서 바꿀 수 있어요) · 기준값은 판별용에서 사이드바 비용으로 총이익이 가장 큰 곳을 찾아요.')
    c = st.columns(3)
    c[0].metric('🟡 노랑 기준 (경보 시작)', f'{M["ty"] * 100:,.2f}%')
    c[1].metric('🔴 빨강 기준 (거래 보류)', f'{M["tr"] * 100:,.2f}%')
    c[2].metric('외상 1건 기준', f'{cost["amount"]:,}만 원', f'마진 {cost["margin"]:.0%} · 손실률 {cost["loss_rate"]:.0%}', delta_color='off')
    if R['token'] != token:
        st.warning('학습한 뒤 데이터가 바뀌었어요. ⑧ 모델 학습에서 다시 학습하세요.')
        return
    part = split(base, token, R['settings'])                 # 학습할 때의 분할 그대로
    te = part == '최종 검증용'
    y = R['y']['최종 검증용']; s = R['scores'][M['name']]['최종 검증용']
    quick = base.loc[te, '당좌비율'].values

    def row(name, dec):
        return {'정책': name, '총이익(만 원)': F.total_profit(dec, y, **cost), '경보(🟡+🔴) 건수': int((dec != 'green').sum()),
                '놓친 부도(건)': int(((dec == 'green') & (y == 1)).sum()), '거절한 정상(건)': int(((dec == 'red') & (y == 0)).sum())}
    T = pd.DataFrame([row('전부 거래', np.repeat('green', len(y))), row('전부 보류', np.repeat('red', len(y))),
                      row('규칙: 당좌비율 < 100%면 보류', np.where(quick < 100, 'red', 'green')),
                      row(f'내 모델 신호등 ({M["name"]})', F.decide(s, M['ty'], M['tr']))]).set_index('정책')
    T['전부 거래 대비(만 원)'] = T['총이익(만 원)'] - T.loc['전부 거래', '총이익(만 원)']
    st.markdown(f'**최종 검증용 {len(y):,}건에 적용했다면** (실제 부도 직전 {int(y.sum())}건)')
    st.dataframe(T.style.format('{:,.0f}'))
    st.markdown('**컷오프별 총이익 — 판별용 (거래/보류 2단계)**')
    grid = np.unique(np.r_[np.quantile(M['va_s'], np.linspace(0, .999, 120)), .5])
    allg = F.total_profit(np.repeat('green', len(M['va_y'])), M['va_y'], **cost)
    prof = [F.total_profit(np.where(M['va_s'] >= g, 'red', 'green'), M['va_y'], **cost) - allg for g in grid]
    fig = go.Figure(go.Scatter(x=grid * 100, y=prof, mode='lines', line=dict(color='#3568D4')))
    fig.add_vline(x=M['tr'] * 100, line_dash='dash', line_color='#DC2626', annotation_text=f'빨강 {M["tr"] * 100:.2f}%')
    if 'ty' in M:
        fig.add_vline(x=M['ty'] * 100, line_dash='dash', line_color='#EAB308', annotation_text=f'노랑 {M["ty"] * 100:.2f}%', annotation_position='top left')
    # 로그 축은 점수 0이 있어 범위가 깨지므로 선형 축으로, 이익이 큰 낮은 구간을 보여 준다 (0.50=50%는 범위 밖이라 글로 설명)
    fig.update_layout(height=380, xaxis_title='컷오프 (위험점수, %)', yaxis_title='전부 거래 대비 총이익(만 원)',
                      xaxis_range=[0, max(15, M['tr'] * 300)])
    chart(fig)
    st.caption('놓친 부도 1건의 손실이 잘못 막은 정상 1건의 기회손실보다 훨씬 커서, 이익이 가장 큰 컷오프는 0.50(50%)보다 훨씬 낮아요(그래프 오른쪽 밖). 사이드바 비용을 바꾸면 기준값이 다시 계산돼요.')


def final_compare(cost, ref):
    """⑪ 최종 검증용: 내가 학습한 모델과 저장된 우리 최종 모델을 같은 기준(판별용에서 찾은 비용 기준)으로 비교."""
    R = st.session_state.get('b_result')
    st.markdown('#### ⑪ 최종 검증 성과 — 내 모델 vs 우리 최종 모델')
    rs, ry = ref['최종 검증용']
    ty, tr = ref['cut']
    rows = {'⭐ 우리 최종 모델 (랜덤포레스트)': metrics(ry, rs, ty, tr, cost)}
    same = False
    if R and R['models']:
        y = R['y']['최종 검증용']
        same = len(y) == len(ry) and (y == ry).all()
        for n, sc in R['scores'].items():
            t1, t2 = thresholds(R['stamp'], n, tuple(cost.items()), sc['판별용'], R['y']['판별용'])
            rows[f'🛠️ 내 {n}'] = metrics(y, sc['최종 검증용'], t1, t2, cost)
    T = pd.DataFrame(rows).T
    show = ['정확도', '정밀도', '재현율', 'F1', 'ROC-AUC', '전부 거래 대비 이익(만 원)', '경보 기준(%)', 'TP', 'FN', 'FP']
    st.dataframe(T[show].rename(columns={'전부 거래 대비 이익(만 원)': '전부 거래 대비 모의 추가 이익(만 원)', 'TP': '잡은 부도', 'FN': '놓친 부도', 'FP': '잘못 경보한 정상'})
                 .style.format('{:,.2f}').format('{:+,.0f}', subset=['전부 거래 대비 모의 추가 이익(만 원)'])
                 .format('{:,.0f}', subset=['잡은 부도', '놓친 부도', '잘못 경보한 정상']))
    if not R or not R['models']:
        st.caption('⑧ 모델 학습에서 직접 학습하면 내 모델이 이 표에 함께 나와요. 지금은 우리 최종 모델만 보여요.')
    elif not same:
        st.caption('내 모델은 분할을 바꿔 최종 검증용 구간이 달라요. 숫자는 각자의 최종 검증용 기준이에요.')
    from sklearn.metrics import roc_curve
    fig = go.Figure()
    curves = [(T.index[0], ry, rs)] + ([(f'🛠️ 내 {n}', R['y']['최종 검증용'], sc['최종 검증용']) for n, sc in R['scores'].items()] if R and R['models'] else [])
    for i, (n, y_, s_) in enumerate(curves):
        fpr, tpr, _ = roc_curve(y_, s_)
        fig.add_scatter(x=fpr, y=tpr, mode='lines', name=f'{n} · AUC {T.loc[n, "ROC-AUC"]:.2f}',
                        line=dict(width=4 if i == 0 else 2, dash=None if i == 0 else 'dot'))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode='lines', name='무작위 (AUC 0.50)', line=dict(color='gray', dash='dash', width=1))
    fig.update_layout(title='최종 검증용 ROC 곡선 — 위·왼쪽으로 붙을수록 부도와 정상을 잘 구분', xaxis_title='잘못 경보한 정상 비율 (1 − 특이도)',
                      yaxis_title='잡은 부도 비율 (재현율)', height=430, legend=dict(orientation='h', y=-0.25))
    chart(fig, key='final_roc')
    cols = st.columns(min(len(T), 3))
    for i, n in enumerate([T.index[0]] + ([T['전부 거래 대비 이익(만 원)'].iloc[1:].idxmax()] if len(T) > 1 else [])):
        r = T.loc[n]
        cm = np.array([[r['TN'], r['FP']], [r['FN'], r['TP']]], dtype=int)
        fig = go.Figure(go.Heatmap(z=cm, x=['거래 (경보 없음)', '경보 (🟡 이상)'], y=['실제 정상', '실제 부도 직전'], texttemplate='%{z:,d}건',
                                   colorscale='Blues', showscale=False))
        fig.update_layout(title=n + (' (내 모델 중 이익 1위)' if i else ''), height=290, yaxis_autorange='reversed', margin=dict(t=50, b=10))
        chart(fig, pane=cols[i], key=f'final_cm_{i}')
    st.divider()
