"""거래처 부도 조기경보 — 노트북과 앱이 함께 쓰는 전처리·비용 계산 함수.

노트북(02_모델링)과 앱(app.py)이 같은 함수를 써야 보고서 숫자와 앱 화면 숫자가 일치한다.
"""
import re

import numpy as np
import pandas as pd

# ---------------- 숫자 표기 규칙 (노트북·앱 공통) ----------------
def fmt(x):
    """소수점 둘째 자리까지 표기하고, 정수가 되면 .00을 뺀다. 예: 0.913 -> '0.91', 62.0 -> '62', 48789 -> '48,789'."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return '-'
    s = f'{v:,.2f}'
    s = s[:-3] if s.endswith('.00') else s
    return '0' if s == '-0' else s


def use_fmt():
    """pandas 표 출력(일반 표·Styler)에 같은 규칙을 기본값으로 건다."""
    pd.set_option('display.float_format', fmt)
    pd.set_option('styler.format.formatter', fmt)


# ---------------- 데이터 분할 (시간순) ----------------
# 6:2:2를 목표로 하되, 한 연도가 중간에 잘리지 않도록 연도 단위로 맞췄다.
# 연도별 누적 행 비율이 60%·80%에 가장 가까운 해 = 2009년(62%)·2013년(79.90%) -> 실제 약 62 : 18 : 20 (01_데이터탐색 파일 4-0)
TRAIN_END, VALID_END = 2009, 2013
PART = {'훈련용': (1999, TRAIN_END), '판별용': (TRAIN_END + 1, VALID_END), '최종 검증용': (VALID_END + 1, 2018)}


def split_part(year):
    """회계연도 -> '훈련용' / '판별용' / '최종 검증용'."""
    return np.select([year <= TRAIN_END, year <= VALID_END], ['훈련용', '판별용'], '최종 검증용')

# X1~X18 -> 논문 정의 이름 (01_데이터탐색 2-3에서 회계 항등식으로 순서 검증)
NAMES = {
    'X1': '유동자산', 'X2': '매출원가', 'X3': '감가상각비', 'X4': 'EBITDA', 'X5': '재고자산',
    'X6': '순이익', 'X7': '매출채권', 'X8': '시가총액', 'X9': '순매출', 'X10': '총자산',
    'X11': '장기부채', 'X12': 'EBIT', 'X13': '매출총이익', 'X14': '유동부채', 'X15': '이익잉여금',
    'X16': '총수익', 'X17': '총부채', 'X18': '총영업비용'}

# ---------------- 1. 모델 입력 변수 15개 (공식 재무지표) ----------------
# 왜 이 15개인가: 사장님이 아는 '공식' 재무건전성 지표로 설명하기 위해, 한국은행 「2024년 기업경영분석」의
# 지표 14개(괄호 안 번호 = 한국은행 지표 번호)와 미국 SEC 'Beginners' Guide to Financial Statements'의
# 재고자산회전율 1개를 골랐다. 모두 Kaggle 파일의 X열로 직접 계산된다. E(자기자본) = 총자산 - 총부채.
FEATURES = {
    # 안정성 — 단기 지급 여력과 부채 부담
    '유동비율': '(702) 유동자산 ÷ 유동부채 × 100 — 곧 갚을 빚을 1년 안에 현금화할 자산이 얼마나 덮나',
    '순운전자본 대 총자본': '(713) (유동자산 − 유동부채) ÷ 총자산 × 100 — 단기 빚을 갚고 남는 여유자금의 비중',
    '자기자본비율': '(701) 자기자본 ÷ 총자산 × 100 — 음수면 빚이 자산보다 많은 자본잠식',
    '부채비율': '(707) 총부채 ÷ 자기자본 × 100 — 자기 돈 대비 빚 (자기자본이 0 이하면 계산 불능)',
    '유동부채비율': '(708) 유동부채 ÷ 자기자본 × 100 — 자기 돈 대비 1년 안에 갚을 빚',
    '비유동장기적합률': '(706) 비유동자산 ÷ (자기자본 + 비유동부채) × 100 — 100% 초과면 장기 투자를 단기 자금에 의존',
    # 수익성 — 손실을 흡수할 이익을 내는가
    '매출액순이익률': '(610) 순이익 ÷ 매출액 × 100 — 매출 100원에서 최종적으로 남는 이익',
    '총자산순이익률(ROA)': '(602) 순이익 ÷ 평균 총자산 × 100 — 자산으로 낸 이익',
    '자기자본순이익률(ROE)': '(606) 순이익 ÷ 평균 자기자본 × 100 — 자기 돈으로 낸 이익',
    # 활동성 — 자산과 재고가 얼마나 빨리 도나
    '총자산회전율': '(801) 매출액 ÷ 평균 총자산 (회) — 자산으로 매출을 얼마나 일으키나',
    '재고자산회전율': '(SEC) 매출원가 ÷ 평균 재고자산 (회) — 재고가 얼마나 빨리 팔리나',
    # 성장성 — 전년 대비 변화
    '매출액증가율': '(506) 당기 매출액 ÷ 전기 매출액 × 100 − 100 — 사업이 커지나 줄어드나',
    '총자산증가율': '(501) 당기말 총자산 ÷ 전기말 총자산 × 100 − 100',
    '유동자산증가율': '(503) 당기말 유동자산 ÷ 전기말 유동자산 × 100 − 100',
    '재고자산증가율': '(504) 당기말 재고자산 ÷ 전기말 재고자산 × 100 − 100 — 매출보다 빨리 늘면 재고가 쌓이는 신호',
}
# 재고자산회전율의 두 정의: 한국은행(807)은 '매출액 ÷ 평균 재고', SEC는 '매출원가 ÷ 평균 재고'.
# 재고는 원가로 기록되므로 분자도 원가를 쓰는 SEC 정의를 택했다(1차 선정 기준).

# 자료 조사로 추가한 후보: 한국은행 원문에서 다시 찾은 지표 2개 + 부도 예측 연구(Altman, Beaver)의 비율 4개
ALT_FEATURES = {
    '당좌비율': '(703) (유동자산 − 재고자산) ÷ 유동부채 × 100 — 재고를 빼고도 갚을 수 있나 '
               '(원 산식은 당좌자산이지만 파일에 선급비용 등이 없어 재고만 뺀 근사치)',
    '매출채권회전율': '(809) 매출액 ÷ 평균 매출채권 (회) — 거래처에서 외상값을 얼마나 빨리 받나',
    # 부도 예측 모형의 비율 (Altman 1968 Z-score, Beaver 1966)
    '이익잉여금/총자산': '(Altman X2) 이익잉여금 ÷ 총자산 × 100 — 과거에 쌓아 둔 이익, 누적 적자면 음수',
    'EBIT/총자산': '(Altman X3) EBIT ÷ 총자산 × 100 — 이자·세금 전 본업 이익 창출력',
    '시가총액/총부채': '(Altman X4) 시가총액 ÷ 총부채 × 100 — 시장이 보는 기업가치 대비 빚 (상장사만 있음)',
    'EBITDA/총부채': '(Beaver 현금흐름÷총부채 근사) EBITDA ÷ 총부채 × 100 — 번 돈으로 빚을 얼마나 감당하나',
}
DESC = {**FEATURES, **ALT_FEATURES}         # 지표 이름 -> 산식·의미 (앱·노트북 표시용)

# ---------------- 2. 비교한 지표 묶음과 최종 선택 ----------------
# 작업 흐름: 1차 선정(한국은행 기업경영분석 체계 14개 + SEC 1개)
#   -> 자료 조사(Altman, Beaver, 한국은행 원문)와 데이터 점검(자본잠식 기업에서 계산 불능, 중복 정보, 결측)
#   -> 6개를 교체·추가 -> 최종 15개 = 한국은행 지표 11개 + Altman Z-score 비율 3개 + Beaver 비율 1개.
FEATURE_SETS = {
    '최종 15개 (한국은행 11 + Altman 3 + Beaver 1)': [
        '유동비율', '당좌비율', '자기자본비율', '순운전자본 대 총자본', '비유동장기적합률',      # 안정성
        '이익잉여금/총자산', '시가총액/총부채',
        '매출액순이익률', '총자산순이익률(ROA)', 'EBIT/총자산', 'EBITDA/총부채',                # 수익성
        '총자산회전율', '매출채권회전율',                                                   # 활동성
        '매출액증가율', '총자산증가율'],                                                    # 성장성
    '1차 선정 15개 (한국은행 14 + SEC 1)': list(FEATURES),
}
SELECTED = '최종 15개 (한국은행 11 + Altman 3 + Beaver 1)'
FEAT = FEATURE_SETS[SELECTED]                # 모델 입력 변수
# 1차 선정 15개에서 뺀 지표와 이유 (01_데이터탐색 파일 5장 변수 선정 근거, 수치 확인은 02_모델링 파일 1-3)
DROPPED = {'부채비율': '자기자본이 0 이하면 계산 불능 — 부도 직전 기업의 약 40%가 빔(훈련용 38.48%, 전체 41.71%). 자기자본비율과 순위상관 1 (앱에서는 참고 지표로 표시)',
           '유동부채비율': '부채비율과 같은 이유로 자본잠식 기업에서 빔',
           '자기자본순이익률(ROE)': '평균 자기자본이 음수면 계산 불능, ROA와 순위상관 0.96',
           '재고자산회전율': '재고 없는 기업 등으로 결측 약 35%, 단독 구분력 약함',
           '유동자산증가율': '단독 구분력이 다른 성장성 지표보다 약함',
           '재고자산증가율': '재고 없는 기업에서 빔, 단독 구분력 약함'}
# 자료 조사로 넣은 지표와 이유
ADDED = {'당좌비율': '한국은행 703. 재고가 안 팔려도 단기 빚을 갚을 수 있는지 봄 — 유동비율보다 엄격한 단기 지급 여력',
         '매출채권회전율': '한국은행 809. 거래처에게서 외상값을 얼마나 빨리 받는지 — 외상 거래 판단에 직접 필요',
         '이익잉여금/총자산': 'Altman(1968) Z-score X2. 쌓아 둔 이익(누적 결손이면 음수)으로 손실을 버틸 힘',
         'EBIT/총자산': 'Altman(1968) Z-score X3. 이자·세금 전 본업 수익력',
         '시가총액/총부채': 'Altman(1968) Z-score X4. 시장이 보는 기업가치 대비 빚 (상장사만 계산 가능)',
         'EBITDA/총부채': 'Beaver(1966) 현금흐름/총부채의 근사. 본업으로 번 돈으로 빚을 감당하는 힘 (현금흐름 항목이 파일에 없음)'}
# 외상 거래 전에 사장님이 확인해야 할 질문 -> 그 질문에 답하는 지표 (변수 선정의 출발점)
QUESTION_GROUPS = {
    '① 당장 갚을 현금이 있는가': ['유동비율', '당좌비율', '순운전자본 대 총자본'],
    '② 빚을 버틸 자본이 있는가': ['자기자본비율', '비유동장기적합률', '이익잉여금/총자산', '시가총액/총부채'],
    '③ 본업에서 돈을 버는가': ['매출액순이익률', '총자산순이익률(ROA)', 'EBIT/총자산', 'EBITDA/총부채'],
    '④ 외상값을 잘 회수하고 매출이 도는가': ['총자산회전율', '매출채권회전율'],
    '⑤ 회사가 커지는가 줄어드는가': ['매출액증가율', '총자산증가율'],
}
QUESTIONS = {
    '유동비율': '1년 안에 갚을 빚을 1년 안에 현금이 될 자산으로 덮을 수 있나 — 내 외상값도 여기서 나온다',
    '당좌비율': '재고가 안 팔려도 단기 빚을 갚을 수 있나',
    '순운전자본 대 총자본': '단기 빚을 다 갚고도 남는 여유자금이 회사 규모에 비해 있나',
    '자기자본비율': '자산 중 갚을 필요 없는 자기 돈이 얼마나 되나 — 음수면 빚이 자산보다 많은 자본잠식',
    '비유동장기적합률': '공장·설비 같은 장기 자산을 단기 빚으로 막고 있지는 않나',
    '이익잉여금/총자산': '과거에 벌어 쌓아 둔 이익으로 손실을 버틸 수 있나',
    '시가총액/총부채': '시장(투자자)이 보는 회사 가치가 빚보다 충분히 큰가 (상장사만 계산 가능)',
    '매출액순이익률': '팔아서 최종적으로 남기나',
    '총자산순이익률(ROA)': '가진 자산으로 이익을 내나',
    'EBIT/총자산': '이자·세금을 내기 전 본업 이익이 자산에 비해 충분한가',
    'EBITDA/총부채': '본업으로 버는 돈으로 빚을 얼마나 감당하나',
    '총자산회전율': '자산을 놀리지 않고 매출을 일으키나',
    '매출채권회전율': '이 회사는 자기 거래처에게서 외상값을 빨리 받나 — 늦으면 나에게 줄 돈도 늦어진다',
    '매출액증가율': '매출이 늘고 있나, 줄고 있나',
    '총자산증가율': '회사 규모가 커지고 있나, 줄고 있나',
}
RATIOS = list(FEATURES) + list(ALT_FEATURES)  # 윈저라이징 대상 (연속형 비율 전부)
FLAGS = {'자본잠식': '자기자본 < 0 (총부채가 총자산보다 큼)이면 1', '흑자여부': '순이익 > 0 이면 1'}

# 계산 불가 사유 — 한국은행도 '분모가 음수인 경우'는 계산 불능([*])으로 표기한다(기업경영분석 일러두기)
WHY_FIRST = '전년 자료 없음(첫 관측연도)'
WHY_GAP = '중간 연도 누락(직전 회계연도 없음)'
WHY_ZERO = '분모 0'
WHY_INV0 = '분모 0(재고 없음)'
WHY_NEG = '분모 음수'


def _calc(num, den, state=None, zero=WHY_ZERO):
    """비율 = num / den. 계산할 수 없으면 값은 NaN, 사유는 문자열로 돌려준다.
    state: 전년 자료가 필요한 지표일 때 'ok' / 'first' / 'gap' (같은 기업의 정확히 직전 회계연도 여부)"""
    why = pd.Series('', index=num.index, dtype=object)
    if state is not None:
        why[state.eq('gap')] = WHY_GAP
        why[why.eq('') & (state.eq('first') | den.isna() | num.isna())] = WHY_FIRST
    why[why.eq('') & den.eq(0)] = zero
    why[why.eq('') & den.lt(0)] = WHY_NEG
    return (num / den).where(why.eq('')), why


def make_ratios(df, prev=None, return_reason=False):
    """금액(한국어 이름) -> 공식 지표 15개 + 대안 2개 + 표시 변수.

    전년 값: prev(같은 열 이름의 전년 금액 DataFrame, 앱 직접 입력용)가 있으면 그것을 쓰고,
    없으면 df의 company_name·year로 '같은 기업의 정확히 직전 회계연도' 행을 찾는다.
    평균 = (전년 말 + 당년 말) / 2 (한국은행 손익관계비율·회전율 방식)."""
    cols = ['총자산', '총부채', '유동자산', '재고자산', '순매출', '매출채권']
    if prev is not None:
        P = prev.reindex(columns=cols).set_axis(df.index)
        state = pd.Series(np.where(P[cols].notna().any(axis=1), 'ok', 'first'), index=df.index)
    elif {'company_name', 'year'} <= set(df.columns):
        g = df.groupby('company_name'); gap = g['year'].diff()
        state = pd.Series(np.select([gap.isna(), gap.ne(1)], ['first', 'gap'], 'ok'), index=df.index)
        P = g[cols].shift(1).where(state.eq('ok'), axis=0)     # 직전 회계연도가 아니면 쓰지 않는다
    else:
        P = pd.DataFrame(np.nan, index=df.index, columns=cols); state = pd.Series('first', index=df.index)
    E = df['총자산'] - df['총부채']; Ep = P['총자산'] - P['총부채']
    avg = lambda cur, pr: (cur + pr) / 2
    out = {
        '유동비율': _calc(df['유동자산'] * 100, df['유동부채']),
        '순운전자본 대 총자본': _calc((df['유동자산'] - df['유동부채']) * 100, df['총자산']),
        '자기자본비율': _calc(E * 100, df['총자산']),
        '부채비율': _calc(df['총부채'] * 100, E),
        '유동부채비율': _calc(df['유동부채'] * 100, E),
        '비유동장기적합률': _calc((df['총자산'] - df['유동자산']) * 100, E + df['총부채'] - df['유동부채']),
        '매출액순이익률': _calc(df['순이익'] * 100, df['순매출']),
        '총자산순이익률(ROA)': _calc(df['순이익'] * 100, avg(df['총자산'], P['총자산']), state),
        '자기자본순이익률(ROE)': _calc(df['순이익'] * 100, avg(E, Ep), state),
        '총자산회전율': _calc(df['순매출'], avg(df['총자산'], P['총자산']), state),
        '재고자산회전율': _calc(df['매출원가'], avg(df['재고자산'], P['재고자산']), state, zero=WHY_INV0),
        '매출액증가율': _calc(df['순매출'] * 100, P['순매출'], state),
        '총자산증가율': _calc(df['총자산'] * 100, P['총자산'], state),
        '유동자산증가율': _calc(df['유동자산'] * 100, P['유동자산'], state),
        '재고자산증가율': _calc(df['재고자산'] * 100, P['재고자산'], state, zero=WHY_INV0),
        '당좌비율': _calc((df['유동자산'] - df['재고자산']) * 100, df['유동부채']),
        '매출채권회전율': _calc(df['순매출'], avg(df['매출채권'], P['매출채권']), state),
    }
    # 부도 예측 모형 비율: 해당 금액 열이 있을 때만 (앱 직접 입력에서는 없을 수 있음)
    for k, a, b in [('이익잉여금/총자산', '이익잉여금', '총자산'), ('EBIT/총자산', 'EBIT', '총자산'),
                    ('시가총액/총부채', '시가총액', '총부채'), ('EBITDA/총부채', 'EBITDA', '총부채')]:
        if a in df:
            out[k] = _calc(df[a] * 100, df[b])
    R = pd.DataFrame({k: v[0] for k, v in out.items()}, index=df.index)
    for k in ['매출액증가율', '총자산증가율', '유동자산증가율', '재고자산증가율']:
        R[k] = R[k] - 100                                  # 당기/전기 × 100 − 100
    R['자본잠식'] = (E < 0).astype(int)
    R['흑자여부'] = (df['순이익'] > 0).astype(int)
    if return_reason:
        return R, pd.DataFrame({k: v[1] for k, v in out.items()}, index=df.index)
    return R


# ---------------- (비교용) 이전 버전 15개 — 부도 예측 모형(Altman·Ohlson·Beaver) 기반 ----------------
# 공식 지표 15개로 바꾸기 전의 변수 묶음. 02_모델링 파일에서 '공식성 vs 예측력' 비교에만 쓴다.
FEATURES_PREV = ['유동비율', '당좌비율', '운전자본/총자산', '부채/총자산', 'EBITDA/총부채', '시가총액/총부채', 'ROA',
                 'EBIT/총자산', '순이익률', '이익잉여금/총자산', '총자산회전율', '매출채권회전율', '매출증감율',
                 '순이익증감율', '자본잠식']


def _ratio(a, b):
    b = b.where(b > 0)          # 분모 0·음수 -> 정의 불가 -> NaN
    return a / b


def make_ratios_prev(df):
    """이전 버전 15개 (기말 잔액 기준, 비교용)."""
    R = pd.DataFrame(index=df.index)
    R['유동비율'] = _ratio(df['유동자산'], df['유동부채'])
    R['당좌비율'] = _ratio(df['유동자산'] - df['재고자산'], df['유동부채'])
    R['운전자본/총자산'] = _ratio(df['유동자산'] - df['유동부채'], df['총자산'])
    R['부채/총자산'] = _ratio(df['총부채'], df['총자산'])
    R['EBITDA/총부채'] = _ratio(df['EBITDA'], df['총부채'])
    R['시가총액/총부채'] = _ratio(df['시가총액'], df['총부채'])
    R['ROA'] = _ratio(df['순이익'], df['총자산'])
    R['EBIT/총자산'] = _ratio(df['EBIT'], df['총자산'])
    R['순이익률'] = _ratio(df['순이익'], df['순매출'])
    R['이익잉여금/총자산'] = _ratio(df['이익잉여금'], df['총자산'])
    R['총자산회전율'] = _ratio(df['순매출'], df['총자산'])
    R['매출채권회전율'] = _ratio(df['순매출'], df['매출채권'])
    R['자본잠식'] = (df['총부채'] > df['총자산']).astype(int)
    g = df.groupby('company_name')
    prev_ok = g['year'].diff().eq(1)
    for col, name in [('순매출', '매출증감율'), ('순이익', '순이익증감율')]:
        prev = g[col].shift(1)
        R[name] = ((df[col] - prev) / prev.abs().where(prev.abs() > 0)).where(prev_ok)
    cont = [c for c in FEATURES_PREV if c != '자본잠식']
    return R[FEATURES_PREV], cont


def winsor_limits(R):
    """상하위 1% 경계 — 반드시 학습 구간으로만 계산."""
    return R[[k for k in RATIOS if k in R]].quantile([0.01, 0.99])


def apply_winsor(R, lims):
    R = R.copy()
    c = [k for k in lims.columns if k in R]          # 직접 입력처럼 일부 비율이 없는 경우도 허용
    R[c] = R[c].clip(lower=lims.loc[0.01, c], upper=lims.loc[0.99, c], axis=1)
    return R


# ================ 비대칭 비용과 컷오프 결정 ================
# 핵심: 부도를 놓치면 외상값의 80%(-800만 원)를 잃고, 정상 거래처를 막으면 마진 10%(100만 원)만 잃는다.
#       두 실수의 비용이 8배 다르므로 컷오프를 0.5로 고정하지 않는다.
#       best_thresholds()가 판별용(2010~2013)에서 총이익이 가장 큰 노랑·빨강 기준점 두 개를 찾고,
#       decide()가 그 두 기준점으로 신호등을 나눈다. 앱은 사이드바 비용이 바뀔 때마다 같은 함수로 다시 찾는다.
# 모든 금액은 가정이며 앱에서 슬라이더로 바꾼다. 단위: 만 원.
DEFAULT_COST = dict(
    amount=1000,        # 외상 거래 1건 금액 (1,000만 원)
    loss_rate=0.80,     # 상대가 부도나면 못 받는 비율
    margin=0.10,        # 거래 1건에서 남는 이익률 (거절하면 놓치는 이익). 근거 범위 3%~23.6%(한국은행 2024 기업경영분석:
                        # 중소기업 매출액영업이익률 3.0% ~ 전산업 매출총이익률 23.6%) 안에서 정한 가정
    yellow_loss_cut=0.50,   # 노란불(선금·담보 요구) 시 부도 손실이 줄어드는 비율
    yellow_churn=0.30,      # 노란불 조건 때문에 거래를 포기하는 정상 거래처 비율
)


def payoff_table(amount, loss_rate, margin, yellow_loss_cut, yellow_churn, check_cost=0.0):
    """비용·이익 행렬: (신호등 결정, 실제 결과) -> 거래 1건의 이익(만 원).

    실제 결과 0 = 정상, 1 = 부도. 기본값이면
      🟢 거래: 정상 +100(마진)   / 부도 -800(놓친 부도: 외상값 80% 손실)
      🟡 조건부: 정상 +70(30% 이탈) / 부도 -400(선금·담보로 손실 절반)
      🔴 보류: 정상 0(마진 100 기회손실) / 부도 0(손실 800을 피함)
    check_cost: 🟡일 때 신용보고서 조회비(기본 0, 02_모델링 파일 6-3 민감도에서만 4.9만 원으로 넣어 본다)
    """
    gain = amount * margin
    loss = amount * loss_rate
    return {
        ('green', 0): gain,                       ('green', 1): -loss,
        ('yellow', 0): gain * (1 - yellow_churn) - check_cost, ('yellow', 1): -loss * (1 - yellow_loss_cut) - check_cost,
        ('red', 0): 0.0,                          ('red', 1): 0.0,
    }


def decide(score, t_yellow, t_red):
    """위험점수 -> 신호등. 점수 < 노랑 기준이면 🟢, 노랑 기준 ≤ 점수 < 빨강 기준이면 🟡, 점수 ≥ 빨강 기준이면 🔴.

    두 기준을 같게 주면 거래/보류 2단계(컷오프 하나)가 된다. 기준값은 0.5가 아니라 best_thresholds()가 고른 값을 쓴다.
    """
    return np.where(score >= t_red, 'red', np.where(score >= t_yellow, 'yellow', 'green'))


def total_profit(decision, y, **cost):
    """총이익 = 혼동행렬 각 칸의 건수 x 비용·이익 행렬의 금액을 모두 더한 값 (만 원). 정책 비교의 기준."""
    pt = payoff_table(**cost)
    # 둘 다 배열로 바꿔 위치로 맞춘다 (Series끼리 비교하면 인덱스가 달라 엉뚱하게 짝지어짐)
    d = np.asarray(decision); yy = np.asarray(y)
    return float(sum(pt[(a, b)] * ((d == a) & (yy == b)).sum() for a in ('green', 'yellow', 'red') for b in (0, 1)))


def best_thresholds(score, y, grid=None, allow_yellow=True, **cost):
    """컷오프 결정: 판별용 데이터에서 총이익이 가장 큰 (노랑, 빨강) 기준값 조합을 찾는다.

    후보 기준값(점수 분위수 200개 + 양 끝)의 모든 (노랑, 빨강) 쌍에 대해 total_profit과 같은 총이익을 계산해 최댓값을 고른다.
    allow_yellow=False면 노랑 = 빨강인 거래/보류 2단계 컷오프 하나만 찾는다.
    반환: (총이익, 노랑 기준, 빨강 기준)
    """
    score = np.asarray(score); y = np.asarray(y)
    if grid is None:
        # 후보 = 하위 0~50% 분위 50개 + 기존 50~99.9% 분위 150개 + (최댓값보다 큰 값).
        # 양 끝을 넣어 '전부 보류'(최솟값 = 모두 경보)와 '전부 거래'(최댓값 초과 = 아무도 경보 안 함)도
        # 후보로 비교한다. 그래야 모델 기준이 이 두 극단보다 나은지 탐색 안에서 확인된다.
        grid = np.unique(np.r_[np.quantile(score, np.linspace(0, 0.5, 50)),
                               np.quantile(score, np.linspace(0.5, 0.999, 150)), score.max() + 1e-9])
    pt = payoff_table(**cost)
    # 기준값별 '점수 < t' 인 정상/부도 수를 한 번에 센다 (이중 반복문 대신 누적 개수 -> 빠름)
    s0, s1 = np.sort(score[y == 0]), np.sort(score[y == 1])
    b0, b1 = np.searchsorted(s0, grid, 'left'), np.searchsorted(s1, grid, 'left')
    n0, n1 = len(s0), len(s1)
    ty_i, tr_i = np.meshgrid(np.arange(len(grid)), np.arange(len(grid)), indexing='ij')
    if not allow_yellow:
        ty_i = tr_i
    g0, g1 = b0[ty_i], b1[ty_i]                       # 초록 = 점수 < 노랑 기준
    y0, y1 = b0[tr_i] - g0, b1[tr_i] - g1             # 노랑 = 노랑 기준 <= 점수 < 빨강 기준
    r0, r1 = n0 - b0[tr_i], n1 - b1[tr_i]             # 빨강
    P = (pt[('green', 0)] * g0 + pt[('green', 1)] * g1 + pt[('yellow', 0)] * y0 + pt[('yellow', 1)] * y1
         + pt[('red', 0)] * r0 + pt[('red', 1)] * r1).astype(float)
    P[ty_i > tr_i] = -np.inf                          # 노랑 기준은 빨강 기준보다 클 수 없음
    i, j = np.unravel_index(np.argmax(P), P.shape)
    return P[i, j], grid[ty_i[i, j]], grid[tr_i[i, j]]   # (총이익, t_yellow, t_red)


def rowspan_table(header, groups):
    """첫 칸(질문)을 rowspan으로 한 번만 쓰는 HTML 표. groups = [(질문, [[지표, ...], ...]), ...]
    마크다운 표는 셀 병합이 안 돼서 노트북·앱·md 문서에 같은 HTML 표를 쓴다."""
    from html import escape
    b = 'style="border:1px solid rgba(128,128,128,.5);padding:4px 8px;text-align:left;vertical-align:middle"'   # 회색 반투명 테두리: 밝은·어두운 테마 모두 보임 (GitHub는 style을 지우고 자체 테두리를 씀)
    out = ['<table style="border-collapse:collapse">', '<thead><tr>' + ''.join(f'<th align="left" {b}>{escape(h)}</th>' for h in header) + '</tr></thead>', '<tbody>']
    for q, rows in groups:
        for i, r in enumerate(rows):
            first = f'<td rowspan="{len(rows)}" align="left" valign="middle" {b}>{escape(q)}</td>' if i == 0 else ''
            out.append('<tr>' + first + ''.join(f'<td align="left" {b}>{escape(str(c))}</td>' for c in r) + '</tr>')
    return '\n'.join(out + ['</tbody>', '</table>'])


if __name__ == '__main__':   # 간단한 자체 점검
    pt = payoff_table(**DEFAULT_COST)
    assert pt[('green', 0)] == 100 and pt[('green', 1)] == -800 and pt[('yellow', 1)] == -400
    s = np.array([0.1, 0.5, 0.9]); y = np.array([0, 0, 1])
    assert list(decide(s, 0.4, 0.8)) == ['green', 'yellow', 'red']
    assert total_profit(decide(s, 0.4, 0.8), y, **DEFAULT_COST) == 100 + 70 + 0
    assert np.isclose(payoff_table(**dict(DEFAULT_COST, margin=0.03, check_cost=4.9))[('yellow', 0)], 16.1)
    # 빠른 탐색이 느린 정의(total_profit)와 같은 답을 내는지 무작위로 확인
    rng = np.random.default_rng(0); sc = rng.random(500); yy = (rng.random(500) < sc * 0.1).astype(int)
    p, ty, tr = best_thresholds(sc, yy, **DEFAULT_COST)
    assert np.isclose(p, total_profit(decide(sc, ty, tr), yy, **DEFAULT_COST)) and ty <= tr
    p2, a, b = best_thresholds(sc, yy, allow_yellow=False, **DEFAULT_COST)
    assert a == b and p2 <= p
    # 인덱스가 0부터 시작하지 않는 Series를 넣어도 같은 답이어야 함 (검증·평가 구간 데이터가 그렇다)
    dser = pd.Series(decide(sc, ty, tr), index=np.arange(500) + 1000)
    assert np.isclose(total_profit(dser, pd.Series(yy, index=dser.index), **DEFAULT_COST), p)
    # 공식 지표: 분모 0·음수·전년 없음·중간 연도 누락이 사유와 함께 처리되는지 확인
    d = pd.DataFrame({'company_name': ['A', 'A', 'A', 'B'], 'year': [2000, 2001, 2003, 2001],
                      '유동자산': [100., 120., 90., 50.], '재고자산': [0., 20., 30., 10.], '유동부채': [50., 0., 60., 40.],
                      '총자산': [200., 220., 180., 100.], '총부채': [150., 230., 170., 60.], '순매출': [300., 330., 200., 80.],
                      '매출원가': [200., 210., 150., 50.], '순이익': [10., -5., 3., 2.], '매출채권': [30., 40., 20., 10.]})
    r, w = make_ratios(d, return_reason=True)
    assert np.isclose(r.loc[0, '유동비율'], 200) and np.isclose(r.loc[0, '자기자본비율'], 25)
    assert w.loc[1, '유동비율'] == WHY_ZERO and np.isnan(r.loc[1, '유동비율'])           # 유동부채 0
    assert w.loc[1, '부채비율'] == WHY_NEG and r.loc[1, '자본잠식'] == 1                  # 자기자본 -10
    assert np.isclose(r.loc[1, '자기자본비율'], -10 / 220 * 100)                         # 음수도 보존
    assert np.isclose(r.loc[1, '매출액증가율'], 10) and np.isclose(r.loc[1, '총자산회전율'], 330 / 210)
    assert w.loc[1, '재고자산회전율'] == '' and np.isclose(r.loc[1, '재고자산회전율'], 210 / 10)
    assert w.loc[0, '매출액증가율'] == WHY_FIRST and w.loc[3, 'ROA' if False else '총자산순이익률(ROA)'] == WHY_FIRST
    assert w.loc[2, '매출액증가율'] == WHY_GAP                                            # 2001 -> 2003
    assert w.loc[1, '재고자산증가율'] == WHY_INV0                                         # 전년 재고 0
    assert w.loc[1, '자기자본순이익률(ROE)'] == '' and np.isclose(r.loc[1, '자기자본순이익률(ROE)'], -5 * 100 / 20)
    # 앱처럼 전년 값을 따로 넣는 경우도 같은 답
    r2 = make_ratios(d.iloc[[1]].drop(columns=['company_name', 'year']), prev=d.iloc[[0]])
    assert np.isclose(r2.iloc[0]['총자산회전율'], r.loc[1, '총자산회전율'])
    assert [fmt(v) for v in (0.913, 62.0, 48789, -97100.0, 0.8, 0.004, float('nan'))] == ['0.91', '62', '48,789', '-97,100', '0.80', '0', '-']
    t = rowspan_table(['질문', '지표'], [('Q1', [['a'], ['b']]), ('Q2', [['c']])])
    assert t.count('<tr>') == 4 and t.count('rowspan="2"') == 1 and t.count('rowspan="1"') == 1
    # 기준값 후보 양 끝: 부도가 너무 비싸면 '전부 보류'(이익 0), 너무 싸면 '전부 거래'가 골라져야 한다
    sc, yy = np.array([.1, .2, .3, .4]), np.array([1, 1, 0, 1])
    assert best_thresholds(sc, yy, **dict(DEFAULT_COST, loss_rate=1.0, margin=0.01))[0] == 0          # 전부 보류
    assert best_thresholds(sc, np.zeros(4, int), **DEFAULT_COST)[0] == 4 * payoff_table(**DEFAULT_COST)[('green', 0)]   # 전부 거래
    print('features.py self-check ok')


# ---------------- 열 설명·열 이름 자동 인식 ----------------
# 거래처 양식 항목: (재무제표 어디에, 어떤 지표에 쓰이나)
FIELD_HELP = {
    '유동자산': ('재무상태표 · 1년 안에 현금이 되는 자산(현금, 매출채권, 재고 등)', '유동비율, 순운전자본 대 총자본'),
    '재고자산': ('재무상태표 · 팔려고 가진 상품·제품·원재료', '당좌비율, 재고자산회전율'),
    '유동부채': ('재무상태표 · 1년 안에 갚을 빚(매입채무, 단기차입금 등)', '유동비율, 당좌비율, 유동부채비율'),
    '총자산': ('재무상태표 · 자산총계', '자기자본비율, ROA, 총자산회전율 등 대부분'),
    '총부채': ('재무상태표 · 부채총계', '자기자본비율, 부채비율, EBITDA/총부채'),
    '순매출': ('손익계산서 · 매출액(할인·반품 뺀 금액)', '매출액순이익률, 회전율 지표'),
    '순이익': ('손익계산서 · 당기순이익', 'ROA, ROE, 매출액순이익률, 흑자 여부'),
    'EBITDA': ('손익계산서 · 영업이익 + 감가상각비 (이자·세금·감가상각 전 이익)', 'EBITDA/총부채 (빚 갚는 힘)'),
    'EBIT': ('손익계산서 · 이자·세금 전 이익(영업이익과 비슷)', 'Altman 지표 EBIT/총자산'),
    '이익잉여금': ('재무상태표 · 지금까지 벌어 회사에 쌓아 둔 이익', 'Altman 지표 이익잉여금/총자산'),
    '매출채권': ('재무상태표 · 외상으로 판 뒤 아직 못 받은 돈', '매출채권회전율'),
    '시가총액': ('주식시장 · 주가 × 발행주식 수 (비상장이면 비워 두기)', '시가총액/총부채 — 비우면 시가총액 제외 모델(14개)'),
}
PREV_HELP = '전년도 같은 항목 · 성장률·평균값 계산에 쓰고 비워도 돼요'
RAW_HELP = {'company_name': '기업 식별자 (익명 처리된 이름)', 'year': '재무제표 회계연도', 'status_label': '원래 라벨: alive(정상) / failed(부도로 분류된 기업)',
            'target': '우리가 만든 목표변수: 부도기업의 마지막(부도 직전) 재무제표 = 1, 나머지 = 0'}
RAW_MEANING = {'유동자산': '1년 안에 현금화할 자산', '매출원가': '판 물건의 원가', '감가상각비': '설비 등의 가치 감소분', 'EBITDA': '이자·세금·감가상각 전 이익',
               '재고자산': '팔려고 가진 재고', '순이익': '당기순이익', '매출채권': '외상으로 판 뒤 못 받은 돈', '시가총액': '주가 × 주식 수',
               '순매출': '매출액', '총자산': '자산총계', '장기부채': '1년 넘게 남은 빚', 'EBIT': '이자·세금 전 이익', '매출총이익': '매출 − 매출원가',
               '유동부채': '1년 안에 갚을 빚', '이익잉여금': '쌓아 둔 이익', '총수익': '전체 수익', '총부채': '부채총계', '총영업비용': '영업에 든 비용 합계'}
ALIASES = {
    '유동자산': ['current assets', '유동자산합계'], '재고자산': ['inventory', 'inventories', '재고'], '유동부채': ['current liabilities', '유동부채합계'],
    '총자산': ['total assets', '자산총계', '자산합계', '자산'], '총부채': ['total liabilities', '부채총계', '부채합계', '부채'],
    '순매출': ['net sales', 'sales', 'revenue', '매출액', '매출', '영업수익'], '순이익': ['net income', '당기순이익', '순이익(손실)', '당기순손익'],
    'EBITDA': ['ebitda'], 'EBIT': ['ebit', '영업이익'], '이익잉여금': ['retained earnings', '이익잉여금(결손금)'],
    '매출채권': ['accounts receivable', 'receivables', '외상매출금'], '시가총액': ['market value', 'market cap', 'market capitalization'],
    '매출원가': ['cost of goods sold', 'cogs'], '감가상각비': ['depreciation', 'depreciation and amortization'], '장기부채': ['long-term debt', 'long term debt'],
    '매출총이익': ['gross profit'], '총수익': ['total revenue'], '총영업비용': ['total operating expenses'],
    '거래처명': ['company', 'company_name', 'name', '기업명', '회사명', '업체명', '거래처'],
    'company_name': ['기업명', '회사명', '거래처명', 'company', 'name'], 'year': ['연도', '회계연도', 'fyear', '년도'],
    'status_label': ['상태', 'status', '라벨', 'label'],
}
_CODE = {v: k for k, v in NAMES.items()}   # 한국어 이름 -> X 코드


def _key(c):
    return re.sub(r'\(.*?\)|\[.*?\]|[\s_\-·]', '', str(c)).lower()


def match_columns(columns, wanted, code_out=False):
    """올린 열 이름을 표준 항목으로 맞춘다. X 코드·한국어 이름·흔한 동의어·영문, 괄호 단위·공백·대소문자 무시.
    wanted: 표준 이름 목록 (전년_항목 포함 가능). code_out=True면 재무 항목을 X 코드로 돌려준다.
    반환: (바꿀 이름 dict, [올린 열, 인식한 항목] 표, 겹침 안내 목록)"""
    def names_of(std):
        base, pre = (std[3:], True) if std.startswith('전년_') else (std, False)
        al = {base, *ALIASES.get(base, [])}
        if base in _CODE:
            al.add(_CODE[base])
        if base in NAMES:                      # X 코드 표준이면 한국어 이름도
            al |= {NAMES[base], *ALIASES.get(NAMES[base], [])}
        if pre:
            return {p + a for a in al for p in ('전년', '전기', 'prev', 'previous', '전년도')}
        return al
    lookup = {}
    for std in wanted:
        for a in names_of(std):
            lookup.setdefault(_key(a), std)
    ren, rows, notes, used = {}, [], [], {}
    for c in columns:
        std = lookup.get(_key(c))
        if std is None:
            rows.append([str(c), '— (모르는 열이라 무시)'])
            continue
        if std in used:
            notes.append(f'"{c}"와 "{used[std]}"가 모두 {std} 항목으로 보여서 앞의 "{used[std]}"를 썼어요.')
            rows.append([str(c), f'{std} (겹쳐서 안 씀)'])
            continue
        used[std] = c
        ren[c] = std
        rows.append([str(c), std])
    return ren, rows, notes
