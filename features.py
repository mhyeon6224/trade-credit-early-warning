"""거래처 부도 조기경보 — 노트북과 앱이 함께 쓰는 전처리·비용 계산 함수.

노트북(02_모델링)과 앱(app.py)이 같은 함수를 써야 보고서 숫자와 앱 화면 숫자가 일치한다.
"""
import numpy as np
import pandas as pd

# X1~X18 -> 논문 정의 이름 (01_데이터탐색 2-3에서 회계 항등식으로 순서 검증)
NAMES = {
    'X1': '유동자산', 'X2': '매출원가', 'X3': '감가상각비', 'X4': 'EBITDA', 'X5': '재고자산',
    'X6': '순이익', 'X7': '매출채권', 'X8': '시가총액', 'X9': '순매출', 'X10': '총자산',
    'X11': '장기부채', 'X12': 'EBIT', 'X13': '매출총이익', 'X14': '유동부채', 'X15': '이익잉여금',
    'X16': '총수익', 'X17': '총부채', 'X18': '총영업비용'}

# 모델 입력 변수 15개와 선택 이유 (사장님이 이해할 수 있고, 01 탐색에서 부도/정상 차이가 뚜렷했던 것)
FEATURES = {
    '유동비율': '1년 안에 갚을 빚 대비 1년 안에 현금화할 자산 — 외상값을 줄 여력',
    '당좌비율': '재고를 빼고도 갚을 수 있나 — 해커톤 때 쓴 유동성 지표',
    '운전자본/총자산': '단기 여유자금 비중 (Altman Z-score 구성 비율)',
    '부채/총자산': '자산 중 빚의 비중 — 1을 넘으면 자본잠식',
    'EBITDA/총부채': '번 현금으로 빚을 얼마나 감당하나 (이자비용이 없어 이자보상배율 대신)',
    '시가총액/총부채': '시장이 보는 기업가치 대비 빚 (Altman)',
    'ROA': '총자산 대비 순이익 — 기본 수익성',
    'EBIT/총자산': '본업 이익 창출력 (Altman)',
    '순이익률': '매출 1원당 남는 이익',
    '이익잉여금/총자산': '과거에 쌓아 둔 이익 — 누적 적자면 음수 (Altman)',
    '총자산회전율': '자산으로 매출을 얼마나 일으키나 (Altman)',
    '매출채권회전율': '상대 기업이 자기 거래처에게서 돈을 잘 받나',
    '매출증감율': '전년 대비 매출 변화 — 사업 축소 신호',
    '순이익증감율': '전년 대비 이익 변화 — 실적 악화 신호',
    '자본잠식': '총부채 > 총자산이면 1',
}
# 제외한 변수와 이유: 매출총이익률·재고/유동자산·장기부채/총자산 -> 01 탐색에서 집단 차이가 작음.
# 흑자여부 -> ROA와 정보가 겹쳐 모델에는 넣지 않고 '흑자인데 위험(노란불 근거)' 확인에만 사용.
FEAT = list(FEATURES)
RATIOS = [f for f in FEAT if f != '자본잠식']


def _ratio(a, b):
    b = b.where(b > 0)          # 분모 0·음수 -> 정의 불가 -> NaN
    return a / b


def make_ratios(df):
    """금액(한국어 이름) -> 비율. df에 company_name, year가 있으면 전년 대비 증감율도 계산."""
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
    R['흑자여부'] = (df['순이익'] > 0).astype(int)
    if {'company_name', 'year'} <= set(df.columns):
        g = df.groupby('company_name')
        prev_ok = g['year'].diff().eq(1)               # 바로 전 해가 있을 때만
        for col, name in [('순매출', '매출증감율'), ('순이익', '순이익증감율')]:
            prev = g[col].shift(1)
            R[name] = ((df[col] - prev) / prev.abs().where(prev.abs() > 0)).where(prev_ok)
    else:
        R['매출증감율'] = np.nan
        R['순이익증감율'] = np.nan
    return R


def winsor_limits(R):
    """상하위 1% 경계 — 반드시 학습 구간으로만 계산."""
    return R[RATIOS].quantile([0.01, 0.99])


def apply_winsor(R, lims):
    R = R.copy()
    R[RATIOS] = R[RATIOS].clip(lower=lims.loc[0.01], upper=lims.loc[0.99], axis=1)
    return R


# ---------------- 비용(이익) 계산 ----------------
# 모든 금액은 가정이며 앱에서 슬라이더로 바꾼다. 단위: 만 원.
DEFAULT_COST = dict(
    amount=1000,        # 외상 거래 1건 금액 (1,000만 원)
    loss_rate=0.80,     # 상대가 부도나면 못 받는 비율
    margin=0.10,        # 거래 1건에서 남는 이익률 (거절하면 놓치는 이익)
    yellow_loss_cut=0.50,   # 노란불(선금·담보 요구) 시 부도 손실이 줄어드는 비율
    yellow_churn=0.30,      # 노란불 조건 때문에 거래를 포기하는 정상 거래처 비율
)


def payoff_table(amount, loss_rate, margin, yellow_loss_cut, yellow_churn):
    """신호등 결정 x 실제 결과 -> 거래 1건의 이익(만 원). 빨강(보류)은 거래 없음 = 0."""
    gain = amount * margin
    loss = amount * loss_rate
    return {
        ('green', 0): gain,                       ('green', 1): -loss,
        ('yellow', 0): gain * (1 - yellow_churn), ('yellow', 1): -loss * (1 - yellow_loss_cut),
        ('red', 0): 0.0,                          ('red', 1): 0.0,
    }


def decide(score, t_yellow, t_red):
    """위험점수 -> 신호등. t_yellow <= t_red."""
    return np.where(score >= t_red, 'red', np.where(score >= t_yellow, 'yellow', 'green'))


def total_profit(decision, y, **cost):
    pt = payoff_table(**cost)
    # 둘 다 배열로 바꿔 위치로 맞춘다 (Series끼리 비교하면 인덱스가 달라 엉뚱하게 짝지어짐)
    d = np.asarray(decision); yy = np.asarray(y)
    return float(sum(pt[(a, b)] * ((d == a) & (yy == b)).sum() for a in ('green', 'yellow', 'red') for b in (0, 1)))


def best_thresholds(score, y, grid=None, allow_yellow=True, **cost):
    """검증 구간에서 총이익이 최대가 되는 (노랑, 빨강) 기준값을 찾는다."""
    score = np.asarray(score); y = np.asarray(y)
    if grid is None:
        grid = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 150)))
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


if __name__ == '__main__':   # 간단한 자체 점검
    pt = payoff_table(**DEFAULT_COST)
    assert pt[('green', 0)] == 100 and pt[('green', 1)] == -800 and pt[('yellow', 1)] == -400
    s = np.array([0.1, 0.5, 0.9]); y = np.array([0, 0, 1])
    assert list(decide(s, 0.4, 0.8)) == ['green', 'yellow', 'red']
    assert total_profit(decide(s, 0.4, 0.8), y, **DEFAULT_COST) == 100 + 70 + 0
    # 빠른 탐색이 느린 정의(total_profit)와 같은 답을 내는지 무작위로 확인
    rng = np.random.default_rng(0); sc = rng.random(500); yy = (rng.random(500) < sc * 0.1).astype(int)
    p, ty, tr = best_thresholds(sc, yy, **DEFAULT_COST)
    assert np.isclose(p, total_profit(decide(sc, ty, tr), yy, **DEFAULT_COST)) and ty <= tr
    p2, a, b = best_thresholds(sc, yy, allow_yellow=False, **DEFAULT_COST)
    assert a == b and p2 <= p
    # 인덱스가 0부터 시작하지 않는 Series를 넣어도 같은 답이어야 함 (검증·평가 구간 데이터가 그렇다)
    dser = pd.Series(decide(sc, ty, tr), index=np.arange(500) + 1000)
    assert np.isclose(total_profit(dser, pd.Series(yy, index=dser.index), **DEFAULT_COST), p)
    d = pd.DataFrame({'유동자산': [100.], '재고자산': [20.], '유동부채': [0.], '총자산': [200.], '총부채': [250.],
                      'EBITDA': [10.], '시가총액': [50.], '순이익': [-5.], 'EBIT': [3.], '순매출': [150.],
                      '이익잉여금': [-30.], '매출채권': [30.]})
    r = make_ratios(d)
    assert np.isnan(r.loc[0, '유동비율']) and r.loc[0, '자본잠식'] == 1
    print('features.py self-check ok')
