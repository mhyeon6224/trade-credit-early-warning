"""02_모델링 파일의 최종 검증 결과와 거래 전략을 표시한다."""
import html
import json
import os
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


import features as F


def appearance():
    # 화면에서만 적용한다. 내려받는 문서는 인쇄용 흰 배경을 유지한다.
    if st.sidebar.toggle('다크 모드', key='dark_mode'):
        st.html("""<style>
        .stApp, [data-testid="stHeader"], [data-testid="stMain"] {background:#101827;color:#e7eefb}
        [data-testid="stSidebar"] {background:#172339;color:#e7eefb}
        .stApp :is(h1,h2,h3,h4,h5,h6,label,[data-testid="stMetricValue"],[data-testid="stExpander"] summary,
          [data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"],[data-testid="stWidgetLabel"],
          [data-testid="stTable"],[data-testid="stTable"] td,[data-testid="stTable"] th) {color:#e7eefb}
        .stApp :is(.card,.who,[data-testid="stAlertContainer"],[data-testid="stFileUploaderDropzone"],
          [data-testid="stCodeBlock"],[data-testid="stForm"],[data-testid="stExpander"]) {
          background:#1d2b44;color:#e7eefb;border-color:#415575}
        .stApp :is(.card h4,.step,a,[role="tab"][aria-selected="true"] p){color:#98c5ff}
        .stApp :is(.card p,.small){color:#cfdaeb}
        .stApp button:not([kind="primary"]):not([kind="primaryFormSubmit"]) {color:#e7eefb;background-color:#223554;border-color:#455c80}
        .stApp button:hover {border-color:#8ebcff}
        .stApp button[role="tab"] {background:transparent!important}
        .stApp [data-baseweb="tab-list"] {background:#1d2b44}
        .stApp button[role="tab"][aria-selected="true"] {background:#2d4470!important;box-shadow:none}
        .stApp :is([data-testid="stMetric"],.flow,[data-testid="stExpander"] details) {background:#1d2b44;border-color:#415575}
        .stApp .flow {color:#e7eefb}
        .stApp [class*="st-key-mycard"] {background:#2a2140 !important}
        .stApp .st-key-grp [data-baseweb="button-group"] {background:#1d2b44}
        .stApp .st-key-grp button {background:transparent !important}
        .stApp .st-key-grp button[kind="segmented_controlActive"] {background:#2d4470 !important;box-shadow:none}
        .stApp .st-key-grp button p {color:#cfdaeb}
        .stApp .st-key-grp button[kind="segmented_controlActive"] p {color:#98c5ff}
        .stApp .st-key-nav button[kind="pillsActive"] {border-color:#E8559A !important}
        .stApp .st-key-nav button[kind="pillsActive"] p {color:#ff9ccb}
        [data-testid="stSidebar"] {border-right-color:#2c3d5c}
        .stApp :is([data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],input,textarea,
          [data-testid="stNumberInputContainer"],[data-testid="stText"]) {color:#eef4ff!important;background-color:#243652!important;-webkit-text-fill-color:#eef4ff}
        .stApp [data-baseweb="select"] svg {fill:#eef4ff}
        .stApp [data-testid="stSlider"] [role="slider"] {background:#84baff}
        .stApp [data-testid="stSlider"] [data-testid="stThumbValue"] {color:#aaceff}

        .stApp :is(.sheet,.sheet>div,.spec,.spec th,.spec td,.lead,.lead>div) {background:#1d2b44;border-color:#415575;color:#e7eefb}
        .stApp :is(.sheet .v,.lead .v,.spec td:first-child,.sheet .k,.lead .k) {color:#98c5ff}
        .stApp :is(.sheet .n,.lead p,.spec th) {color:#cfdaeb}
        .stApp .spec .sub {color:#cfdaeb}
        .stApp .spec .bar {background:#415575}
        .stApp .spec .bar i {background:#98c5ff}
        .stApp .hero {background:linear-gradient(125deg,#213660,#2755a7)}
        .stApp .verdict .big {color:inherit}
        </style>""")


def chart(fig, *, pane=None, **kwargs):
    # 각 차트의 신호등 색과 범례는 유지하고 글자, 축과 바탕색만 바꾼다.
    fig.update_layout(font_family="'Pretendard Variable', Pretendard, 'Noto Sans KR', sans-serif")
    if st.session_state.get('dark_mode'):
        fig.update_layout(template='plotly_dark',paper_bgcolor='#18243a',plot_bgcolor='#18243a',
                          font_color='#e7eefb',hoverlabel=dict(bgcolor='#243652',font_color='#ffffff'))
        fig.update_xaxes(gridcolor='#344866')
        fig.update_yaxes(gridcolor='#344866')
        kwargs['theme']=None
    return (pane if pane is not None else st).plotly_chart(fig, **kwargs)


@st.cache_data
def load_scores():
    with np.load('outputs/policy_scores.npz',allow_pickle=False) as archive:
        return {key:archive[key] for key in archive.files}


def current_matrices(data, cost):
    # 판별용에서 노랑과 빨강 경계를 동시에 고른 뒤 최종 검증용에 그대로 적용한다.
    # 이진 혼동행렬의 양성은 노랑과 빨강을 합친 경보이다.
    scores = load_scores()
    y = scores['test']
    for name, row in data.items():
        _, cut, red = F.best_thresholds(scores[name+'_va'],scores['validation'],**cost)
        alert = scores[name+'_te'] >= cut
        row['cut'] = cut
        row['red'] = red
        row['cm'] = [[int(((y==actual)&(alert==pred)).sum()) for pred in (0,1)] for actual in (0,1)]


def evaluation(metrics,cost,measure):
    # 실제 예측 점수에서 계산해 저장한 ROC 좌표를 사용한다. 축의 표시 정밀도만 조절한다.
    data = json.loads(Path('outputs/roc.json').read_text(encoding='utf8'))
    names = list(data)
    colors = dict(zip(names, ['#4C78A8', '#138879', '#263C76', '#805AD5']))
    details = [
        '선형 결합으로 위험 순위를 추정하는 기준 모델입니다. 중앙값 대체 후 표준화하고 C=0.01과 클래스별 가중치를 적용했습니다.',
        '재무비율을 조건별로 분기합니다. 정상과 부실을 1대1로 추출한 훈련 표본에서 중앙값을 구했습니다. 표준화 없이 최대 깊이 3, 잎당 최소 50건을 적용했습니다.',
        '의사결정나무 300개의 예측을 평균합니다. 중앙값 대체 후 별도 표준화나 재표집 없이 깊이 6, 잎당 최소 20건을 적용했습니다.',
        '비선형 관계를 학습합니다. 훈련용 부실 행을 20배로 늘린 뒤 중앙값 대체와 표준화를 적용하고 은닉층 1개(8개 노드), alpha=0.001과 조기 종료를 사용했습니다.'
    ]
    labels = ['정확도','정밀도','재현율','F1','ROC-AUC']
    baseline = metrics.loc[metrics['구간']=='최종 검증용'].set_index('모델')[labels]
    st.markdown('#### 최종 검증용 15,786건 · 2014–2018년')
    mode = st.radio('분류 기준', ['현재 사이드바 비용','기본 비용','점수 0.50 이상 경보'],horizontal=True)
    fixed = mode.startswith('점수')
    if mode=='현재 사이드바 비용':
        current_matrices(data,cost)
        st.caption(f"거래액 {cost['amount']:,}만 원 · 마진 {cost['margin']:.2%} · 손실률 {cost['loss_rate']:.2%} · 손실 감소 {cost['yellow_loss_cut']:.2%} · 이탈률 {cost['yellow_churn']:.2%}")
    if st.session_state.get('dark_mode'):
        colors=dict(zip(names,['#81b8ff','#53d7bd','#ffb96e','#bb9eff']))
    table = baseline.copy()
    # 분류 기준을 바꾸면 같은 혼동행렬에서 네 가지 성과지표를 다시 구한다.
    for n in names:
        tn,fp,fn,tp = np.array(data[n]['fixed' if fixed else 'cm']).ravel()
        table.loc[n,labels[:4]] = [(tn+tp)/(tn+fp+fn+tp),tp/max(1,tp+fp),tp/(tp+fn),2*tp/max(1,2*tp+fp+fn)]
    st.caption('선택한 기준을 순위·성과표·혼동행렬에 공통 적용합니다. 경보가 없으면 정밀도는 0입니다. ROC와 AUC는 전체 기준값을 사용하므로 비용을 바꿔도 유지됩니다.')
    scores=table[measure].sort_values(ascending=False)
    rank_chart=go.Figure(go.Bar(y=scores.index,x=scores.values,orientation='h',
        marker_color=[colors[n] for n in scores.index],texttemplate='%{x:.2f}',textposition='outside'))
    rank_chart.update_layout(yaxis_autorange='reversed',yaxis_automargin=True,xaxis_tickformat='.2f',
        xaxis_range=[0,max(.01,scores.max()*1.2)],height=290,margin=dict(t=15,b=30))
    chart(rank_chart)
    table['경보 기준(%)']=[50. if fixed else data[n]['cut']*100 for n in table.index]
    def roc(selected):
        fig = go.Figure()
        for n in selected:
            d = data[n]
            fig.add_scatter(x=d['fpr'], y=d['tpr'],mode='lines',name=f"{n} · AUC {d['auc']:.2f}",
                            line_color=colors[n],hovertemplate='오경보율 %{x:.2f}<br>재현율 %{y:.2f}')
        fig.add_shape(type='line',x0=0,y0=0,x1=1,y1=1,line=dict(color='gray',dash='dash'))
        fig.update_layout(title='ROC 곡선',xaxis_title='오경보율 (FPR)',yaxis_title='재현율 (TPR)',
                          xaxis_tickformat='.2f',yaxis_tickformat='.2f',legend=dict(orientation='h',y=-.28))
        return fig
    def matrix(n):
        cm = np.array(data[n]['fixed' if fixed else 'cm'])
        fig = go.Figure(go.Heatmap(z=cm, x=['정상','경보'],y=['정상','부실'],texttemplate='%{z:,d}건',
                                   colorscale='Blues',showscale=False))
        fig.update_layout(title=n.split('(')[0],height=300,xaxis_title='예측',yaxis_title='실제',
                          yaxis_autorange='reversed',margin=dict(l=10,r=10,t=50,b=10))
        return fig
    tabs = st.tabs(['전체 비교','로지스틱 회귀','의사결정나무','랜덤포레스트','신경망'])
    with tabs[0]:
        st.dataframe(table.style.format('{:,.2f}'))
        st.download_button('성과지표 CSV 다운로드',table.to_csv().encode('utf-8-sig'),
                           f'모델성과_{mode}.csv','text/csv',on_click='ignore')
        chosen = st.multiselect('그래프에 표시할 모델', names,default=names)
        if chosen:
            fig = go.Figure()
            for n in chosen:
                fig.add_bar(name=n,x=labels,y=table.loc[n,labels].values,marker_color=colors[n],
                            texttemplate='%{y:.2f}',textposition='outside')
            fig.update_layout(title='모델별 성과지표',barmode='group',yaxis_range=[0,1.15],
                              yaxis_tickformat='.2f',legend=dict(orientation='h',y=-.2))
            chart(fig)
            chart(roc(chosen),key='combined_roc')
            st.markdown('#### 혼동행렬 · 실제 부실 152건')
            for i,n in enumerate(chosen):
                if i%2==0:
                    cols=st.columns(2)
                chart(matrix(n),pane=cols[i%2],key='all_'+n)
        else:
            st.info('표시할 모델을 하나 이상 선택하세요.')
    for tab,n,description in zip(tabs[1:],names,details):
        with tab:
            st.write(description)
            st.caption('경보 기준 ' + ('0.50' if fixed else f"{data[n]['cut']:.2%}") + ' · 공통 입력은 재무지표 15개입니다.')
            for col,k in zip(st.columns(5),labels):
                col.metric(k,f'{table.loc[n,k]:.2f}')
            l,r=st.columns(2)
            chart(matrix(n),pane=l,key='single_'+n)
            chart(roc([n]),pane=r,key='roc_'+n)
            tn,fp,fn,tp=np.array(data[n]['fixed' if fixed else 'cm']).ravel()
            st.write(f'실제 부실 152건 중 {tp:,}건을 잡고 {fn:,}건을 놓쳤습니다. 정상 거래처에 대한 경보는 {fp:,}건입니다.')


def explore(train, adjusted, target):
    st.markdown('#### 직접 그려 보는 재무지표')
    col1,col2=st.columns(2)
    kind=col1.selectbox('그래프 유형',['분포 비교','산점도','상자그림'])
    group=col2.radio('표본 범위',['전체','정상','부실'],horizontal=True)
    raw=st.toggle('극단값 조정 전 값 사용')
    df=train if raw else adjusted[train.columns]
    x=st.selectbox('탐색 지표',list(train.columns))
    if kind=='산점도':
        y=st.selectbox('함께 볼 지표',[k for k in train if k!=x])
    if kind=='분포 비교':
        bins=st.slider('구간 수',10,100,40,5)
    fig=go.Figure()
    for flag,label,color in [(0,'정상','#4C78A8'),(1,'부실','#E07846')]:
        if group not in ['전체',label]:
            continue
        fields=[x,y] if kind=='산점도' else [x]
        subset=df.loc[target==flag,fields].dropna()
        if subset.empty:
            continue
        args=dict(name=f'{label} {len(subset):,}건',marker_color=color)
        if kind=='산점도':
            fig.add_scattergl(x=subset[x],y=subset[y],mode='markers',opacity=.45,**args)
        elif kind=='분포 비교':
            fig.add_histogram(x=subset[x],histnorm='percent',nbinsx=bins,bingroup='ratio',opacity=.65,**args)
        else:
            fig.add_box(y=subset[x],**args)
    fig.update_layout(barmode='overlay',xaxis_title=x if kind!='상자그림' else '집단',
                      yaxis_title=y if kind=='산점도' else (x if kind=='상자그림' else '집단 내 비중(%)'),
                      xaxis_tickformat=',.2f',yaxis_tickformat=',.2f',legend=dict(orientation='h',y=-.25))
    chart(fig)
    st.caption('결측을 제외한 관측치입니다. 범례를 클릭해 집단을 숨기거나 그래프를 드래그해 확대할 수 있습니다.')


def generate(context, token):
    # 고정된 Google 주소에 요약만 보낸다. 인증 정보는 URL, 결과 파일, 오류 메시지에서 제외한다.
    prompt = ('한국어로 중소기업 외상거래 검토 의견을 작성하세요. 아래 판정과 안전도 수치는 바꾸지 말고, 그 수치를 근거로 해석하세요. '
              '머리말·제목·마크다운 없이 한 줄에 하나씩 구분|항목|내용 형식으로 정확히 20줄을 작성하세요. "구분|항목|내용"이라는 머리글 줄은 쓰지 마세요. '
              '종합 의견 3줄(항목: 강점, 유의점, 종합 판단), '
              '질문별 해석 5줄(항목: 질문 번호와 짧은 이름, 내용: 안전도 수치를 정상 기업·부도 직전 중앙값과 비교한 뜻과 담당자가 확인할 점), '
              '계약 전 질문 3줄, 납품 중 점검 3줄, 연체 시 대응 3줄(항목: 담당 부서), '
              '재점검 신호 3줄(항목: 지켜볼 지표, 내용: 어떤 변화가 보이면 거래 조건을 다시 볼지). '
              '내용은 각 120자 이내의 전문적인 존댓말 문장으로 쓰세요. '
              '없는 수치, 신용등급, 법률 주장, 회수 보장은 만들지 마세요. '+context)
    req=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent',
        # 짧은 검토안이므로 추론 수준을 낮춰 대기 시간을 줄인다.
        data=json.dumps({'generationConfig':{'thinkingConfig':{'thinkingLevel':'LOW'}},'contents':[{'parts':[{'text':prompt}]}]}).encode(),
        headers={'Content-Type':'application/json','x-goog-api-key':token})
    with urllib.request.urlopen(req,timeout=65) as response:
        candidate=json.load(response)['candidates'][0]
        if candidate.get('finishReason')!='STOP':
            raise ValueError('incomplete')
        return '\n'.join(p.get('text','') for p in candidate['content']['parts'] if not p.get('thought')).strip()[:6000]


POOL = ThreadPoolExecutor(2)   # Gemini 호출을 화면 뒤에서 돌린다


def ai_rows(ai):
    # AI가 구분 기호를 지키지 않아도 문장을 버리지 않고 원문을 보존한다.
    # 다만 형식 설명을 그대로 따라 쓴 머리글 줄(구분|항목|내용)과 표 구분선(---|---)은 내용이 아니므로 버린다.
    rows=[]
    for line in ai.splitlines():
        cells=[v.strip() for v in line.strip('| ').split('|',2)]
        if not line.strip('|-: ') or cells==['구분','항목','내용']:
            continue
        rows.append(cells if len(cells)==3 else ['검토 사항','',line.strip()])
    return rows


def sheet(items):
    # (라벨, 값, 설명) 묶음을 가는 선으로만 나눈 요약 띠로 만든다.
    return '<div class="sheet">'+''.join(f'<div><div class="k">{a}</div><div class="v">{b}</div><div class="n">{c}</div></div>' for a,b,c in items)+'</div>'


def spec(headers, rows):
    # 첫 칸을 굵게 쓰는 가로줄 표. 화면 전용이라 값은 앱이 만든 문구만 넣는다.
    head=''.join(f'<th>{h}</th>' for h in headers)
    body=''.join('<tr>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>' for row in rows)
    return f'<div class="spec"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def strategy_document(entry, analysis, strategy, cost, verdict, reasons, wait=False, detail='', panes=None):
    # ⑮ 화면에서는 탭 두 개(시뮬레이션, 실행 계획)에 나눠 그리고, ⑯에서는 문서만 만들므로 임시 영역에 그린다.
    sim,plan=panes or (st.container(),st.container())
    key='advance_'+analysis['decision']
    # 선금은 미회수 원금만 줄인다고 가정한다. 사이드바의 담보 효과와 중복 계산하지 않는다.
    st.session_state.setdefault(key,dict(green=10,yellow=40,red=100)[analysis['decision']])
    with sim:
        st.markdown('#### 거래 조건 시뮬레이션')
        advance=st.slider('선금 비율(%) · 협상 시나리오',0,100,step=5,key=key)
        amount=cost['amount']
        upfront=amount*advance/100
        exposure=amount-upfront
        downside=exposure*cost['loss_rate']
        cols=st.columns(3)
        for pane,label,value in zip(cols,['선금','남은 외상','부도 시 가정 손실'],[upfront,exposure,downside]):
            pane.metric(label,f'{value:,.2f}만 원')
        note='선금 협상 예시입니다. 담보 효과는 중복 적용하지 않으며 신호등 판정은 왼쪽 비용 가정으로 유지합니다.'
        st.caption(note)
    steps=[
        ('계약 전 · 영업', {'green':'첫 주문은 소량으로 시작하고 기존 미수금과 새 주문을 합쳐 한도를 검토하세요.',
                         'yellow':'선금 입금과 담보 범위를 확인한 뒤 잔금 조건을 계약에 기록하세요.',
                         'red':'신규 외상은 보류하고 전액 입금이 확인된 물량만 출하하세요.'}[analysis['decision']]),
        ('납품 시 · 물류','검수 담당자와 인수증을 확보하고 분할 납품마다 청구서와 결제일을 대조하세요.'),
        ('만기 전 · 회계','입금 예정일과 이의 제기 내역을 확인하세요. 어음은 만기와 실제 결제 여부를 별도로 관리하세요.'),
        ('미입금 시 · 책임자','추가 외상 출하를 멈추고 미수 잔액과 상환 일정을 서면으로 확인하세요.'),
        ('다음 주문 전 · 영업','결제 이력과 최신 재무제표를 다시 확인하고 연체 해소와 내부 승인을 거쳐 한도를 재검토하세요.')]
    with plan:
        st.markdown('#### 거래 실행 계획')
        st.caption('시점별로 누가 무엇을 확인할지 순서대로 정리했어요.')
        st.markdown(spec(['단계','시점','담당','확인 및 조치 사항'],[(f'{n}단계',*title.split(' · '),body) for n,(title,body) in enumerate(steps,1)]),unsafe_allow_html=True)
    weak=[q for q,_,_ in strategy['weak']]
    context=f'판정 {verdict}, 권고 {strategy["headline"]}, 취약 영역 {", ".join(weak) or "확인된 영역 없음"}, 가정 선금 {advance}%. {detail}'
    # 기업명, 원본 파일, 거래 금액 및 위험점수는 외부로 보내지 않는다. 질문별 안전도 백분위와 지표 이름만 보낸다.
    model_info = analysis.get('model') or ('추천 모델 · 입력 14개' if entry['unlisted'] else '추천 모델 · 입력 15개')
    validation = analysis.get('validation', '판별용 2010–2013')
    # Gemini는 화면에 드러내지 않는다. ⑮에서는 부르지 않고, ⑯ 보고서(wait=True)에 들어올 때 최종 선금 비율로 한 번만 불러 문서에만 넣는다.
    token=os.getenv('GEMINI_API_KEY')
    if not token:
        try:
            token=st.secrets.get('GEMINI_API_KEY')
        except (FileNotFoundError,KeyError):
            token=None
    ai=''
    if token:
        # 응답은 요약(context)에만 좌우되므로 같은 요약이면 다시 호출하지 않는다.
        jobs=st.session_state.setdefault('ai_jobs',{})
        if wait:
            job=jobs.get(context) or jobs.setdefault(context,POOL.submit(generate,context,token.strip()))
            try:
                with st.spinner('보고서 작성 중'):
                    ai=job.result(timeout=70)
            except Exception:
                ai=''   # 키·한도·시간 초과 등 어떤 실패든 기본 전략 보고서로 내보낸다
        else:
            # 실패한 요청은 ⑮에 다시 들어왔다가 ⑯으로 갈 때만 재시도한다. ⑯에서는 실패 후 매번 기다리지 않는다.
            for k in [k for k,j in jobs.items() if j.done() and j.exception()]:
                del jobs[k]
    # 사용자 입력과 AI 응답을 HTML로 실행하지 않고 텍스트로만 출력한다.
    esc=html.escape
    # 표의 행을 한 번만 구성해 HTML 미리보기와 PDF에서 같은 판단 근거를 제공한다.
    def table(headers, rows):
        head=''.join('<th>'+esc(h)+'</th>' for h in headers)
        body=''.join('<tr>'+''.join('<td>'+esc(str(cell))+'</td>' for cell in row)+'</tr>' for row in rows)
        return '<table><tr>'+head+'</tr>'+body+'</table>'

    decision = analysis['decision']
    lead = {'green':'일반 외상 거래를 검토하되, 첫 납품 전 결제 조건과 한도를 확인하십시오.',
            'yellow':'선금 또는 담보 조건을 합의하고 이행 여부를 확인한 후 출하하십시오.',
            'red':'신규 외상을 보류하고 전액 입금이 확인된 물량만 출하하십시오.'}[decision]
    conditions = table(['거래 금액','마진','정상 거래 이익','부도 시 손실'],[[
        f'{amount:,.2f}만 원', f"{cost['margin']:.2%}", f"{amount*cost['margin']:,.2f}만 원", f"{amount*cost['loss_rate']:,.2f}만 원"]])
    terms = table(['항목','권고 조건','판단 근거'],strategy['terms'])
    terms_extra = ''.join('<li>'+esc(v)+'</li>' for v in reasons)
    risk = '<h2>우선 검토할 재무지표</h2><ul>'+terms_extra+'</ul>' if reasons else ''
    actions = table(['시점','담당','확인 및 조치 사항'],[(t.split(' · ')[0],t.split(' · ')[1],v.replace('하세요.','하십시오.')) for t,v in steps])
    cash = table(['선금 비율','선금','외상 잔액','부도 시 잔액 손실'],[
        [f'{advance}%', f'{upfront:,.2f}만 원', f'{exposure:,.2f}만 원', f'{downside:,.2f}만 원']])
    extra = '<h2>약한 질문 묶음에 맞춘 추가 조치</h2>'+table(['취약 영역','권고 조치'],[(q,t) for q,t,_ in strategy['weak']]) if weak else ''   # 이유는 진단 보고서에 있다
    ai_table=''
    if ai:
        rows=ai_rows(ai)
        # 종합 의견은 글머리표로 먼저 보여주고, 나머지는 구분마다 작은 제목과 표로 묶는다.
        opinion=''.join('<li><b>'+esc(k)+'</b> — '+esc(v)+'</li>' for g,k,v in rows if g=='종합 의견')
        groups={}
        for g,k,v in rows:
            if g!='종합 의견':
                groups.setdefault(g,[]).append([k,v])
        ai_table=('<h2>Gemini 추가 분석과 전략 · 검토용 초안</h2>'
                  '<p>웹앱의 판정과 질문별 안전도를 근거로 AI가 덧붙인 해석이에요. 수치와 판정은 웹앱 결과 그대로이며, 계약 전에 담당자가 검토하세요.</p>'
                  +('<ul>'+opinion+'</ul>' if opinion else '')+''.join('<h3>'+esc(g)+'</h3>'+table(['항목','내용'],r) for g,r in groups.items()))
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
    <style>body{{font:16px/1.6 sans-serif;color:#233756;background:white;max-width:850px;margin:30px auto;padding:0 16px}}
    h2{{color:#214880;font-size:18px}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;border:1px solid #ced9e8;text-align:left}}
    th{{background:#193968;color:white}}.verdict{{padding:12px;background:#edf4fc}}@media print{{button{{display:none}}}}</style>
    <body><button onclick="window.print()">인쇄</button><h1>거래 전략 보고서</h1>
    <p>{esc(model_info)} · {esc(validation)}</p>
    <p>{esc(entry['name'])} · 모델 위험점수 {analysis['score']:.2%} · 노랑 {analysis['ty']:.2%} / 빨강 {analysis['tr']:.2%}</p>
    <div class="verdict"><b>{esc(verdict)}</b>　{lead}</div>
    <h2>거래 1건의 손익 가정</h2>{conditions}
    <p>손실률 {cost['loss_rate']:.2%} · 조건부 거래 시 손실 감소율 {cost['yellow_loss_cut']:.2%} · 정상 거래처 이탈률 {cost['yellow_churn']:.2%}</p>
    <h2>권고 조건과 판단 근거</h2>{terms}
    <h2>선금 협상 시나리오</h2>{cash}
    <p>선금을 받은 뒤 남은 외상 잔액에만 손실률을 적용했습니다. 담보 효과는 중복 계산하지 않았습니다.</p>
    {risk}{extra}<!--page--><h1>거래 실행 계획</h1><p>{esc(entry['name'])} · {esc(verdict)} · 선금 가정 {advance}%</p>
    {actions}{ai_table}
    <h2>판단 시 유의사항</h2>
    <p>미국 상장사 자료로 부도기업의 마지막 관측연도를 추정한 결과입니다. 실제 외상대금 회수 확률과 다를 수 있으므로 결제 이력과 최신 신용자료를 함께 검토하십시오.</p></body></html>"""


def vega(spec, **kwargs):
    # Altair로 작성한 손익 곡선과 정책 비교도 화면 모드에 맞춘다.
    if st.session_state.get('dark_mode'):
        spec=spec.configure(background='#18243a').configure_axis(
            labelColor='#e7eefb',titleColor='#e7eefb',gridColor='#344866').configure_legend(
            labelColor='#e7eefb',titleColor='#e7eefb')
        kwargs['theme']=None
    st.altair_chart(spec,**kwargs)
