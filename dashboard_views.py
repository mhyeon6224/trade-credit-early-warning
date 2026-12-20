"""노트북 02의 최종 검증 결과와 거래 전략을 표시한다."""
import html
import json
import os
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def evaluation(metrics):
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
    fixed = st.radio('분류 기준', ['판별용 이익 최대 · 노랑 이상 경보','점수 0.50 이상 경보'],horizontal=True).startswith('점수')
    table = baseline.copy()
    # 분류 기준을 바꾸면 같은 혼동행렬에서 네 가지 성과지표를 다시 구한다.
    for n in names:
        tn,fp,fn,tp = np.array(data[n]['fixed' if fixed else 'cm']).ravel()
        table.loc[n,labels[:4]] = [(tn+tp)/(tn+fp+fn+tp),tp/max(1,tp+fp),tp/(tp+fn),2*tp/max(1,2*tp+fp+fn)]
    st.caption('위 평가 질문은 기본 비용을 사용합니다. 아래 분류 기준은 성과표와 혼동행렬에 적용되며 ROC 곡선은 전체 기준값을 사용합니다. 경보가 없을 때 정밀도는 0으로 표시합니다.')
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
                           '모델성과_고정.csv' if fixed else '모델성과_기본.csv','text/csv',on_click='ignore')
        chosen = st.multiselect('그래프에 표시할 모델', names,default=names)
        if chosen:
            fig = go.Figure()
            for n in chosen:
                fig.add_bar(name=n,x=labels,y=table.loc[n].values,marker_color=colors[n],
                            texttemplate='%{y:.2f}',textposition='outside')
            fig.update_layout(title='모델별 성과지표',barmode='group',yaxis_range=[0,1.15],
                              yaxis_tickformat='.2f',legend=dict(orientation='h',y=-.2))
            st.plotly_chart(fig)
            st.plotly_chart(roc(chosen),key='combined_roc')
            st.markdown('#### 혼동행렬 · 실제 부실 152건')
            for i,n in enumerate(chosen):
                if i%2==0:
                    cols=st.columns(2)
                cols[i%2].plotly_chart(matrix(n),key='all_'+n)
        else:
            st.info('표시할 모델을 하나 이상 선택하세요.')
    for tab,n,description in zip(tabs[1:],names,details):
        with tab:
            st.write(description)
            st.caption('경보 기준 ' + ('0.50' if fixed else f"{data[n]['cut']:.2%}") + ' · 공통 입력은 재무지표 15개입니다.')
            for col,k in zip(st.columns(5),labels):
                col.metric(k,f'{table.loc[n,k]:.2f}')
            l,r=st.columns(2)
            l.plotly_chart(matrix(n),key='single_'+n)
            r.plotly_chart(roc([n]),key='roc_'+n)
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
    st.plotly_chart(fig)
    st.caption('결측을 제외한 관측치입니다. 범례를 클릭해 집단을 숨기거나 그래프를 드래그해 확대할 수 있습니다.')


def generate(context, token):
    # 고정된 Google 주소에 요약만 보낸다. 인증 정보는 URL, 결과 파일, 오류 메시지에서 제외한다.
    prompt = ('한국어로 중소기업 외상거래 검토안을 작성하세요. 아래 판정과 조건은 변경하지 마세요. '
              '계약 전 질문, 납품 중 점검, 연체 시 대응 각 두 가지를 담당자와 함께 600자 이내 평문으로 제시하세요. '
              '없는 수치, 신용등급, 법률 주장, 회수 보장은 만들지 마세요. '+context)
    req=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent',
        # 짧은 검토안이므로 추론 수준을 낮춰 대기 시간을 줄인다.
        data=json.dumps({'generationConfig':{'thinkingConfig':{'thinkingLevel':'LOW'}},'contents':[{'parts':[{'text':prompt}]}]}).encode(),
        headers={'Content-Type':'application/json','x-goog-api-key':token})
    with urllib.request.urlopen(req,timeout=65) as response:
        candidate=json.load(response)['candidates'][0]
        if candidate.get('finishReason')!='STOP':
            raise ValueError('incomplete')
        return ' '.join(p.get('text','') for p in candidate['content']['parts'] if not p.get('thought')).strip()[:1800]


def strategy_document(entry, analysis, strategy, cost, verdict, reasons):
    st.markdown('#### 거래 조건 시뮬레이션')
    # 선금은 미회수 원금만 줄인다고 가정한다. 사이드바의 담보 효과와 중복 계산하지 않는다.
    advance=st.slider('선금 비율(%) · 협상 시나리오',0,100,dict(green=10,yellow=40,red=100)[analysis['decision']],5,
                      key='advance_'+analysis['decision'])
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
    for title,body in steps:
        st.markdown(f'**{title}** · {body}')
    weak=[q for q,_,_ in strategy['weak']]
    context=f'판정 {verdict}, 취약 영역 {", ".join(weak) or "확인된 영역 없음"}, 가정 선금 {advance}%.'
    # 기업명, 원본 파일, 거래 금액 및 위험점수는 외부로 보내지 않는다.
    identity=(entry['name'],analysis['score'],tuple(cost.items()),context)
    with st.expander('Gemini 추가 전략 · 선택 사항'):
        st.write('버튼을 누르면 아래 요약만 Google Gemini에 전송합니다. API 이용료가 발생할 수 있습니다.')
        st.text(context)
        token=os.getenv('GEMINI_API_KEY')
        if not token:
            try:
                token=st.secrets.get('GEMINI_API_KEY')
            except (FileNotFoundError,KeyError):
                token=None
        if not token:
            st.info('배포 설정의 Secrets에 GEMINI_API_KEY를 등록하면 생성할 수 있습니다. 기본 전략 보고서는 키 없이 이용할 수 있습니다.')
        if st.button('요약 전송 및 추가 전략 생성',disabled=not token):
            try:
                with st.spinner('추가 전략 작성 중'):
                    answer=generate(context,token.strip())
                    if not answer:
                        raise ValueError()
                    st.session_state['suggestion']=(identity,answer)
            except urllib.error.HTTPError as exc:
                # 원문, 요청 헤더 및 키는 출력하지 않고 서비스 상태 번호만 구분한다.
                reason = {400:'요청 형식 또는 키가 유효하지 않습니다.',
                          401:'인증 정보를 확인하세요.',403:'키의 접근 권한 또는 사용 제한을 확인하세요.',
                          404:'현재 모델을 이 키로 사용할 수 없습니다.',
                          429:'호출 한도나 사용 가능 할당량을 확인하세요.',
                          503:'서비스가 일시적으로 혼잡합니다.'}
                st.warning(f'Gemini 요청 실패 (HTTP {exc.code}) · '+reason.get(exc.code,'잠시 후 다시 시도하세요.'))
            except (TimeoutError, urllib.error.URLError):
                st.warning('Gemini 연결 지연 또는 시간 초과입니다. 잠시 후 다시 시도하세요.')
            except (KeyError, IndexError, ValueError):
                st.warning('Gemini가 완성된 검토안을 반환하지 않았습니다. 기본 보고서는 이용 가능합니다.')
            except Exception:
                st.warning('추가 전략 처리 중 오류가 발생했습니다. 기본 보고서는 이용 가능합니다.')
    saved=st.session_state.get('suggestion')
    ai=saved[1] if saved and saved[0]==identity else ''
    if ai:
        st.caption('Gemini 초안 · 실제 계약 전 내용 검토 필요')
        st.text(ai)
    # 사용자 입력과 AI 응답을 HTML로 실행하지 않고 텍스트로만 출력한다.
    esc=html.escape
    def items(rows):
        return ''.join('<p>'+esc(str(row))+'</p>' for row in rows)
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
    <style>body{{font:16px/1.6 sans-serif;color:#233756;max-width:800px;margin:40px auto}}h2{{color:#214880}}@media print{{button{{display:none}}}}</style>
    <body><button onclick="window.print()">인쇄</button><h1>거래 전략 보고서</h1>
    <p>{esc(entry['name'])} · {esc(verdict)} · 모델 위험점수 {analysis['score']:.2%}</p>
    <p>{esc(strategy['headline'])}</p>
    <p>노랑 {analysis['ty']:.2%} / 빨강 {analysis['tr']:.2%} · 거래액 {amount:,.2f}만 원 · 마진 {cost['margin']:.2%} · 손실률 {cost['loss_rate']:.2%} · 손실 감소 {cost['yellow_loss_cut']:.2%} · 이탈률 {cost['yellow_churn']:.2%}</p>
    <h2>거래 조건과 근거</h2>{items(reasons)}{items(' · '.join(row) for row in strategy['terms'])}
    {items(' · '.join(row) for row in strategy['weak'])}
    <h2>선금 협상 예시</h2><p>선금 {advance}% ({upfront:,.2f}만 원) · 잔액 {exposure:,.2f}만 원 · 부도 시 가정 손실 {downside:,.2f}만 원</p>
    <p>{note}</p><!--page--><h2>단계별 실행 계획</h2>{items(' · '.join(row) for row in steps)}
    {('<h2>Gemini 추가 전략 · 검토용 초안</h2>'+items(ai.splitlines())) if ai else ''}
    <p>미국 상장사 마지막 관측연도 기반 모의 진단입니다. 실제 미수금 회수 확률을 의미하지 않습니다. 결제 이력과 신용자료를 함께 검토하세요.</p></body></html>"""
