# 🚦 거래처 부도 조기경보

중소기업 사장님이 **외상·어음 거래를 하기 전에** 상대 기업의 재무 안정성으로 부도 위험을 보고,
**오분류 비용**(못 받는 손실 vs 놓친 이익)을 고려해 🟢 거래 / 🟡 선금·담보 요구 / 🔴 보류 를 권하는 Streamlit 웹앱.

AI 비즈니스 최종 챌린지(AI Business Challenge 2027) 과제 · 경영학과 202543177 문지현

**배포 앱**: https://mhyeon6224-trade-credit-early-warning.streamlit.app/ (비밀번호 `kmis`)

앱 구성: **거래처 진단** 탭(이용 안내 → ① 데이터 입력(예시 기업·직접 입력·CSV 일괄 업로드) → ② 재무 분석(질문 5가지·지표 15개) → ③ 신호등 결과(게이지·기대손익) → ④ 거래 전략(선금·담보·한도·결제기한·재점검 주기, 우선 확인할 지표) → ⑤ 보고서(PDF·HTML 다운로드, 목록 요약 CSV))과 **분석 과정·성과** 탭(분석 과정 · 정책 비교 · 모델 성과와 한계). PDF 보고서는 PyMuPDF로 만든다.

## 먼저 읽을 문서 (VS Code에서 열고 Ctrl+Shift+V로 미리보기)

| 문서 | 내용 |
|---|---|
| [`report/목표_설정.md`](report/목표_설정.md) | `00_목표설정.ipynb`과 같은 내용: 도입 배경(수업에서 배운 어음 이야기, 신용조회 비용), 이 데이터가 무엇인지, 우리가 재려는 것, 검증 범위, 분석 순서 |
| [`report/변수_선정_근거.md`](report/변수_선정_근거.md) | 지표 15개를 고른 이유와 출처 (1차 선정 → 자료 조사·데이터 점검 → 최종 15개) |
| [`report/보고서_초안.md`](report/보고서_초안.md) | 보고서 장별 초안과 수치 |
| 발표 PPT | 미리캔버스에서 제작, PDF는 미리캔버스에서 내려받음 (대본: [`report/발표_대본.md`](report/발표_대본.md), 앱 화면: `report/앱화면/`, `report/app_screens/`) |
| [`report/내가_설명할_것.md`](report/내가_설명할_것.md) | 발표 때 직접 설명할 판단 14가지 |

## 파일 구성

| 파일 | 내용 |
|---|---|
| `00_목표설정.ipynb` | 목표 설정: 도입 배경, 거래처 재무상태와 외상대금의 연결, 데이터 설명, 재고 싶은 것, 검증 범위 |
| `01_데이터탐색.ipynb` | 데이터 검증, 부도 라벨 재정의, 재무비율·윈저라이징, 부도/정상 비교, 시간순 분할 계획 |
| `02_모델링.ipynb` | 변수 선정 근거, 단순 정책·로지스틱 회귀·의사결정나무·랜덤포레스트·신경망 비교, 비용 기반 신호등 기준값, 민감도, 최종 평가 |
| `features.py` | 노트북과 앱이 같이 쓰는 전처리·비용 계산 함수 (보고서 숫자와 앱 숫자를 일치시키기 위함) |
| `app.py` | Streamlit 앱 |
| `data/american_bankruptcy.csv` | 원본 데이터 |
| `outputs/` | 학습된 모델, 기준값, 성과표, 그래프 |
| `참고자료/` | 초기 검토 기록 (1차 선정 지표 목록, 주제·데이터 정리) — 앱·노트북은 읽지 않음 |

## 데이터

- Kaggle *US Company Bankruptcy Prediction Dataset* (utkarshx27, CC0) — 미국 NYSE·NASDAQ 상장사 8,971곳, 1999~2018, 78,682건
- 원 출처: Lombardo et al. (2022), *Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks*, Future Internet 14(8):244 · https://github.com/sowide/bankruptcy_dataset
- 원본 라벨은 부도 기업의 모든 연도가 `failed`로 되어 있어, 부도 기업의 **마지막 재무제표 연도만 1**(부도 직전 재무 상태)로 다시 정의했다.

## 로컬 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

비밀번호는 과제에서 지정한 값이다. 배포 시 Streamlit secrets에 `APP_PASSWORD`를 두면 그 값을 쓴다.

## Streamlit Community Cloud 배포

1. https://share.streamlit.io 에 GitHub 계정으로 로그인
2. **Create app** → 이 저장소, 브랜치 `main`, 파일 `app.py`
3. Advanced settings에서 Python 3.11 선택 (깨끗한 3.11 가상환경에서 `requirements.txt`만 설치해 앱 테스트를 통과함. 모델은 scikit-learn 1.9.0으로 저장 → 같은 버전 유지)
4. Deploy → 배포 주소: https://mhyeon6224-trade-credit-early-warning.streamlit.app/
