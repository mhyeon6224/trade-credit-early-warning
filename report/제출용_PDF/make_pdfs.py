# 제출용 PDF 만들기. 저장소 맨 위 폴더에서 실행: python report/제출용_PDF/make_pdfs.py
# 노트북 3개(실행 결과 포함) + 코드(app.py, features.py) + 발표 PPT를 PDF로 만든다.
# 필요: Chrome(또는 Edge), PowerPoint(Windows). 노트북은 이미 실행된 상태 그대로 변환한다.
import html, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'report' / '제출용_PDF'
BROWSERS = [r'C:\Program Files\Google\Chrome\Application\chrome.exe',
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe']
BROWSER = next(b for b in BROWSERS if os.path.exists(b))
TMP = Path(tempfile.mkdtemp())


def html_to_pdf(src, dst):
    # 브라우저 인쇄로 PDF를 만든다 (한글 글꼴은 Windows 글꼴을 그대로 씀)
    subprocess.run([BROWSER, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={dst}', Path(src).as_uri()], check=True, capture_output=True)
    print('PDF', dst.name)


# 1) 노트북 -> HTML -> PDF
for nb in ['00_목표설정', '01_데이터탐색', '02_모델링']:
    subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'html', str(ROOT / f'{nb}.ipynb'),
                    '--output-dir', str(TMP)], check=True, capture_output=True)
    h = TMP / f'{nb}.html'
    # 긴 코드 줄이 PDF 오른쪽에서 잘리지 않게 줄바꿈하고, 그림은 쪽 너비에 맞춘다
    wrap = '<style>pre{white-space:pre-wrap!important;word-break:break-all} img{max-width:100%!important;height:auto}</style></head>'
    h.write_text(h.read_text(encoding='utf-8').replace('</head>', wrap, 1), encoding='utf-8')
    html_to_pdf(h, OUT / f'{nb}.pdf')

# 2) 코드 파일 -> 줄 번호 붙인 HTML -> PDF 하나
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
fmt = HtmlFormatter(linenos='inline', style='default')
body = ''.join(f'<h2>{name}</h2>' + highlight((ROOT / name).read_text(encoding='utf-8'), PythonLexer(), fmt)
               for name in ['app.py', 'features.py'])
page = (f'<html><head><meta charset="utf-8"><title>코드</title><style>{fmt.get_style_defs(".highlight")}'
        'body{font-family:"Malgun Gothic",sans-serif} pre{font-family:Consolas,"Malgun Gothic",monospace;font-size:9pt;'
        'white-space:pre-wrap;word-break:break-all} h2{page-break-before:always} h2:first-of-type{page-break-before:auto}'
        f'</style></head><body><h1>{html.escape("거래처 부도 조기경보 — 앱 코드")}</h1>{body}</body></html>')
(TMP / 'code.html').write_text(page, encoding='utf-8')
html_to_pdf(TMP / 'code.html', OUT / '코드_app_features.pdf')

# 3) 발표 PPT -> PDF (PowerPoint)
pptx = ROOT / 'report' / '거래처_부도_조기경보_보고서.pptx'
ps = (f"$pp=New-Object -ComObject PowerPoint.Application; $p=$pp.Presentations.Open('{pptx}',$true,$false,$false); "
      f"$p.SaveAs('{OUT / '거래처_부도_조기경보_보고서.pdf'}',32); $p.Close(); $pp.Quit()")
subprocess.run(['powershell', '-NoProfile', '-Command', ps], check=True)
print('PDF 거래처_부도_조기경보_보고서.pdf')
