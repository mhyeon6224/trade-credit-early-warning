"""튼튼 돼지저금통 & 방패 마스코트 (인라인 SVG). 부도 1건 손실을 막아 내 돈을 지킨다는 뜻."""

PINK, PINK2, DEEP, GOLD, NAVY, BLUE = '#F9B4CF', '#F48FB1', '#C2185B', '#FBBF24', '#1B2A59', '#3568D4'


def _pig(x=0, y=0, s=1.0, extra=''):
    """정면을 보는 통통한 분홍 돼지저금통(금화 배지 포함). extra는 몸 위에 덧그릴 요소."""
    return f'''<g transform="translate({x},{y}) scale({s})">
  <polygon points="52,52 64,22 82,46" fill="{PINK2}" stroke="{DEEP}" stroke-width="3" stroke-linejoin="round"/>
  <polygon points="148,52 136,22 118,46" fill="{PINK2}" stroke="{DEEP}" stroke-width="3" stroke-linejoin="round"/>
  <rect x="58" y="128" width="20" height="26" rx="8" fill="{PINK2}" stroke="{DEEP}" stroke-width="3"/>
  <rect x="122" y="128" width="20" height="26" rx="8" fill="{PINK2}" stroke="{DEEP}" stroke-width="3"/>
  <ellipse cx="100" cy="96" rx="68" ry="54" fill="{PINK}" stroke="{DEEP}" stroke-width="3"/>
  <rect x="86" y="44" width="28" height="6" rx="3" fill="{DEEP}" opacity=".55"/>
  <circle cx="78" cy="86" r="6.5" fill="#3B2A3A"/><circle cx="80" cy="84" r="2" fill="#fff"/>
  <circle cx="122" cy="86" r="6.5" fill="#3B2A3A"/><circle cx="124" cy="84" r="2" fill="#fff"/>
  <circle cx="62" cy="104" r="8" fill="#FF7EB0" opacity=".45"/><circle cx="138" cy="104" r="8" fill="#FF7EB0" opacity=".45"/>
  <ellipse cx="100" cy="108" rx="21" ry="14" fill="{PINK2}" stroke="{DEEP}" stroke-width="2.5"/>
  <ellipse cx="93" cy="108" rx="3.5" ry="5" fill="{DEEP}"/><ellipse cx="107" cy="108" rx="3.5" ry="5" fill="{DEEP}"/>
  <circle cx="58" cy="128" r="12" fill="{GOLD}" stroke="#B45309" stroke-width="2.5"/>
  <text x="58" y="133" font-size="13" font-weight="800" text-anchor="middle" fill="#92400E">₩</text>
  {extra}
</g>'''


def _shield(x, y, s=1.0):
    return (f'<g transform="translate({x},{y}) scale({s})"><path d="M0,0 L30,-8 L60,0 L60,26 C60,48 30,62 30,62 C30,62 0,48 0,26 Z" '
            f'fill="{BLUE}" stroke="{NAVY}" stroke-width="3"/><path d="M16,26 L27,37 L45,16" fill="none" stroke="#fff" stroke-width="6" '
            'stroke-linecap="round" stroke-linejoin="round"/></g>')


def svg(kind, size=150):
    """kind: hero(신호등 건너는 저금통) / green(근육 저금통) / yellow(자물쇠 보물상자) / red(금 간 저금통 + 반창고 + 우산)."""
    if kind == 'hero':
        body = ''.join(f'<rect x="{10 + i * 34}" y="178" width="22" height="10" rx="3" fill="#fff" opacity=".85"/>' for i in range(8))
        body += ('<rect x="262" y="40" width="8" height="140" rx="3" fill="#CBD5E1"/><rect x="246" y="14" width="40" height="88" rx="10" fill="#1F2937"/>'
                 '<circle cx="266" cy="32" r="9" fill="#4B5563"/><circle cx="266" cy="58" r="9" fill="#4B5563"/>'
                 '<circle cx="266" cy="84" r="10" fill="#22C55E"/><circle cx="266" cy="84" r="15" fill="#22C55E" opacity=".25"/>')
        body += _pig(20, 10, 1.0) + _shield(170, 92, 0.9)
        vb, w = '0 0 300 195', size * 2
    elif kind == 'green':
        arm = '<text x="180" y="100" font-size="44" text-anchor="middle">💪</text>'
        body = _pig(10, 18, 0.9, '') + arm + '<text x="186" y="30" font-size="22" text-anchor="middle">✨</text>' + _shield(6, 118, 0.6)
        vb, w = '0 0 210 180', size
    elif kind == 'yellow':
        body = (f'<rect x="30" y="80" width="150" height="80" rx="10" fill="#B45309" stroke="#78350F" stroke-width="3"/>'
                f'<path d="M30,84 C30,40 180,40 180,84 Z" fill="#D97706" stroke="#78350F" stroke-width="3"/>'
                f'<rect x="30" y="80" width="150" height="12" fill="{GOLD}" stroke="#78350F" stroke-width="2"/>'
                f'<rect x="58" y="50" width="12" height="110" fill="{GOLD}" opacity=".9"/><rect x="140" y="50" width="12" height="110" fill="{GOLD}" opacity=".9"/>'
                f'<path d="M92,96 L92,84 C92,70 118,70 118,84 L118,96" fill="none" stroke="#6B7280" stroke-width="6"/>'
                f'<rect x="84" y="94" width="42" height="34" rx="7" fill="{GOLD}" stroke="#92400E" stroke-width="3"/>'
                f'<circle cx="105" cy="108" r="5" fill="#78350F"/><rect x="103" y="110" width="4" height="10" fill="#78350F"/>'
                f'<circle cx="40" cy="40" r="10" fill="{GOLD}" stroke="#B45309" stroke-width="2"/><circle cx="172" cy="34" r="8" fill="{GOLD}" stroke="#B45309" stroke-width="2"/>')
        vb, w = '0 0 210 180', size
    else:
        crack = (f'<polyline points="92,52 102,70 90,82 104,96 94,110" fill="none" stroke="#7F1D1D" stroke-width="3.5" stroke-linejoin="round"/>'
                 f'<g transform="rotate(-28 118 70)"><rect x="98" y="62" width="42" height="15" rx="6" fill="#FDE68A" stroke="#B45309" stroke-width="2"/>'
                 f'<circle cx="113" cy="69.5" r="1.6" fill="#B45309"/><circle cx="119" cy="69.5" r="1.6" fill="#B45309"/><circle cx="125" cy="69.5" r="1.6" fill="#B45309"/></g>')
        rain = ''.join(f'<line x1="{x}" y1="{y}" x2="{x - 4}" y2="{y + 12}" stroke="#60A5FA" stroke-width="3" stroke-linecap="round"/>'
                       for x, y in [(12, 20), (30, 6), (190, 14), (204, 34), (14, 54), (200, 64)])
        umb = (f'<path d="M40,58 C40,8 176,8 176,58 C164,48 150,48 140,58 C128,48 112,48 108,58 C96,48 80,48 72,58 C60,48 50,48 40,58 Z" '
               f'fill="{BLUE}" stroke="{NAVY}" stroke-width="3"/><line x1="108" y1="16" x2="108" y2="8" stroke="{NAVY}" stroke-width="4"/>')
        body = rain + _pig(18, 46, 0.86, crack) + umb
        vb, w = '0 0 215 185', size
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="{w}" role="img" aria-label="{kind}">{body}</svg>'


if __name__ == '__main__':   # assets/에 파일로도 저장
    from pathlib import Path
    out = Path(__file__).with_name('assets'); out.mkdir(exist_ok=True)
    for k in ['hero', 'green', 'yellow', 'red']:
        (out / f'mascot_{k}.svg').write_text(svg(k), encoding='utf-8')
    print('saved', sorted(p.name for p in out.glob('*.svg')))


def img(kind, size=150):
    """Streamlit 마크다운은 SVG의 path를 지우므로 data URI 이미지로 넣는다."""
    import base64
    w = size * 2 if kind == 'hero' else size
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg(kind, size).encode()).decode()}" width="{w}" alt="{kind} 마스코트">'
