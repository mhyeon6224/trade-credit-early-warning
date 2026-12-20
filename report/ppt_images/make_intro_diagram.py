# PPT 도입 그림: 어음 거래 구조 + 문제 -> 지금의 방법 -> 한계 -> 아이디어 (저장소 폴더에서 실행)
from PIL import Image, ImageDraw, ImageFont
import os
os.makedirs('report/ppt_images', exist_ok=True)
FD='C:/Windows/Fonts/'
def F(s,b=False): return ImageFont.truetype(FD+('malgunbd.ttf' if b else 'malgun.ttf'), s)
W,H=3532,1180
NAVY=(31,45,115); GREY=(89,89,89); LIGHT=(238,240,247); RED=(220,38,38); WHITE=(255,255,255); YEL=(234,179,8)
im=Image.new('RGB',(W,H),WHITE); d=ImageDraw.Draw(im)
def ctext(x,y,t,f,fill=NAVY):
    for i,l in enumerate(t.split('\n')):
        w=d.textlength(l,font=f); d.text((x-w/2,y+i*f.size*1.3),l,font=f,fill=fill)
def building(cx,top,w,h,color,label):
    d.rounded_rectangle((cx-w/2,top,cx+w/2,top+h),18,fill=color)
    cols,rows=4,4; ww=w/(cols*2+1); wh=h/(rows*2+2)
    for r in range(rows):
        for c in range(cols):
            x=cx-w/2+ww*(1+2*c); y=top+wh*(1+2*r)
            d.rectangle((x,y,x+ww,y+wh),fill=WHITE)
    d.rectangle((cx-ww*0.9,top+h-wh*1.9,cx+ww*0.9,top+h),fill=WHITE)
    d.rectangle((cx-w/2-30,top+h,cx+w/2+30,top+h+16),fill=color)
    ctext(cx,top+h+34,label,F(54,True),color)
def arrow(x1,x2,y,color,width=18):
    d.line((x1,y,x2,y),fill=color,width=width)
    s=1 if x2>x1 else -1
    d.polygon([(x2+s*46,y),(x2-s*6,y-40),(x2-s*6,y+40)],fill=color)
by=70; bh=330; bw=300
building(430,by,bw,bh,NAVY,'우리 회사 (납품 기업)')
building(1750,by,bw,bh,GREY,'거래처 (구매 기업)')
arrow(640,1500,by+90,NAVY); ctext(1070,by+10,'① 물건을 먼저 납품',F(50,True))
arrow(1540,680,by+250,YEL)
nx,ny=1070,by+175
d.rounded_rectangle((nx-95,ny-10,nx+95,ny+50),8,fill=WHITE,outline=YEL,width=6)
ctext(nx,ny-2,'어음',F(40,True),(150,110,0))
ctext(1070,by+290,'② 돈 대신 어음 (나중에 주겠다는 약속)',F(50,True),(150,110,0))
bx=2130
d.rounded_rectangle((bx,by-20,W-40,by+470),28,fill=(254,242,242),outline=RED,width=5)
ctext((bx+W-40)/2,by+10,'금융위기 때 생긴 일 (1997년)',F(56,True),RED)
lines=['거래처가 부도나면 어음은 휴지가 된다','→ 받을 돈을 못 받은 우리 회사도 자금난','→ 우리 회사의 어음도 부도 (연쇄부도)','은행의 어음할인도 53조 → 47조 원으로 줄어','만기 전에 현금으로 바꾸기도 어려웠다']
for i,l in enumerate(lines):
    d.text((bx+60,by+110+i*70),l,font=F(46,i<3),fill=(60,60,60) if i>=3 else NAVY)
fy=660; fh=440; gap=70; n=4; fw=(W-80-gap*(n-1))/n
steps=[('문제','외상·어음 거래는\n거래처의 신용에 기대는 거래','거래처가 쓰러지면\n나도 같이 흔들린다'),
       ('지금의 방법','유료 신용조회 보고서를\n돈을 내고 산다','건당 7,000~49,000원\n(KoDATA 기준)'),
       ('한계','거래처가 많은 중소기업은\n조회비가 쌓여 부담이 된다','모든 거래처를 매번\n조회하기 어렵다'),
       ('아이디어','공개된 재무제표로\n재무 건전성을 먼저 점검','위험 신호가 나온 곳만\n자세히 조회한다')]
for i,(h1,b1,b2) in enumerate(steps):
    x=40+i*(fw+gap); last=i==n-1
    d.rounded_rectangle((x,fy,x+fw,fy+fh),28,fill=NAVY if last else LIGHT)
    tc=WHITE if last else NAVY
    d.rounded_rectangle((x+40,fy+36,x+40+(d.textlength(h1,font=F(46,True))+60),fy+36+78),39,fill=YEL if last else NAVY)
    d.text((x+70,fy+50),h1,font=F(46,True),fill=NAVY if last else WHITE)
    for j,l in enumerate(b1.split('\n')): d.text((x+44,fy+150+j*70),l,font=F(52,True),fill=tc)
    for j,l in enumerate(b2.split('\n')): d.text((x+44,fy+310+j*56),l,font=F(40),fill=(220,225,245) if last else GREY)
    if not last:
        ax=x+fw+8; ay=fy+fh/2
        d.polygon([(ax,ay-34),(ax+54,ay),(ax,ay+34)],fill=NAVY)
im.save('report/ppt_images/intro_diagram.png')
