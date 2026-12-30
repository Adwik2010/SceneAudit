"""Build a vector figure from curves.csv and two original confirmation rows."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

fonts = Path(reportlab.__file__).resolve().parent / "fonts"
pdfmetrics.registerFont(TTFont("Vera", str(fonts / "Vera.ttf")))
pdfmetrics.registerFont(TTFont("VeraBd", str(fonts / "VeraBd.ttf")))
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
INK, MUTED, LIGHT = "#16293B", "#41596B", "#CDD7DF"
A, B, JOIN = "#006C9A", "#B8366B", "#392C62"
PALETTE = {"both": "#00638C", "goal": "#B64700", "blind": "#65449A"}
TINT = {"both": "#C0E2F0", "goal": "#FBD9C1", "blind": "#DFD5F0"}
POLICIES = ["both", "goal", "blind"]
NAMES = ["Both images", "Goal only", "Neither"]


def text(x, y, s, size=8.4, bold=False, color=INK, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont("VeraBd" if bold else "Vera", size*.94)
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x, y, s)


def trace(points, color, width=1, dash=(), fill=False):
    c.saveState()
    c.setLineJoin(1)
    c.setLineWidth(width)
    c.setDash(dash)
    c.setStrokeColor(HexColor(color))
    c.setFillColor(HexColor(color))
    p = c.beginPath()
    p.moveTo(*points[0])
    for pt in points[1:]:
        p.lineTo(*pt)
    if fill:
        p.close()
    c.drawPath(p, stroke=int(not fill), fill=int(fill))
    c.restoreState()


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, fill=1, stroke=0)


def dot(x, y, color, r=2.5, outline="white", lw=.55):
    c.setFillColor(HexColor(color))
    c.setStrokeColor(HexColor(outline) if outline.startswith("#") else HexColor("#ffffff"))
    c.setLineWidth(lw)
    c.circle(x, y, r, fill=1, stroke=1)


def marker(x, y, i):
    if i == 0:
        dot(x,y,A,2.85)
    elif i == 1:
        box(x-2.85,y-2.85,5.7,5.7,"#ffffff")
        box(x-2.3,y-2.3,4.6,4.6,B)
    else:
        dot(x,y,JOIN,3)
        dot(x,y,"#FFFFFF",1.15,lw=0)


def example(rb):
    with np.load(HERE/"inputs.npz") as f:
        ix = np.searchsorted(f["row"], [761984, 765861])
        assert f["row"][ix].tolist() == [761984, 765861]
        assert f["episode"][ix].tolist() == [8284, 8327]
        assert np.isin(f["row"][ix], rb.load(rb.OUT, "confirmation")["idx"]).all()
        s, g, rgb = f["start"][ix], f["goal"][ix], f["rgb_goal"][ix].astype(int)
    policy = json.loads((rb.OUT / "policy.json").read_text())
    u = rb.goal_policy(rgb, policy)
    assert np.all(rgb == [81,79]) and np.array_equal(u[0], u[1])
    p = np.concatenate([s[:,None], rb.simulate(s, g, u, paths=True)], axis=1)
    dist = np.linalg.norm(p[0]-p[1], axis=1)
    assert np.flatnonzero(dist==0)[0] == 38 and np.all(p[:,38] == 21)
    inside = np.linalg.norm(p-g[:,None], axis=2) < 16
    assert not inside[:,:50].any() and inside[:,50].all()
    with (HERE/"pair.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step","command_x","command_y","x_A","y_A","x_B","y_B","separation"])
        for k in range(51):
            w.writerow([k, *(u[0,k-1] if k else ("","")), *p[0,k], *p[1,k], dist[k]])
    return p, g


def sequence(p, goal):
    text(1,254,"A   Two starts, identical goal-only commands",9.8,True)
    for i,(x,label) in enumerate([(253,"A"),(275,"B"),(297,"Both")]):
        marker(x, 257, i)
        text(x+5.5,254,label,8.2)
    dot(335,257,"#FFF2CE",4,"#BC7500",.9)
    text(342,254,"Goal region",8.2)
    for j,(t,label) in enumerate([(0,"Starts"), (12,"Wall contact"), (20,"Door passed"),
                                  (38,"Same corner"), (50,"First hit")]):
        x0, y0, scale = 1.7+j*80.2, 176, 71.5/204
        def point(pt):
            x,y=pt
            return (x0+(x-10)*scale, y0+(214-y)*scale)
        box(x0,y0,71.5,71.5,"#F4F7FA")
        # Exact locations of the rendered walls in the 224-pixel image.
        for x,y,w,h in [(10,10,204,4),(10,210,204,4),(10,10,4,204),(210,10,4,204),
                         (107,10,11,25),(107,64,11,150)]:
            box(*point((x,y+h)), w*scale, h*scale, "#475B6C")
        for k in range(2):
            dot(*point(goal[k]),"#FFF1CA",16*scale,"#BD7500",.85)
        paths = [[point(pt) for pt in series] for series in p]
        if t:
            for series, color in zip(paths, ["#52A3C1","#D87898"]):
                trace(series[:min(38,t)+1], color, 1.25)
        if t < 38:
            for i in range(2):
                marker(*paths[i][t], i)
        else:
            if t > 38:
                trace(paths[0][38:t+1],JOIN,1.55)
            marker(*paths[0][t],2)
        text(x0+35.75,165, f"{t}   {label}",8.05,True,align="center")
    trace([(1,158),(395,158)],LIGHT,.6)


def chart():
    with (HERE/"curves.csv").open() as f:
        scores = {(r["policy"], r["metric"], int(r["step"])): r for r in csv.DictReader(f)
                  if r["weight"] == "draw"}
    text(1,145,"B   Hit by each step",9.8,True)
    text(106,145,"1,990 confirmation episodes",8.4,color=MUTED)
    x = lambda t: 27 + 4.10*t
    y = lambda r: 25 + 108*r
    for pct in [0,25,50,75,100]:
        h = y(pct/100)
        trace([(x(0),h),(x(50),h)],LIGHT,.5)
        text(x(0)-2.7,h-2.65,str(pct)+"%",7.85,color=MUTED,align="right")
    for t in [0,10,20,25,30,40,50]:
        trace([(x(t),y(0)),(x(t),y(0)-2.2)],MUTED,.5)
        text(x(t),y(0)-10.5,str(t),8,color=MUTED,align="center")
    trace([(x(25),y(0)),(x(25),y(1))],"#8294A2",.7,(2,2))
    text(x(25),3.0,"Raw actions executed",8.5,align="center")
    def steps(name, field):
        out = [(x(0),y(0))]
        for t in range(1,51):
            out.extend([(x(t),out[-1][1]),(x(t),y(float(scores[name,"by",t][field])))])
        return out
    for name in POLICIES:
        trace(steps(name,"upper95")+steps(name,"lower95")[::-1],TINT[name],fill=True)
    for name in POLICIES:
        trace(steps(name,"rate"),PALETTE[name],1.55)
    for name, label, t, r in [("both","Both images",28,.875),("blind","Neither",29,.649),
                               ("goal","Goal only",28,.077)]:
        text(x(t),y(r),label,8.3,True,PALETTE[name])
    text(250,145,"C   Successful episodes",9.8,True)
    for xx, label, align in [(250,"Inputs","left"),(355,"By 50","right"),(393,"At 50","right")]:
        text(xx,128,label,8.6,True,align=align)
    trace([(250,123),(394,123)],INK,.7)
    for j,(name,label) in enumerate(zip(POLICIES,NAMES)):
        yy = 110-17*j
        text(250,yy,label,8.8,True,PALETTE[name])
        for xx,metric in [(355,"by"),(393,"at")]:
            text(xx,yy,format(int(scores[name,metric,50]["unweighted_count"]),","),9,align="right")
        trace([(250,yy-5),(394,yy-5)],LIGHT,.52)
    n = int(scores["goal","by",50]["unweighted_count"]) - int(scores["goal","by",49]["unweighted_count"])
    assert n == 1216
    text(250,52,"Goal only",8.7,True,PALETTE["goal"])
    text(250,40,f"In {n:,} episodes (61.1%), the",8.55)
    text(250,28,"first hit came on the last step.",8.55)


def main():
    global c
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extension", type=Path, default=HERE.parent / "extension")
    args=cli.parse_args()
    sys.path.insert(0, str(args.extension.resolve()))
    import room_blind as rb
    p, g = example(rb)
    c = Canvas(str(HERE/"trajectory.pdf"), pagesize=(396,264), invariant=1, initialFontName="Vera")
    c.setTitle("TwoRoom wall contact and cumulative success")
    c.setAuthor("Anonymous")
    sequence(p,g)
    chart()
    c.save()


if __name__ == "__main__":
    main()
