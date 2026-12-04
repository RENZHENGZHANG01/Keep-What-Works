"""Writes figs_src/fig_searchspace.tex (the edit-space diagram, Fig. 2) with the success@B numbers of panel c read from ../data/results.json."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, math, sys
sys.path.insert(0,'../scripts'); from kwwjson import jpath
d=json.load(open(jpath('results.json'))); B=d['B']
def g(k,b): return d['curves'][k]['mean'][B.index(b)]
bok='bot' if '40|bot|n|main' in d['curves'] else 'bo'
Bs=[2,5,20,40]; ed=[g('40|qwen_drl|n|main',b) for b in Bs]; bv=[g(f'40|{bok}|n|main',b) for b in Bs]
L=[]
L.append(r"""\documentclass[border=0pt]{standalone}
\input{common.tex}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (6.75,2.2);""")
# panel a
L.append(r"""\node[anchor=west,font=\fontsize{7}{8}\selectfont\bfseries] at (0,2.1) {a};\node[anchor=west] at (0.1,2.1) {parent and fragment library};
% backbone
\draw[ink,line width=.9pt] (0.12,1.2) -- (0.38,1.36) -- (0.64,1.2) -- (0.90,1.36) -- (1.16,1.2);
\draw[ink,line width=.6pt] (0.06,1.02) -- (0.03,1.02) -- (0.03,1.52) -- (0.06,1.52);
\draw[ink,line width=.6pt] (1.22,1.02) -- (1.25,1.02) -- (1.25,1.52) -- (1.22,1.52);
\node[font=\fontsize{6.4}{7}\selectfont\itshape] at (1.31,1.0) {$_n$};
\foreach \x/\y/\dy/\k in {0.38/1.36/1/1,0.64/1.2/-1/2,0.90/1.36/1/3,1.16/1.2/-1/4}{
  \draw[ink,line width=.7pt] (\x,\y) -- (\x,{\y+\dy*0.27});
  \draw[qb,line width=.7pt,fill=white] (\x,{\y+\dy*0.34}) circle (0.075);
  \node[font=\fontsize{6.4}{7}\selectfont\bfseries,text=qb] at (\x,{\y+\dy*0.34}) {\k};
}
\node[align=left,anchor=north west] at (0.0,0.82) {editable sites $s_1,\dots,s_n$\\$n\le 8$ per parent (mean 4.2)};
% library
\node[anchor=south] at (1.88,1.93) {library $\mathcal F$, $m=40$};
\foreach \i/\t in {0/{--F},1/{--OMe},2/{--CN},3/{--Ph},4/{--CF$_3$}}{
  \node[box,minimum width=0.5in,minimum height=0.17in,font=\fontsize{6.4}{7}\selectfont] at (1.88,{1.78-0.2*\i}) {\t};}
\node[anchor=north] at (1.88,0.94) {$\vdots$};
\node[anchor=north,align=center] at (1.88,0.86) {+35 more};
\draw[arr] (1.62,1.5) to[bend right=15] (1.0,1.7);\node[font=\fontsize{6.2}{7}\selectfont,text=ink2,anchor=south] at (1.33,1.66) {edit $(s,f)$};
\node[align=left,anchor=north west] at (0.0,0.5) {an edit swaps the side chain at one\\unused site for a fragment;\\$nm+1$ actions with the stop};
""")
# panel b: tree
levels=[5,9,15,25]; xs=[3.1,3.65,4.2,4.75]; span=[0.8,1.2,1.45,1.55]; cy=1.12
pos=[]
for k,(n,x,s) in enumerate(zip(levels,xs,span)):
    ys=[cy+s/2-s*i/(n-1) for i in range(n)]; pos.append([(x,y) for y in ys])
par=lambda k,i: int(i*levels[k-1]/levels[k]) if k>0 else None
chain=[2,4,7]
rad=[0.028,0.022,0.017,0.011]
L.append(r"""\node[anchor=west,font=\fontsize{7}{8}\selectfont\bfseries] at (2.45,2.1) {b};\node[anchor=west] at (2.55,2.1) {edit tree of one parent};""")
L.append(r"\fill[ink] (2.62,%.3f) circle (0.04); \node[anchor=east] at (2.56,%.3f) {$x_0$};"%(cy,cy))
for i in range(levels[0]):
    x,y=pos[0][i]; L.append(r"\draw[rg,line width=.35pt] (2.62,%.3f) -- (%.3f,%.3f);"%(cy,x,y))
for k in range(1,4):
    for i in range(levels[k]):
        p=pos[k-1][par(k,i)]; x,y=pos[k][i]; L.append(r"\draw[rg,line width=.3pt] (%.3f,%.3f) -- (%.3f,%.3f);"%(p[0],p[1],x,y))
for k in range(4):
    for i in range(levels[k]):
        x,y=pos[k][i]; L.append(r"\fill[rg] (%.3f,%.3f) circle (%.3f);"%(x,y,rad[k]))
# chain highlight
pts=[(2.62,cy)]+[pos[k][chain[k]] for k in range(3)]
for a,b in zip(pts[:-1],pts[1:]): L.append(r"\draw[qb,line width=1.3pt] (%.3f,%.3f) -- (%.3f,%.3f);"%(a[0],a[1],b[0],b[1]))
for k in range(3):
    x,y=pos[k][chain[k]]; L.append(r"\fill[qb] (%.3f,%.3f) circle (0.04); \node[font=\fontsize{6.2}{7}\selectfont\bfseries,text=qb,anchor=south west,xshift=1pt,yshift=1pt] at (%.3f,%.3f) {$q_%d$};"%(x,y,x,y,k+1))
x,y=pos[2][chain[2]]
L.append(r"\node[font=\fontsize{8}{8}\selectfont,text=white] at (%.3f,%.3f) {\scalebox{.55}{$\checkmark$}};"%(x,y))
cnt=[160,9600,256000,2560000]
for k in range(4):
    x=xs[k]; L.append(r"\node[align=center] at (%.3f,0.27) {%d edit%s};\node[align=center,font=\fontsize{6.6}{7.4}\selectfont\bfseries] at (%.3f,0.15) {%s};"%(x,k+1,'' if k==0 else 's',x,f"{cnt[k]:,}".replace(',','{,}')))
L.append(r"\node[align=center,font=\fontsize{6.2}{7}\selectfont,text=ink2] at (3.92,0.03) {structures at level $j$: $\binom{n}{j}m^j$, here $n=4$, $m=40$};")
L.append(r"\node[text=qb,align=left,anchor=west,font=\fontsize{6.2}{7}\selectfont] at (3.75,2.1) {\textbf{a solving chain: 3 queries}};")
# panel c
L.append(r"""\node[anchor=west,font=\fontsize{7}{8}\selectfont\bfseries] at (5.3,2.1) {c};\node[anchor=west] at (5.4,2.1) {budget $B$ vs. one-edit level};
\node[anchor=west,align=left] at (5.38,1.9) {160 one-edit structures};
\draw[ink2,line width=.6pt] (5.4,1.78) rectangle (6.25,1.84);
""")
sc=0.85/160
L.append(r"\node[anchor=west,font=\fontsize{6.2}{7}\selectfont,text=ink2] at (5.4,1.55) {queries};\node[anchor=west,font=\fontsize{6.2}{7}\selectfont,text=qb] at (5.95,1.55) {editor};\node[anchor=west,font=\fontsize{6.2}{7}\selectfont,text=bo] at (6.35,1.55) {BO};")
for i,(b,e,v) in enumerate(zip(Bs,ed,bv)):
    y=1.33-0.2*i
    L.append(r"\node[anchor=east] at (5.55,%.3f) {$B=%d$};"%(y,b))
    L.append(r"\fill[ink2] (5.6,%.3f) rectangle (%.3f,%.3f);"%(y-0.035,5.6+b*sc*0.0+max(0.01,b*0.85/160),y+0.035))
    L.append(r"\node[anchor=west,text=qb,font=\fontsize{6.6}{7.4}\selectfont\bfseries] at (5.95,%.3f) {%.2f};\node[anchor=west,text=bo,font=\fontsize{6.6}{7.4}\selectfont\bfseries] at (6.35,%.3f) {%.2f};"%(y,e,y,v))
L.append(r"\draw[ink2,line width=.4pt] (5.4,1.45) -- (6.7,1.45);")
L.append(r"""\node[anchor=north west,align=left,font=\fontsize{6.2}{7}\selectfont,text=ink2] at (5.4,0.48) {bars: share of the one-edit level\\covered by $B$ queries;\\numbers: success$@B$};""")
L.append(r"\end{tikzpicture}\end{document}")
open('fig_searchspace.tex','w').write("\n".join(L))
print(ed,bv)
