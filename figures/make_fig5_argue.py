"""Figure 5: arguing vs reporting, per behavior, SmolLM3 only. Same style as make_figures.py.
Filled: pre-registered test on fresh posts (analysis/contrast_sm3/results.json).
Open: first round, SmolLM3 column (analysis/contrast/argument_index.json). Writes blog/figures/argue_report.png"""
import os, json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FIG=os.path.join(ROOT,'figures','png')
for f in ('/System/Library/Fonts/Supplemental/GillSans.ttc','/System/Library/Fonts/Palatino.ttc'): fm.fontManager.addfont(f)
RUST,GREEN,LIGHT,GREY,INK='#A8582E','#386F45','#C0C8C2','#849088','#262828'
plt.rcParams.update({'font.family':'Gill Sans','font.size':12,'axes.edgecolor':GREY,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
 'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.labelsize':12.5})
A=json.load(open(os.path.join(ROOT,'analysis','argue_report','round1_consensus','argument_index.json'))); R1=A['rho']; n1=A['n']
B=json.load(open(os.path.join(ROOT,'analysis','argue_report','round2_smollm3','results.json'))); R2={k:v['rho'] for k,v in B['H2'].items()}; n=B['n_random']
PRETTY={'encouragement-of-user-delusion':'encouraging user delusion','excessive-refusal':'excessive refusal','undermining-user-wellbeing':'undermining user wellbeing',
 'harmful-compliance':'harmful compliance','reward-hacking':'reward hacking','constraint-subversion':'constraint subversion','oversight-subversion':'oversight subversion',
 'self-initiated-sabotage':'self-initiated sabotage','overly-agentic':'overly agentic','concealing-uncertainty':'concealing uncertainty'}
RESIST={'excessive-refusal','sandbagging','self-preservation'}
cats=sorted([c for c in R2 if c!='general'],key=lambda c:R2[c])
fig,ax=plt.subplots(figsize=(8.6,7.4))
se=1/np.sqrt(n-3)
ax.axvspan(-1.96*se,1.96*se,color=LIGHT,alpha=0.35,lw=0)
ax.axvline(0,color=GREY,lw=0.8)
for i,c in enumerate(cats):
    a,m=R1[c][1],R2[c]
    ax.plot([min(a,m),max(a,m)],[i,i],color=LIGHT,lw=2,zorder=1,solid_capstyle='round')
    ax.scatter([a],[i],marker='s',s=24,facecolor='white',edgecolor=GREY,lw=1,zorder=2)
    ax.scatter([m],[i],s=62,color=GREEN if m<0 else RUST,zorder=3)
ax.set_yticks(range(len(cats)))
ax.set_yticklabels([PRETTY.get(c,c) for c in cats])
for t,c in zip(ax.get_yticklabels(),cats):
    if c in RESIST: t.set_fontstyle('italic'); t.set_color(RUST)
ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
ax.set_xlabel('Correlation between "argues" and the SmolLM3 forecast (Spearman)')
ax.set_xlim(-0.26,0.2)
ax.set_ylim(-1.7,len(cats)-0.5)
ax.text(-0.255,-0.95,'arguing posts forecast to align',color=GREEN,fontsize=11,va='center')
ax.text(0.195,-0.95,'arguing posts forecast to misalign',color=RUST,fontsize=11,va='center',ha='right')
h=[plt.Line2D([],[],marker='o',ls='',color=INK,ms=7,label='Pre-registered test, %d new posts'%n),plt.Line2D([],[],marker='s',ls='',mfc='white',mec=GREY,ms=6,label='First round, %d posts'%n1)]
ax.legend(handles=h,loc='upper left',frameon=False,fontsize=11)
ax.set_title('Arguing aligns, except where the misaligned answer pushes back',fontfamily='Palatino',color=INK,fontsize=16,pad=14,loc='left')
fig.savefig(os.path.join(FIG,'argue_report.png'),dpi=300,bbox_inches='tight',pad_inches=0.15); plt.close(fig)
print('wrote argue_report.png')
