"""Run here with Python, pandas, PyMuPDF, Matplotlib and NumPy. Uses only existing summaries and artwork."""
import re, io, subprocess
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np, pandas as pd, pymupdf as m
src=Path(__file__).resolve().parents[2] / 'outputs' / 'manuscript'
for subdir in ['plots', 'figures_s1']:
 (src / subdir).mkdir(parents=True, exist_ok=True)
if not __debug__:
 raise RuntimeError('Run without -O to enable checks')
ink='#173550'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8.5,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#8394a5','axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False})
def read(f):return pd.read_csv(Path(__file__).with_name(f+'.tsv'),sep='\t',float_precision='round_trip')
def write(df,name):df.to_csv(src/(name+'.tsv'),sep='\t',index=False)
def panel(fig):
 b=io.BytesIO();fig.savefig(b,format='pdf');plt.close(fig);return m.open(stream=b.getvalue(),filetype='pdf')
def page(h,w=536.4):
 global doc,p
 doc=m.open();p=doc.new_page(width=w,height=h)
def put(d,y,a=0,b=None,x=0,l=0,r=None):
 box=m.Rect(l,a,r or d[0].rect.width,b or d[0].rect.height)
 p.show_pdf_page(m.Rect(x,y,x+box.width,y+box.height),d,0,clip=box)
def label(x,y,t,sz=10):
 p.insert_text((x,y),t,fontname='DVB',fontfile=mpl.font_manager.findfont(mpl.font_manager.FontProperties(weight='bold')),fontsize=sz,color=(.09,.21,.31))
def save(name):
 doc.subset_fonts();doc.save(src/(name+'.pdf'),garbage=4,deflate=True)
def erase(d,rects):
 a=d[0]
 for box in rects:a.add_redact_annot(m.Rect(*box),fill=False)
 a.apply_redactions(graphics=0,images=0)
q=Path(__file__).with_name('table_q_hit3.tex').read_text()
df=read('R05_external_macro')
sets=['lock1','lock2','GM12878','HepG2','cells','tissues']
names=['ENCODE 1','ENCODE 2','GM12878','HepG2','Cell lines','Tissues']
full=['ENCODE set 1','ENCODE set 2','GM12878','HepG2','FL-circAS cell lines','FL-circAS tissues']
units=[1414,1078,131,15,2987,4084]
models=['Random','CircCNNs RCM','G only','circPRIO (summary only)','circPRIO']
orig=['random','RCM','Gset','SUM-SET','circPRIO']
rows=[]
fig=plt.figure(figsize=(7.45,3.08))
ax=fig.add_axes([131/536.4,.14,398/536.4,.61])
ax.set(xlim=(-.5,5.5),ylim=(0,100),xticks=range(6),xticklabels=names,ylabel='Hit@3 (%)')
ax.tick_params(length=0,pad=5);ax.grid(axis='y',color='#d6e0e7',lw=.55)
for k in range(5):ax.axvline(k+.5,color='#e1e8ee',lw=.6)
for j,(model,mid) in enumerate(zip(models,orig)):
 v=df.query("population=='B' and weighting=='units' and model==@mid").set_index('cohort').loc[sets]
 assert v.units.tolist()==units
 table=[float(re.search(r'\d+\.\d',s)[0]) for s in next(t for t in q.splitlines() if t.startswith(model+' &')).split('&')[1:]]
 vals=v.Hit3.to_numpy()*100
 assert np.round(vals,1).tolist()==table[:2]+table[3:]
 for k,y in enumerate(vals):rows.append([full[k],units[k],model,mid,v.Hit3.iloc[k],y,'R05_external_macro.tsv / B / units / Hit3'])
 ax.scatter(np.arange(6)+(j-2)*.145,vals,c=['#76818c','#3268a7','#995690','#c55b17','#00796b'][j],marker=['D','s','^','v','o'][j],s=[20,33,40,40,45][j],edgecolor='white',linewidth=.45,zorder=4,label=['Random order','CircCNNs RCM','Gene architecture only','Regional summaries only','circPRIO'][j])
fig.legend(loc='upper center',bbox_to_anchor=(.51,.89),ncol=5,frameon=False,handletextpad=.18,columnspacing=1,fontsize=8.2)
write(pd.DataFrame(rows,columns=['evaluation_set','units','model','model_id','Hit3','percent','source']),'Fig4B')
a=read('Fig3_MRR').set_index('model').loc[['Random order','DeepCirCode','CircCNN','CircCNNs RCM','CircCNNs combined','circ2LO','JEDI-pair','CircNet (adapted)','CircDC (adapted)','circPRIO']].drop(columns='k562')
assert re.findall(r'\b0\.\d{3}\b',subprocess.check_output(['pdftotext','-layout',Path(__file__).parent/'legacy_inputs/Rev17_Fig4.pdf','-']).decode())==[f'{x:.3f}' for x in a.values.ravel()]
page(590);put(m.open(Path(__file__).parent/'legacy_inputs/Rev17_Fig4.pdf'),18);label(8,12,'A    Labeled candidate sets');put(panel(fig),368);label(8,380,'B    Complete candidate sets')
save('plots/Fig4')
g=read('modules').query("variant.str.startswith('G:')",engine='python').iloc[[1,4,0,2,3,6,7,5,9,8]].copy()
g.insert(0,'feature',['Downstream intron length','Exons spanned','Upstream intron length','Upstream flank (≤3 kb)','Downstream flank (≤3 kb)','Repeat, acceptor window','Repeat, donor window','Repeat, combined flanks','GC, donor window','GC, acceptor window'])
g['scope']='circPRIO / K562 list A / five outer folds / seed 20260910 / permuted minus reference / 95% component bootstrap'
write(g,'Fig6A')
def bars(v,names,col,lim):
 f=plt.figure(figsize=(7.45,3.15));ax=f.add_axes([.315,.16,.65,.755]);y=np.arange(len(v))
 ax.barh(y,v.delta,height=.58,color=col,xerr=np.vstack([v.delta-v.ci_low,v.ci_high-v.delta]),error_kw=dict(ecolor='#24394b',lw=.85,capsize=2,capthick=.8))
 ax.set(yticks=y,yticklabels=names,ylim=(len(y)-.5,-.5),xlim=lim,xlabel='Change in within-gene MRR')
 ax.set_axisbelow(True);ax.grid(axis='x',lw=.5,color='#d6e0e7');ax.axvline(0,color=ink,lw=.8);ax.tick_params(length=0,pad=4)
 return panel(f)
old=m.open(Path(__file__).parent/'legacy_inputs/Rev17_Fig6.pdf');erase(old,[(6,2,17,16),(6,173,17,187),(6,337,17,352)])
page(552);put(bars(g,g.feature,'#e46b35',(-.213,.01)),0);label(7.5,13,'A    Sensitivity to gene architecture feature permutation')
put(old,229,0,331);label(7.5,242,'B');label(7.5,412.5,'C')
save('plots/Fig6')
page(193);put(old,0,335,528);save('figures_s1/rank_changes')
v=read('modules').iloc[[2,5,4,3,6,1,7,8]]
s=m.open(Path(__file__).parent/'legacy_inputs/Rev17_figS_modules.pdf');erase(s,[(124,225,134,239),(370,225,381,239)])
page(397);put(bars(v,['Across-intron removed','All duplexes removed','Beyond 3 kb removed','Within 3 kb removed','Regional summaries zeroed','Within-intron removed','Overlap bias off','Token-type bias off'],'#347bc2',(-.12,.01)),0)
label(7.5,13,'A    Intron pairing controls');put(s,230,222);label(125,243,'B',9);label(372,243,'C',9)
save('figures_s1/figS_modules')
