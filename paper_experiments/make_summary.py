"""Paper tables and figures, computed from the run logs only. Run: ../.venv/bin/python make_summary.py"""
import csv,glob,os,re,statistics as st,sys,collections
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.dirname(H); sys.path.insert(0,R+'/gpu')
from pathlib import Path
import speedup_table as T
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':T.INK2,'axes.grid':True,'grid.color':T.GRID,'grid.linewidth':.6,'axes.axisbelow':True})
OUT=Path(H)
def wcsv(name,hdr,rows):
    with open(OUT/name,'w',newline='') as f: w=csv.writer(f); w.writerow(hdr); w.writerows(rows)
def load(out,phase): return T.load_runs(Path(R)/out,phase,8)
def dirty(path_key):  # (phase,config,case,rep) -> max foreign cpu pct, from contamination.csv / contamination_rerun.csv
    return DIRTY.get(path_key,0.0)
DIRTY={}
for r in csv.DictReader(open(OUT/'contamination.csv')):
    if int(r['samples_with_cpu'])>0: DIRTY[('speedup_out',r['phase'],r['config'],r['case'],int(r['rep']))]=float(r['max_foreign_cpu'])
for r in csv.DictReader(open(OUT/'contamination_rerun.csv')):
    m=re.match(r'.*speedup_rerun/(\w+)/(\w+)/(\w+)\.r(\d)\.meta',r['run'])
    if m and int(r['n_samples'])>0: DIRTY[('speedup_rerun',m[1],m[2],m[3],int(m[4]))]=float(r['max_total_cpu_pct'])
D=lambda run,src,ph: DIRTY.get((src,ph,run['config'],run['case'],run['rep']),0.0)
med=lambda x: st.median(x) if x else None
fmt=lambda x,n=3: '' if x is None else round(x,n)

# --- table_threads
runs=load('speedup_out','threads'); rows=[]
for c in T.CASE_ORDER:
    for r in [x for x in runs if x['case']==c]:
        rows.append([c,r['config'],r['threads'],r['datapaths'],fmt(r['topo_ms']),fmt(r['size_ms']),fmt(r['topo_loop_ms']),fmt(r['size_loop_ms']),r['total_sec'],r['score'],
                     'NOT USABLE: foreign jobs, all 128 logical CPUs pinned' if r['config']=='cpu128' else ('128 SMT threads (2 per core)' if r['threads']==128 else '')])
wcsv('table_threads.csv','case config threads datapaths topology_ms_per_iter sizing_ms_per_iter gpu_topology_loop_ms gpu_sizing_loop_ms total_s score note'.split(),rows)
thr={(r['case'],r['config']):r for r in runs}

# --- table_throughput (13 cases)
tp=[dict(r,src='speedup_out') for r in load('speedup_out','throughput')]+[dict(r,src='speedup_rerun') for r in load('speedup_rerun','throughput')]
hdr='case paths set n_cpu n_gpu cpu_topo_med cpu_topo_min cpu_topo_max gpu_topo_med gpu_topo_min gpu_topo_max gpu_topo_loop_med gpu_topo_loop_min gpu_topo_loop_max topo_speedup_startup_included topo_speedup_loop_only cpu_size_med cpu_size_min cpu_size_max gpu_size_med gpu_size_min gpu_size_max gpu_size_loop_med gpu_size_loop_min gpu_size_loop_max size_speedup_startup_included size_speedup_loop_only'.split()
rows=[]; TP={}
for c in T.CASE_ORDER:
    for name,keep in (('all_original',lambda r:r['src']=='speedup_out'),('clean',lambda r:D(r,r['src'],'throughput')==0)):
        cp=[r for r in tp if r['case']==c and r['config']=='cpu64' and keep(r)]; gp=[r for r in tp if r['case']==c and r['config']=='gpu' and keep(r)]
        def s(rs,k): v=[r[k] for r in rs if r[k] is not None]; return [med(v),min(v),max(v)] if v else [None]*3
        ct,gt,gl=s(cp,'topo_ms'),s(gp,'topo_ms'),s(gp,'topo_loop_ms'); cs,gs,gsl=s(cp,'size_ms'),s(gp,'size_ms'),s(gp,'size_loop_ms')
        rows.append([c,cp[0]['datapaths'] if cp else '',name,len(cp),len(gp)]+[fmt(x) for x in ct+gt+gl]+[fmt(ct[0]/gt[0]),fmt(ct[0]/gl[0])]+[fmt(x) for x in cs+gs+gsl]+[fmt(cs[0]/gs[0]),fmt(cs[0]/gsl[0])])
        TP[(c,name)]=dict(P=cp[0]['datapaths'],ct=ct,gt=gt,gl=gl,cs=cs,gs=gs,gsl=gsl)
wcsv('table_throughput.csv',hdr,rows)

# --- table_full
fl=[dict(r,src='speedup_out') for r in load('speedup_out','full')]+[dict(r,src='speedup_rerun') for r in load('speedup_rerun','full')]
def optim(r,src):
    s=T.parse_log(Path(R)/src/'full'/r['config']/f"{r['case']}.r{r['rep']}.log")['stage']
    g=lambda k: s.get(k,{}).get('time_sec',0.0)
    return g('topology_interp')+g('topology_prob')+g('sizing_interp')+g('sizing_prob'), g('topology_project')+g('sizing_project'),g('area_recovery'),g('timing_cleanup'),g('load'),g('finalize')
rows=[];FULL={}
for c in T.CASE_ORDER:
    for cfg in ('cpu64','gpu'):
        rs=[r for r in fl if r['case']==c and r['config']==cfg]
        for r in rs:
            o,p,a,cl,l,w=optim(r,r['src']); d=DIRTY.get((r['src'],'full',cfg,c,r['rep']),0)
            rows.append([c,r['datapaths'],cfg,'rerun' if r['src']=='speedup_rerun' else 'original',fmt(o),fmt(p),fmt(a),fmt(cl),fmt(l),fmt(w),fmt(r['total_sec']),r['total_sec']>600,r['score'],d,
                         'other-user CPU samples during run' if d else ''])
            FULL.setdefault((c,cfg),[]).append((r,o))
wcsv('table_full.csv','case paths config run optimization_s projection_s area_recovery_s cleanup_s load_s write_s end_to_end_s exceeds_600s score max_foreign_cpu_pct note'.split(),rows)

# --- table_determinism
rows=[]
for c in ('benchmark16','benchmark19'):
    for m in ('det','nondet'):
        h=[open(OUT/f'determinism/{m}/r{i}/{c}.sha256').read() for i in (1,2,3)]
        for s in ('topology_interp','sizing_interp','sizing_prob'):
            v=[float(re.search(r'\[train\] %s done: [\d.]+s \(([\d.]+) ms'%s,open(OUT/f'determinism/{m}/r{i}/{c}.log').read())[1]) for i in (1,2,3)]
            rows.append([c,m,s,med(v),min(v),max(v),len(set(h))==1,'16 hashes per run, sha256 of best_*.npy and final structure'])
        # cross-setting: hash set equality handled below
    same=len({open(OUT/f'determinism/{m}/r1/{c}.sha256').read() for m in ('det','nondet')})==1
    rows.append([c,'det vs nondet','all stages','','','',same,'hashes identical between settings'])
wcsv('table_determinism.csv','case setting stage median_ms_per_iter min_ms max_ms runs_identical note'.split(),rows)

# --- figures
C,G,INK=T.CPU_COLOR,T.GPU_COLOR,T.INK
def save(f,n): f.savefig(OUT/n,bbox_inches='tight'); plt.close(f)
# 1 time per iteration vs #paths
fig,ax=plt.subplots(1,2,figsize=(7,3),sharex=True)
for a,(t,kc,kg,kl,ttl) in zip(ax,(('topology','ct','gt','gl','Topology'),('sizing','cs','gs','gsl','Sizing'))):
    cs=[c for c in T.CASE_ORDER]; cs.sort(key=lambda c:TP[(c,'clean')]['P']); P=[TP[(c,'clean')]['P'] for c in cs]
    a.plot(P,[TP[(c,'clean')][kc][0] for c in cs],'-o',color=C,ms=4,lw=1.5,label='CPU, 64 threads')
    a.plot(P,[TP[(c,'clean')][kg][0] for c in cs],'-s',color=G,ms=4,lw=1.5,label='GPU (with start-up)')
    a.plot(P,[TP[(c,'clean')][kl][0] for c in cs],'--',color=G,lw=1,label='GPU (loop only)')
    a.set(xscale='log',yscale='log',xlabel='timing paths',title=ttl)
    lo,hi=TP[('benchmark7','clean')]['P'],TP[('benchmark16','clean')]['P']
    a.axvspan(lo,hi,color='#999',alpha=.18,lw=0); a.text((lo*hi)**.5,a.get_ylim()[0]*1.15,'b7–b16',ha='center',fontsize=8,color=T.INK2)
ax[0].set_ylabel('ms per iteration'); ax[0].legend(frameon=False,loc='upper left')
save(fig,'fig_time_vs_paths.pdf')
# 2 thread scaling (cpu128 left out: contaminated)
fig,ax=plt.subplots(1,3,figsize=(7,2.6),sharey=False)
for a,c in zip(ax,('testcase4','benchmark16','benchmark19')):
    xs=[1,8,16,32,64]
    for k,ls,lab in (('topo_ms','-o','topology'),('size_ms','--s','sizing')):
        a.plot(xs,[thr[(c,f'cpu{x}')][k] for x in xs],ls,color=C,ms=4,lw=1.4,label='CPU '+lab)
        g=thr[(c,'gpu')][k.replace('_ms','_loop_ms')]; a.axhline(g,color=G,ls='-' if 'topo' in k else '--',lw=1.2,label='GPU '+lab+' (loop)')
    a.set(xscale='log',yscale='log',title=c,xlabel='CPU threads'); a.set_xticks(xs); a.set_xticklabels(xs); a.minorticks_off()
ax[0].set_ylabel('ms per iteration'); fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,-.1)); fig.tight_layout()
save(fig,'fig_thread_scaling.pdf')
# 3 full-run breakdown (rerun used where one exists)
parts=['topology','sizing','projection','area recovery','cleanup','load + write']; col=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#b5b5b5']
def brk(c,cfg):
    lst=FULL[(c,cfg)]; r,o=sorted(lst,key=lambda x:x[0]['src'])[-1]
    s=T.parse_log(Path(R)/r['src']/'full'/cfg/f"{c}.r{r['rep']}.log")['stage']; g=lambda k:s.get(k,{}).get('time_sec',0.0)
    tp=g('topology_interp')+g('topology_prob'); sz=g('sizing_interp')+g('sizing_prob')
    return [tp,sz,g('topology_project')+g('sizing_project'),g('area_recovery'),g('timing_cleanup'),g('load')+g('finalize')]
fig,axs=plt.subplots(1,2,figsize=(7,3.6),sharey=True)
cs=T.CASE_ORDER
for a,cfg,ttl in zip(axs,('cpu64','gpu'),('CPU, 64 threads','GPU')):
    left=[0]*len(cs); B=[brk(c,cfg) for c in cs]
    for i,p in enumerate(parts):
        v=[b[i] for b in B]; a.barh(cs,v,left=left,color=col[i],label=p,height=.65,edgecolor='white',lw=.6); left=[l+x for l,x in zip(left,v)]
    a.axvline(600,color=T.INK2,lw=1,ls=':'); a.set(title=ttl,xlabel='seconds')
axs[0].invert_yaxis(); axs[0].set_xlim(0,1700); axs[1].set_xlim(0,700); axs[0].text(620,6.2,'600 s limit',fontsize=8,color=T.INK2)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,-.04)); fig.tight_layout()
save(fig,'fig_full_breakdown.pdf')
# 4 per-level time vs width
Lc=list(csv.DictReader(open(OUT/'level_profile/cpu_levels.csv'))); Lg=list(csv.DictReader(open(OUT/'level_profile/gpu_levels.csv')))
fig,axs=plt.subplots(2,3,figsize=(7,4.6),sharex=True,sharey=True)
for j,c in enumerate(('testcase4','benchmark16','benchmark19')):
    for i,(sw,g) in enumerate((('fanout_level','levels:fanout_level'),('tree_level','levels:tree_level'))):
        a=axs[i,j]
        for t,m,cl in (('1','^','#00b894'),('64','o',C)):
            r=[x for x in Lc if x['case']==c and x['stage']=='topology_interp' and x['threads']==t and x['ctx']=='soft' and x['sweep']==sw]
            a.plot([int(x['width']) for x in r],[float(x['ms_per_epoch']) for x in r],m,color=cl,ms=3,label=f'CPU {t} thread'+('s' if t!='1' else ''))
        r=[x for x in Lg if x['case']==c and x['stage']=='topology_interp' and x['item']==g]
        a.plot([int(x['width']) for x in r],[float(x['median_ms']) for x in r],'s',color=G,ms=3,label='GPU (synchronized)')
        a.set(xscale='log',yscale='log',title=c if i==0 else '')
        if j==0: a.set_ylabel(('bottom-up ' if i==0 else 'top-down ')+'ms/level')
        if i==1: a.set_xlabel('nodes in level')
axs[0,0].legend(frameon=False,fontsize=8); fig.tight_layout(); save(fig,'fig_per_level.pdf')
print('done')
