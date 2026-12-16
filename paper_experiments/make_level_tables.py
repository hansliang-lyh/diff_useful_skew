"""Per-level profile tables: level_profile/cpu_levels.csv, cpu_sections.csv, gpu_levels.csv (written by gpu_level_profile.py), profile_summary.csv"""
import re,csv,glob,os,collections
D=os.path.dirname(os.path.abspath(__file__))+'/level_profile/'
GROUP={'sync_choices':'fwd other','fanout_prep':'fwd other','data_skew':'fwd paths','slack_parallel':'fwd paths','slack_serial':'fwd paths (serial)','area':'fwd other','dslack_serial_max':'bwd paths (serial)','dslack_terms':'bwd paths','dslack_serial_sum':'bwd paths (serial)','dslack_grad':'bwd paths','d_data_skew':'bwd paths','d_delay':'bwd other','d_area':'bwd other','d_logits':'bwd other','zero_grad':'bwd other','adam_serial':'adam','adam_update':'adam'}
L=open(D+'cpu_levels.csv','w',newline=''); lw=csv.writer(L); lw.writerow('case,stage,threads,ctx,sweep,level,width,edges,ms_per_epoch'.split(','))
S=open(D+'cpu_sections.csv','w',newline=''); sw=csv.writer(S); sw.writerow('case,stage,threads,ctx,section,ms_per_epoch'.split(','))
tot={}
for f in sorted(glob.glob(D+'logs/cpu*_m*_*.log')):
    t,mode,case=re.match(r'.*/cpu(\d+)_m(\d)_(.*)\.log',f).groups()
    for l in open(f):
        m=re.match(r'\[PROF_TOTAL\] stage=(\S+) mode=(\d) threads=(\d+) epochs=(\d+) total_ms=([\d.]+)',l)
        if m: tot[(case,m[1],t,mode)]=float(m[5])
        m=re.match(r'\[PROF\] stage=(\S+) ctx=(\S+) section=(\S+) level=(-?\d+) width=(\d+) edges=(\d+) ms=([\d.]+)',l)
        if m and mode=='2':
            st,ctx,sec,lv,w,e,ms=m.groups()
            if int(lv)>=0: lw.writerow([case,st,t,ctx,sec,lv,w,e,ms])
            else: sw.writerow([case,st,t,ctx,sec,ms])
L.close();S.close()
w=csv.writer(open(D+'cpu_totals.csv','w',newline='')); w.writerow('case,stage,threads,total_ms_no_level_timing,total_ms_level_timing,difference_pct'.split(','))
for (c,s,t,m),v in sorted(tot.items()):
    if m=='0' and (c,s,t,'2') in tot: w.writerow([c,s,t,v,tot[(c,s,t,'2')],round(100*(tot[(c,s,t,'2')]/v-1),2)])
