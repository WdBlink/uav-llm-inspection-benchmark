"""Publication assets from a validated main analysis and source-bound traces."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,statistics,sys,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

RUN=Path(__file__).resolve().parents[1]
COND=('B0','B1','B2','B3-M1','B3-M2','B3-M3','B4-M1','B4-M2')
STRATA=('ID.L1','ID.L2','ID.L3','OOD.L2','OOD.L3')
COLORS=('#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#6D3A8A','#555555')
MARKERS=('o','s','^','D','v','P','X','*')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'axes.labelsize':7.2,'axes.titlesize':7.4,'xtick.labelsize':6.8,'ytick.labelsize':6.8,'legend.fontsize':6.4,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6,'savefig.dpi':300})
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
fmean=statistics.fmean


def save(fig,name):
    fig.savefig(OUT/'fig'/f'{name}.pdf')
    fig.savefig(OUT/'fig'/f'{name}.png',dpi=220)
    plt.close(fig)


def root_components(condition,field):
    return [v[condition][field] for v in comp['root_means'].values() if field in v[condition]]


def overall(condition,field): return fmean(root_components(condition,field))


def domain(condition,dom): return primary['domains'][dom]['level_macro_mean'][condition]


def figure3():
    fig,ax=plt.subplots(1,3,figsize=(7.16,2.55),gridspec_kw={'width_ratios':[1.05,1.1,.9]})
    for j,s in enumerate(STRATA):
        xs=[comp['stratum_means'][s][c]['Y'] for c in COND]
        ax[0].scatter(xs,np.arange(8)+(j-2)*.10,s=12,marker=('o','s','^','D','v')[j],label=s.replace('.',' '),color=('#0072B2','#4F96B4','#8CB4BD','#D55E00','#BD8B6D')[j])
    ax[0].set(yticks=range(8),yticklabels=COND,xlim=(0,1.03),xlabel='Level-stratum mean $Y$',title='(a) Complete quality comparison')
    ax[0].invert_yaxis();ax[0].grid(axis='x',alpha=.2)
    ax[0].legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.18),handletextpad=.2,columnspacing=.5)
    names=('architecture-M1','architecture-M2','classic-M1')
    for y,(dom,n) in enumerate((d,n) for d in ('ID','OOD') for n in names):
        c=primary['domains'][dom]['contrasts'][n];lo,hi=c['ci95_bounded_simultaneous_global6_bonferroni'];color='#0072B2' if dom=='ID' else '#D55E00'
        ax[1].plot([lo,hi],[y,y],color=color,lw=1);ax[1].plot(c['effect'],y,'o',ms=3,color=color)
    ax[1].set(yticks=range(6),yticklabels=[f'{d} {n}' for d in ('ID','OOD') for n in ('M1 arch.','M2 arch.','M1 vs B1')],xlim=(-1.03,1.03),xlabel='Paired root difference in $Y$',title='(b) Simultaneous 95% bounds')
    ax[1].invert_yaxis();ax[1].axvline(0,c='.5',ls='--',lw=.6);ax[1].grid(axis='x',alpha=.2)
    mat=[[overall(c,f) for f in ('C','S','D')] for c in COND]
    im=ax[2].pcolormesh(np.arange(4)-.5,np.arange(9)-.5,mat,vmin=0,vmax=1,cmap='cividis',shading='flat',rasterized=False)
    ax[2].set_xlim(-.5,2.5);ax[2].set_ylim(7.5,-.5)
    for i in range(8):
        for j in range(3):ax[2].text(j,i,f'{mat[i][j]:.2f}',ha='center',va='center',fontsize=6.2,color='white' if mat[i][j]<.45 else 'black')
    ax[2].set(xticks=range(3),xticklabels=['$C$','$S$','$D$*'],yticks=range(8),yticklabels=COND,title='(c) Delivery components')
    fig.subplots_adjust(left=.08,right=.985,bottom=.29,top=.88,wspace=.95)
    save(fig,'f3_main_results')


def figure4():
    fig,ax=plt.subplots(1,3,figsize=(7.16,2.65),gridspec_kw={'width_ratios':[1,1,.75]})
    groups=defaultdict(list)
    for e in traces['event_episodes']:
        for row in e['events']['rows']:
            if row['eligible']:
                groups[e['condition'],e['domain']].append(row)
    counts=[]
    for pane,endpoint,title in ((ax[0],'information_response','(a) Information response'),(ax[1],'recovery','(b) Delivered-quality recovery')):
        for i,c in enumerate(COND):
            for dom,color,offset in (('ID','#0072B2',-.11),('OOD','#D55E00',.11)):
                rr=groups[c,dom];observed=[];censored=[]
                for r in rr:
                    v=r[endpoint]; x=v['elapsed']/v['followup_horizon']
                    (censored if v['censored'] else observed).append(x)
                if observed:pane.scatter(observed,[i+offset]*len(observed),s=9,c=color,alpha=.40,linewidths=0,marker='o' if dom=='ID' else 's')
                if censored:pane.scatter([1]*len(censored),[i+offset]*len(censored),s=18,facecolors='none',edgecolors=color,linewidths=.6,marker='>')
                counts.append({'endpoint':endpoint,'condition':c,'domain':dom,'eligible':len(rr),'observed':len(observed),'right_censored':len(censored)})
        pane.set(yticks=range(8),yticklabels=COND,xlim=(-.03,1.07),xticks=(0,.5,1),xlabel='Elapsed / original follow-up window',title=title)
        pane.invert_yaxis();pane.grid(axis='x',alpha=.2)
    values=[];accepted=[]
    for c in COND:
        roots=defaultdict(list)
        for row in traces['episodes']:
            if row['condition']==c and row['level']==3:roots[row['case_id']].append(row)
        assert len(roots)==28
        expected=1 if c in ('B0','B1','B2') else 3
        assert all(sorted(r['repeat_ordinal'] for r in rows)==list(range(expected)) for rows in roots.values())
        values.append(fmean(fmean(r['tools'].get('handoff_observation',0) for r in rows) for rows in roots.values()))
        accepted.append(fmean(fmean(r['accepted_tools'].get('handoff_observation',0) for r in rows) for rows in roots.values()))
    ax[2].barh(np.arange(8)-.17,values,height=.32,color='#777777',label='requested');ax[2].barh(np.arange(8)+.17,accepted,height=.32,color='#0072B2',label='accepted');ax[2].legend(frameon=False,loc='lower right',fontsize=6);ax[2].set(yticks=range(8),yticklabels=COND,xlabel='Calls / L3 episode',title='(c) Handover requests');ax[2].invert_yaxis();ax[2].grid(axis='x',alpha=.2)
    if max(values)==0:ax[2].set_xlim(0,1);ax[2].text(.5,3.5,'0 in every\nL3 episode',ha='center',va='center')
    handles=[Line2D([],[],marker='o',ls='',c='#0072B2',label='ID (upper)'),Line2D([],[],marker='s',ls='',c='#D55E00',label='OOD (lower)'),Line2D([],[],marker='>',ls='',color='.3',mfc='none',label='right-censored')]
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.44,-.005),frameon=False)
    fig.subplots_adjust(left=.08,right=.98,bottom=.27,top=.88,wspace=.85)
    (OUT/'event-counts.json').write_text(json.dumps(counts,indent=1,sort_keys=True)+'\n')
    save(fig,'f4_event_handover')


def figure5(records):
    from review_io import write_csv
    assert len(records)==1296
    assert {(r['case_id'],r['condition'],r['repeat_ordinal']) for r in records}=={(r['case_id'],r['condition'],r['repeat_ordinal']) for r in episodes}
    fig,ax=plt.subplots(1,3,figsize=(7.16,2.25),gridspec_kw={'width_ratios':[1,1,1]})
    rootlat=defaultdict(list);roottok=defaultdict(list);rootreps=defaultdict(list)
    qq={case:{c:x['Y'] for c,x in vv.items()} for case,vv in comp['root_means'].items()}
    response_data=[];episode_data=[];point_data=[];denominators=[]
    for i,c in enumerate(COND):
        if c in ('B0','B1','B2'):continue
        selected=[r for r in records if r['condition']==c]
        assert len(selected)==216
        times=[];non_generation=0
        for r in selected:
            measured=[]
            for response in r['valid_flight_responses']:
                value=response['service_generation_and_journaling_wall_seconds']
                generated=response['kind']=='response'
                assert generated==(value is not None)
                if generated:
                    assert math.isfinite(value) and value>=0
                    measured.append(value)
                else:non_generation+=1
                response_data.append({**{k:r[k] for k in ('case_id','condition','repeat_ordinal')},'decision_attempt':response['decision_attempt'],'kind':response['kind'],'service_seconds':value,'final_after_flight':response['final_after_flight']})
            assert measured and len(measured)==r['valid_flight_usage']['calls'], 'A complete measured-generation episode is required; do not silently drop a latency repeat.'
            value=fmean(measured)
            times.extend(measured)
            rootlat[r['case_id'],c].append(value)
            roottok[r['case_id'],c].append(r['all_known_attempt_usage']['tokens'])
            rootreps[r['case_id'],c].append(r['repeat_ordinal'])
            episode_data.append({**{k:r[k] for k in ('case_id','condition','repeat_ordinal')},'measured_responses':len(measured),'non_generation_responses':r['non_generation_responses'],'mean_service_seconds':value,'context_rejections':r['context_rejections'],**{'all_attempt_'+k:r['all_known_attempt_usage'][k] for k in ('calls','tokens')}})
        points=[]
        for (case,condition),values in rootlat.items():
            if condition!=c:continue
            assert sorted(rootreps[case,c])==[0,1,2]
            x,y=fmean(values),qq[case][c]
            points.append((x,y));point_data.append(dict(case_id=case,condition=c,planned_repeats=3,measured_repeats=len(values),mean_episode_service_seconds=x,root_mean_Y=y))
        assert len(points)==72
        ordered=np.sort(times);ax[0].step(ordered,np.arange(1,len(ordered)+1)/len(ordered),where='post',color=COLORS[i],label=c,lw=1,ls=('-','--','-.',':',(0,(5,1,1,1,1,1)))[i-3])
        ax[1].scatter([v[0] for v in points],[v[1] for v in points],s=9,color=COLORS[i],marker=MARKERS[i],alpha=.55,label=c,linewidths=.3)
        denominators.append(dict(condition=c,planned_episodes=216,measured_episodes=216,no_measured_episodes=0,planned_roots=72,displayed_roots=len(points),measured_generation_responses=len(times),non_generation_responses=non_generation))
    ax[0].set(xlabel='Service time per response (s)',ylabel='Empirical cumulative fraction',ylim=(0,1.02),title='(a) Observed service latency');ax[0].legend(handles=[Line2D([],[],color=COLORS[i],ls=('-','--','-.',':',(0,(5,1,1,1,1,1)))[i-3],marker=MARKERS[i],ms=3,label=c) for i,c in enumerate(COND) if i>=3],frameon=False,loc='lower right')
    ax[1].set(xlabel='Within-root mean service time (s)',ylabel='Within-root mean $Y$',title='(b) Root-level association');ax[1].grid(alpha=.2)
    toks=[0 if c in ('B0','B1','B2') else fmean(fmean(v) for (case,cond),v in roottok.items() if cond==c)/1000 for c in COND]
    ax[2].barh(range(8),toks,color=COLORS);ax[2].set(yticks=range(8),yticklabels=COND,xlabel='All-attempt tokens / episode (k)',title='(c) Resource use with retries');ax[2].invert_yaxis();ax[2].grid(axis='x',alpha=.2)
    fig.subplots_adjust(left=.07,right=.98,bottom=.23,top=.88,wspace=.7)
    write_csv(OUT/'f5-service-responses.csv',response_data)
    write_csv(OUT/'f5-episode-resources.csv',episode_data)
    write_csv(OUT/'f5-root-associations.csv',point_data)
    write_csv(OUT/'f5-denominators.csv',denominators)
    save(fig,'f5_latency_cost')


def tables():
    rows=[];success={c:sum(r['score']['SR'] for r in episodes if r['condition']==c) for c in COND}
    for c in COND:
        rr=[c,f'{domain(c,"ID"):.3f}',f'{domain(c,"OOD"):.3f}']+[f'{overall(c,f):.3f}' for f in ('C','S','D','Q','H','E')]
        nn=sum(r['condition']==c for r in episodes);rr += [f'{success[c]}/{nn}']
        rows.append(' & '.join(rr)+r' \\')
    text=r'''\begin{table*}[t]
\caption{Complete main results. $Y_{\rm ID/OOD}$ uses equal-level macro means within each domain. Component columns use equal-root means over all 72 roots; $D^*$ excludes the 16 L1 roots, where it is not applicable. SR is the actual episode success count/denominator. Three LLM repeats are averaged inside each root for means; all attempts are retained separately. $Y=Q$ in this matrix because every retained flight has $H=E=1$.}
\label{tab:main}\centering\footnotesize
\setlength{\tabcolsep}{4.8pt}
\begin{tabular}{lrrrrrrrrr}\toprule
Policy & $Y_{\rm ID}$ & $Y_{\rm OOD}$ & $C$ & $S$ & $D^*$ & $Q$ & $H$ & $E$ & SR \\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table*}
'''
    (OUT/'tab/tab3_main_results.tex').write_text(text)
    counts=[]
    for c in COND:
        rr=[r for r in episodes if r['condition']==c];cc=Counter()
        for r in rr:
            s=r['score'];cat=('hard' if s['H']==0 or s['E']==0 else 'success' if s['SR'] else 'coverage' if s['C']<.8 else 'static' if s['S']<.6 else 'dynamic' if s['D'] is not None and s['D']<.5 else 'other')
            cc[cat]+=1
        assert sum(cc.values())==len(rr)
        counts.append({'condition':c,'n':len(rr),**{k:cc[k] for k in ('success','coverage','static','dynamic','hard','other')}})
    body='\n'.join(' & '.join([r['condition']]+[str(r[k]) for k in ('n','success','coverage','static','dynamic','hard')])+r' \\' for r in counts)
    text=r'''\begin{table}[t]
\caption{Post hoc descriptive failure categories (episode counts). Apply hard failure first ($H=0$ or $E=0$), then SR success, coverage shortfall ($C<.8$), static shortfall ($S<.6$), and dynamic shortfall ($D<.5$). Categories are mutually exclusive by this order; they are outcome diagnostics, not causal attributions. No residual category occurred.}
\label{tab:failures}\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrr}\toprule
Policy & $n$ & SR & $C$ short & $S$ short & $D$ short & hard\\\midrule
'''+body+r'''
\bottomrule\end{tabular}\end{table}
'''
    assert all(r['other']==0 for r in counts)
    (OUT/'tab/tab4_failure_types.tex').write_text(text)
    (OUT/'failure-counts.json').write_text(json.dumps(counts,indent=1)+'\n')
    with (OUT/'results-source-data.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['condition','Y_ID_macro','Y_OOD_macro',*('C','S','D_L2L3','Q','H','E'),'SR_successes','episodes'])
        for c in COND:writer.writerow([c,domain(c,'ID'),domain(c,'OOD'),*[overall(c,k) for k in ('C','S','D','Q','H','E')],success[c],sum(r['condition']==c for r in episodes)])
    macros={'NumRoots':72,'NumEpisodes':1296,'NumID':48,'NumOOD':24,'NumLevelOne':16,'NumLevelTwo':28,'NumLevelThree':28,'SecLimitations':r'Sec.~VI'}
    (OUT/'numbers.tex').write_text('% Generated from actual main statistics.\n'+''.join('\\newcommand{\\'+k+'}{'+str(v)+'}\n' for k,v in macros.items()))

