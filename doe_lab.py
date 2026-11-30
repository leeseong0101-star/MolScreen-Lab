"""Balanced two-level factorial design; descriptive effects and pure-error estimates."""
from itertools import product, combinations
from io import BytesIO
import numpy as np
import pandas as pd
from scipy.stats import t


def design(factors, repeats=2, seed=42):
    if not 2<=len(factors)<=4 or not 1<=repeats<=5: raise ValueError('Use 2–4 factors and 1–5 repeats.')
    names=[str(n).strip() for n,_,_ in factors]
    if any(not n for n in names) or len(set(n.casefold() for n in names))!=len(names): raise ValueError('Factor names must be distinct and nonempty.')
    if any(not str(lo).strip() or not str(hi).strip() or str(lo).strip()==str(hi).strip() for _,lo,hi in factors): raise ValueError('Each factor needs two distinct levels.')
    letters=list('ABCD'[:len(factors)])
    rows=[]
    for codes in product([-1,1],repeat=len(factors)):
        for rep in range(1,repeats+1):
            row={'Replicate':rep}
            for letter,code,(name,lo,hi) in zip(letters,codes,factors):
                row[letter+'_code']=code; row[letter+'_level']=str(lo if code==-1 else hi).strip(); row[letter+'_factor']=str(name).strip()
            rows.append(row)
    d=pd.DataFrame(rows).sample(frac=1,random_state=int(seed)).reset_index(drop=True)
    d.insert(0,'Run_ID',[f'DOE-{i+1:03d}' for i in range(len(d))]); d['Yield_pct']=np.nan
    return d


def evaluate(plan, observed):
    if not set(plan.columns).issubset(observed.columns): raise ValueError('Use the downloaded design with all original columns.')
    if len(observed)!=len(plan) or observed.Run_ID.isna().any() or observed.Run_ID.duplicated().any() or set(observed.Run_ID)!=set(plan.Run_ID): raise ValueError('Run IDs must match the complete randomized design exactly.')
    o=observed.set_index('Run_ID').loc[plan.Run_ID].reset_index()
    for c in plan.columns.drop(['Run_ID','Yield_pct']):
        if c.endswith('_code') or c=='Replicate':
            same=pd.to_numeric(o[c],errors='coerce').eq(plan[c]).all()
        else: same=o[c].fillna('').astype(str).str.strip().eq(plan[c].astype(str)).all()
        if not same: raise ValueError('Design changed: '+c)
    y=pd.to_numeric(o.Yield_pct,errors='coerce').astype(float)
    if not (np.isfinite(y)&y.between(0,100)).all(): raise ValueError('Complete every yield with a numeric value from 0 to 100.')
    x=plan.copy(); x['Yield_pct']=y
    codes=[c for c in x if c.endswith('_code')]
    g=x.groupby(codes,sort=True).Yield_pct.agg(['count','mean','std']).reset_index().rename(columns={'count':'N','mean':'Mean_pct','std':'SD_pp'})
    levels=[c.replace('_code','_level') for c in codes]
    g=g.merge(x[codes+levels].drop_duplicates(),on=codes,how='left')
    df=len(x)-len(g); residual=x.Yield_pct-x.groupby(codes).Yield_pct.transform('mean'); mse=float((residual**2).sum()/df) if df>0 else np.nan
    se=2*np.sqrt(mse/len(x)) if df>0 else np.nan
    effects=[]
    for size in range(1,len(codes)+1):
        for term in combinations(codes,size):
            sign=x[list(term)].prod(axis=1); effect=float(2*np.mean(sign*y))
            # Two-sided, individual 95% intervals, not multiplicity-adjusted.
            half=float(t.ppf(.975,df)*se) if df>0 and se>0 else np.nan
            effects.append({'Term':':'.join(c[0] for c in term),'Order':size,'Effect_pp':effect,'SE_pp':se,'CI95_low':effect-half,'CI95_high':effect+half,'Pure_error_df':df})
    e=pd.DataFrame(effects); e['Abs_effect_pp']=e.Effect_pp.abs(); e=e.sort_values('Abs_effect_pp',ascending=False)
    return x,g.sort_values('Mean_pct',ascending=False),e,{'Runs':len(x),'Combinations':len(g),'Pure_error_df':df,'Pure_error_SD_pp':float(np.sqrt(mse)) if df>0 else None}


def synthetic(plan):
    d=plan.copy(); d['Yield_pct']=60+8*d.A_code-4*d.B_code+3*d.A_code*d.B_code+(d.Replicate-(d.Replicate.max()+1)/2)*2
    return d


def doe_ui(st,ko):
    L=lambda en,kr: kr if ko else en
    st.header(L('Design of experiments (DoE)','DoE 실험설계 및 효과 분석'))
    st.info(L('Only balanced, randomized two-level full factorial designs. Set scientifically and safely justified levels yourself. No optimum, design space or safety claim.','균형 2수준 완전요인 설계만 지원합니다. 과학적·안전성 근거가 있는 수준을 직접 정하세요. 최적점, 설계공간 또는 안전성을 보장하지 않습니다.'))
    n=st.slider(L('Number of factors','변수 수'),2,4,2,key='doe_n'); reps=st.slider(L('Independent repeats per combination','조합당 독립 반복 수'),1,5,2,key='doe_reps'); seed=int(st.number_input(L('Randomization seed','무작위 배정 시드'),0,999999,42,key='doe_seed'))
    factors=[]
    for i in range(n):
        a,b,c=st.columns(3); letter='ABCD'[i]
        name=a.text_input(L(f'Factor {letter}',f'변수 {letter}'),f'Factor {letter}',key=f'doe_name_{i}')
        lo=b.text_input(L('Low / level −1','낮은 수준 / −1'),'Low',key=f'doe_lo_{i}'); hi=c.text_input(L('High / level +1','높은 수준 / +1'),'High',key=f'doe_hi_{i}'); factors.append((name,lo,hi))
    try: plan=design(factors,reps,seed)
    except ValueError as e: st.warning(str(e)); return
    st.metric(L('Planned runs','계획 실험 수'),len(plan)); st.dataframe(plan,hide_index=True)
    st.download_button(L('Download randomized design CSV','무작위 실험계획표 CSV 다운로드'),plan.to_csv(index=False).encode('utf-8-sig'),'DoE_design.csv','text/csv',key='doe_plan')
    st.caption(L('Fill only Yield_pct; retain IDs and all settings. Independently replicate runs; no technical replicates treated as independent. Keep reaction, endpoint and other variables fixed.','Yield_pct만 채우고 ID 및 조건을 유지하세요. 독립 실험을 반복하고 기술적 반복을 독립 실험으로 취급하지 마세요. 반응, 수율 기준, 기타 변수는 동일하게 유지합니다.'))
    demo=st.checkbox(L('Use synthetic demo (not experimental data)','가상 실습 데이터 사용 (실측 아님)'),key='doe_demo')
    upload=st.file_uploader(L('Completed design CSV','완성된 실험계획표 CSV'),type=['csv'],key='doe_upload',disabled=demo)
    if not demo and upload is None: return
    import hashlib
    payload=plan.to_csv(index=False).encode()+ (b'synthetic' if demo else upload.getvalue()); digest=hashlib.sha256(payload).hexdigest()[:20]
    endpoint=st.selectbox(L('Endpoint','측정 지표'),['isolated','assay','conversion'],key='doe_endpoint')
    ok=demo or st.checkbox(L('Confirm independent runs, same reaction and endpoint, and actual execution matched the plan','독립 실험·동일 반응 및 측정 지표·계획대로 수행했음을 확인'),key=f'doe_confirm_{digest}_{endpoint}')
    if not ok: return
    try:
        if demo: obs=synthetic(plan)
        else:
            try: obs=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='utf-8-sig',keep_default_na=False)
            except UnicodeDecodeError: obs=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='cp949',keep_default_na=False)
        runs,means,effects,stats=evaluate(plan,obs)
    except Exception as e: st.error(str(e)); return
    if demo: st.warning(L('Synthetic data only; not a real reaction.','가상 수치이며 실제 반응 결과가 아닙니다.'))
    if stats['Pure_error_df']==0 or not stats['Pure_error_SD_pp']:
        st.warning(L('No positive pure-error estimate: confidence intervals unavailable.','양의 순수오차 추정값이 없어 신뢰구간을 제공하지 않습니다.'))
    st.subheader(L('Factor effects','요인 효과 및 교호작용')); st.dataframe(effects,hide_index=True); st.bar_chart(effects.set_index('Term').Effect_pp)
    st.caption(L('Effect = high minus low mean for main effects; interaction is the coded factorial contrast. 95% intervals are individual, unadjusted, assuming independent constant-variance errors. No curvature or lack-of-fit test is possible for this saturated cell-mean model.','주효과는 높은 수준 평균−낮은 수준 평균이며 교호작용은 코드화된 요인 대비입니다. 95% 구간은 독립·등분산 오차를 가정한 개별 구간이며 다중비교 보정은 없습니다. 포화 셀 평균 모델이므로 곡률 및 적합결여 검정은 불가능합니다.'))
    st.subheader(L('Observed combination means (not optimum)','관측 조합 평균 (최적점 아님)')); st.dataframe(means,hide_index=True)
    stats.update({'Endpoint':endpoint,'Synthetic':bool(demo),'Seed':seed,'Repeats':reps,'Method':'Balanced 2-level full factorial; all factorial contrasts; pure error; unadjusted individual CI'})
    st.dataframe(pd.DataFrame(list(stats.items()),columns=['Parameter','Value']),hide_index=True)
    from process_lab import export_process
    st.download_button(L('Export DoE workbook','DoE 분석 Excel 다운로드'),export_process([('Design and results',runs),('Combination means',means),('Effects',effects),('Settings',pd.DataFrame(list(stats.items()),columns=['Parameter','Value']))]),'MolScreen_DoE_Report.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='doe_export')
