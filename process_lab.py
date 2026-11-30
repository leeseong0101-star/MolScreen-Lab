"""V3.0: descriptive process development workspace, independent of SMILES screening."""
from io import BytesIO
import numpy as np
import pandas as pd

COLUMNS=['Run_ID','Reaction_ID','Yield_basis','Scale_mmol','Catalyst','Catalyst_mol_pct','Reagent_equiv','Solvent','Concentration_M','Temperature_C','Time_h','Atmosphere','Procedure_ID','Purification','Yield_pct','Purity_pct','Recovery_pct']
FACTORS=['Scale_mmol','Catalyst','Catalyst_mol_pct','Reagent_equiv','Solvent','Concentration_M','Temperature_C','Time_h','Atmosphere','Procedure_ID','Purification']
NUMERIC=['Scale_mmol','Catalyst_mol_pct','Reagent_equiv','Concentration_M','Temperature_C','Time_h','Yield_pct','Purity_pct','Recovery_pct']
ALIASES=dict(zip(COLUMNS,['실험ID','반응ID','수율기준','규모mmol','촉매','촉매mol%','시약당량','용매','농도M','온도C','시간h','분위기','절차ID','정제법','수율%','순도%','회수율%']))
BASIS=['isolated','assay','conversion','other']
MAX_ROWS=2000

def norm(s):
    return ''.join(c for c in str(s).casefold() if c.isalnum())

def demo_process():
    rows=[]
    for i,(scale,solvent,temp,y,p,r) in enumerate([
        (1,'Solvent A',60,48,96,80),(1,'Solvent A',60,50,97,82),
        (1,'Solvent A',70,68,98,85),(1,'Solvent A',70,70,98,86),
        (1,'Solvent B',70,56,96,76),(1,'Solvent B',70,58,97,78),
        (5,'Solvent A',70,65,98,84),(5,'Solvent A',70,64,98,83),
        (20,'Solvent A',70,57,97,79),(20,'Solvent A',70,59,97,80)
    ]):
        rows.append([f'DEMO-{i+1:02d}','SYNTHETIC-DEMO','isolated',scale,'Catalyst A',5,1.2,solvent,0.1,temp,12,'N2','P-01','Method A',y,p,r])
    return pd.DataFrame(rows,columns=COLUMNS)

def prepare(raw):
    if not 1<=len(raw)<=MAX_ROWS: raise ValueError('Upload 1–2,000 rows.')
    lookup={norm(v):k for k,v in ALIASES.items()}
    lookup.update({norm(k):k for k in COLUMNS})
    mapping={c:lookup[norm(c)] for c in raw.columns if norm(c) in lookup}
    if len(set(mapping.values()))!=len(mapping): raise ValueError('Duplicate recognized column names.')
    x=raw.rename(columns=mapping).copy().reset_index(drop=True)
    required=['Run_ID','Reaction_ID','Yield_basis','Yield_pct']
    if not set(required).issubset(x): raise ValueError('Required columns: '+', '.join(required))
    for c in COLUMNS:
        if c not in x: x[c]=np.nan
    flags=[[] for _ in range(len(x))]
    def flag(mask,msg):
        for i in np.flatnonzero(np.asarray(mask,dtype=bool)): flags[i].append(msg)
    for c in set(COLUMNS)-set(NUMERIC):
        x[c]=x[c].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else None)
    x['Yield_basis']=x.Yield_basis.map(lambda v: {'분리수율':'isolated','분석수율':'assay','전환율':'conversion','기타':'other'}.get(v,str(v).lower()) if v else None)
    flag(x.Run_ID.isna(),'Missing Run_ID')
    flag(x.Run_ID.notna() & x.Run_ID.duplicated(keep=False),'Duplicate Run_ID')
    flag(x.Reaction_ID.isna(),'Missing Reaction_ID')
    flag(~x.Yield_basis.isin(BASIS),'Unknown yield basis')
    for c in NUMERIC:
        orig=x[c]; entered=orig.notna() & orig.astype(str).str.strip().ne('')
        v=pd.to_numeric(orig,errors='coerce').astype(float)
        ok=np.isfinite(v)
        if c in ['Yield_pct','Purity_pct','Recovery_pct']: ok &= v.between(0,100)
        elif c in ['Scale_mmol','Concentration_M']: ok &= v>0
        elif c in ['Catalyst_mol_pct','Reagent_equiv','Time_h']: ok &= v>=0
        elif c=='Temperature_C': ok &= v>=-273.15
        flag(entered & ~ok,'Invalid '+c)
        x[c]=v.where(ok)
    flag(x.Yield_pct.isna(),'Missing valid yield')
    # Avoid silently analyzing rows with invalid entered numbers or duplicate identifiers.
    x['Data_issue']=['; '.join(f) for f in flags]
    x['Usable']=x.Data_issue.eq('')
    x['Condition_complete']=x[FACTORS].notna().all(axis=1)
    return x

def group_stats(x,factor,outcome='Yield_pct'):
    g=x.dropna(subset=[factor,outcome]).groupby(factor,dropna=True)[outcome].agg(['count','mean','std','min','max']).reset_index()
    return g.rename(columns={'count':'N','mean':'Mean_pct','std':'SD_pp','min':'Min_pct','max':'Max_pct'})

def matched_comparison(x,factor):
    # Same reaction, endpoint and every other recorded factor; still observational.
    controls=[c for c in FACTORS if c!=factor]
    cols=['Match_ID',factor,'N','Mean_pct','SD_pp','Min_pct','Max_pct']
    full=x[x.Condition_complete].copy()
    output=[]
    for _,g in full.groupby(controls,dropna=False,sort=False):
        if g[factor].nunique()<2: continue
        s=group_stats(g,factor)
        s.insert(0,'Match_ID',f'M-{len(output)+1:03d}')
        for c in controls: s[c]=g[c].iloc[0]
        output.append(s)
    return pd.concat(output,ignore_index=True) if output else pd.DataFrame(columns=cols+controls)

def scale_pairs(matched):
    cols=['Match_ID','Scale_from_mmol','Scale_to_mmol','Scale_ratio','N_from','N_to','Yield_from_pct','Yield_to_pct','Delta_yield_pp']
    rows=[]
    for sid,g in matched.groupby('Match_ID'):
        g=g.sort_values('Scale_mmol')
        for i in range(1,len(g)):
            a,b=g.iloc[i-1],g.iloc[i]
            rows.append([sid,a.Scale_mmol,b.Scale_mmol,b.Scale_mmol/a.Scale_mmol,a.N,b.N,a.Mean_pct,b.Mean_pct,b.Mean_pct-a.Mean_pct])
    return pd.DataFrame(rows,columns=cols)

def export_process(tables):
    b=BytesIO()
    with pd.ExcelWriter(b,engine='openpyxl') as w:
        for name,df in tables:
            safe=df.map(lambda v:"'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v)
            safe.to_excel(w,sheet_name=name,index=False)
            w.sheets[name].freeze_panes='A2'
            w.sheets[name].auto_filter.ref=w.sheets[name].dimensions
    return b.getvalue()

def process_ui(st,ko):
    L=lambda en,kr: kr if ko else en
    st.header(L('Process development workspace','합성공정 개발 워크스페이스'))
    st.info(L('Descriptive analysis only. Not a validated design space, safety assessment, GMP record or optimized recipe. Use authorized data only.','관측 데이터 분석용입니다. 검증된 설계공간, 안전성 평가, GMP 기록 또는 최적 공정 처방이 아닙니다. 사용 권한이 있는 데이터만 입력하세요.'))
    st.caption(L('Use one Reaction_ID per identical substrate/product transformation and one Yield_basis per endpoint. Procedure_ID identifies the same reagent identities, addition/workup and other unlisted conditions. Purity and recovery must be independently measured percentages. Scale is limiting substrate mmol.','동일 기질·생성물 반응에 동일 Reaction_ID, 동일 수율 측정 기준에 동일 Yield_basis를 사용하세요. Procedure_ID는 시약 종류·첨가·후처리 등 미기재 조건이 동일한 절차의 식별자입니다. 순도·회수율은 별도 측정 백분율, 규모는 제한 시약 mmol 기준입니다.'))
    st.download_button(L('Blank reaction template CSV','반응 데이터 양식 CSV'),pd.DataFrame(columns=COLUMNS).to_csv(index=False).encode('utf-8-sig'),'process_template.csv','text/csv',key='process_template')
    demo=demo_process()
    st.download_button(L('Synthetic demo CSV','가상 실습 데이터 CSV'),demo.to_csv(index=False).encode('utf-8-sig'),'process_synthetic.csv','text/csv',key='process_demo')
    up=st.file_uploader(L('Upload reaction records (CSV / XLSX)','반응 실험 데이터 업로드 (CSV / XLSX)'),type=['csv','xlsx'],key='process_upload')
    try:
        if up is None: raw=demo
        elif up.name.lower().endswith('.csv'):
            try: raw=pd.read_csv(BytesIO(up.getvalue()),encoding='utf-8-sig',dtype=object)
            except UnicodeDecodeError: raw=pd.read_csv(BytesIO(up.getvalue()),encoding='cp949',dtype=object)
        else:
            book=pd.ExcelFile(BytesIO(up.getvalue()),engine='openpyxl')
            sheet=st.selectbox(L('Sheet','시트'),book.sheet_names,key='process_sheet')
            raw=pd.read_excel(book,sheet_name=sheet,dtype=object)
        x=prepare(raw)
    except Exception as e: st.error(str(e)); return
    synthetic=x.Reaction_ID.astype(str).str.contains('SYNTHETIC',case=False).any()
    if synthetic: st.warning(L('Synthetic demonstration; no real reaction or experimental evidence.','가상 실습용 수치입니다. 실제 반응이나 실험 근거가 아닙니다.'))
    st.dataframe(x,hide_index=True)
    valid=x[x.Usable]
    if valid.empty: st.warning(L('No valid reaction records. Review data issues.','유효한 실험 행이 없습니다. 오류 항목을 검토하세요.')); return
    import hashlib
    dataset_key=hashlib.sha256(pd.util.hash_pandas_object(x,index=True).values.tobytes()).hexdigest()[:20]
    groups=valid[['Reaction_ID','Yield_basis']].drop_duplicates().itertuples(index=False,name=None)
    choices=list(groups)
    reaction,basis=st.selectbox(L('Comparable reaction / endpoint','비교할 반응 / 수율 기준'),choices,format_func=lambda v:f'{v[0]} | {v[1]}',key='process_group')
    g=valid[(valid.Reaction_ID==reaction)&(valid.Yield_basis==basis)]
    if basis in ('conversion','other'): st.warning(L('Conversion/other endpoints must not be interpreted as isolated yield.','전환율·기타 지표를 분리수율로 해석하면 안 됩니다.'))
    a,b,c=st.columns(3); a.metric(L('Comparable rows','비교 행 수'),len(g)); b.metric(L('Mean endpoint (%)','평균 지표 (%)'),f'{g.Yield_pct.mean():.1f}'); c.metric(L('Complete conditions','조건 완비 행 수'),int(g.Condition_complete.sum()))
    tabs=st.tabs([L('Condition analysis','반응 조건 비교'),L('Purification','정제 분석'),L('Scale-up','스케일업'),L('Review & report','검토 및 보고서')])
    tables=[('All records',x),('Comparable records',g)]
    with tabs[0]:
        factor=st.selectbox(L('Compare factor','비교 변수'),FACTORS,key='process_factor')
        desc=group_stats(g,factor); matched=matched_comparison(g,factor)
        st.caption(L('Unadjusted group summaries can be confounded by other conditions.','단순 그룹 통계는 다른 조건의 영향을 받을 수 있습니다.'))
        st.dataframe(desc,hide_index=True)
        st.subheader(L('Matched recorded conditions','나머지 기록 조건 일치 비교'))
        st.caption(L('Requires all listed conditions. Unrecorded variables may still differ. Single observations are not replicates.','기재된 모든 조건이 필요합니다. 미기록 변수는 다를 수 있으며 단일 관측은 반복 실험이 아닙니다.'))
        st.dataframe(matched,hide_index=True)
        if not desc.empty: st.bar_chart(desc.set_index(factor)['Mean_pct'])
        tables.extend([('Condition summary',desc),('Matched conditions',matched)])
    with tabs[1]:
        st.caption(L('Recovery is supplied target recovery, not crude mass ratio. Purity methods and recovery denominators must be comparable.','회수율은 입력한 목적물 회수율이며 조제품 질량비가 아닙니다. 순도 측정법과 회수율 분모가 비교 가능해야 합니다.'))
        pur_ok=st.checkbox(L('Confirm comparable purity methods and recovery denominators','순도 측정법·회수율 산정 기준의 비교 가능성 확인'),key='process_pur_confirm_'+dataset_key+'_'+str(reaction)+'_'+str(basis))
        pur=pd.DataFrame()
        if pur_ok:
            pur=group_stats(g,'Purification','Purity_pct').merge(group_stats(g,'Purification','Recovery_pct'),on='Purification',how='outer',suffixes=('_purity','_recovery'))
            st.dataframe(pur,hide_index=True)
            tables.append(('Purification summary',pur))
    with tabs[2]:
        scale=matched_comparison(g,'Scale_mmol'); pairs=scale_pairs(scale)
        st.caption(L('Adjacent tested scales under matching recorded conditions; no extrapolation or heat/mass transfer assessment.','기재 조건이 같은 인접 실험 규모 비교입니다. 외삽이나 열·물질전달 안전성 평가는 포함하지 않습니다.'))
        st.dataframe(scale,hide_index=True); st.dataframe(pairs,hide_index=True)
        tables.extend([('Scale groups',scale),('Scale changes',pairs)])
    with tabs[3]:
        threshold=st.number_input(L('Review purity below (%)','검토할 순도 하한 (%)'),0.0,100.0,98.0,key='process_purity_threshold')
        flagged=g[['Run_ID','Condition_complete','Purity_pct','Recovery_pct']].copy()
        flagged['Review_reason']=flagged.apply(lambda r:'; '.join(([ 'Incomplete conditions' ] if not r.Condition_complete else [])+(['Missing purity'] if pd.isna(r.Purity_pct) else (['Below user purity threshold'] if r.Purity_pct<threshold else []))+(['Missing recovery'] if pd.isna(r.Recovery_pct) else [])),axis=1)
        st.dataframe(flagged,hide_index=True)
        summary={'rows':len(g),'mean_endpoint_pct':round(float(g.Yield_pct.mean()),3),'yield_basis':basis,'incomplete_condition_rows':int((~g.Condition_complete).sum()),'matched_groups':int(matched.Match_ID.nunique()),'scale_comparisons':len(pairs),'purity_review_threshold_pct':threshold,'review_rows':int(flagged.Review_reason.ne('').sum()),'synthetic':bool(synthetic)}
        if not matched.empty:
            spans=matched.groupby('Match_ID')['Mean_pct'].agg(['min','max'])
            summary['largest_matched_mean_difference_pp']=round(float((spans['max']-spans['min']).max()),3)
        if not pairs.empty:
            summary['scale_delta_min_pp']=round(float(pairs.Delta_yield_pp.min()),3)
            summary['scale_delta_max_pp']=round(float(pairs.Delta_yield_pp.max()),3)
        summary['factor_compared']=factor
        summary['purification_comparability_confirmed']=bool(pur_ok)
        import json
        report=L('# Process development summary\n\n','# 합성공정 개발 분석보고서\n\n')+L('Descriptive observations only.','관측 데이터의 기술적 요약입니다.')+'\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n\n'+L('Next: verify data comparability and replication; review isolation/purity methods, impurities, process safety, thermal and mixing risks before scale changes. Do not infer causality or an approved operating range.','후속 검토: 데이터 비교 가능성 및 반복 실험, 분리·순도 측정법, 불순물, 공정 안전성, 열 및 혼합 위험을 확인하세요. 인과관계 또는 승인된 운전 범위를 추정하지 않습니다.')
        st.text(report)
        st.download_button(L('Process report (Markdown)','공정 보고서 (Markdown)'),report.encode('utf-8'),'Process_Report.md','text/markdown',key='process_report')
        prompt=L('Interpret the following aggregate observations only. Distinguish evidence, limitations and verification priorities. No invented conditions or safety conclusions.','다음 집계 결과만 해석하세요. 관측 근거, 한계, 추가 검증 우선순위를 구분하고 존재하지 않는 실험 조건이나 안전성 결론을 생성하지 마세요.')+'\n'+json.dumps(summary,ensure_ascii=False,indent=2)
        st.download_button(L('AI review prompt (no external transfer)','AI 검토 요청문 (자동 외부 전송 없음)'),prompt.encode('utf-8'),'Process_AI_Prompt.txt','text/plain',key='process_prompt')
        tables.extend([('Review flags',flagged),('Process summary',pd.DataFrame(list(summary.items()),columns=['Parameter','Value']))])
    st.download_button(L('Export process workbook','공정 분석 Excel 다운로드'),export_process(tables),'MolScreen_Process_Report.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='process_export')
