"""Experimental-data integration, exploratory SAR and transparent prioritization."""
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, Draw

UNITS = {'pM': 1e-12, 'nM': 1e-9, 'µM': 1e-6, 'mM': 1e-3, 'M': 1.0}


def numeric(series, positive=False):
    v = pd.to_numeric(series, errors='coerce').astype(float)
    return v.where(np.isfinite(v) & ((v > 0) if positive else True))


def integrate(result, activity_col=None, unit='nM', docking_col=None):
    x = result[['Row_ID','Compound','Canonical_SMILES','Scaffold_ID','Screening_Result','Tanimoto_Similarity']].copy()
    a = numeric(result[activity_col], True) if activity_col else pd.Series(np.nan,index=result.index)
    x['IC50_nM'] = a * (UNITS[unit] / 1e-9)
    x['IC50_nM'] = x['IC50_nM'].where(np.isfinite(x['IC50_nM']) & (x['IC50_nM'] > 0))
    x['pIC50'] = 9 - np.log10(x['IC50_nM'])
    x['Docking_score'] = numeric(result[docking_col]) if docking_col else np.nan
    return x


def sar(x, sim_cut=0.75, fold_cut=10):
    cols=['Row_A','Row_B','Compound_A','Compound_B','SMILES_A','SMILES_B','Similarity','Delta_pIC50','Fold_difference','More_active','Same_scaffold']
    v=x[(x.Screening_Result!='Invalid') & x.pIC50.notna() & x.Canonical_SMILES.notna()].copy()
    v=v[~v.Canonical_SMILES.duplicated(keep=False)]
    if len(v)>500: return pd.DataFrame(columns=cols),len(v),False
    rows=list(v.itertuples(index=False)); gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    fps=[gen.GetFingerprint(Chem.MolFromSmiles(r.Canonical_SMILES)) for r in rows]; out=[]
    for i,a in enumerate(rows):
        for j,s in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i])):
            b=rows[j]; d=abs(a.pIC50-b.pIC50)
            if s>=sim_cut and d>=np.log10(fold_cut)-1e-12:
                out.append([a.Row_ID,b.Row_ID,a.Compound,b.Compound,a.Canonical_SMILES,b.Canonical_SMILES,s,d,10**min(d,300),a.Compound if a.pIC50>b.pIC50 else b.Compound,bool(pd.notna(a.Scaffold_ID) and pd.notna(b.Scaffold_ID) and a.Scaffold_ID==b.Scaffold_ID)])
    return pd.DataFrame(out,columns=cols).sort_values(['Delta_pIC50','Similarity'],ascending=False),len(v),True


def prioritize(x, weights):
    y=x.copy(); active={k:w for k,w in weights.items() if w>0}; y['Priority_score']=np.nan
    y['Priority_status']=np.where(y.Screening_Result=='Selected','Missing enabled data','Screening review / invalid')
    if active:
        eligible=(y.Screening_Result=='Selected') & y[list(active)].notna().all(axis=1)
        z=y.loc[eligible]; score=pd.Series(0.,index=z.index)
        for col,w in active.items():
            v=z[col]; oriented=-v if col=='Docking_score' else v
            score += w * (oriented.rank(method='average',pct=True) if len(v)>1 else pd.Series(1.,index=v.index))
        y.loc[eligible,'Priority_score']=100*score/sum(active.values()); y.loc[eligible,'Priority_status']='Ranked'
    else: y.loc[y.Screening_Result=='Selected','Priority_status']='No enabled criteria'
    y['Priority_rank']=y.Priority_score.rank(method='min',ascending=False).astype('Int64')
    return y.sort_values(['Priority_rank','Row_ID'],na_position='last')


def research_ui(st,result,ko,input_columns=None):
    L=lambda en,kr: kr if ko else en
    extras=[]; config={}
    import hashlib
    dataset_key=hashlib.sha256(pd.util.hash_pandas_object(result,index=True).values.tobytes()).hexdigest()[:20]
    st.caption(L('Use one target and comparable assay / docking protocol. Values with <, >, units in cells or nonnumeric text are not used.','동일 타깃 및 비교 가능한 실험·도킹 조건만 사용하세요. 부등호, 셀 내 단위, 비수치 값은 분석에서 제외됩니다.'))
    options=[None]+[c for c in (input_columns if input_columns is not None else result.columns) if c in result.columns and c not in {'Row_ID','Compound','SMILES','Canonical_SMILES','Scaffold_ID','Screening_Result','Tanimoto_Similarity'}]
    def guess(names):
        for c in options[1:]:
            if ''.join(ch for ch in str(c).lower() if ch.isalnum()) in names: return options.index(c)
        return 0
    fmt=lambda c: c if c is not None else L('Not provided','미입력')
    a=st.selectbox(L('Experimental IC50 column','실험 IC50 열'),options,index=guess({'ic50','ic50nm','ic50um','ic50µm','ic50μm','ic50pm','ic50mm','ic50m','실험ic50'}),format_func=fmt,key='research_ic50')
    unit_guess='nM'
    if a:
        n=''.join(ch for ch in str(a).lower() if ch.isalnum())
        unit_guess={'ic50pm':'pM','ic50um':'µM','ic50µm':'µM','ic50μm':'µM','ic50mm':'mM','ic50m':'M'}.get(n,'nM')
    unit=st.selectbox(L('IC50 unit (all rows; verify)','IC50 단위 (전체 행, 확인 필수)'),list(UNITS),index=list(UNITS).index(unit_guess),key=f'research_unit_{a}')
    d=st.selectbox(L('Docking score column','Docking score 열'),options,index=guess({'dockingscore','dockscore','glidescore','glidegscore','도킹점수'}),format_func=fmt,key='research_dock')
    if a is not None and a==d: st.warning(L('Select different columns.','서로 다른 열을 선택하세요.')); return extras,config
    assay=st.checkbox(L('IC50 values are exact, same target and comparable assay conditions','IC50은 정확한 수치이며 동일 타깃·비교 가능한 실험 조건입니다'),key=f'research_assay_ok_{dataset_key}_{a}_{unit}',disabled=a is None)
    dock=st.checkbox(L('Docking scores use one comparable protocol; lower is better','Docking score는 동일한 비교 가능 프로토콜이며 낮을수록 우수합니다'),key=f'research_dock_ok_{dataset_key}_{d}',disabled=d is None)
    x=integrate(result,a,unit,d); config.update({'IC50 source column':a,'IC50 unit':unit,'Comparable IC50 confirmed':bool(a and assay),'Docking source column':d,'Comparable docking confirmed':bool(d and dock)})
    extras.append(('Activity Docking',x))
    tabs=st.tabs([L('Experimental data','실험 데이터'),L('SAR / Activity Cliff','SAR / 활성 절벽'),L('Follow-up priorities','후속 연구 우선순위')])
    with tabs[0]:
        c1,c2=st.columns(2); c1.metric(L('Numeric IC50','유효 IC50 수'),int(x.pIC50.notna().sum())); c2.metric(L('Numeric docking','유효 도킹 점수 수'),int(x.Docking_score.notna().sum()))
        st.dataframe(x,hide_index=True)
        if a and d and assay and dock:
            paired=x[(x.Screening_Result!='Invalid')].dropna(subset=['pIC50','Docking_score'])
            if len(paired)>=3: st.scatter_chart(paired,x='Docking_score',y='pIC50'); st.caption(L('Exploratory scatter only; not predictive validation.','탐색적 산점도이며 예측 성능 검증이 아닙니다.'))
    with tabs[1]:
        st.caption(L('Cliffs are high-similarity pairs with large measured activity differences; not causal substituent assignments. Repeated identical structures are excluded rather than averaging unknown replicates.','활성 절벽은 구조 유사성이 높으나 측정 활성 차이가 큰 쌍입니다. 치환기의 인과효과를 확정하지 않습니다. 동일 구조의 반복 행은 임의 평균하지 않고 제외합니다.'))
        sc=st.slider(L('Minimum pair similarity','쌍별 최소 유사도'),0.0,1.0,0.75,0.05,key='research_cliff_sim'); fold=st.selectbox(L('Minimum IC50 fold difference','최소 IC50 배수 차이'),[3,10,30,100],index=1,key='research_fold')
        config.update({'Cliff similarity cutoff':sc,'Cliff fold cutoff':fold,'Cliff fingerprint':'Morgan radius 2 / 2048 bits / chirality included','Cliff max unique rows':500})
        if a and assay:
            v=x[(x.Screening_Result!='Invalid') & x.pIC50.notna() & x.Scaffold_ID.notna()]
            groups=v.groupby('Scaffold_ID').pIC50.agg(['count','min','median','max']).reset_index(); st.dataframe(groups,hide_index=True); extras.append(('SAR Scaffold',groups))
            pairs,n,done=sar(x,sc,fold); st.caption(L(f'{n} eligible unique rows.',f'비교 가능한 고유 행: {n}개.'))
            if not done: st.warning(L('Limit 500 eligible unique rows; upload a smaller subset.','고유 행 500개 제한: 더 작은 부분집합을 업로드하세요.'))
            else:
                st.dataframe(pairs,hide_index=True); extras.append(('Activity Cliffs',pairs))
                if not pairs.empty:
                    i=st.selectbox(L('Inspect pair','쌍 비교'),range(len(pairs)),format_func=lambda i:f'{pairs.iloc[i].Compound_A} / {pairs.iloc[i].Compound_B}',key='research_pair'); p=pairs.iloc[i]
                    st.image(Draw.MolsToGridImage([Chem.MolFromSmiles(p.SMILES_A),Chem.MolFromSmiles(p.SMILES_B)],molsPerRow=2,subImgSize=(300,230)))
        else: st.info(L('Map measured IC50 and confirm comparable conditions to enable SAR.','측정 IC50 열과 비교 가능 조건을 확인하면 SAR가 활성화됩니다.'))
    with tabs[2]:
        st.caption(L('Only screening-selected compounds with complete enabled data are ranked. Percentile scores are relative to this library, not predicted activity or synthesis feasibility.','기존 선별 조건을 충족하고 선택 기준 데이터가 모두 있는 화합물만 순위를 부여합니다. 백분위 점수는 라이브러리 내 상대 순위이며 활성 예측이나 합성 가능성 평가가 아닙니다.'))
        wa=st.slider(L('Measured activity weight','실측 활성 가중치'),0,100,70,key='research_weight_a',disabled=not(a and assay)); wd=st.slider(L('Docking weight','도킹 가중치'),0,100,30,key='research_weight_d',disabled=not(d and dock)); ws=st.slider(L('Reference similarity weight','기준 구조 유사도 가중치'),0,100,0,key='research_weight_s',disabled=not x.Tanimoto_Similarity.notna().any())
        weights={'pIC50':wa if a and assay else 0,'Docking_score':wd if d and dock else 0,'Tanimoto_Similarity':ws if x.Tanimoto_Similarity.notna().any() else 0}
        ranked=prioritize(x,weights); config.update({f'Priority weight {k}':w for k,w in weights.items()}); config['Priority method']='Weighted within-eligible percentiles; larger pIC50/similarity, lower docking; complete cases only'
        st.metric(L('Ranked compounds','순위 부여 화합물'),int(ranked.Priority_rank.notna().sum())); st.dataframe(ranked,hide_index=True); extras.append(('Follow-up Priorities',ranked))
        if not any(weights.values()): st.info(L('Enable a comparable data source or similarity weight.','비교 가능한 데이터 또는 유사도 가중치를 활성화하세요.'))
    return extras,config
