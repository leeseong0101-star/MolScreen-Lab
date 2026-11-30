"""Target-specific exploratory QSAR with a held-out scaffold split."""
import hashlib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from research import UNITS, numeric


def fit_qsar(result, activity_col, unit, cutoff=0.4):
    x = result[['Row_ID','Compound','Canonical_SMILES']].copy().reset_index(drop=True)
    raw = result[activity_col].reset_index(drop=True)
    blank = raw.isna() | raw.astype(str).str.strip().eq('')
    a = numeric(raw, True)
    y = -np.log10(a) - np.log10(UNITS[unit])
    y = y.where(y.between(0,15))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    fps, groups, structures = {}, {}, {}
    for i,s in enumerate(x.Canonical_SMILES):
        if pd.isna(s): continue
        m=Chem.MolFromSmiles(str(s))
        if m is None or len(Chem.GetMolFrags(m))!=1 or not any(a.GetAtomicNum()==6 for a in m.GetAtoms()): continue
        if any(a.GetAtomicNum() not in {1,5,6,7,8,9,14,15,16,17,34,35,53} for a in m.GetAtoms()): continue
        fps[i]=gen.GetFingerprint(m)
        structures[i]=Chem.MolToSmiles(m,isomericSmiles=True)
        core=MurckoScaffold.GetScaffoldForMol(m)
        groups[i]=Chem.MolToSmiles(core,isomericSmiles=False) if core.GetNumAtoms() else 'ACYCLIC'
    labeled=[i for i in fps if pd.notna(y[i])]
    counts=pd.Series([structures[i] for i in labeled],dtype=str).value_counts()
    known={structures[i] for i in labeled}
    trainable=[i for i in labeled if counts[structures[i]]==1]
    g=np.array([groups[i] for i in trainable]); ids=np.array(trainable,dtype=int)
    if len(ids)<40 or len(set(g))<5:
        raise ValueError('MIN_DATA')
    split=None
    for tr,te in GroupShuffleSplit(n_splits=30,test_size=0.25,random_state=42).split(ids,groups=g):
        if len(tr)>=25 and len(te)>=10:
            split=(ids[tr],ids[te]); break
    if split is None: raise ValueError('MIN_SPLIT')
    tr,te=split
    def features(indices): return np.array([np.asarray(fps[int(i)],dtype=np.uint8) for i in indices])
    def model(): return RandomForestRegressor(n_estimators=150,min_samples_leaf=2,max_features='sqrt',random_state=42,n_jobs=1)
    def nearest(i, reference): return max(DataStructs.BulkTanimotoSimilarity(fps[int(i)],[fps[int(j)] for j in reference]))
    def metrics(actual,pred):
        return {'MAE_pIC50':mean_absolute_error(actual,pred),'RMSE_pIC50':float(np.sqrt(mean_squared_error(actual,pred))),'R2':r2_score(actual,pred) if np.std(actual)>1e-12 else np.nan}
    rf=model().fit(features(tr),y.iloc[tr]); pred=rf.predict(features(te)); base=np.repeat(y.iloc[tr].mean(),len(te))
    scores=pd.DataFrame([{'Model':'Random Forest',**metrics(y.iloc[te],pred)},{'Model':'Training mean baseline',**metrics(y.iloc[te],base)}])
    hold=x.iloc[te].copy(); hold['Scaffold_group']=[groups[i] for i in te]; hold['Measured_pIC50']=y.iloc[te].values; hold['Predicted_pIC50']=pred; hold['Residual']=hold.Measured_pIC50-hold.Predicted_pIC50; hold['Nearest_train_similarity']=[nearest(i,tr) for i in te]
    x['Measured_pIC50']=y; x['Scaffold_group']=pd.Series(groups); x['QSAR_status']='Unsupported structure'; x['Predicted_pIC50']=np.nan; x['Predicted_IC50_nM']=np.nan; x['Nearest_training_similarity']=np.nan
    for i in fps:
        if i in labeled: status='Measured / duplicate excluded' if counts[structures[i]]>1 else ('Training' if i in tr else 'Held-out test')
        elif not blank[i]: status='Non-exact or invalid IC50'
        elif structures[i] in known: status='Known structure / no prediction'
        else: status='Unmeasured'
        x.loc[i,'QSAR_status']=status
    candidates=x.index[x.QSAR_status=='Unmeasured'].tolist()
    final=model().fit(features(ids),y.iloc[ids])
    if candidates:
        p=final.predict(features(candidates)); similarities=[nearest(i,ids) for i in candidates]
        x.loc[candidates,'Predicted_pIC50']=p; x.loc[candidates,'Predicted_IC50_nM']=10**(9-p); x.loc[candidates,'Nearest_training_similarity']=similarities
        x.loc[candidates,'QSAR_status']=['Low similarity / extrapolation' if s<cutoff else 'Exploratory prediction' for s in similarities]
    config={'QSAR labeled unique':len(ids),'QSAR train rows':len(tr),'QSAR test rows':len(te),'QSAR train groups':len(set(groups[i] for i in tr)),'QSAR test groups':len(set(groups[i] for i in te)),'QSAR split':'Bemis-Murcko groups; acyclic grouped; seed 42; first feasible split by size','QSAR model':'Random Forest 150 trees, min_samples_leaf=2, sqrt features; Morgan radius 2 / 2048 bits / chirality','QSAR similarity threshold':cutoff,'QSAR refit':'All eligible unique exact measured rows after held-out evaluation','QSAR duplicate policy':'Exclude repeated exact structures; no arbitrary replicate averaging','QSAR pIC50 range':'0 to 15; positive exact IC50 only'}
    config['QSAR validation status']='Weak' if scores.iloc[0].MAE_pIC50>=scores.iloc[1].MAE_pIC50 or pd.isna(scores.iloc[0].R2) or scores.iloc[0].R2<=0 else 'Exploratory internal validation only'
    config['QSAR synthetic demo']=bool('QSAR_Demo' in result and result['QSAR_Demo'].astype(str).str.contains('SYNTHETIC',case=False).any())
    return scores,hold,x,config


def demo_data():
    cores=['c1ccccc1','c1ccncc1','c1nccnc1','c1ccc2ccccc2c1','c1ccc2[nH]ccc2c1','C1CCCCC1','c1ccsc1','c1ccoc1']
    subs=['C','CC','CCC','F','Cl','Br','CO','O']
    rows=[{'Compound':f'SYN-{j}-{i}','SMILES':p+c,'IC50_nM':10**(1+(i%4)*0.5+j*0.2)} for j,c in enumerate(cores) for i,p in enumerate(subs)]
    rows += [{'Compound':'SYN-unmeasured-1','SMILES':'N#Cc1ccccc1','IC50_nM':None},{'Compound':'SYN-unmeasured-2','SMILES':'N#Cc1ccncc1','IC50_nM':None}]
    return pd.DataFrame(rows).assign(QSAR_Demo='SYNTHETIC; invented labels, not experimental evidence')


def qsar_ui(st,result,ko,input_columns=None):
    L=lambda en,kr: kr if ko else en
    if 'QSAR_Demo' in result and result['QSAR_Demo'].astype(str).str.contains('SYNTHETIC',case=False).any():
        st.warning(L('Synthetic demo only: no biological target or experimental validity.','가상 실습 데이터: 실제 타깃이나 실험적 유효성이 없습니다.'))
    st.caption(L('Train on one target and comparable exact IC50 measurements. Keep unmeasured IC50 cells blank in the same file. No pretrained universal model.','동일 타깃·비교 가능한 정확한 실측 IC50으로 학습합니다. 같은 파일의 미측정 화합물은 IC50 셀을 비워 두세요. 범용 사전학습 모델은 없습니다.'))
    source=[c for c in (input_columns if input_columns is not None else result.columns) if c in result.columns and c not in {'SMILES','Canonical_SMILES','Compound'}]
    options=[None]+[c for c in source if 'ic50' in str(c).lower()]
    other=[c for c in source if c not in options]
    options+=other
    guess=next((i for i,c in enumerate(options) if c is not None and ''.join(ch for ch in str(c).lower() if ch.isalnum()) in {'ic50','ic50nm','ic50um','ic50μm','ic50pm','ic50mm','ic50m','실험ic50'}),0)
    col=st.selectbox(L('Measured IC50 column','실측 IC50 열'),options,index=guess,format_func=lambda c:c if c is not None else L('Select column','열 선택'),key='qsar_column')
    norm=''.join(ch for ch in str(col).lower() if ch.isalnum())
    default={'ic50pm':'pM','ic50um':'µM','ic50μm':'µM','ic50mm':'mM','ic50m':'M'}.get(norm,'nM')
    unit=st.selectbox(L('IC50 unit (all rows)','IC50 단위 (전체 행)'),list(UNITS),index=list(UNITS).index(default),key=f'qsar_unit_{col}')
    target=st.text_input(L('Target / assay identifier','타깃 / 실험 조건 식별자'),key='qsar_target').strip()
    cutoff=st.slider(L('Low similarity warning threshold','낮은 유사도 경고 기준'),0.0,1.0,0.4,0.05,key='qsar_cutoff')
    digest=hashlib.sha256(pd.util.hash_pandas_object(result,index=True).values.tobytes()).hexdigest()
    key=(digest,col,unit,target,cutoff)
    ok=st.checkbox(L('I confirm comparable exact IC50 for one target, or synthetic demo only','실제 데이터는 단일 타깃·비교 가능한 정확한 IC50임을 확인하거나, 가상 실습용임을 확인합니다'),key=f'qsar_confirm_{digest[:16]}_{col}_{unit}_{target}')
    st.caption(L('Minimum: 40 unique measured compounds, 5 scaffold groups; held-out test ≥10, train ≥25. Small or heterogeneous data are not sufficient.','최소 고유 실측 화합물 40종, 골격 그룹 5개; 검증 10종 이상, 학습 25종 이상. 소량 또는 이질적인 데이터는 적합하지 않습니다.'))
    if st.button(L('Train and evaluate QSAR','QSAR 학습 및 검증'),key='qsar_train',disabled=not(col and target and ok)):
        st.session_state.pop('qsar_result',None)
        try:
            with st.spinner(L('Training and evaluating...','학습 및 검증 중...')):
                scores,hold,preds,config=fit_qsar(result,col,unit,cutoff)
                config.update({'QSAR target/assay':target,'QSAR activity column':col,'QSAR unit':unit})
                st.session_state['qsar_result']=(key,scores,hold,preds,config)
        except ValueError as e:
            errors={'MIN_DATA':L('Not enough eligible unique measured compounds or scaffold groups.','유효한 고유 실측 화합물 또는 골격 그룹이 부족합니다.'),'MIN_SPLIT':L('No feasible scaffold split; add more diverse measured structures.','골격 분리 검증에 필요한 데이터가 부족합니다. 다양한 실측 구조를 추가하세요.')}
            st.warning(errors.get(str(e),str(e)))
        except Exception as e: st.error(str(e))
    if not ok or 'qsar_result' not in st.session_state: return [],{}
    old,scores,hold,preds,config=st.session_state['qsar_result']
    if old!=key: st.info(L('Settings changed. Train again.','설정이 변경되었습니다. 다시 학습하세요.')); return [],{}
    st.subheader(L('Held-out scaffold test','독립 골격 검증 결과')); st.dataframe(scores,hide_index=True)
    st.scatter_chart(hold,x='Measured_pIC50',y='Predicted_pIC50'); st.dataframe(hold,hide_index=True)
    if scores.iloc[0].MAE_pIC50>=scores.iloc[1].MAE_pIC50 or pd.isna(scores.iloc[0].R2) or scores.iloc[0].R2<=0:
        st.warning(L('Weak validation: do not use predictions for decisions.','검증 성능이 낮습니다. 예측값을 연구 의사결정에 사용하지 마세요.'))
    st.caption(L('One held-out split is internal validation, not prospective experimental validation. Similarity is a warning heuristic, not a confidence interval.','단일 골격 분리 검증은 내부 검증이며 전향적 실험 검증이 아닙니다. 유사도는 경고용 참고 지표이며 신뢰구간이 아닙니다.'))
    st.subheader(L('Unmeasured compounds / final refit','미측정 화합물 / 전체 학습 재적합')); st.dataframe(preds,hide_index=True)
    st.caption(L('Predictions are separate from measured IC50 and do not alter screening or measured-data rankings.','예측값은 실측 IC50과 분리되며 기존 스크리닝 및 실측 기반 순위에 반영되지 않습니다.'))
    return [('QSAR Metrics',scores),('QSAR Heldout',hold),('QSAR Predictions',preds)],config
