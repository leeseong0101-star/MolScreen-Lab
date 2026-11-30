from io import BytesIO
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import sklearn

SAMPLE = pd.DataFrame({'Compound':['Aspirin','Paracetamol','Ibuprofen','Caffeine','Benzoic acid','Catechol'], 'SMILES':['CC(=O)Oc1ccccc1C(=O)O','CC(=O)Nc1ccc(O)cc1','CC(C)Cc1ccc(C(C)C(=O)O)cc1','Cn1c(=O)c2c(ncn2C)n(C)c1=O','O=C(O)c1ccccc1','Oc1ccccc1O']})
DEFAULT = 'CC(=O)Oc1ccccc1C(=O)O'


# Flexible input mapping for ACS exports and ordinary compound libraries.
NAME_ALIASES = ('compound','compoundname','caindexname','name','compoundid','id','casregistrynumber','casnumber')
SMILES_ALIASES = ('smiles','canonicalsmiles','isomericsmiles','smilesstring','structuresmiles')

def normalize_header(value):
    return ''.join(c for c in str(value).casefold() if c.isalnum())

def find_header(raw):
    for i in range(min(len(raw), 50)):
        cells = [normalize_header(v) for v in raw.iloc[i] if pd.notna(v)]
        if any(c in SMILES_ALIASES for c in cells):
            return i
    return 0

def table_from_raw(raw, header):
    if header >= len(raw): raise ValueError('Header row is outside the file.')
    names, used = [], set()
    for i, value in enumerate(raw.iloc[header]):
        base = str(value).strip() if pd.notna(value) and str(value).strip() else f'Column {i+1}'
        name, suffix = base, 2
        while name in used:
            name = f'{base} ({suffix})'; suffix += 1
        names.append(name); used.add(name)
    data = raw.iloc[header+1:].copy()
    data.columns = names
    data = data.replace(r'^\s*$', np.nan, regex=True).dropna(how='all').reset_index(drop=True)
    return data

def suggest_column(columns, aliases):
    for alias in aliases:
        for c in columns:
            if normalize_header(c) == alias: return c
    return None

def map_input(data, name_col, smiles_col):
    if name_col == smiles_col: raise ValueError('Choose different name and SMILES columns.')
    result = data.copy()
    # Keep original columns, including CAS numbers, and avoid collisions with derived fields.
    reserved = {'Compound','SMILES','Canonical_SMILES','MW','LogP','TPSA','HBD','HBA','Rotatable_Bonds','Lipinski_Violations','Violation_Details','PAINS_Count','PAINS_Pattern','Tanimoto_Similarity','Cluster','PCA1','PCA2','Screening_Result','Selection_Reason','Similarity_Rank','Row_ID','Scaffold_SMILES','Scaffold_Status','Scaffold_ID','Scaffold_Size'}
    used = set(result.columns) | reserved
    for col in list(result.columns):
        if col in reserved and not ((col == 'Compound' and col == name_col) or (col == 'SMILES' and col == smiles_col)):
            new = f'Input_{col}'
            while new in used: new = 'Input_' + new
            used.add(new); result.rename(columns={col:new},inplace=True)
    result['Compound'] = data[name_col].where(data[name_col].notna(), pd.Series([f'Compound {i+1}' for i in range(len(data))], index=data.index)) if name_col is not None else [f'Compound {i+1}' for i in range(len(data))]
    result['SMILES'] = data[smiles_col]
    return result

def molecule(value):
    if pd.isna(value) or not str(value).strip(): return None
    m = Chem.MolFromSmiles(str(value).strip())
    return m if m is not None and m.GetNumAtoms() else None

def scaffold_fields(m):
    if m is None:
        return None, 'Invalid SMILES'
    if len(Chem.GetMolFrags(m)) != 1 or not any(a.GetAtomicNum()==6 for a in m.GetAtoms()):
        return None, 'Outside scaffold scope'
    if any(a.GetAtomicNum() not in {1,5,6,7,8,9,14,15,16,17,34,35,53} for a in m.GetAtoms()):
        return None, 'Outside scaffold scope'
    if not m.GetRingInfo().NumRings():
        return None, 'Acyclic (no ring scaffold)'
    try:
        core = MurckoScaffold.GetScaffoldForMol(m)
        if not core.GetNumAtoms(): return None, 'No scaffold'
        return Chem.MolToSmiles(core, isomericSmiles=False), 'Assigned'
    except Exception:
        return None, 'Scaffold extraction failed'

def scaffold_summary(result):
    assigned = result[result.Scaffold_Status == 'Assigned']
    rows=[]
    for sid, g in assigned.groupby('Scaffold_ID',sort=True):
        rows.append({'Scaffold_ID':sid,'Scaffold_SMILES':g.Scaffold_SMILES.iloc[0], 'Compound_Count':len(g), 'Unique_Structures':g.Canonical_SMILES.nunique(), 'Selected_Count':int((g.Screening_Result=='Selected').sum()), 'Review_Count':int((g.Screening_Result=='Review').sum())})
    return pd.DataFrame(rows,columns=['Scaffold_ID','Scaffold_SMILES','Compound_Count','Unique_Structures','Selected_Count','Review_Count'])

def analyze(data, reference=DEFAULT, max_lip=1, exclude_pains=True, max_tpsa=None, min_sim=None, k=3):
    if not {'Compound','SMILES'}.issubset(data.columns): raise ValueError('Required columns: Compound, SMILES')
    if len(data)==0 or len(data)>2000: raise ValueError('Upload 1–2,000 rows.')
    ref = molecule(reference) if str(reference).strip() else None
    if str(reference).strip() and ref is None: raise ValueError('Invalid reference SMILES.')
    if min_sim is not None and ref is None: raise ValueError('Similarity filter requires a reference.')
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    rfp = fpgen.GetFingerprint(ref) if ref is not None else None
    params = FilterCatalogParams()
    for c in [params.FilterCatalogs.PAINS_A,params.FilterCatalogs.PAINS_B,params.FilterCatalogs.PAINS_C]: params.AddCatalog(c)
    catalog = FilterCatalog(params)
    records, fps, positions = [], [], []
    fields = ['Canonical_SMILES','MW','LogP','TPSA','HBD','HBA','Rotatable_Bonds','Lipinski_Violations','Violation_Details','PAINS_Count','PAINS_Pattern','Tanimoto_Similarity','Cluster','PCA1','PCA2','Screening_Result','Selection_Reason','Scaffold_SMILES','Scaffold_Status','Scaffold_ID','Scaffold_Size']
    for i, (_, row) in enumerate(data.iterrows()):
        r = row.to_dict(); r.update({f:None for f in fields}); r['Row_ID']=i+1
        m = molecule(row['SMILES'])
        r['Scaffold_SMILES'], r['Scaffold_Status'] = scaffold_fields(m)
        if m is None:
            r.update(Screening_Result='Invalid',Selection_Reason='Invalid or empty SMILES'); records.append(r); continue
        mw,lp,tpsa,hbd,hba = Descriptors.MolWt(m),Descriptors.MolLogP(m),Descriptors.TPSA(m),Descriptors.NumHDonors(m),Descriptors.NumHAcceptors(m)
        v = [n for n,flag in [('MW',mw>500),('LogP',lp>5),('HBD',hbd>5),('HBA',hba>10)] if flag]
        patterns = [a.GetDescription() for a in catalog.GetMatches(m)]
        fp = fpgen.GetFingerprint(m); sim = DataStructs.TanimotoSimilarity(fp,rfp) if rfp is not None else None
        reasons = []
        if not any(a.GetAtomicNum()==6 for a in m.GetAtoms()): reasons.append('No carbon: outside organic drug-likeness scope')
        if len(Chem.GetMolFrags(m))>1: reasons.append('Multiple fragments: review salt or mixture')
        if any(a.GetAtomicNum() in {3,4,11,12,13,19,20,21,22,23,24,25,26,27,28,29,30,31,37,38,39,40,41,42,43,44,45,46,47,48,49,50,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83} for a in m.GetAtoms()): reasons.append('Metal-containing structure: review descriptor applicability')
        if len(v)>max_lip: reasons.append('Lipinski violations')
        if exclude_pains and patterns: reasons.append('PAINS alert')
        if max_tpsa is not None and tpsa>max_tpsa: reasons.append('High TPSA')
        if min_sim is not None and sim<min_sim: reasons.append('Low similarity')
        r.update(Canonical_SMILES=Chem.MolToSmiles(m), MW=round(mw,2),LogP=round(lp,2),TPSA=round(tpsa,2),HBD=hbd,HBA=hba,Rotatable_Bonds=Descriptors.NumRotatableBonds(m),Lipinski_Violations=len(v),Violation_Details=', '.join(v) or 'None',PAINS_Count=len(patterns),PAINS_Pattern=', '.join(patterns) or 'None',Tanimoto_Similarity=sim,Screening_Result='Review' if reasons else 'Selected',Selection_Reason='; '.join(reasons) or 'Meets configured criteria')
        positions.append(i); fps.append(fpgen.GetFingerprintAsNumPy(m)); records.append(r)
    result = pd.DataFrame(records)
    counts = result.loc[result.Scaffold_Status=='Assigned','Scaffold_SMILES'].value_counts()
    ordered = sorted(counts.index, key=lambda core: (-counts[core],core))
    ids = {core:f'SCF-{i+1:03d}' for i,core in enumerate(ordered)}
    result['Scaffold_ID'] = result.Scaffold_SMILES.map(ids)
    result['Scaffold_Size'] = result.Scaffold_SMILES.map(counts).astype('Int64')
    actual_k = 0; variance = None
    if fps:
        X=np.asarray(fps,dtype=float); distinct=len(np.unique(X,axis=0)); actual_k=min(int(k),distinct)
        labels=KMeans(n_clusters=actual_k,n_init=20,random_state=42).fit_predict(X)+1 if actual_k>1 else np.ones(len(X),dtype=int)
        result.loc[positions,'Cluster']=labels
        if distinct>=2 and len(X)>=2:
            pca=PCA(n_components=2); coords=pca.fit_transform(X); variance=float(sum(pca.explained_variance_ratio_))
            result.loc[positions,'PCA1']=coords[:,0]; result.loc[positions,'PCA2']=coords[:,1]
    result['Cluster']=result['Cluster'].astype('Int64')
    result['Similarity_Rank']=pd.to_numeric(result['Tanimoto_Similarity']).rank(ascending=False,method='min').astype('Int64')
    result=result.sort_values(['Tanimoto_Similarity','Row_ID'],ascending=[False,True],na_position='last').reset_index(drop=True)
    settings={'Reference SMILES':reference,'Max Lipinski violations':max_lip,'Exclude PAINS alerts':exclude_pains,'Max TPSA':max_tpsa,'Min similarity':min_sim,'Requested clusters':k,'Actual clusters':actual_k,'PCA explained variance':variance,'Fingerprint':'Morgan radius 2 / 2048 bits','Clustering':'K-means / Euclidean / seed 42','Scaffold method':'Bemis–Murcko / atom and bond types retained / stereochemistry ignored / single organic ring-containing structures only','Scaffold IDs':'Ranked by input row count, then canonical scaffold SMILES; IDs are dataset-specific','RDKit version':rdBase.rdkitVersion,'scikit-learn version':sklearn.__version__}
    return result,settings

def export_report(result,settings):
    b=BytesIO()
    # Protect spreadsheet text from being interpreted as a formula.
    def safe(df):
        return df.map(lambda v: "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v)
    with pd.ExcelWriter(b,engine='openpyxl') as w:
        for name,frame in [('All Compounds',result),('Selected Candidates',result[result.Screening_Result=='Selected']),('Review Required',result[result.Screening_Result!='Selected']),('Scaffold Summary',scaffold_summary(result)),('Screening Settings',pd.DataFrame(list(settings.items()),columns=['Parameter','Value']))]:
            safe(frame).to_excel(w,sheet_name=name,index=False)
            w.sheets[name].freeze_panes='A2'; w.sheets[name].auto_filter.ref=w.sheets[name].dimensions
    return b.getvalue()

def main():
    import streamlit as st
    import matplotlib.pyplot as plt
    st.set_page_config(page_title='MolScreen Lab',layout='wide')
    st.markdown('''<style>.stButton button,.stDownloadButton button{border-radius:3px} h1,h2,h3{letter-spacing:-.025em} [data-testid="stMetric"]{border-top:2px solid #345e60;padding-top:8px}</style>''',unsafe_allow_html=True)
    st.caption('CHEMINFORMATICS / RESEARCH WORKSPACE / V1.2')
    st.title('MolScreen Lab')
    st.write('Molecular screening & structural exploration')
    st.info('Public or authorized data only. This research prototype is not an activity predictor.')
    with st.sidebar:
        st.header('Screening configuration')
        ref=st.text_area('Reference SMILES (optional)',DEFAULT)
        lip=st.slider('Maximum Lipinski violations',0,4,1)
        pains=st.checkbox('Exclude PAINS alerts from selected list',True)
        tpsa=st.checkbox('Apply TPSA limit')
        tp=st.number_input('Maximum TPSA (Å²)',0.0,1000.0,90.0,disabled=not tpsa)
        sim=st.checkbox('Apply similarity cutoff')
        si=st.slider('Minimum Tanimoto similarity',0.0,1.0,0.3,0.05,disabled=not sim)
        k=st.slider('Requested clusters',2,10,3)
    upload=st.file_uploader('Upload compound library (Excel or CSV)',type=['xlsx','csv'])
    st.download_button('Download sample CSV',SAMPLE.to_csv(index=False).encode(),'molscreen_sample.csv','text/csv')
    try:
        if upload is None:
            data=SAMPLE.copy(); st.caption('Using six public example structures.')
        else:
            if upload.name.lower().endswith('.csv'):
                import csv
                text=upload.getvalue().decode('utf-8-sig')
                rows=list(csv.reader(text.splitlines(keepends=True)))
                raw=pd.DataFrame(rows)
            else:
                book=pd.ExcelFile(upload,engine='openpyxl')
                sheet=st.selectbox('Excel sheet',book.sheet_names)
                raw=pd.read_excel(book,sheet_name=sheet,header=None,dtype=object)
            if raw.empty: raise ValueError('The file or sheet is empty.')
            detected=find_header(raw)
            header=int(st.number_input('Header row (Excel row number)',min_value=1,max_value=len(raw),value=detected+1,key=f'header_{upload.name}_{sheet if not upload.name.lower().endswith(".csv") else "csv"}_{detected}_{len(raw)}'))-1
            table=table_from_raw(raw,header)
            columns=list(table.columns)
            suggested_smiles=suggest_column(columns,SMILES_ALIASES)
            suggested_name=suggest_column(columns,NAME_ALIASES)
            smiles_col=st.selectbox('SMILES column', [None]+columns,index=columns.index(suggested_smiles)+1 if suggested_smiles else 0,format_func=lambda x: x if x is not None else 'Select a column')
            name_options=[None]+[c for c in columns if c!=smiles_col]
            name_col=st.selectbox('Compound name column',name_options,index=name_options.index(suggested_name) if suggested_name in name_options else 0,format_func=lambda x: x if x is not None else 'Generate compound IDs')
            if smiles_col is None: st.warning('Select the column containing SMILES.'); return
            data=map_input(table,name_col,smiles_col)
            st.caption(f'{len(data)} data rows after header row {header+1}. Original identifiers are retained.')
        st.dataframe(data.head(10),hide_index=True)
    except Exception as e:
        st.error(str(e)); return
    import hashlib
    key=(hashlib.sha256(pd.util.hash_pandas_object(data,index=True).values.tobytes()).hexdigest(),tuple(data.columns),ref,lip,pains,tpsa,tp,sim,si,k)
    if st.button('Run analysis',type='primary'):
        st.session_state.pop('screen',None)
        try:
            with st.spinner('Calculating molecular descriptors and fingerprints...'):
                result,settings=analyze(data,ref,lip,pains,tp if tpsa else None,si if sim else None,k)
                st.session_state['screen']=(key,result,settings)
        except Exception as e: st.error(str(e))
    if 'screen' not in st.session_state: return
    old,result,settings=st.session_state['screen']
    if old!=key: st.warning('Input or settings changed. Run analysis again.'); return
    cols=st.columns(4)
    for c,(name,n) in zip(cols,[('Total',len(result)),('Selected',(result.Screening_Result=='Selected').sum()),('Review',(result.Screening_Result=='Review').sum()),('Invalid',(result.Screening_Result=='Invalid').sum())]): c.metric(name,int(n))
    t1,t2,t3,t5,t4=st.tabs(['Analysis results','Structure gallery','AI clustering','Scaffold analysis','Methods & export'])
    with t1:
        choice=st.radio('Show', ['All','Selected','Review','Invalid'],horizontal=True)
        subset=result if choice=='All' else result[result.Screening_Result==choice]
        st.dataframe(subset,hide_index=True)
        st.caption('Selection means matching configured rules, not proven activity or safety.')
    with t2:
        valid=result[result.Screening_Result!='Invalid'].head(12)
        mols=[molecule(x) for x in valid.SMILES]
        legends=[str(r.Compound)[:45]+(f' | T={r.Tanimoto_Similarity:.3f}' if pd.notna(r.Tanimoto_Similarity) else '') for r in valid.itertuples()]
        if mols: st.image(Draw.MolsToGridImage(mols,molsPerRow=3,subImgSize=(300,220),legends=legends))
        else: st.write('No valid structures.')
        st.caption('Up to 12 valid compounds, ranked by similarity if a reference is supplied.')
    with t3:
        plotted=result.dropna(subset=['PCA1','PCA2'])
        if not plotted.empty:
            fig,ax=plt.subplots(figsize=(8,5))
            for label,g in plotted.groupby('Cluster'):
                ax.scatter(g.PCA1,g.PCA2,label=f'Cluster {label}',alpha=.8)
                if len(plotted)<=20:
                    for r in g.itertuples(): ax.annotate(str(r.Compound)[:24],(r.PCA1,r.PCA2),xytext=(4,4),textcoords='offset points',fontsize=8)
            ax.set(xlabel='PC1',ylabel='PC2'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption(f"PCA explained variance: {settings['PCA explained variance']:.1%}")
        else: st.write('At least two distinct fingerprints are needed for PCA.')
        st.caption('K-means uses Euclidean distance, not Tanimoto distance. Cluster IDs do not represent activity or rank.')
    with t5:
        summary=scaffold_summary(result)
        assigned=result[result.Scaffold_Status=='Assigned']
        a,b,c=st.columns(3)
        a.metric('Unique scaffolds',len(summary))
        b.metric('Assigned compounds',len(assigned))
        c.metric('Unassigned rows',len(result)-len(assigned))
        st.caption('Bemis–Murcko cores retain rings and linkers; most terminal side chains are removed. Stereochemistry is ignored for grouping. No-ring, mixture, metal and invalid structures are not grouped into a common scaffold.')
        st.dataframe(result.Scaffold_Status.value_counts().rename_axis('Status').reset_index(name='Rows'),hide_index=True)
        if not summary.empty:
            st.bar_chart(summary.set_index('Scaffold_ID').Compound_Count.head(20))
            st.dataframe(summary,hide_index=True)
            sid=st.selectbox('Inspect scaffold',summary.Scaffold_ID.tolist())
            group=assigned[assigned.Scaffold_ID==sid]
            core=molecule(group.Scaffold_SMILES.iloc[0])
            st.image(Draw.MolToImage(core,size=(320,220)),caption=f'{sid}: common core')
            st.dataframe(group,hide_index=True)
            shown=group.head(12)
            st.image(Draw.MolsToGridImage([molecule(v) for v in shown.SMILES],molsPerRow=3,subImgSize=(300,220),legends=[str(v)[:45] for v in shown.Compound]))
            st.caption('Up to 12 member structures. Counts include duplicate input rows; unique structures are listed separately. Scaffold membership is not evidence of shared activity.')
        else:
            st.info('No eligible ring scaffolds in this input.')
    with t4:
        st.dataframe(pd.DataFrame([(a,str(b)) for a,b in settings.items()],columns=['Parameter','Value']),hide_index=True)
        st.write('PAINS is a structural warning, not confirmed assay interference. Lipinski is an oral drug-likeness heuristic. No IC50 prediction or experimental validation is included.')
    st.download_button('Export Excel report',export_report(result,settings),'MolScreen_Final_Report.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

if __name__=='__main__': main()
