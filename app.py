from io import BytesIO
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import sklearn

SAMPLE = pd.DataFrame({'Compound':['Aspirin','Paracetamol','Ibuprofen','Caffeine','Benzoic acid','Catechol'], 'SMILES':['CC(=O)Oc1ccccc1C(=O)O','CC(=O)Nc1ccc(O)cc1','CC(C)Cc1ccc(C(C)C(=O)O)cc1','Cn1c(=O)c2c(ncn2C)n(C)c1=O','O=C(O)c1ccccc1','Oc1ccccc1O']})
DEFAULT = 'CC(=O)Oc1ccccc1C(=O)O'

def molecule(value):
    if pd.isna(value) or not str(value).strip(): return None
    m = Chem.MolFromSmiles(str(value).strip())
    return m if m is not None and m.GetNumAtoms() else None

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
    fields = ['Canonical_SMILES','MW','LogP','TPSA','HBD','HBA','Rotatable_Bonds','Lipinski_Violations','Violation_Details','PAINS_Count','PAINS_Pattern','Tanimoto_Similarity','Cluster','PCA1','PCA2','Screening_Result','Selection_Reason']
    for i, (_, row) in enumerate(data.iterrows()):
        r = row.to_dict(); r.update({f:None for f in fields}); r['Row_ID']=i+1
        m = molecule(row['SMILES'])
        if m is None:
            r.update(Screening_Result='Invalid',Selection_Reason='Invalid or empty SMILES'); records.append(r); continue
        mw,lp,tpsa,hbd,hba = Descriptors.MolWt(m),Descriptors.MolLogP(m),Descriptors.TPSA(m),Descriptors.NumHDonors(m),Descriptors.NumHAcceptors(m)
        v = [n for n,flag in [('MW',mw>500),('LogP',lp>5),('HBD',hbd>5),('HBA',hba>10)] if flag]
        patterns = [a.GetDescription() for a in catalog.GetMatches(m)]
        fp = fpgen.GetFingerprint(m); sim = DataStructs.TanimotoSimilarity(fp,rfp) if rfp is not None else None
        reasons = []
        if len(v)>max_lip: reasons.append('Lipinski violations')
        if exclude_pains and patterns: reasons.append('PAINS alert')
        if max_tpsa is not None and tpsa>max_tpsa: reasons.append('High TPSA')
        if min_sim is not None and sim<min_sim: reasons.append('Low similarity')
        r.update(Canonical_SMILES=Chem.MolToSmiles(m), MW=round(mw,2),LogP=round(lp,2),TPSA=round(tpsa,2),HBD=hbd,HBA=hba,Rotatable_Bonds=Descriptors.NumRotatableBonds(m),Lipinski_Violations=len(v),Violation_Details=', '.join(v) or 'None',PAINS_Count=len(patterns),PAINS_Pattern=', '.join(patterns) or 'None',Tanimoto_Similarity=sim,Screening_Result='Review' if reasons else 'Selected',Selection_Reason='; '.join(reasons) or 'Meets configured criteria')
        positions.append(i); fps.append(fpgen.GetFingerprintAsNumPy(m)); records.append(r)
    result = pd.DataFrame(records)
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
    settings={'Reference SMILES':reference,'Max Lipinski violations':max_lip,'Exclude PAINS alerts':exclude_pains,'Max TPSA':max_tpsa,'Min similarity':min_sim,'Requested clusters':k,'Actual clusters':actual_k,'PCA explained variance':variance,'Fingerprint':'Morgan radius 2 / 2048 bits','Clustering':'K-means / Euclidean / seed 42','RDKit version':rdBase.rdkitVersion,'scikit-learn version':sklearn.__version__}
    return result,settings

def export_report(result,settings):
    b=BytesIO()
    # Protect spreadsheet text from being interpreted as a formula.
    def safe(df):
        return df.map(lambda v: "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v)
    with pd.ExcelWriter(b,engine='openpyxl') as w:
        for name,frame in [('All Compounds',result),('Selected Candidates',result[result.Screening_Result=='Selected']),('Review Required',result[result.Screening_Result!='Selected']),('Screening Settings',pd.DataFrame(list(settings.items()),columns=['Parameter','Value']))]:
            safe(frame).to_excel(w,sheet_name=name,index=False)
            w.sheets[name].freeze_panes='A2'; w.sheets[name].auto_filter.ref=w.sheets[name].dimensions
    return b.getvalue()

def main():
    import streamlit as st
    import matplotlib.pyplot as plt
    st.set_page_config(page_title='MolScreen Lab',layout='wide')
    st.markdown('''<style>.stApp{background:#f5f6f4;color:#192e38} [data-testid="stSidebar"]{background:#e8eeeb} .stButton button,.stDownloadButton button{border-radius:3px} h1,h2,h3{letter-spacing:-.025em} [data-testid="stMetric"]{border-top:2px solid #345e60;padding-top:8px}</style>''',unsafe_allow_html=True)
    st.caption('CHEMINFORMATICS / RESEARCH WORKSPACE / V1.0')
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
        if upload is None: data=SAMPLE.copy(); st.caption('Using six public example structures.')
        elif upload.name.lower().endswith('.csv'): data=pd.read_csv(upload)
        else: data=pd.read_excel(upload,engine='openpyxl')
        data.columns=data.columns.astype(str).str.strip()
        if not {'Compound','SMILES'}.issubset(data.columns): raise ValueError('Required columns: Compound and SMILES.')
        if data.columns.duplicated().any(): raise ValueError('Duplicate column names.')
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
    t1,t2,t3,t4=st.tabs(['Analysis results','Structure gallery','AI clustering','Methods & export'])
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
    with t4:
        st.dataframe(pd.DataFrame([(a,str(b)) for a,b in settings.items()],columns=['Parameter','Value']),hide_index=True)
        st.write('PAINS is a structural warning, not confirmed assay interference. Lipinski is an oral drug-likeness heuristic. No IC50 prediction or experimental validation is included.')
    st.download_button('Export Excel report',export_report(result,settings),'MolScreen_Final_Report.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

if __name__=='__main__': main()
