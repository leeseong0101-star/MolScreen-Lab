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
from research import research_ui
from qsar import qsar_ui, demo_data
from reporting import report_ui
from process_lab import process_ui
from doe_lab import doe_ui

SAMPLE = pd.DataFrame({'Compound':['Aspirin','Paracetamol','Ibuprofen','Caffeine','Benzoic acid','Catechol'], 'SMILES':['CC(=O)Oc1ccccc1C(=O)O','CC(=O)Nc1ccc(O)cc1','CC(C)Cc1ccc(C(C)C(=O)O)cc1','Cn1c(=O)c2c(ncn2C)n(C)c1=O','O=C(O)c1ccccc1','Oc1ccccc1O']})
DEFAULT = 'CC(=O)Oc1ccccc1C(=O)O'


# Flexible input mapping for ACS exports and ordinary compound libraries.
NAME_ALIASES = ('compound','compoundname','caindexname','name','compoundid','id','casregistrynumber','casnumber','화합물','화합물명','화합물이름','화합물id','물질명','물질번호','화합물번호','이름','cas번호')
SMILES_ALIASES = ('smiles','canonicalsmiles','isomericsmiles','smilesstring','structuresmiles','스마일스','구조smiles','화학구조smiles','표준smiles')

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

def export_report(result,settings,extra_sheets=()):
    b=BytesIO()
    # Protect spreadsheet text from being interpreted as a formula.
    def safe(df):
        return df.map(lambda v: "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v)
    with pd.ExcelWriter(b,engine='openpyxl') as w:
        for name,frame in [('All Compounds',result),('Selected Candidates',result[result.Screening_Result=='Selected']),('Review Required',result[result.Screening_Result!='Selected']),('Scaffold Summary',scaffold_summary(result)),('Screening Settings',pd.DataFrame(list(settings.items()),columns=['Parameter','Value']))]+list(extra_sheets):
            safe(frame).to_excel(w,sheet_name=name,index=False)
            w.sheets[name].freeze_panes='A2'; w.sheets[name].auto_filter.ref=w.sheets[name].dimensions
    return b.getvalue()


UI_KO = {'CHEMINFORMATICS / RESEARCH WORKSPACE / V1.2': '화학정보학 / 연구 분석 플랫폼 / V1.3', 'Molecular screening & structural exploration': '화합물 스크리닝 및 구조 분석', 'Public or authorized data only. This research prototype is not an activity predictor.': '공개 또는 사용 허가된 데이터만 사용하세요. 이 연구용 프로토타입은 약효 예측 모델이 아닙니다.', 'Screening configuration': '스크리닝 설정', 'Reference SMILES (optional)': '기준 화합물 SMILES (선택 사항)', 'Maximum Lipinski violations': 'Lipinski 최대 위반 수', 'Exclude PAINS alerts from selected list': 'PAINS 경고 화합물을 선별 목록에서 제외', 'Apply TPSA limit': 'TPSA 상한 적용', 'Maximum TPSA (Å²)': '최대 TPSA (Å²)', 'Apply similarity cutoff': '구조 유사도 하한 적용', 'Minimum Tanimoto similarity': '최소 Tanimoto 유사도', 'Requested clusters': '군집 수', 'Upload compound library (Excel or CSV)': '화합물 파일 업로드 (Excel 또는 CSV)', 'Download sample CSV': '예제 CSV 다운로드', 'Using six public example structures.': '공개 예제 화합물 6종을 사용 중입니다.', 'Excel sheet': 'Excel 시트', 'Header row (Excel row number)': '열 제목 행 (Excel 행 번호)', 'SMILES column': 'SMILES 열', 'Select a column': '열을 선택하세요', 'Compound name column': '화합물 이름 열', 'Generate compound IDs': '화합물 ID 자동 생성', 'Select the column containing SMILES.': 'SMILES가 포함된 열을 선택하세요.', 'Run analysis': '분석 실행', 'Calculating molecular descriptors and fingerprints...': '분자 물성과 Fingerprint를 계산하고 있습니다...', 'Input or settings changed. Run analysis again.': '입력 또는 설정이 변경되었습니다. 분석을 다시 실행하세요.', 'Analysis results': '분석 결과', 'Structure gallery': '화학구조 보기', 'AI clustering': 'AI 군집화', 'Scaffold analysis': '골격 분석', 'Methods & export': '분석 방법 및 내보내기', 'Show': '표시 범위', 'Selection means matching configured rules, not proven activity or safety.': '선별은 설정된 조건을 충족한다는 뜻이며 약효나 안전성을 보장하지 않습니다.', 'No valid structures.': '유효한 화학구조가 없습니다.', 'Up to 12 valid compounds, ranked by similarity if a reference is supplied.': '유효 화합물 최대 12개를 표시합니다. 기준 화합물이 있으면 유사도 순으로 정렬합니다.', 'At least two distinct fingerprints are needed for PCA.': 'PCA에는 서로 다른 Fingerprint가 최소 2개 필요합니다.', 'K-means uses Euclidean distance, not Tanimoto distance. Cluster IDs do not represent activity or rank.': 'K-means는 Tanimoto가 아닌 유클리드 거리를 사용합니다. 군집 번호는 활성이나 순위를 뜻하지 않습니다.', 'Unique scaffolds': '고유 골격 수', 'Assigned compounds': '골격 분류 완료', 'Unassigned rows': '미분류 행', 'Bemis–Murcko cores retain rings and linkers; most terminal side chains are removed. Stereochemistry is ignored for grouping. No-ring, mixture, metal and invalid structures are not grouped into a common scaffold.': 'Bemis–Murcko 골격은 고리와 연결부를 유지하고 대부분의 말단 치환기를 제거합니다. 분류 시 입체화학은 고려하지 않으며, 비고리형·혼합물·금속·잘못된 구조는 공통 골격으로 분류하지 않습니다.', 'Inspect scaffold': '골격 선택', 'Up to 12 member structures. Counts include duplicate input rows; unique structures are listed separately. Scaffold membership is not evidence of shared activity.': '소속 구조는 최대 12개를 표시합니다. 개수에는 중복 행이 포함되며 고유 구조 수는 별도로 표시합니다. 같은 골격이 동일 활성을 의미하지는 않습니다.', 'No eligible ring scaffolds in this input.': '분류 가능한 고리 골격이 없습니다.', 'PAINS is a structural warning, not confirmed assay interference. Lipinski is an oral drug-likeness heuristic. No IC50 prediction or experimental validation is included.': 'PAINS는 구조적 경고이며 실험 간섭을 확정하지 않습니다. Lipinski는 경구용 약물 유사성의 경험적 기준입니다. IC50 예측이나 실험 검증 기능은 포함하지 않습니다.', 'Export Excel report': 'Excel 보고서 다운로드', 'The file or sheet is empty.': '파일 또는 시트가 비어 있습니다.', 'Header row is outside the file.': '제목 행이 파일 범위를 벗어났습니다.', 'Choose different name and SMILES columns.': '화합물 이름 열과 SMILES 열은 서로 달라야 합니다.', 'Required columns: Compound, SMILES': '필수 열: Compound, SMILES', 'Upload 1–2,000 rows.': '1~2,000개 행을 업로드하세요.', 'Invalid reference SMILES.': '기준 화합물 SMILES가 잘못되었습니다.', 'Similarity filter requires a reference.': '유사도 필터를 사용하려면 기준 화합물이 필요합니다.'}
STATUS_KO = {'Total': '전체', 'Selected': '선별', 'Review': '추가 검토', 'Invalid': '입력 오류', 'All': '전체', 'Assigned': '분류 완료', 'Invalid SMILES': '잘못된 SMILES', 'Outside scaffold scope': '골격 분석 범위 외', 'Acyclic (no ring scaffold)': '비고리형 (고리 없음)', 'No scaffold': '골격 없음', 'Scaffold extraction failed': '골격 추출 실패'}
COLUMN_KO = {'Compound': '화합물', 'SMILES': 'SMILES', 'Canonical_SMILES': '표준 SMILES', 'MW': '분자량 (MW)', 'LogP': 'LogP', 'TPSA': 'TPSA (Å²)', 'HBD': '수소결합 주개 (HBD)', 'HBA': '수소결합 받개 (HBA)', 'Rotatable_Bonds': '회전 가능 결합 수', 'Lipinski_Violations': 'Lipinski 위반 수', 'Violation_Details': '위반 항목', 'PAINS_Count': 'PAINS 경고 수', 'PAINS_Pattern': 'PAINS 패턴', 'Tanimoto_Similarity': 'Tanimoto 유사도', 'Cluster': '군집', 'Screening_Result': '선별 결과', 'Selection_Reason': '선별 근거', 'Similarity_Rank': '유사도 순위', 'Row_ID': '입력 행 ID', 'Scaffold_SMILES': '골격 SMILES', 'Scaffold_Status': '골격 분석 상태', 'Scaffold_ID': '골격 ID', 'Scaffold_Size': '골격 소속 화합물 수', 'Compound_Count': '화합물 수', 'Unique_Structures': '고유 구조 수', 'Selected_Count': '선별 수', 'Review_Count': '추가 검토 수', 'Status': '상태', 'Rows': '행 수', 'Parameter': '분석 설정', 'Value': '값'}
REASON_KO = {'Invalid or empty SMILES': '잘못되었거나 비어 있는 SMILES', 'No carbon: outside organic drug-likeness scope': '탄소 없음: 유기 저분자 약물 유사성 평가 범위 외', 'Multiple fragments: review salt or mixture': '여러 분자 조각: 염 또는 혼합물 검토', 'Metal-containing structure: review descriptor applicability': '금속 포함 구조: 물성 계산 적용 가능성 검토', 'Lipinski violations': 'Lipinski 기준 위반', 'PAINS alert': 'PAINS 경고', 'High TPSA': 'TPSA 상한 초과', 'Low similarity': '유사도 하한 미달', 'Meets configured criteria': '설정된 선별 기준 충족'}
SETTING_KO = {'Reference SMILES': '기준 SMILES', 'Max Lipinski violations': 'Lipinski 최대 위반 수', 'Exclude PAINS alerts': 'PAINS 경고 제외', 'Max TPSA': 'TPSA 상한', 'Min similarity': '유사도 하한', 'Requested clusters': '요청 군집 수', 'Actual clusters': '실제 군집 수', 'PCA explained variance': 'PCA 설명 분산 비율', 'Fingerprint': '분자 Fingerprint', 'Clustering': '군집화 방법', 'Scaffold method': '골격 분석 방법', 'Scaffold IDs': '골격 ID 부여 기준', 'RDKit version': 'RDKit 버전', 'scikit-learn version': 'scikit-learn 버전'}

def localized_frame(frame,ko):
    if not ko: return frame
    out=frame.copy()
    for col in ('Screening_Result','Scaffold_Status','Status'):
        if col in out: out[col]=out[col].map(lambda v: STATUS_KO.get(v,v))
    if 'Selection_Reason' in out:
        out['Selection_Reason']=out['Selection_Reason'].map(lambda v: '; '.join(REASON_KO.get(x,x) for x in v.split('; ')) if isinstance(v,str) else v)
    if 'Violation_Details' in out: out['Violation_Details']=out['Violation_Details'].replace({'None':'없음'})
    # Avoid duplicate display headings if source columns already use Korean.
    used=set(out.columns)
    rename={}
    for col in out.columns:
        new=COLUMN_KO.get(col,col)
        if new!=col:
            if new in used: new=f'{new} ({col})'
            while new in used: new+='*'
            used.add(new); rename[col]=new
    return out.rename(columns=rename)

def main():
    import streamlit as st
    import matplotlib.pyplot as plt
    st.set_page_config(page_title='MolScreen Lab',layout='wide')
    st.markdown('''<style>.stButton button,.stDownloadButton button{border-radius:3px} h1,h2,h3{letter-spacing:-.025em} [data-testid="stMetric"]{border-top:2px solid #345e60;padding-top:8px}</style>''',unsafe_allow_html=True)
    language=st.sidebar.radio('Language / 언어',['한국어','English'],horizontal=True,key='ui_language')
    ko=language=='한국어'
    T=lambda value: UI_KO.get(value,value) if ko else value
    L=lambda en,kr: kr if ko else en
    st.caption('화학정보학 / 연구 분석 플랫폼 / V3.1.1' if ko else 'CHEMINFORMATICS / RESEARCH WORKSPACE / V3.1.1')
    st.title('MolScreen Lab')
    st.caption(L('Molecular screening · Process development | Research prototype','화합물 분석 · 합성공정 개발 | 연구용 프로토타입'))
    workspace=st.sidebar.radio(L('Workspace','연구 메뉴'),['Molecular screening','Process development'],format_func=lambda v:L(v,{'Molecular screening':'신약·화합물 분석','Process development':'합성공정 개발'}[v]),key='workspace_v3')
    if workspace=='Process development':
        mode=st.sidebar.radio(L('Process module','공정 분석 메뉴'),['Records','DoE'],format_func=lambda v:L({'Records':'Reaction records','DoE':'DoE experiment design'}[v],{'Records':'반응 기록 분석','DoE':'DoE 실험설계'}[v]),key='process_mode_v31')
        if mode=='DoE': doe_ui(st,ko)
        else: process_ui(st,ko)
        return
    st.write(T('Molecular screening & structural exploration'))
    st.caption(L('1. Upload CSV/XLSX or use the example  →  2. Set criteria  →  3. Run analysis  →  4. Review and export','1. CSV/XLSX 업로드 또는 예제 사용  →  2. 기준 설정  →  3. 분석 실행  →  4. 결과 검토 및 저장'))
    st.info(L('Public or authorized data only. QSAR predictions are exploratory and target-specific, not experimentally validated.','공개 또는 사용 허가된 데이터만 사용하세요. QSAR 예측은 타깃별 탐색적 결과이며 실험 검증을 의미하지 않습니다.'))
    with st.sidebar:
        st.header(T('Screening configuration'))
        ref=st.text_area(T('Reference SMILES (optional)'),DEFAULT,key='reference_smiles')
        lip=st.slider(T('Maximum Lipinski violations'),0,4,1,key='lipinski_max')
        pains=st.checkbox(T('Exclude PAINS alerts from selected list'),True,key='exclude_pains')
        tpsa=st.checkbox(T('Apply TPSA limit'),key='enable_tpsa')
        tp=st.number_input(T('Maximum TPSA (Å²)'),0.0,1000.0,90.0,disabled=not tpsa,key='max_tpsa')
        sim=st.checkbox(T('Apply similarity cutoff'),key='enable_similarity')
        si=st.slider(T('Minimum Tanimoto similarity'),0.0,1.0,0.3,0.05,disabled=not sim,key='min_similarity')
        k=st.slider(T('Requested clusters'),2,10,3,key='cluster_count')
    upload=st.file_uploader(T('Upload compound library (Excel or CSV)'),type=['xlsx','csv'],key='library_upload')
    st.download_button(T('Download sample CSV'),SAMPLE.to_csv(index=False).encode(),'molscreen_sample.csv','text/csv')
    demo=SAMPLE.assign(IC50_nM=[10,100,250,1000,10000,500],Docking_score=[-8,-7,-9,-6,-5,-8],Data_note='SYNTHETIC DEMO ONLY; no experimental or docking evidence')
    st.download_button(L('Download synthetic research demo CSV','실습용 가상 IC50·도킹 데이터 CSV 다운로드'),demo.to_csv(index=False).encode('utf-8-sig'),'molscreen_synthetic_demo.csv','text/csv',key='research_demo_download')
    st.caption(L('Synthetic demo values are invented for functionality testing only. Do not interpret them as measurements.','가상 실습 데이터는 기능 검증용 임의 수치이며 실제 측정값이 아닙니다.'))
    st.download_button(L('Download synthetic QSAR demo CSV','QSAR 가상 실습 데이터 다운로드'),demo_data().to_csv(index=False).encode('utf-8-sig'),'molscreen_qsar_synthetic.csv','text/csv',key='qsar_demo_download')
    try:
        if upload is None:
            data=SAMPLE.copy(); st.caption(T('Using six public example structures.'))
        else:
            if upload.name.lower().endswith('.csv'):
                import csv
                try: text=upload.getvalue().decode('utf-8-sig')
                except UnicodeDecodeError: text=upload.getvalue().decode('cp949')
                rows=list(csv.reader(text.splitlines(keepends=True)))
                raw=pd.DataFrame(rows)
            else:
                book=pd.ExcelFile(upload,engine='openpyxl')
                sheet=st.selectbox(T('Excel sheet'),book.sheet_names,key='sheet_select')
                raw=pd.read_excel(book,sheet_name=sheet,header=None,dtype=object)
            if raw.empty: raise ValueError('The file or sheet is empty.')
            detected=find_header(raw)
            header=int(st.number_input(T('Header row (Excel row number)'),min_value=1,max_value=len(raw),value=detected+1,key=f'header_{upload.name}_{sheet if not upload.name.lower().endswith(".csv") else "csv"}_{detected}_{len(raw)}'))-1
            table=table_from_raw(raw,header)
            columns=list(table.columns)
            suggested_smiles=suggest_column(columns,SMILES_ALIASES)
            suggested_name=suggest_column(columns,NAME_ALIASES)
            smiles_col=st.selectbox(T('SMILES column'), [None]+columns,index=columns.index(suggested_smiles)+1 if suggested_smiles else 0,format_func=lambda x: x if x is not None else T('Select a column'),key='smiles_mapping')
            name_options=[None]+[c for c in columns if c!=smiles_col]
            name_col=st.selectbox(T('Compound name column'),name_options,index=name_options.index(suggested_name) if suggested_name in name_options else 0,format_func=lambda x: x if x is not None else T('Generate compound IDs'),key='name_mapping')
            if smiles_col is None: st.warning(T('Select the column containing SMILES.')); return
            data=map_input(table,name_col,smiles_col)
            st.caption(L(f'{len(data)} data rows after header row {header+1}. Original identifiers are retained.',f'제목 행 {header+1} 이후 데이터 {len(data)}개를 읽었습니다. 원본 식별 정보는 유지됩니다.'))
        st.dataframe(data.head(10),hide_index=True)
    except Exception as e:
        st.error(T(str(e))); return
    import hashlib
    key=(hashlib.sha256(pd.util.hash_pandas_object(data,index=True).values.tobytes()).hexdigest(),tuple(data.columns),ref,lip,pains,tpsa,tp,sim,si,k)
    if st.button(T('Run analysis'),type='primary',key='run_analysis'):
        st.session_state.pop('screen',None)
        try:
            with st.spinner(T('Calculating molecular descriptors and fingerprints...')):
                result,settings=analyze(data,ref,lip,pains,tp if tpsa else None,si if sim else None,k)
                st.session_state['screen']=(key,result,settings)
        except Exception as e: st.error(T(str(e)))
    if 'screen' not in st.session_state: return
    old,result,settings=st.session_state['screen']
    if old!=key: st.warning(T('Input or settings changed. Run analysis again.')); return
    cols=st.columns(4)
    for c,(name,n) in zip(cols,[('Total',len(result)),('Selected',(result.Screening_Result=='Selected').sum()),('Review',(result.Screening_Result=='Review').sum()),('Invalid',(result.Screening_Result=='Invalid').sum())]): c.metric(L(name, STATUS_KO[name]),int(n))
    t1,t2,t3,t5,t6,t7,t8,t4=st.tabs([T('Analysis results'),T('Structure gallery'),T('AI clustering'),T('Scaffold analysis'),L('Research data / SAR / priority','연구 데이터 / SAR / 우선순위'),L('QSAR prediction','QSAR 활성 예측'),L('Research report','연구보고서'),T('Methods & export')])
    with t1:
        choice=st.radio(T('Show'), ['All','Selected','Review','Invalid'],horizontal=True,format_func=lambda x:L(x,STATUS_KO[x]),key='result_filter')
        subset=result if choice=='All' else result[result.Screening_Result==choice]
        st.dataframe(localized_frame(subset,ko),hide_index=True)
        st.caption(T('Selection means matching configured rules, not proven activity or safety.'))
    with t2:
        valid=result[result.Screening_Result!='Invalid'].head(12)
        mols=[molecule(x) for x in valid.SMILES]
        legends=[str(r.Compound)[:45]+(f' | T={r.Tanimoto_Similarity:.3f}' if pd.notna(r.Tanimoto_Similarity) else '') for r in valid.itertuples()]
        if mols: st.image(Draw.MolsToGridImage(mols,molsPerRow=3,subImgSize=(300,220),legends=legends))
        else: st.write(T('No valid structures.'))
        st.caption(T('Up to 12 valid compounds, ranked by similarity if a reference is supplied.'))
    with t3:
        plotted=result.dropna(subset=['PCA1','PCA2'])
        if not plotted.empty:
            fig,ax=plt.subplots(figsize=(8,5))
            for label,g in plotted.groupby('Cluster'):
                ax.scatter(g.PCA1,g.PCA2,label=f'Cluster {label}',alpha=.8)
                if len(plotted)<=20:
                    for r in g.itertuples(): ax.annotate(str(r.Compound)[:24],(r.PCA1,r.PCA2),xytext=(4,4),textcoords='offset points',fontsize=8)
            ax.set(xlabel='PC1',ylabel='PC2'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption(L('PCA explained variance: ','PCA 설명 분산 비율: ')+f"{settings['PCA explained variance']:.1%}")
        else: st.write(T('At least two distinct fingerprints are needed for PCA.'))
        st.caption(T('K-means uses Euclidean distance, not Tanimoto distance. Cluster IDs do not represent activity or rank.'))
    with t5:
        summary=scaffold_summary(result)
        assigned=result[result.Scaffold_Status=='Assigned']
        a,b,c=st.columns(3)
        a.metric(T('Unique scaffolds'),len(summary))
        b.metric(T('Assigned compounds'),len(assigned))
        c.metric(T('Unassigned rows'),len(result)-len(assigned))
        st.caption(T('Bemis–Murcko cores retain rings and linkers; most terminal side chains are removed. Stereochemistry is ignored for grouping. No-ring, mixture, metal and invalid structures are not grouped into a common scaffold.'))
        st.dataframe(localized_frame(result.Scaffold_Status.value_counts().rename_axis('Status').reset_index(name='Rows'),ko),hide_index=True)
        if not summary.empty:
            st.bar_chart(summary.set_index('Scaffold_ID').Compound_Count.head(20))
            st.dataframe(localized_frame(summary,ko),hide_index=True)
            sid=st.selectbox(T('Inspect scaffold'),summary.Scaffold_ID.tolist(),key='scaffold_inspect')
            group=assigned[assigned.Scaffold_ID==sid]
            core=molecule(group.Scaffold_SMILES.iloc[0])
            st.image(Draw.MolToImage(core,size=(320,220)),caption=f'{sid}: '+L('common core','공통 골격'))
            st.dataframe(localized_frame(group,ko),hide_index=True)
            shown=group.head(12)
            st.image(Draw.MolsToGridImage([molecule(v) for v in shown.SMILES],molsPerRow=3,subImgSize=(300,220),legends=[str(v)[:45] for v in shown.Compound]))
            st.caption(T('Up to 12 member structures. Counts include duplicate input rows; unique structures are listed separately. Scaffold membership is not evidence of shared activity.'))
        else:
            st.info(T('No eligible ring scaffolds in this input.'))
    with t6:
        extra_sheets, research_settings = research_ui(st,result,ko,list(data.columns))
    with t7:
        qsar_sheets,qsar_settings=qsar_ui(st,result,ko,list(data.columns))
    extra_sheets=list(extra_sheets)+list(qsar_sheets)
    full_settings={**settings,**research_settings,**qsar_settings,'Release':'V3.1.1'}
    with t8:
        report_sheets=report_ui(st,result,extra_sheets,full_settings,ko)
    extra_sheets=list(extra_sheets)+list(report_sheets)
    full_settings['Report method']='Deterministic summary; downloadable aggregate-only AI review prompt; no external API calls'
    with t4:
        st.dataframe(localized_frame(pd.DataFrame([(L(a,SETTING_KO.get(a,a)),str(b)) for a,b in full_settings.items()],columns=['Parameter','Value']),ko),hide_index=True)
        st.write(L('PAINS is a structural warning; Lipinski is an oral drug-likeness heuristic. QSAR predictions require target-specific training and independent experimental verification.','PAINS는 구조적 경고이며 Lipinski는 경구용 약물 유사성의 경험적 기준입니다. QSAR 예측은 타깃별 학습과 별도 실험 검증이 필요합니다.'))
    st.download_button(T('Export Excel report'),export_report(result,full_settings,extra_sheets),'MolScreen_Final_Report.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

if __name__=='__main__': main()
