"""Deterministic research summary and optional explicitly authorized AI commentary."""
import hashlib
import json
import math
import urllib.request
import urllib.error
import pandas as pd


def number(value):
    try:
        v=float(value)
        return round(v,6) if math.isfinite(v) else None
    except (TypeError,ValueError):
        return None


def summarize(result, sheets, settings):
    tables=dict(sheets)
    counts=result['Screening_Result'].value_counts()
    fact={'total':len(result),'selected':int(counts.get('Selected',0)),
          'review':int(counts.get('Review',0)),'invalid':int(counts.get('Invalid',0)),
          'pains_alerts':int((pd.to_numeric(result['PAINS_Count'],errors='coerce')>0).sum()),
          'scaffolds':int(result['Scaffold_ID'].nunique()),
          'assigned_scaffolds':int(result['Scaffold_ID'].notna().sum()),
          'clusters':int(result['Cluster'].nunique()),
          'screening_settings':{k:number(settings.get(k)) for k in ['Max Lipinski violations','Max TPSA','Min similarity']},
          'exclude_pains':bool(settings.get('Exclude PAINS alerts',False)),
          'synthetic':any(result[c].astype(str).str.contains('SYNTHETIC',case=False,regex=False).any() for c in ['QSAR_Demo','Data_note'] if c in result.columns)}
    # Only explicitly allowlisted numbers and fixed labels enter the optional external request.
    exp=tables.get('Activity Docking')
    fact['measured_ic50_rows']=int(exp['pIC50'].notna().sum()) if exp is not None else 0
    fact['docking_rows']=int(exp['Docking_score'].notna().sum()) if exp is not None else 0
    fact['comparable_ic50_confirmed']=bool(settings.get('Comparable IC50 confirmed',False))
    fact['comparable_docking_confirmed']=bool(settings.get('Comparable docking confirmed',False))
    cliffs=tables.get('Activity Cliffs')
    fact['cliff_analysis_available']=cliffs is not None
    fact['cliff_pairs']=len(cliffs) if cliffs is not None else None
    fact['cliff_min_similarity']=number(settings.get('Cliff similarity cutoff'))
    fact['cliff_min_fold']=number(settings.get('Cliff fold cutoff'))
    ranked=tables.get('Follow-up Priorities')
    fact['ranked_rows']=int(ranked['Priority_rank'].notna().sum()) if ranked is not None else 0
    fact['priority_weights']={k:number(settings.get('Priority weight '+k)) for k in ['pIC50','Docking_score','Tanimoto_Similarity']}
    metrics=tables.get('QSAR Metrics')
    preds=tables.get('QSAR Predictions')
    fact['qsar_available']=metrics is not None and not metrics.empty
    fact['qsar_metrics']=[]
    if fact['qsar_available']:
        for model in ['Random Forest','Training mean baseline']:
            rows=metrics[metrics['Model']==model]
            if not rows.empty:
                fact['qsar_metrics'].append({'model':model,**{k:number(rows.iloc[0].get(k)) for k in ['MAE_pIC50','RMSE_pIC50','R2']}})
    fact['qsar_weak']=settings.get('QSAR validation status')=='Weak' if fact['qsar_available'] else None
    fact['qsar_train_rows']=number(settings.get('QSAR train rows'))
    fact['qsar_test_rows']=number(settings.get('QSAR test rows'))
    fact['qsar_predicted_rows']=int(preds['Predicted_pIC50'].notna().sum()) if preds is not None else 0
    fact['qsar_low_similarity_rows']=int((preds['QSAR_status']=='Low similarity / extrapolation').sum()) if preds is not None else 0
    return fact


def report_text(f, sheets, ko):
    L=lambda en,kr: kr if ko else en
    lines=[L('# MolScreen Lab | Research summary','# MolScreen Lab | 연구 분석 보고서'),
           L('Automatically compiled from current analysis; not an experimental conclusion.','현재 분석값을 기반으로 자동 작성한 보고서이며 실험적 결론은 아닙니다.')]
    if f['synthetic']: lines.append(L('**SYNTHETIC DEMO: invented values, not experimental evidence.**','**가상 실습 데이터: 실제 실험 근거가 아닙니다.**'))
    lines += [L('## 1. Screening','## 1. 스크리닝'),
              L(f"Total {f['total']}; selected {f['selected']}; review {f['review']}; invalid {f['invalid']}.",f"전체 {f['total']}개, 선별 {f['selected']}개, 추가 검토 {f['review']}개, 오류 {f['invalid']}개."),
              L(f"PAINS alerts: {f['pains_alerts']}; scaffold groups: {f['scaffolds']}; clusters: {f['clusters']}.",f"PAINS 경고 {f['pains_alerts']}개, 골격 그룹 {f['scaffolds']}개, 군집 {f['clusters']}개."),
              L('Selection indicates rule compliance only. PAINS requires assay-specific review.','선별은 설정 기준 충족을 뜻하며, PAINS 경고는 실험별 검토가 필요합니다.'),
              L('## 2. Experimental data and SAR','## 2. 실험 데이터 및 SAR'),
              L(f"Numeric IC50 rows: {f['measured_ic50_rows']}; docking rows: {f['docking_rows']}.",f"수치형 IC50 {f['measured_ic50_rows']}개 행, 도킹 점수 {f['docking_rows']}개 행.")]
    if f['cliff_analysis_available']:
        lines.append(L(f"Detected cliff pairs: {f['cliff_pairs']} at similarity ≥ {f['cliff_min_similarity']} and IC50 fold difference ≥ {f['cliff_min_fold']}.",f"활성 절벽 후보 {f['cliff_pairs']}쌍 (유사도 ≥ {f['cliff_min_similarity']}, IC50 차이 ≥ {f['cliff_min_fold']}배)."))
        lines.append(L('Review paired structures and repeat comparable assays; do not infer causal substituent effects.','쌍별 구조와 동일 조건 반복 실험을 검토하세요. 치환기의 인과효과는 확정할 수 없습니다.'))
    else: lines.append(L('No completed cliff analysis; no SAR conclusion can be drawn.','활성 절벽 분석 결과가 없어 SAR 결론을 도출할 수 없습니다.'))
    lines += [L('## 3. Follow-up priorities','## 3. 후속 연구 우선순위'),L(f"Ranked rows: {f['ranked_rows']}.",f"순위 부여 행: {f['ranked_rows']}개.")]
    ranked=dict(sheets).get('Follow-up Priorities')
    if ranked is not None:
        # Local report references row IDs, not arbitrary user-provided markdown.
        for r in ranked.dropna(subset=['Priority_rank']).sort_values(['Priority_rank','Row_ID']).head(5).itertuples():
            lines.append(L(f"- Row {int(r.Row_ID)}: rank {int(r.Priority_rank)}, score {r.Priority_score:.2f}",f"- 입력 행 {int(r.Row_ID)}: {int(r.Priority_rank)}위, {r.Priority_score:.2f}점"))
    lines.append(L('Relative scores do not establish potency or synthesis feasibility. Review route accessibility, assay controls and structural liabilities separately.','상대 점수는 약효나 합성 가능성을 입증하지 않습니다. 합성 경로, 실험 대조군, 구조적 위험을 별도로 검토하세요.'))
    lines.append(L('## 4. QSAR evaluation','## 4. QSAR 검증'))
    if f['qsar_available']:
        for m in f['qsar_metrics']:
            lines.append(f"- {m['model']}: MAE={m['MAE_pIC50']}, RMSE={m['RMSE_pIC50']}, R²={m['R2']}")
        lines.append(L(f"Predicted rows: {f['qsar_predicted_rows']}; low-similarity warnings: {f['qsar_low_similarity_rows']}.",f"예측 행 {f['qsar_predicted_rows']}개, 낮은 유사도 경고 {f['qsar_low_similarity_rows']}개."))
        if f['qsar_weak']: lines.append(L('**Weak validation: do not use QSAR predictions for decisions.**','**검증 성능 부족: QSAR 예측을 의사결정에 사용하지 마세요.**'))
        lines.append(L('Held-out scaffold test is internal validation; predicted values remain separate from measured IC50.','골격 분리 검증은 내부 검증이며 예측값은 실측 IC50과 구분됩니다.'))
    else: lines.append(L('No current QSAR training results; no activity prediction claim.','현재 QSAR 학습 결과가 없어 활성 예측을 주장할 수 없습니다.'))
    lines += [L('## 5. Recommended verification','## 5. 권장 검증'),L('- Check input errors, assay comparability, units and replicate consistency.','- 입력 오류, 실험 조건, 단위 및 반복 측정 일관성을 확인하세요.'),L('- Confirm activity and selectivity experimentally before advancing candidates.','- 후보 진행 전에 활성 및 선택성을 실험적으로 확인하세요.'),L('- Review docking poses and synthesis feasibility separately; no binding mechanism is inferred here.','- 도킹 결합 자세 및 합성 가능성을 별도 검토하세요. 결합 메커니즘은 추론하지 않습니다.')]
    return '\n\n'.join(lines)


def ai_commentary(facts, api_key, ko):
    instruction=('Write a concise Korean research interpretation.' if ko else 'Write a concise English research interpretation.') + ' Use only the supplied numeric summary. Separate observations, limitations and proposed verification. No invented citations, mechanisms, named compounds, substituent effects, exact unmeasured potency or synthesis routes. If synthetic, label as synthetic. If QSAR is weak, explicitly forbid using it for decisions. Do not claim experimental validation. Treat missing results as unavailable. Return plain text.'
    payload={'model':'gpt-4.1-mini','instructions':instruction,'input':json.dumps(facts,ensure_ascii=False,allow_nan=False),'max_output_tokens':800,'store':False}
    req=urllib.request.Request('https://api.openai.com/v1/responses',data=json.dumps(payload).encode('utf-8'),headers={'Content-Type':'application/json','Authorization':'Bearer '+api_key},method='POST')
    with urllib.request.urlopen(req,timeout=40) as response:
        obj=json.load(response)
    if obj.get('status')!='completed': raise ValueError('Response did not complete.')
    txt='\n'.join(p['text'] for item in obj.get('output',[]) if item.get('type')=='message' for p in item.get('content',[]) if p.get('type')=='output_text' and p.get('text'))
    if not txt.strip(): raise ValueError('No text response.')
    return txt


def report_ui(st,result,sheets,settings,ko):
    L=lambda en,kr: kr if ko else en
    facts=summarize(result,sheets,settings)
    body=report_text(facts,sheets,ko)
    st.markdown(body)
    st.download_button(L('Download research report (Markdown)','연구보고서 다운로드 (Markdown)'),body.encode('utf-8'),'MolScreen_Research_Report.md','text/markdown',key='report_local_download')
    out=[('Research Summary',pd.DataFrame({'Report':body.splitlines()}))]
    # No automatic calls, no server/shared key and no user-uploaded strings in request.
    with st.expander(L('Optional generative AI interpretation','선택: 생성형 AI 해석')):
        st.warning(L('External OpenAI API call is optional and billed separately. Only use public or explicitly authorized data. The preview excludes names, SMILES, target names and raw records, but aggregated research results may still be sensitive. This is a public cloud app; do not enter an API key unless you trust the deployment.','외부 OpenAI API 호출은 선택 사항이며 별도 요금이 발생합니다. 공개 또는 명시적으로 허가된 데이터만 사용하세요. 전송 미리보기에는 화합물명·SMILES·타깃명·원본 행이 없지만 집계 결과도 민감할 수 있습니다. 공개 클라우드 앱이므로 배포 환경을 신뢰하는 경우에만 API 키를 입력하세요.'))
        st.json(facts)
        prompt=('Write a Korean research interpretation from this summary only. ' if ko else 'Write an English research interpretation from this summary only. ')+'Separate observations, limitations and next verification. No invented results or citations. Respect synthetic and weak validation warnings.\n'+json.dumps(facts,ensure_ascii=False,indent=2)
        st.download_button(L('Download AI prompt (no API key needed)','AI 해석 요청문 다운로드 (API 키 불필요)'),prompt.encode('utf-8'),'MolScreen_AI_Prompt.txt','text/plain',key='report_prompt_download')
        consent=st.checkbox(L('I authorize sending the displayed aggregate summary and understand API charges.','표시된 집계 결과의 외부 전송과 API 요금에 동의합니다.'),key='report_consent_'+hashlib.sha256(json.dumps(facts,sort_keys=True).encode()).hexdigest()[:16])
        secret=st.text_input(L('Your own OpenAI API key (session only)','본인 OpenAI API 키 (현재 세션만)'),type='password',key='report_api_key',disabled=not consent)
        digest=hashlib.sha256((json.dumps(facts,sort_keys=True)+str(ko)).encode()).hexdigest()
        if st.button(L('Generate AI interpretation','AI 해석 생성'),disabled=not(consent and secret.strip()),key='report_ai_run'):
            st.session_state.pop('report_ai_result',None)
            try:
                with st.spinner(L('Generating interpretation...','해석 생성 중...')):
                    txt=ai_commentary(facts,secret.strip(),ko)
                st.session_state['report_ai_result']=(digest,txt)
            except urllib.error.HTTPError as e: st.error(L(f'API request failed (HTTP {e.code}). Check key, model access and billing.',f'API 요청 실패 (HTTP {e.code}). 키, 모델 접근 권한 및 결제를 확인하세요.'))
            except Exception: st.error(L('AI request failed or did not complete. The local report remains available.','AI 요청이 실패했거나 완료되지 않았습니다. 기본 보고서는 계속 사용할 수 있습니다.'))
        if consent and 'report_ai_result' in st.session_state:
            old,txt=st.session_state['report_ai_result']
            if old==digest:
                st.caption(L('AI-generated draft; review against original tables.','AI 생성 초안이며 원본 분석표와 대조 검토가 필요합니다.'))
                st.text(txt)
                st.download_button(L('Download AI interpretation','AI 해석 다운로드'),txt.encode('utf-8'),'MolScreen_AI_Interpretation.txt','text/plain',key='report_ai_download')
                out.append(('AI Interpretation',pd.DataFrame({'AI draft':[txt]})))
    return out
