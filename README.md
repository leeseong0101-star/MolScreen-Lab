# MolScreen Lab

**Chemistry research workflow prototype | 화학 연구 분석 워크플로 프로토타입**

[Open the Streamlit application](https://molscreen-lab.streamlit.app)

Current release: **V3.1.1** · Korean / English

## Purpose / 개발 목적

MolScreen Lab brings molecular screening, experimental activity analysis and descriptive synthesis-process analysis into a single reproducible workflow. The project demonstrates how a chemistry researcher can use AI-assisted software development to reduce manual data handling. It is not a validated drug discovery, GMP or process-safety system.

화합물 데이터 정리, 물성 평가, 구조·활성 비교 및 합성공정 실험 기록 분석을 통합한 연구용 도구입니다. 반복적인 데이터 처리의 효율화와 분석 기준의 명시를 목표로 하며, 실제 약효·공정 안전성·규제 적합성을 보장하지 않습니다.

## Workspaces

| Workspace | Function | Method |
|---|---|---|
| Molecular screening | Excel/CSV import and property calculation | RDKit, Lipinski, PAINS alerts |
| Molecular screening | Structural exploration | Morgan fingerprints, Tanimoto, Bemis–Murcko, K-means/PCA |
| Molecular screening | Experimental data and SAR | IC50 to pIC50; comparable-condition activity cliffs |
| Molecular screening | Follow-up priorities | Configurable weighted percentile ranking; complete enabled data only |
| Molecular screening | Exploratory QSAR | Random forest regression, scaffold-group held-out split, mean baseline |
| Process development | Reaction-record analysis | Group summaries, matched recorded conditions, purification and scale comparisons |
| Process development | DoE | Balanced randomized two-level full factorial design; factorial contrasts and pure-error estimates |
| Reporting | Research summaries | Rule-based report, Excel export, downloadable aggregate AI-review prompt |

## Quick start / 사용 방법

1. Select Korean or English and a workspace in the sidebar.
2. Molecular screening: upload a CSV/XLSX with SMILES and optional compound identifiers; map header and columns, set screening criteria, and run analysis. Optional measured IC50 and docking data must be comparable within one target and protocol.
3. Process development: use the blank reaction template or the synthetic demonstration. Compare records only within the same reaction and endpoint; complete all recorded conditions for matched comparisons.
4. Review the result tables, assumptions and warnings. Export the corresponding Excel workbook.
5. The built-in demonstration data are synthetic where activity, docking or process results are supplied. They are not experimental evidence.

### Minimum input formats

Molecular data: `Compound, SMILES` (compound identifiers can also be generated); optional `IC50_nM, Docking_score`. Keep genuinely unmeasured IC50 cells blank for QSAR. Confirm the measurement unit and comparable assay conditions.

Process data: `Run_ID, Reaction_ID, Yield_basis, Yield_pct`. Download the template for additional variables, including scale, catalyst, solvent, concentration, temperature, duration, procedure, purification, purity and recovery.

## Scientific limitations

- Screening selection indicates rule compliance, not biological activity or safety. PAINS alerts are not confirmed interference.
- Docking scores are comparable only under a suitable common protocol. Similarity and activity cliffs do not establish causal substituent effects or binding interactions.
- QSAR requires at least 40 eligible unique measured structures and five scaffold groups, with a feasible split. This is a software minimum, not a guarantee of predictive accuracy. Internal held-out evaluation is not prospective validation; weak performance is flagged. Predictions are separate from measurements.
- Process comparisons are descriptive and may be affected by unrecorded variables. They do not establish an operating range, optimum, safety assessment or GMP compliance.
- DoE assumes independent experimental runs and constant-variance errors for its individual confidence intervals. No curvature or lack-of-fit assessment is provided by the saturated cell-mean model.
- Real-world case studies and time-saving benchmarks have not yet been established in this repository.

## Verification status

Local calculation checks (2026-11-30) used matching V2.0 analysis modules and V3.1 DoE core: six sample structures (5 selected, 1 review); invalid/blank SMILES; single and duplicate structures; an ACS-format spreadsheet (27 rows, header row 5, 23 selected, 3 review, 1 invalid without reference); synthetic QSAR (48 train, 16 test, 2 predictions, weak validation warning); synthetic DoE (A +16 pp, B -8 pp, A:B +6 pp). These are calculation checks, not end-to-end browser tests. V3.1.1 UI changes still require live Streamlit verification.

## Privacy and security

Use public or explicitly authorized data only. The hosted app is public; processing occurs on the hosting server. Do not upload confidential structures, unpublished laboratory results, passwords or API keys. V3.1.1 does not collect API keys or automatically send data to external AI services. An optional aggregate review prompt can be downloaded and shared manually when authorized.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Main files: `app.py` (application and molecular screening), `research.py` (SAR and prioritization), `qsar.py` (model evaluation), `reporting.py` (reports), `process_lab.py` (process analysis), `doe_lab.py` (DoE).

## Portfolio next steps

Use authorized real-world datasets, compare calculations to independent reference results, measure manual versus automated task time, and document limitations with reproducible screenshots. No efficiency improvement is claimed before measurement.
