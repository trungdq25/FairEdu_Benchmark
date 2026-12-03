# Reproducible study protocol (v5.0)

- Fixed processed train/test partitions: `train_student_performance` (887), `test_student_performance` (157); OULAD 26760/4722; Dropout 3760/664. All CSVs frozen by SHA256. Target `Probability` binary. Do not assert 1=Dropout.
- Datasets are **processed derivatives** of UCI Student Performance, Open University OULAD and UCI Dropout, not the untouched public files. Public source transformations must be separately verified where original preprocessing scripts are unavailable.
- TSTR trains Random Forest on synthetic and tests on the same real held-out test; TRTR is the real baseline. The real test is never passed to the generator.
- Groups: `sex × parent_edu_group`, `gender × imd_band`, `Gender × Scholarship holder` by dataset. Performance derived features reconstructed from raw source variables, not generated independently.
- Generation: GAUSSIAN_COPULA, CTGAN, COPULA_GAN, TVAE, TabFairGAN without explicit fairness configuration, LLM_EXT and LLM_EXT_FAIR using OpenAI JSON Schema. For LLM, the FAIR variant alters prompting, not post hoc group outcomes.
- 3 generation seeds 42/2024/7; 100 epochs for GAN models using epoch parameter; full real training set for SDV; synthetic sizes 887/6000/3760 respectively. Log specific settings, versions, hashes, per-seed data.
- Primary metrics: F1 and AUROC; demographic parity difference, equal opportunity difference/WGD, equalized odds difference; group support and confusion matrices; numeric KS and categorical TVD, diversity/exact pattern match; runtime and token usage. Conditional bootstrap intervals are descriptive conditional on the trained classifier (not complete training uncertainty).
- Truncate/repair generator outputs by pre-declared domain semantics; repair numeric macro triples from TRAIN only. Report raw vs repaired differences explicitly. No real test rows in any prompt or repair domain.
- Reproducibility: pipeline script same for free and paid, shared code_sha256, metadata/row checks, checkpoint signatures; combine rejects incompatible manifests. `BENCHMARK_RESULTS_MASTER.csv` is one row per `(dataset, method, seed)`.
- Three seeds are insufficient to claim statistical significance; heterogeneous dataset macro average is an operational aggregate, not a universal ranking. High exact pattern overlap in OULAD has alternate explanations due to low dimensionality and must not be treated as conclusive privacy breach.
- The `PUBLICATION_CHECK` technical gate is not peer review. Any `BLOCKED` status disallows copying numbers into a final claim without remediation.
