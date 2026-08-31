# EXP0 — Layer Selection Divergence

## 프로젝트 구조

```text
exp0_layer_selection_divergence/
│
├── config.yaml
│   # 임베딩 모델명(예: all-mpnet-base-v2), pilot 문서 수(30~50),
│   # query 유형별 개수(a=2,b=1,c=1), threshold T 초기값, D_max=1(문단→문장 2-level),
│   # LLM query-gen 모델명, random seed
│
├── data_prep/
│   ├── load_qasper.py
│   │   # allenai/qasper 로딩, pilot 문서 30~50편 샘플링(재현성 위해 seed 고정)
│   │   # 각 문서를 {doc_id, paragraphs:[{para_id, text, sentences:[...]}],
│   │   # qas:[{question, evidence_paragraph_ids}]} 스키마로 정규화
│   │
│   ├── query_type_a_factual.py
│   │   # QASPER 원 질문 중 evidence가 특정 문단 1~2개로 좁게 특정되는 것만
│   │   # 필터링해 (a) 유형으로 채택
│   │
│   ├── query_type_b_thematic.py
│   │   # LLM 프롬프트로 "이 논문의 전체 기여/결론은?" 류 질문 생성
│   │   # 결과를 저장, 사람 검수용 CSV로 export
│   │
│   ├── query_type_c_multihop.py
│   │   # 서로 다른 두 섹션(예: intro 동기 + conclusion 결과)의 문단을
│   │   # LLM에 함께 넣어 두 섹션을 모두 참조해야 답 가능한 질문 생성
│   │   # 필요시 HotpotQA distractor 문서를 보강 소스로 추가 로딩하는 옵션 포함
│   │
│   └── review_queries.py
│       # (b)(c) 생성 질문 사람 검수 반영을 위한 간단한 CLI/
│       # 스프레드시트 export-import 스크립트
│
├── core/
│   ├── embed.py
│   │   # sentence-transformers 래퍼
│   │   # 문단 전체 encode(=node text embedding, c_I), 문장 개별 encode(x_i)
│   │   # 배치 계산 + 캐싱(문서-단위 pickle/parquet)
│   │   # 같은 문서 재실행 시 재계산 방지
│   │
│   ├── epsilon.py
│   │   # 문단별 ε_I = max_i ||x_i - c_I||_2 오프라인 계산 (§2.2)
│   │
│   ├── ladr_search.py
│   │   # §2.4 Bound-Gated Adaptive Descent의 2-level(문단→문장) 축소판
│   │   # 문단 root 전체에 대해 s_I=q·c_I 계산
│   │   # → threshold T 비교
│   │   # → 통과 문단만 문장 단위로 drill-down
│   │   # 반환값: depth_vector — 문단별 최종 도달 depth r_i ∈ {0,1}
│   │
│   ├── threshold.py
│   │   # T 초기화 및 갱신 규칙(단조 비감소)
│   │   # §5.0 목적상 단순 고정 T 또는 top-k 기반 동적 T 둘 다 지원
│   │   # 실험 설정에서 switch 가능하게 구현
│   │
│   └── baseline_global_level.py
│       # SmartChunk류 global single-level 시뮬레이션
│       # 문서 전체에 대해 (level_min, level_max) 하나만 선택
│       # → 결과적으로 모든 문단이 같은 depth를 갖는 상수 depth_vector 생성
│       # (이론적으로 σ_d ≈ 0인 것을 코드로도 재현)
│
├── run_experiment/
│   ├── run_ladr_on_corpus.py
│   │   # pilot 문서 각각에 대해 문서당 4개 query(a×2,b×1,c×1) 전부 실행
│   │   # 문서별로 {doc_id, query_id, query_type, depth_vector} 레코드를 저장
│   │   # (parquet/jsonl)
│   │
│   ├── run_baseline_on_corpus.py
│   │   # 동일 query 세트에 대해 baseline_global_level 실행
│   │   # 동일 스키마로 저장(비교용)
│   │
│   └── sanity_check_factual.py
│       # (a) 유형 query에서 QASPER evidence_paragraph_id와
│       # 실제 depth > 0(drill-down)된 문단 id가 일치하는지 자동 대조
│       # + 불일치 사례 목록 출력
│
├── metrics/
│   ├── lsd.py
│   │   # 두 depth_vector 간 LSD 계산
│   │   # 단순 버전: 불일치 비율
│   │   # 세밀 버전: 절대차 평균
│   │
│   ├── sigma_d.py
│   │   # 한 query 내 depth_vector의 표준편차 σ_d 계산
│   │
│   └── within_vs_cross_type.py
│       # 문서 단위로 same-type query 쌍 / different-type query 쌍을 나눠
│       # LSD 페어 리스트 생성
│       # → scipy.stats.wilcoxon(
│       #       cross_type_LSDs,
│       #       within_type_LSDs,
│       #       alternative='greater'
│       #   )
│
├── viz/
│   ├── heatmap_single_doc.py
│   │   # 문서 1편 선택
│   │   # x = 문단 index
│   │   # y = query 유형(3)
│   │   # color = depth level
│   │   # matplotlib/seaborn 기반 히트맵
│   │
│   └── aggregate_depth_distribution.py
│       # corpus 전체에서 query 유형별 평균 depth 분포
│       # 막대/바이올린 플롯
│       # RAPTOR Fig.7 스타일의 type-split 버전
│
├── stats/
│   └── run_wilcoxon_test.py
│       # within_vs_cross_type.py 결과를 받아 검정 실행
│       # p-value 및 검정력 사전 확인
│       # 30~50편 규모에서 충분한지 power analysis 간단 체크
│
├── report/
│   └── success_criteria_report.py
│       # §5.0.8 성공기준 4개 항목을 자동 집계해 pass/fail 리포트 생성
│       #
│       # (1) σ_d > 0 유의성
│       # (2) cross > within LSD, p < 0.05
│       # (3) baseline σ_d ≈ 0 확인
│       # (4) sanity check 통과율
│
└── main.py
    # data_prep
    #     → core(임베딩·ε 계산)
    #     → run_experiment(LADR/baseline 실행)
    #     → metrics
    #     → viz
    #     → stats
    #     → report
    #
    # 순서로 전체 파이프라인을 한 번에 실행하는 드라이버
```

## Pipeline Overview

```text
QASPER / HotpotQA
        │
        ▼
   data_prep
        │
        ├── Type A: Factual
        ├── Type B: Thematic
        └── Type C: Multihop
        │
        ▼
   core
        │
        ├── Embedding
        ├── ε_I calculation
        ├── LADR adaptive descent
        ├── Threshold
        └── Global-level baseline
        │
        ▼
 run_experiment
        │
        ├── LADR
        └── Baseline
        │
        ▼
    metrics
        │
        ├── LSD
        ├── σ_d
        └── Within vs. Cross Type
        │
        ▼
      stats
        │
        └── Wilcoxon / Power Analysis
        │
        ▼
       viz
        │
        ├── Single-document heatmap
        └── Aggregate depth distribution
        │
        ▼
      report
        │
        └── Success Criteria Pass / Fail
```

## 핵심 실험 가설

이 실험은 **query type에 따라 adaptive layer selection이 달라지는지**를 검증하는 것을 목적으로 한다.

### LADR

각 query에 대해 문단별 최종 도달 depth를

```text
depth_vector = [r_1, r_2, ..., r_n]
```

으로 정의하며, 2-level 설정에서는

```text
r_i ∈ {0, 1}
```

이다.

따라서 query마다 문서 내에서 서로 다른 문단이 서로 다른 depth를 선택할 수 있다.

### Global-level Baseline

baseline에서는 문서 전체에 하나의 level만 선택하므로

```text
depth_vector = [r, r, ..., r]
```

형태의 상수 벡터가 된다.

따라서 이론적으로:

```text
σ_d ≈ 0
```

이어야 한다.

## Success Criteria

최종 실험에서는 다음 네 가지 기준을 자동 평가한다.

1. **Adaptive depth variation**

   * LADR의 query-level `σ_d > 0`이 통계적으로 유의한지 확인

2. **Query-type divergence**

   * 서로 다른 query type 간 LSD가 동일 query type 내 LSD보다 큰지 확인
   * Wilcoxon signed-rank test
   * `p < 0.05`

3. **Baseline validation**

   * Global-level baseline에서 `σ_d ≈ 0`인지 확인

4. **Factual sanity check**

   * Type A 질문의 QASPER evidence paragraph와
     LADR이 실제 drill-down한 paragraph의 일치율을 확인

## Reproducibility

실험 재현성을 위해 다음 항목을 `config.yaml`에서 명시적으로 관리한다.

* Embedding model
* Pilot corpus size
* Query type별 query 수
* Threshold 초기값
* Threshold update strategy
* Maximum depth
* LLM query-generation model
* Random seed
* Output directory
* Cache directory
* Device (`cpu` / `cuda`)

