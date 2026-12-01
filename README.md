# XGBoost–TabPFN Cascade for Tabular Classification


**University of Mindanao · Machine Learning Final Project**


[Read the final paper](./FinalProject_Paper.pdf)

```mermaid
flowchart LR
    accTitle: How XGBoost routes predictions to TabPFN
    A[Traffic violation record] --> B[XGBoost]
    B --> C{Confidence gate}
    C -->|Confident| F[Final class probabilities]
    C -->|Uncertain| D[Select up to 10,000 matching rows]
    D --> E[TabPFN v2]
    E --> F
    classDef boost fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef gate fill:#fef3c7,stroke:#b45309,color:#451a03,stroke-width:2px
    classDef context fill:#ede9fe,stroke:#7c3aed,color:#2e1065,stroke-width:2px
    classDef output fill:#ccfbf1,stroke:#0f766e,color:#042f2e,stroke-width:2px
    class A,B boost
    class C gate
    class D,E context
    class F output
```


This study evaluates whether a pretrained TabPFN v2 classifier can improve predictions on uncertain cases from XGBoost when its context is selected from a training pool larger than 10,000 rows. The proposed cascade uses the released TabPFN v2 checkpoint and selects up to 10,000 labeled rows per context without fine-tuning.


## How the cascade works


1. **Predict with XGBoost.** XGBoost learns from the fold’s training data and predicts class probabilities for each test row.
2. **Route uncertain rows.** The confidence gate compares the two highest predicted probabilities. Rows with a margin below a validation-selected threshold go to TabPFN v2. The remaining rows keep their XGBoost scores.
3. **Select a context.** The cascade ranks training rows by matches on three categorical pairs: charge and description, driver state and city, and vehicle make and model. Rows with the same combination of categories can share a context.
4. **Score the deferred rows.** TabPFN v2 predicts from the selected context. The cascade uses either TabPFN’s probabilities or their average with XGBoost’s, depending on validation performance.


## Experiment


The study uses 70,340 records from Montgomery County’s [Traffic Violations dataset](https://www.openml.org/search?type=data&id=42345) to classify each record as a citation, warning, or safety equipment repair order (SERO). The paper reports stratified 10-fold cross-validation, with 63,306 training-pool rows and 7,034 test rows per fold, on a Tesla T4.


| Model | AUNU ↑ | Accuracy ↑ | Macro-F1 ↑ | Reported runtime per test fold ↓ |
| --- | ---: | ---: | ---: | ---: |
| M1 · TabPFN v2 with random context | 0.9010 | 76.63% | 0.8329 | 18 s |
| M2 · XGBoost alone | 0.9044 | 77.96% | 0.8427 | **13 s** |
| M3 · Cascade with random context | 0.9042 | 77.93% | 0.8424 | 25 s |
| M4 · Cascade with hierarchical context | **0.9047** | **78.22%** | **0.8442** | 126 min |


Values are reported fold means. AUNU is the unweighted mean of the one-vs-rest ROC AUCs. M4 also took about 54 minutes per fold for validation.


## What the results show


- **Accuracy improved modestly.** M4 gained 1.59 percentage points over standalone TabPFN v2 and 0.26 points over XGBoost alone.
- **The larger gain was on deferred rows.** About 10% of test rows were routed to TabPFN. On those rows, AUNU was 0.5783 for M4 and 0.5313 for M3.
- **The gain came with a substantial runtime cost.** M4 used 630–751 contexts per fold and took about 300 times as long as M3, which reused a single context.

The evaluation covers one dataset. M3 and M4 also used different probability-combination rules in two folds, so their comparison measures the effect of the full cascade configurations. A comparison with the same probability rule across folds would help isolate the contribution of hierarchical context selection.

## Paper and authors

*Extending TabPFN Beyond 10,000 Training Samples: A Confidence-Gated XGBoost–TabPFN Cascade with Hierarchical Context Selection for Tabular Classification*

Patrick Joseph Melendres, Xander Calzado, John Cameron Quiamco, and Nickler Saraña · University of Mindanao
