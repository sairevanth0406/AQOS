# Offline evaluation and deployment gate

Option A freezes all base weights. The 30-case pilot reserves seven cases for validation and excludes any test groups. Final evaluation and deployment below are target behavior.

```mermaid
flowchart TD
    A[Reviewed reference cases] --> B[Group and freeze splits]
    B --> C[Training groups]
    B --> D[Validation groups]
    B --> E[Sealed test groups]
    Q[Frozen Qwen and SmolLM2 variants] --> F[Measure feasible variants]
    C --> B1[Seeded prompt and device order]
    B1 --> B2{Eligible at both checks?}
    B2 -->|Yes| F
    B2 -->|No| B3[Record skip and exclude from fit]
    F --> B4[Check identity and collect RAM and VRAM]
    B4 --> Z[Record budget and runtime stop reason]
    Z --> Y[Keep strict and extracted scores separately]
    Y --> S[Successful executions]
    S --> P[Fit quality, latency and RAM estimators]
    F --> R[Fit failure risk on attempted executions]
    F --> T[Fit decision tree baseline]
    P --> G[Score feasible configurations]
    R --> G
    T --> H
    G --> H[Compare policies on validation]
    D --> H
    H --> I{All gates passed?}
    I -->|No| J[Keep incumbent and report failure]
    I -->|Yes| K[Freeze candidate and thresholds]
    K --> L[Evaluate once on final test]
    E --> L
    L --> M[Publish metrics including regressions]
    K --> N[Operator reviews promotion]
    N --> O[Activate or retain incumbent]
```

[All diagrams](README.md)
