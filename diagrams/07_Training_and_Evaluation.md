# Offline evaluation and deployment gate

Option A keeps Qwen frozen. AQOS fits its own models on benchmark observations. The pilot implements offline validation replay. Final evaluation and deployment below are target behavior.

```mermaid
flowchart TD
    A[Reviewed reference cases] --> B[Group and freeze splits]
    B --> C[Training groups]
    B --> D[Validation groups]
    B --> E[Sealed test groups]
    Q[Frozen Qwen GGUF variants] --> F[Measure feasible variants]
    C --> F
    F --> S[Successful executions]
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
