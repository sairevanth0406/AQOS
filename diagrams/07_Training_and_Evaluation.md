# Offline evaluation and deployment gate

Option A freezes all base weights. The default 30-case pilot reserves seven cases for validation. The frozen development set has 112 training and 28 validation prompts. The separate 28-case holdout stays outside [validation comparisons](10_Paired_Comparison.md). Final evaluation and deployment below are target behavior.

```mermaid
flowchart TD
    A[Draft prompt pairs and references] --> R1[Independent review]
    R1 --> B[Freeze related groups together]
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
    G --> A1[Rank under three preference profiles]
    A1 --> H
    A1 --> B5{Complete study and export parity?}
    B5 -->|Yes| B6[Versioned local JSON with eligible profiles]
    B5 -->|No| B7[Reject export]
    A1 --> A2[Hypothetical resident replay]
    A3[Measured warm and release timings] --> A2
    A2 --> A4[Separate sensitivity report]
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
