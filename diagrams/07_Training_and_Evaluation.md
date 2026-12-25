# Offline evaluation and deployment gate

Target protocol. Group related prompts before splitting. Never train on production requests or use final test results to tune a policy.

```mermaid
flowchart TD
    A[Reviewed reference cases] --> B[Group and freeze splits]
    B --> C[Training groups]
    B --> D[Validation groups]
    B --> E[Sealed test groups]
    C --> F[Measure each feasible variant]
    F --> G[Fit predictors and tree baseline]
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
