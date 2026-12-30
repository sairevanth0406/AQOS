# Paired validation analysis

```mermaid
flowchart TD
    A[Public study manifest and trials] --> B{Inventory, splits and identities valid?}
    B -->|No| C[Reject study]
    B -->|Yes| D[Partition by prompt family]
    D --> E[Training observations]
    E --> F[Fit trees and masked predictors]
    D --> G[Validation request and hardware]
    F --> H[Choose among admitted configurations]
    G --> H
    D --> I[Validation outcomes]
    H --> J[Match first choices to recorded trials]
    I --> J
    J --> K[Count skips and failures]
    J --> L[Pair outcomes by case and repeat]
    L --> M[Resample family differences]
    K --> N[Markdown and JSON reports]
    M --> N
```

The validation outcomes enter only after selection. The sealed holdout and live policy stay separate.

[Comparison guide](../docs/COMPARISON.md) · [All diagrams](README.md)
