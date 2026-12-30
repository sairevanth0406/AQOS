# Resident worker measurement

```mermaid
flowchart TD
    A[Choose ordered pair] --> B{Admission passes?}
    B -->|No| C[Record skip and break transition]
    B -->|Yes| D[Verify and load worker]
    D --> E[Cold request]
    E --> F[Second request on same worker]
    F --> G[Release worker and verify results]
    G --> H{More variants?}
    H -->|Yes| B
    H -->|No| I[Review paired measurements]
    C --> H
```

Each process serves two benchmark requests. Live requests still use the single-request path.
