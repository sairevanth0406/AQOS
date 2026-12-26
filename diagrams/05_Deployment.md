# Local deployment

One loopback API process serializes setup and inference. Chat can retry on CPU. The paired study pins its requested device and forbids substitution. Stop live traffic during measurement.

```mermaid
flowchart TB
    HF[Approved model source]
    subgraph PC[Target workstation]
        B[Browser] -->|Loopback port 8000| A[FastAPI]
        X[Local pilot launcher] --> P[Setup and validation]
        P -->|Verified files| I{Runtime import permitted?}
        I -->|Yes| J[Smoke profiles]
        I -->|No| K[Stop and keep verified files]
        J -->|Passed| A
        X --> S[(Private run summaries)]
        X -->|Optional after checks| E
        P --> M[(Local GGUF files)]
        A --> R[Router and resource probe]
        R -->|Subprocess| W[llama.cpp worker]
        M --> W
        W --> C[CPU and RAM]
        W -. Optional .-> G[GPU and VRAM]
        A --> L[(Private local observations)]
        E[Offline experiment runner] --> W
        Y[Paired study runner] -->|Fixed CPU| W
        Y -->|Fixed CUDA| Z[CUDA worker]
        M --> Z
        Z --> G
        G --> N[NVML sampler]
        N --> T
        Y --> T
        E --> T[(Trials and candidate models)]
        T --> V[Validation gate]
        V --> R
    end
    A -->|Scan and suggest| D[Storage and hardware profiles]
    A -->|Selected IDs only| P
    P --> L
    L -->|Saved selection and device checks| R
    HF -->|Explicit setup only| P
```

[All diagrams](README.md)
