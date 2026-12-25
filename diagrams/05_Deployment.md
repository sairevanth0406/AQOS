# Local deployment

Initial deployment has one API process and one CPU worker per attempt. GPU support and a resident worker are conditional extensions. Keep the experiment runner separate from live traffic during measurement.

```mermaid
flowchart TB
    HF[Approved model source]
    subgraph PC[Target workstation]
        B[Browser] -->|Loopback port 8000| A[FastAPI]
        P[Setup and validation] --> M[(Local GGUF files)]
        A --> R[Router and resource probe]
        R -->|Subprocess| W[llama.cpp worker]
        M --> W
        W --> C[CPU and RAM]
        W -. Optional .-> G[GPU and VRAM]
        A --> L[(Private local observations)]
        E[Offline experiment runner] --> W
        E --> T[(Trials and candidate models)]
        T --> V[Validation gate]
        V --> R
    end
    HF -->|Explicit setup only| P
```

[All diagrams](README.md)
