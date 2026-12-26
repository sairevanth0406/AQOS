# Logical data model

Target SQLite schema. The prototype uses JSON and JSONL. Private user requests are separate from benchmark prompts and reference answers. Each trial links to a case and its actual measurements.

```mermaid
erDiagram
    MODEL ||--o{ ARTIFACT : groups
    SELECTION }o--o{ ARTIFACT : enables
    ARTIFACT ||--o{ DEVICE_PROFILE : validates
    MODEL {
        string model_id PK
        string family
        float parameters_b
    }
    ARTIFACT ||--o{ ATTEMPT : requested
    REQUEST ||--o{ ATTEMPT : records
    SNAPSHOT ||--o{ ATTEMPT : informs
    EXPERIMENT ||--o{ TRIAL : groups
    BENCHMARK_CASE ||--o{ TRIAL : repeats
    TRIAL o|--o{ ATTEMPT : measures
    EXPERIMENT ||--o{ POLICY : produces
    ARTIFACT {
        string artifact_id PK
        string sha256
        string precision
        string model_id FK
        string revision
    }
    REQUEST {
        string request_id PK
        string preferred_model
        string initial_model
        string selected_model
        string task
        int output_limit
    }
    ATTEMPT {
        string attempt_id PK
        string request_id FK
        string artifact_id FK
        string actual_digest
        string snapshot_id FK
        string trial_id FK "optional"
        string outcome
        string requested_device
        string executed_device
        int content_tokens
        float worker_vram_peak_mb "nullable"
        float gpu_peak_used_mb "device wide"
        float gpu_delta_mb "change from baseline"
        int vram_samples
        float elapsed_s
        float peak_mb
    }
    SNAPSHOT {
        string snapshot_id PK
        int free_ram_mb
        int free_vram_mb
        float cpu_pct
    }
    BENCHMARK_CASE {
        string case_id PK
        string group_id
        string split
        string reference
    }
    EXPERIMENT {
        string run_id PK
        string manifest_hash
    }
    TRIAL {
        string trial_id PK
        string case_id FK
        string metric
        int repeat
        string run_id FK
        float quality
    }
    POLICY {
        string version PK
        string run_id FK
        string bank_signature
        string status
    }
```

[All diagrams](README.md)
