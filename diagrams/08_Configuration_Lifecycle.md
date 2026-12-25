# Configuration lifecycle

The CPU pilot stores successful smoke checks in local/approved.json. A fresh preparation run replaces the approval list with the successful entries. The worker checks file bytes before each load. A temporary resource shortage during serving skips that attempt. The diagram shows the target lifecycle including future persistent rejection states.

```mermaid
stateDiagram-v2
    [*] --> Unregistered: Discover local GGUF
    Unregistered --> Staged: Register metadata and pinned digest
    [*] --> Missing: Baseline or optional catalog entry
    Missing --> Staged: Check storage budget before download or import locally
    Staged --> Verified: Digest and identity match
    Staged --> Rejected: Corrupt or wrong file
    Verified --> Ready: Short and long probes pass with versioned peak profile
    Verified --> Rejected: Incompatible runtime
    Ready --> Deferred: Insufficient resources
    Deferred --> Ready: Resources recover
    Ready --> Running: Recheck passes
    Running --> Ready: Worker exits cleanly
    Running --> Deferred: Resource failure
    Running --> Rejected: Artifact mismatch
    Ready --> Staged: File or runtime changed
    Rejected --> Staged: Replace or repair
```

[All diagrams](README.md)
