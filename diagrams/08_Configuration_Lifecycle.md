# Configuration lifecycle

Target lifecycle for each artifact. Temporary memory pressure does not invalidate a verified file. Changed bytes require new verification and calibration.

```mermaid
stateDiagram-v2
    [*] --> Missing
    Missing --> Staged: Explicit download or local import
    Staged --> Verified: Digest and identity match
    Staged --> Rejected: Corrupt or wrong file
    Verified --> Ready: Smoke test passes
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
