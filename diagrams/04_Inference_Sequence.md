# Inference sequence

Target behavior. The API owns admission. A mismatch between expected and loaded artifacts counts as failure. The attempt loop stops at the first verified success.

```mermaid
sequenceDiagram
    actor U as Requester
    participant A as FastAPI
    participant R as Router
    participant H as Probe and bank
    participant W as Local worker
    U->>A: POST /generate
    alt Invalid or busy
        A-->>U: 422 or 429
    else Admitted
        A->>R: Validated request
        R->>H: Snapshot resources and variants
        H-->>R: Ready artifacts and budgets
        R->>R: Filter by exact pin or rank feasible variants by model preference
        loop Once per distinct eligible ID until verified or cleanup fails
            R->>H: Resample RAM and check calibrated demand after host reserve
            alt Insufficient capacity
                R->>R: Record skip
            else Feasible
                R->>W: Model and variant identity, digest and input
                alt Timeout, mismatch or failure
                    W-->>R: Error or deadline
                    R->>R: Stop worker tree and allow next eligible model after cleanup
                else Verified generation
                    W-->>R: Answer, identity and metrics
                    R->>R: Check ID, digest, format and nonempty answer before return
                end
            end
        end
        R-->>A: Outcome and trace
        A-->>U: 200 or 503
    end
```

[All diagrams](README.md)
