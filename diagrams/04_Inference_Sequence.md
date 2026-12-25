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
        R->>R: Filter, predict and rank
        loop While unanswered and untried candidates remain
            R->>H: Resample RAM and check calibrated demand after host reserve
            alt Insufficient capacity
                R->>R: Record skip
            else Feasible
                R->>W: Artifact identity and input
                alt Timeout, mismatch or failure
                    W-->>R: Error or deadline
                    R->>R: Release worker and log attempt
                else Verified generation
                    W-->>R: Answer, identity and metrics
                    R->>R: Save outcome and stop retries
                end
            end
        end
        R-->>A: Outcome and trace
        A-->>U: 200 or 503
    end
```

[All diagrams](README.md)
