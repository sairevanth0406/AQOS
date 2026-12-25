# Use cases

The requester and experiment operator are roles on the same workstation. They do not imply separate accounts or authentication.

```mermaid
flowchart LR
    U[Requester]
    O[Experiment operator]
    subgraph AQOS
        A([Check hardware and model availability])
        B([Submit prompt and context])
        C([Select feasible precision])
        D([View answer and execution trace])
        E([Register and verify artifacts])
        F([Run controlled benchmarks])
        G([Review results and promote policy])
        H([Restore previous policy])
    end
    U --> A
    U --> B
    B --> C
    C --> D
    U --> D
    O --> E
    O --> F
    O --> G
    O --> H
    F --> E
```

[All diagrams](README.md)
