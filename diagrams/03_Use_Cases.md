# Use cases

The requester and experiment operator are roles on the same workstation. They do not imply separate accounts or authentication.

```mermaid
flowchart LR
    U[Requester]
    O[Experiment operator]
    subgraph AQOS
        A([Check hardware and model availability])
        I([Review suggestions and download size])
        J([Select, verify and calibrate variants])
        B([Chat with recent history])
        C([Select feasible model, precision and device])
        D([View answer and execution trace])
        E([Register and verify artifacts])
        F([Run controlled benchmarks])
        G([Review results and promote policy])
        H([Restore previous policy])
    end
    U --> A
    A --> I --> J --> B
    U --> I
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
