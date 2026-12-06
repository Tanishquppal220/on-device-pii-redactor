# FLOW — on-device-pii-redactor

> **What this is:** How user data moves through the system — client, APIs, auth, state, database. Use Mermaid so the AI can read and edit it.
> **Update when:** an endpoint, auth step, or state store changes.

## Auth flow
```mermaid
sequenceDiagram
  participant U as User
  participant C as Client
  participant A as API
  participant D as DB
  U->>C: (TBD)
```

## Main data flow
```mermaid
flowchart LR
  User --> Client --> API --> DB
```

## State management
- Where state lives (client / server / URL / cache): TBD

## API surface
| Method | Route | Auth | Purpose |
|---|---|---|---|
| | | | |
