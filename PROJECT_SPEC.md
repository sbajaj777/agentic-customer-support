# Project specification

Northline Market supports customer policy questions and simulated order resolution through a web portal. The system uses deterministic transactional decisions, cited policy retrieval, persisted customer context, and explicit confirmation before business records change.

The core interfaces are the FastAPI endpoints in support/api.py and the Streamlit portal in app.py. The SQLite schema is in support/db.py. Proposal confirmation is separate from chat generation, binds to the session and proposal identifier, and rechecks eligibility in the write transaction.

Acceptance evidence includes deterministic tests, the seeded dataset audit, measured retrieval and workflow results, and source-linked implementation documentation. Hosted deployment and live API testing require separate environment access.

