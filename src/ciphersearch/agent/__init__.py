"""Privacy-aware hybrid retrieval for AI-agent tasks (CipherSearch v3).

    policy.py    task model, sensitivity rules, what each architecture exposes, feasibility
    costs.py     transparent cost model from measured CPU time and bytes
    router.py    deterministic router: feasible set first (privacy = hard constraint),
                 then the cheapest feasible architecture
    provider.py  emulated remote retrieval provider (plaintext search, CKKS search,
                 records, PIR, bulk download) that logs what it observes
    backends.py  client-side execution of each architecture

The router runs on the device and never sends a task anywhere to decide how to handle it.
"""
