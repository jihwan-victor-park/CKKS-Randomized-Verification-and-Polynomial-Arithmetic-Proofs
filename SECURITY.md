# Security analysis

CipherSearch provides **query-private semantic vector search under an honest-but-curious server model.** It is a course prototype and has not been audited.

Version 2 adds two **integrity** mechanisms against a server that may deviate arbitrarily. See [Integrity (v2)](#integrity-v2) below. They do not make CipherSearch "verifiable FHE": neither proves that the CKKS computation was performed correctly.

## Threat model

The server follows the protocol but tries to learn the client's query from everything it sees.

| | Server sees | Server never receives |
|---|---|---|
| Setup | CKKS parameters, rotation (Galois) keys | Secret key |
| Query | Encrypted query, chosen method and dimension | Query text, query embedding |
| Result | Encrypted scores it computed itself | Decrypted scores, the top-K ranking |
| Always | Timing, sizes, frequency, network address | |

Document embeddings are **public** by assumption. Hiding them is not a goal.

## Why the query is hidden

A CKKS ciphertext hides its plaintext under the **Ring-LWE assumption**: samples (a, a·s + e) look uniformly random to anyone without s. With N = 8192 the modulus may be at most 218 bits for 128-bit classical security under the HomomorphicEncryption.org tables. This project uses 200 bits (60+40+40+60). SEAL checks this at start-up and the code refuses to run if the check fails.

Two further assumptions are easy to miss:

- **Circular security.** A rotation key encrypts a rotated copy of the secret key under the secret key itself. Publishing it is assumed safe; this is standard in FHE but is an extra assumption beyond plain Ring-LWE.
- **Nothing decrypted goes back to the server.** See the next section.

## The CKKS-specific risk: sharing decrypted results

CKKS is IND-CPA secure, but that does not cover the case where an attacker sees *decrypted* outputs. Li and Micciancio ([ePrint 2020/1533](https://eprint.iacr.org/2020/1533)) showed that a decrypted CKKS value contains the encryption noise, and that a passive attacker holding a ciphertext together with its decryption can recover the **secret key**.

CipherSearch is designed around this: scores are decrypted on the client, ranked on the client, and never sent anywhere. Any change that reports scores back to the server (analytics, or a "was this helpful?" feature with scores attached) would break the security argument, not just leak the scores. Making that safe would need noise flooding before release ([ePrint 2022/816](https://eprint.iacr.org/2022/816)).

## What is not protected

1. **Correctness.** Nothing *proves* that the server computed the right thing. Without `--verify`, a malicious server can return wrong scores undetected. With `--verify`, wrong scores are detected *probabilistically* when they exceed the CKKS noise floor and were chosen without knowledge of the secret challenges (see below). Smaller or adaptive corruptions can pass.
2. **A malicious server, for confidentiality.** A server could return a crafted ciphertext and watch how the client reacts, for example which document it fetches next or whether it rejects. That is a decryption oracle, and CKKS is not chosen-ciphertext secure. v2 re-keys after every rejection, which limits but does not remove this risk.
3. **What the client does next.** If the client downloads the top result from the same server, the server learns the result. The default demo avoids this by keeping public document text locally. **`--verify` gives this up on purpose:** it fetches the top records from the server to authenticate them, and the server logs the indices. A real deployment would need private information retrieval.
4. **Metadata.** Timing, request frequency, sizes, method and dimension are visible. No padding or cover traffic.
5. **The database, from the client.** The client sees every document's score, and unused packed slots hold further combinations of document coordinates. Repeated queries could reconstruct the embeddings. Acceptable here only because the documents are public.
6. **The client device.** Malware there sees everything.
7. **The local prototype.** Client and server run on one machine as one user, so a compromised operating system defeats the separation. The process split demonstrates the architecture; it is not an isolation boundary.
8. **Transport.** Loopback HTTP, no TLS, no authentication. Ciphertexts stay confidential, but a network attacker could tamper with them.
9. **The rest of a RAG pipeline.** Sending retrieved text to an LLM reveals it to that LLM.
10. **Cluster pruning (IVF), not implemented.** If it were, the client would tell the server which clusters to search, which reveals the query's approximate topic.

## Safeguards and how they are checked

| Safeguard | Check in `tests/` |
|---|---|
| Server modules reference no key-generation, encryption or decryption API | `test_server_code_never_references_secret_key_apis` |
| Server process never imports the client module | `test_server_process_does_not_import_the_client_module` |
| Nothing sent contains the plaintext query; metadata fields are allow-listed | `test_requests_contain_no_secret_key_and_no_plaintext_query` |
| Results are unreadable under any other key | `test_server_response_is_ciphertext_the_server_cannot_read` |
| Server log contains no scores | `test_server_log_shows_only_permitted_information` |
| Insecure parameters are refused | `test_insecure_parameters_are_rejected` |
| Encryption is randomized | `test_encryption_is_randomized` |

The randomization test is a sanity check, not a proof of semantic security.

Other choices: the secret key exists only in client memory and is never written to disk; messages use JSON plus raw bytes rather than `pickle`, so a malicious peer cannot run code through deserialization; the server binds to 127.0.0.1 only. SEAL objects pass through short-lived temporary files during serialization because the Python binding only writes to paths; these hold ciphertexts and public keys, never the secret key or the plaintext query.

## Integrity (v2)

Full analysis: [report/verification_extension.md](report/verification_extension.md) §5 and [report/soundness_analysis.md](report/soundness_analysis.md).

**Threat model.** For integrity the server is **malicious**: it may return wrong, stale, replayed, reordered or partial results, search a different database, or serve altered records. For confidentiality the model above still applies.

**Trusted preprocessing is required.** `scripts/trusted_setup.py` must run on the true database, by the client or by someone the client trusts. It writes to `runtime/trusted/`, which Git ignores and which only the client reads:
- the manifest and its digest, which the client pins;
- the audit challenges (seed, w = rᵀD).

Without that step neither check means anything. A Merkle root or manifest sent by the server during a search is never trusted. The client compares the server's manifest digest with the pinned one and refuses to connect if they differ.

**What each mechanism guarantees:**

| Mechanism | Guarantees | Does not guarantee |
|---|---|---|
| Merkle tree over canonical records, pinned manifest | A fetched record (text, id, embedding hash, model, version, index) is the one in the pinned snapshot, assuming SHA-256 is collision-resistant | Correct scores; correct or complete top-k; truthful documents. Not zero-knowledge. |
| Secret randomized audit, k challenges | An error e chosen independently of the challenges is accepted with probability at most (τ/‖e‖∞ + 2⁻⁵³)^k. An honest result is rejected with probability at most 2⁻³⁰ per challenge, *if* the CKKS error satisfies the calibrated model. | Errors below τ (about 6·10⁻⁵ for diagonal, 3·10⁻⁴ for packed). Adaptive errors from a server that learns a challenge or gets feedback on a reused one. Public verifiability. The error model itself is empirical. |

**Challenge secrecy rules, and how they are enforced:**
- Seeds come from `os.urandom` (32 bytes) and are expanded with SHAKE-256. Each challenge is used once. A ledger is fsynced before use, and an exhausted pool stops auditing rather than reusing a challenge.
- The pool and ledger are files with mode 0600 in a 0700 directory. Their repr omits secrets, and residuals stay out of the repr of audit results.
- The server process cannot import `ciphersearch.verification`, and no request carries r, w, ρ or the accept/reject outcome.
- Benchmark outputs contain rates and τ only. Simulations that need reproducibility use explicitly seeded generators and are labelled as simulations.

**Reaction attacks.** A rejection changes client behaviour, which a malicious server can observe. After any rejection the client discards its CKKS keys and reconnects (`AuthenticatedSearchClient._reject`). Feedback is then tied to a key that is never used again. This mitigates, but does not prevent, the leak of one bit per query.

**Demonstrated failure modes (measured, not hypothetical).** A server that knows the challenge can add an error orthogonal to r: 200 of 200 such answers were accepted by the leaked challenge. A server given accept/reject feedback on a reused challenge found an accepted corruption in 29 of 30 runs.

**Not implemented.** Signatures on the manifest (no signature library is installed), TLS, private record retrieval, and any proof of the CKKS computation. `experiments/polynomial_proof/` proves one toy ring multiplication with a single-party development Groth16 setup, which is insecure. It verifies nothing the server produced.

**Additional safeguards and their tests:**

| Safeguard | Check |
|---|---|
| Unambiguous length-prefixed record encoding; float32-only embedding bytes | `test_encoding_is_unambiguous`, `test_embedding_encoding_refuses_other_dtypes` |
| RFC 6962 tree: domain separation, odd leaf promoted not duplicated, shape derived from (index, size) | `test_domain_separation_prefixes`, `test_odd_leaf_is_promoted_not_duplicated`, `test_wrong_direction_rejected`, `test_truncated_or_padded_proof_rejected` |
| Edited text, embedding, id, index, version and stale snapshots rejected, including a record recomputed by the server | `test_modified_text_rejected` … `test_stale_manifest_rejected_by_pin`, `test_server_recomputed_record_for_modified_text_rejected` |
| Server-supplied manifest not trusted | `test_stale_manifest_rejected_by_pin`, `test_wrong_size_database_refused_at_connect` |
| Challenges single-use, from the OS, hidden in repr, stored privately | `test_each_challenge_is_used_once`, `test_seeds_come_from_the_os_and_are_distinct`, `test_repr_hides_secret_material`, `test_private_storage_round_trip_and_ledger` |
| No audit secret reaches the server; the server cannot import the verifier | `test_no_audit_secret_ever_reaches_the_server`, `test_server_never_imports_the_verification_package`, `test_server_process_does_not_import_the_client_module[malicious_server]` |
| Re-key after rejection | `test_rejection_triggers_a_new_key_and_session` |
| Real-CKKS tampering through public operations caught (add_plain, drop, swap, replay, wrong key, wrong database) | `tests/test_tampering.py`, `tests/test_authenticated_search.py` |
| A known challenge is defeated, as the analysis predicts | `test_orthogonal_error_escapes_a_known_challenge` |

## Version 3: architectures and the router

Version 3 compares four retrieval architectures. It also adds a local router that chooses among them per task, treating privacy as a hard constraint. Confidentiality is argued against an honest-but-curious provider, as before.

| Architecture | Retrieval provider sees | Assumption | Still visible |
|---|---|---|---|
| A, conventional | Task text, embedding, scores, results | The provider's policies and controls | Everything |
| B, local | Nothing per query (a one-time corpus download, if any) | The device is trusted | That the corpus was downloaded |
| C, CipherSearch | CKKS ciphertexts; then the indices of the fetched records | RLWE (IND-CPA) | Fetched indices, timing, sizes, identity |
| D, CipherSearch + PIR | CKKS and BFV ciphertexts only | RLWE; records padded to one size | Number and timing of fetches, identity |

- **PIR (D)** returns padded records with Merkle proofs. Response sizes do not depend on the index. Serialized sizes vary by under 1% because of SEAL's compression, and the variation is independent of the index. PIR does not hide that fetches happened, when, how many, or from whom.
- **The router** runs locally, uses no model and opens no connection (tested). Escalation only raises sensitivity: regular expressions plus a watchlist. Unknown sensitivity means local or held. A sensitive task without any trigger can still be misclassified as public. The user's declared sensitivity is the real safeguard.
- **Encrypted document embeddings (E7)** use the client's own single key. This is not a multi-user private database.
- **The language model is out of scope.** If a cloud model receives the instruction or the retrieved text, it sees them. Private retrieval protects only the retrieval step.
- **The exposure audit** searches the emulated provider's logs for query text and indices. It checks the prototype against its own claims. It is not a model of any company's deployment.
