# Security analysis

CipherSearch provides **query-private semantic vector search under an honest-but-curious server model.** It is a course prototype and has not been audited.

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

1. **Correctness.** Nothing proves that the server computed the right thing. A malicious server can return wrong scores undetected. FHE gives privacy, not integrity; integrity would need verifiable computation.
2. **A malicious server.** Results are trusted blindly. A server could return a crafted ciphertext and watch how the client reacts, for example which document it fetches next. That is a decryption oracle, and CKKS is not chosen-ciphertext secure.
3. **What the client does next.** If the client downloads the top result from the same server, the server learns the result. The demo avoids this by keeping public document text locally. A real deployment would need private information retrieval.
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
