# Superseded runs (kept, not used in the report)

`tampering_ciphertext_level_first.*`: first run of `benchmarks/tampering_ciphertext.py`.
Queries were drawn WITH replacement, and evaluation query 24 was drawn twice in a row
(diagonal trials 14 and 15). Its "replay" was therefore the correct answer to the same
query, and the audit rightly accepted it: diagonal replay shows 18/19 detected, and the
undetected one was not an attack. The script was changed to draw queries without
replacement, and the experiment was rerun. All other rows of this first run agree with the
rerun within sampling error.
