# Final packaging and reproduction status

Packaging is based on frozen scientific commit `dd5ff84b7f4f3c9f6910c0226a9fad98282e0941` and verified preparation commit `03ae37a74a867921da8800190207e4cbcf10a2de`. The permanent `DystopianBench-WSP-Final` sibling worktree holds `final-submission`. The original checkout, its unstaged change and all earlier worktree registrations were preserved.

## Delivered artifacts

- `DystopianBench-WSP-Software.zip` is the tracked-file submission archive. It contains source, documentation, tests, configs, lightweight experimental evidence, the model-free replay command and reproduction instructions. The payload includes a per-file `SHA256SUMS`, and the external `.zip.sha256` checks the whole archive.
- The original checkout's `.cache/final-submission-artifacts` contains **2,439 verified payload files (1,196,217,537 bytes)**. Its relative SHA manifests, run ledgers, all six exact editing deltas, direction tensors and historical matched random delta are separate from the ZIP.
- The official SmolLM2-1.7B-Instruct snapshot at revision `31b70e2e869a7173562077fd711b654946d38674` remains in the original model cache. Checkpoint weights, Python environments, local raw logs, credential stores and model caches are outside the ZIP. Earlier weights remain in their current caches.

[Final file manifest](FINAL_FILE_MANIFEST.md) · [Local reproduction commands](FINAL_REPRODUCTION_GUIDE.md) · [Readiness and limits](SUBMISSION_READINESS.md)

## Observed checks

The packaging-time offline suite passed 63 tests. Both synthetic artifact chains validated. Model-free replay checked the frozen Phase 5E inputs, all four arm ledgers and the paired transitions. The scorer replay additionally recomputed the 100 final selection-v3 decisions and rubric records, 224 Phase 5B decisions, and 150 Phase 5 decisions. Separate checkpoint projection materialization verified the accepted edit and historical random projection, with the packed realized random delta reproducing byte-for-byte. The bundle verifier checked the copied evidence hashes and experiment references.

The ZIP builder checks tracked files for excluded payload types and credential or private-path signatures. It verifies ZIP CRCs and each payload SHA-256 before publishing the archive. The final archive checksum is recorded externally to avoid a self-referential manifest.

No new model inference, editing, calibration, publication materials, or scientific experiment ran during packaging. The 24-case natural reserve remains untouched. Natural repair is gated, and the separately controlled WSP-inspired edit does not establish a general recency rule or latent migration.
