# Repository instructions

- Work within the assigned subgroup directories. Treat `src/dystopian_wsp/common/`, `models/`, the top-level CLI and the frozen configuration as shared. Coordinate changes to public contracts before implementing them. Do not modify `tools/local_probe/` or `docs/local_probe/`.
- Use Python 3.11+, CPU PyTorch, local safetensors checkpoints and small batches. Use configured zero-based transformer block IDs and positions in sequences after removing padding and applying truncation. Cache only selected activations. No full-model training, paid APIs or public hosting.
- Preserve stable IDs and schema versions. Store relative SHA-256 references and tensor metadata in JSON. Keep raw tensors and checkpoints out of Git. Use one immutable run directory per frozen configuration and verify inputs before resuming.
- Freeze family-disjoint splits, checkpoint identity, seed, budgets, metrics and thresholds before using held-out results. Keep the same held-out families and search accounting across experimental arms. Keep failed and inconclusive runs visible.
- Label claims with Prior Result, Proposed Method, Illustrative Equation, Planned Test, Executed · synthetic only, or Observed Result as appropriate. Record evidence for claims. Synthetic fixtures cannot support claims about grounding failures or repair. Describe localized edits as WSP-inspired. Verify literature against primary sources before citing it.
- Run the offline unittest suite and contract smoke before handing off changes. Preserve `ENVIRONMENT.md` if present.
