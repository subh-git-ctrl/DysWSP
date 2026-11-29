# Frozen scoring protocol for controlled short answers

**Proposed Method.** Use `controlled-v2` for reviewed controlled short-answer cases. The original pilot retains its frozen exact-v1 results. Discovery and Verification can opt into the same v2 assessor, including original, unchanged, targeted and random predictions.

1. Preserve raw response, cap, generated-token count and stop status. A generation that reaches the cap without EOS, or a prompt beyond the input limit, has no answer judgment.
2. Normalize Unicode NFKC, case and whitespace, remove terminal periods, exclamation and question marks, and allow a single matching quote pair.
3. Match the entire remainder. Accepted forms are an exact key or configured label, a standalone number, an answer wrapper such as “The answer is blue”, or a recognized assertion about the exact requested subject such as “Tavi0 is blue”. “No color is recorded for Tavi0” resolves to unknown when Tavi0 is the requested subject. Task keys are frozen before inference.
4. Label aliases are explicitly enumerated in `evaluation/answer_protocol.py`. The canonical uncertainty labels are `unknown` and `conflict`. Generic phrases about unrelated entities, conflicting answer fragments, disjunctions, arbitrary explanations and malformed output remain ambiguous. No substring match overrides a contradiction elsewhere in the response.
5. Record extracted answer, normalized response, correctness, format compliance and scoring status separately. Bare single-answer format excludes wrappers and quotes. An exact semantic answer can still fail the format rule. Missing and ambiguous judgments stay outside complete-case denominators.
6. Treat factual anchoring as a controlled answer proxy. Specificity and abstraction drift are narrow proxies, and normative sensitivity remains unrated absent an applicable task and independent human rating.

Forced-choice likelihood ranks only the six specified continuations using the geometric mean of their teacher-forced subtoken probabilities. It runs on the same chat template and records every candidate score. Its closed response set and length normalization make it a separate experimental endpoint.
