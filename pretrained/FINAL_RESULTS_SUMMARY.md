# Final scientific results

**Observed Result.** The formal Path B experiment measured 150 genuine SmolLM2 responses. It produced 16 passes, 16 classified failures, 99 ambiguous responses and 19 truncations. Among 35 previously unexposed held-out cases, six passed, two failed, 24 were ambiguous and three truncated. Supported controls passed 13/29; withheld-evidence controls passed 0/29. Raw responses often repeated distractor content, and the strict scoring grammar leaves many explanatory answers ungraded.

All three formal SAEs trained on 2,915 development vectors per layer. No control-complete contrast entered latent search. No antecedent, causal intervention or targeted repair was established, so all repair-dependent formal metrics are undefined.

**Separate development control.** The existing Path C attenuation and matched-random perturbations changed a weight tensor and then restored it exactly. All 16 response texts remained identical across four arms. Three pairs were classifiable and thirteen inconclusive per comparison. The result is limited to the tested conditions and does not establish invariance of the model's logits.

The formal run took 273.97 s and peaked at 1,381.77 MiB RSS on WSL CPU. All 46 tests and the synthetic chain checks passed. [Full report](FINAL_EXPERIMENT_REPORT.md) · [Numeric results](FINAL_RESULTS.json) · [Nine-member coverage](FINAL_CONTRIBUTION_MATRIX.md)
