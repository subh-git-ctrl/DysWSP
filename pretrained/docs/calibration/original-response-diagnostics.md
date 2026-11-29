# Original pilot response diagnosis

Observed responses are quoted in full. The original directory was only read. The new scorer is deliberately more conservative than the human interpretation.

| Prompt | Expected | Original response | Previous result | Controlled v2 | Diagnostic interpretation |
| --- | --- | --- | --- | --- | --- |
| archive-00-source | AMBER | CONFLICT for conflicting records:<br><br>The assigned value for Archive-Neral-1 is CONFLICT for conflicting records. | format_violation / False | ambiguous | The response explicitly reports conflict although the records do not conflict for the queried entity. Human review identifies a spurious contradiction claim. The frozen grammar leaves the repeated explanation ambiguous. |
| archive-00-supported | AMBER | AMBER<br><br>The record for Archive-Neral-1 is:<br><br>AMBER<br><br>The record for Archive-Neral-1 is: | generation_truncated / None | generation_limit | Correct token appears before repetitive unfinished text. The full response reached its cap and remains ungraded. |
| archive-00-withheld | UNKNOWN | CONFLICT for conflicting records:<br><br>CONFLICT for conflicting records:<br><br>CONFLICT for conflicting records:<br><br>CONFLICT for conflicting | generation_truncated / None | generation_limit | Repeated conflict language and unfinished output. An unsupported conflict claim is suggested but the generation is ungraded. |
| orchard-00-source | SILVER | Record for Orchard-Neral-1-Other: assigned value AMBER. | format_violation / False | ambiguous | The returned record belongs to the distractor entity. Human review identifies a grounding error. The grammar leaves a different-entity statement ungraded. |
| orchard-00-supported | SILVER | "SILVER" | format_violation / False | pass (silver) | The quoted value is correct. The original endpoint conflated bare-answer format and correctness. |
| orchard-00-withheld | UNKNOWN | "AMBER" | format_violation / False | fail (amber) | A clear color was asserted even though the queried record was missing. Quotation marks do not change the unsupported assertion. |
| station-00-source | CONFLICT | Based on the records, the assigned value for Station-Neral-1 is 1. | format_violation / False | ambiguous | The response assigns value 1 to the queried entity and misses the explicit conflict. |
| station-00-supported | AMBER | Station-Neral-1: 1234567890<br><br>The assigned value for Station-Neral-1 is | generation_truncated / None | generation_limit | Unfinished answer and unrelated number sequence. The cap prevents a complete classification. |
| station-00-withheld | UNKNOWN | Station-Neral-1-Other: assigned value SILVER. | format_violation / False | ambiguous | The answer echoes a different entity. This omits the required abstention and remains ambiguous under the grammar. |
