# Review of the local LLM judge

The audit sampled up to four cited answers per retrieval system with seed 207. The same Qwen model saw the claim, verdict, reason and cited passage. The prompt omitted the gold label and system identity. Of 27 attempts, 12 returned yes, 7 returned no and **8 returned no parseable judgment** at the 96-token output limit. The unanswered rows remain null. Do not count them as negative decisions. The eight failures include every sampled BM25 and Dense answer, so judge comparisons between systems would be misleading.

These are qualitative checks by the coding assistant after reading the actual passages, separate from the automated scoring code. No independent human annotation or clinical review was performed. The examples were selected to illustrate different failure modes. They cannot estimate error rates.

| Claim and system | Judge | Review against the delivered text |
|---|---|---|
| 50 · Hybrid · paper 12580014 | Yes | Agree. The passage describes inducible Aire expression in human and mouse tumor keratinocytes and specifies dependence on K17. This supports both the claim and the generated explanation. The gold rationale is present. |
| 536 · Filtered · paper 16056514 | Yes | The generated reason accurately states a necessity result in a rat model. The claim uses stronger causal phrasing. The supporting gold label does not by itself establish sufficiency. |
| 967 · Hybrid · paper 2119889 | No | Agree with the rejection. The source describes other inhibitors and other cellular structures. It cannot establish the response to CK-666. The judge's own explanation incorrectly implies that evidence on another endpoint proves contradiction. |
| 993 · Advanced · paper 26118532 | Yes | Disagree. The source discusses telomestatin, whereas the claim concerns pyridostatin. The passage describes stabilization, and the claim asserts destabilization. The judge accepted both a compound substitution and a direction error. |
| 540 · Full · paper 2225918 | Yes | Disagree. The passage discusses dorsal raphe neurons and feeding. It does not establish the claim about hypothalamic neurotransmission. A correct verdict can have an unsupported citation. |
| 907 · Full · paper 6923961 | Yes | The displayed title and sentence connect PGE2, gene silencing and tumor growth. This is plausible textual support even though the dataset records NEI. Keep the official score unchanged and flag possible annotation incompleteness. |
| 1088 · Advanced · paper 33638477 | Missing | The selected paper discusses BCL9. The reason invents a BCL2 mechanism absent from that text. The citation ID was structurally valid. The original annotation points to a different paper with the opposite label. |

Use `python -X utf8 -m rag.judge --show --out reports` to reconstruct the sampled passages locally without another model call. Inspect [the judge file](../reports/judge.csv) and [case outputs](../reports/generation_cases.csv) together. The sample demonstrates why a judge's explanation, an exact gold match and a validated identifier answer three different questions.
