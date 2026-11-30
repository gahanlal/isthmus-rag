# Cross-domain retrieval and answer QA

## BEIR retrieval

The runner evaluates the BEIR test qrels for SciFact, NFCorpus, and ArguAna.
It indexes complete corpora with token-aware ONNX MiniLM on CPU and applies
the default hybrid Isthmus pipeline. The reports contain input SHA-256 hashes,
per-query metrics, pipeline settings, and question-level paired bootstrap
intervals. Each input archive was verified against BEIR's published MD5.

Metrics are document-level: positive qrels define relevance, unjudged
documents count as nonrelevant, and nDCG uses TREC's linear graded gains.
Retrieved chunks are deduplicated to documents after a 30-chunk cutoff, so
these are not unrestricted top-30-document results. Isthmus's selected
document order and its first-occurrence context order are reported separately;
neither is a conventional retrieval score ranking. The comparison is not
context-size-matched. ArguAna removes the query's own document, overfetching
all of its chunks before the cutoff. Long queries are embedded using a
token-bounded prefix, while lexical search uses the full query. Additional
requirement embeddings are also bounded; truncation counts are reported. This
matters for ArguAna, where 513 of 1,406 test queries exceed MiniLM's limit.
Five ArguAna test questions each have one positive qrel whose document is
absent from the downloaded corpus. They remain in the denominator and count
as misses; the report identifies them.

On SciFact's 300 test queries, hybrid document hit@10 was 84.7%, versus
57.3% for documents in the Isthmus context. The paired difference was -27.3
percentage points (95% bootstrap interval -32.3 to -22.3). At rank 1, the
same measures were 54.0% and 57.3%, respectively. These results identify a
recall/selection tradeoff, not evidence that the first-rank difference is
statistically reliable.

On NFCorpus's 323 test queries, hybrid hit@10 was 71.8% and document
recall@10 was 15.9%; Isthmus context hit@10 was 45.5% and recall@10 was
6.1%. The paired hit difference was -26.3 points (95% interval -31.3 to
-21.7). NFCorpus often has multiple relevant documents, so hit and recall
answer different questions.

On ArguAna's 1,406 test queries, hybrid hit@10 was 81.4%, versus 26.7%
for the Isthmus context: a -54.7-point paired difference (95% interval
-57.3 to -52.1). Hybrid hit@1 was 28.4%, versus 26.5% for the Isthmus
context. ArguAna tests counterargument retrieval, and the long-query
embedding limitation described above is especially relevant.

The source datasets are [BEIR](https://github.com/beir-cellar/beir);
[SciFact](https://github.com/allenai/scifact) claims and evidence annotations
are CC BY 4.0 and abstracts are ODC-By 1.0; the BEIR
[NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus/blob/main/README.md)
and [ArguAna](https://huggingface.co/datasets/BeIR/arguana/blob/main/README.md)
dataset cards identify CC BY-SA 4.0. Check the original sources and applicable
rights before redistribution.

```powershell
py -3.14 -m evaluation.beir_benchmark --dataset scifact `
  --database evaluation\results\beir-scifact-minilm.sqlite `
  --report evaluation\results\beir-scifact-test.json
```

Change the dataset and database/report paths for `nfcorpus` or `arguana`.
The datasets must already be downloaded and extracted under
`data\benchmarks\beir`.

### Synthetic long-query validation

On 50 seeded NFCorpus development questions, a stress test prepended 300
repetitions of `filler` to each question, yielding 603-613 MiniLM tokens.
Both arms retained the full text for lexical search. The baseline embedded a
bounded prefix; the experimental arm embedded all segments and fused their
dense rankings. Hybrid document hit@10 was 56% for both, and selected-context
hit@10 was 38% for both. The selected-context hit did not change for any of
the 50 questions; this does not establish improved retrieval. Document qrels
are not passage or answer labels, and this deliberately artificial tail-signal
test is not representative of naturally long questions. No ArguAna test data
was used for tuning.

The opt-in `PipelineConfig(long_query_strategy="segment")` requires a
token-aware provider, splits oversized query and requirement embeddings into
at most eight pieces each, and fails explicitly above that limit. It fuses
segment rankings and uses their mean normalized vector for downstream
similarities. Short inputs keep the normal path; providers without token
metadata cannot use this option. It is not a validated default improvement.
The historical BEIR test results above used the separate prefix workaround.

```powershell
py -3.14 -m evaluation.long_query_validation `
  --database evaluation\results\beir-nfcorpus-minilm.sqlite `
  --report evaluation\results\long-query-nfcorpus-dev-new.json `
  --sample-size 50
```

## CRAG answer-quality smoke test

The [CRAG repository](https://github.com/facebookresearch/CRAG) supplies a
10-question public-test example. We compared hybrid and Isthmus on up to five
non-empty supplied search-result snippets per question, using the same per-question word
budget and blinded arm labels. This is a convenience sample across four domains,
not the full CRAG test set, its full HTML-page task, a knowledge-graph test,
or an official CRAG score. Source snippets, questions and references were
sent to the user-authorized OpenAI API; the reports do not redistribute HTML.
CRAG is CC BY-NC 4.0, and web pages can have separate rights. Do not assume
the example grants permission for commercial use or redistribution of pages.

The `gpt-4o-mini` answer and judge runs were not independent human review.
The first prompt produced no source citations in 20 answers. Repeating the
citation instruction in the user prompt produced citations in 10 of 20
answers on the same examples. This is a small, unheld-out prompt ablation,
not proof of general improvement or citation support. The production answer
path rejects unknown citations and uncited factual answers, accepts only the
exact prescribed uncited abstention, and passes cited passages to its model
support assessment. A historical synthetic two-call production-path check passed citation
validation and the model-based assessment. The smoke-test judge itself marked some uncited factual answers
as supported and sometimes misclassified abstentions, so its score totals
should not be treated as ground truth. Questions and references reflect the
dataset's historical query time, not necessarily current facts.

The two CRAG runs used 42,589 input and 4,429 output tokens in total. Small
synthetic citation probes used an additional 1,592 input and 135 output
tokens; a prior connectivity check used 13 total tokens. Actual charges depend
on the account's pricing. The JSON reports record usage per request.

```powershell
py -3.14 -m evaluation.crag_answer_qa `
  --report evaluation\results\crag-example-answer-qa.json
py -3.14 -m evaluation.crag_answer_qa --reinforce-citations `
  --report evaluation\results\crag-example-answer-qa-citation-prompt.json
```

Both runners checkpoint completed API responses and reject resuming with
different input/configuration. Store the downloaded CRAG example at
`data\benchmarks\crag\dev_data.jsonl.bz2`.

## QASPER answer QA

The separate QASPER answer run samples 20 answerable, 5 mixed and 5
unanswerable test questions with a fixed seed; it is deliberately stratified,
not proportional to the test population. It compares hybrid and Isthmus at
the same per-question 800-word maximum, blind-randomizes labels, stores
responses and request usage incrementally, and reports judgments by stratum.
The answer and judge requests use temperature zero and output caps of 256
and 512 tokens, respectively.
Unanswerability is scoped to the designated paper: an answer grounded in
another retrieved paper is not automatically wrong. See the report for the
complete sample and model judgments; model-as-judge results require human
verification. This experiment evaluates raw generated answers, not the
production two-call validation path. The initial judge incorrectly marked
some answers correct despite having no answerable reference for the
designated paper. A separate blinded reference-only audit compares the
answerable and mixed cases to the paper's annotations and marks all five
unanswerable cases indeterminate for reference correctness. Its results are
still model judgments, not independent human labels. The reference-only judge
marked 8 of 25 hybrid answers and 2 of 25 Isthmus answers correct, but
targeted manual checks found at least three false positives among those ten
labels, so these counts are not reliable accuracy scores. Valid citation
format appeared in 29 of 30 hybrid and 28 of 30 Isthmus answers; formatting
does not establish that the cited text supports an answer. The report records
the three spot checks and the original model judgments.

The QASPER generation, initial judge, and reference audit used 160,984 input
and 10,907 output tokens in total.

The next retrieval experiments should test less aggressive document
selection against hybrid at matched context sizes on validation data before
changing defaults. For QA, questions such as "their model" need paper-aware
provenance, and answer/citation judgments need independently reviewed labels;
the model judges above are not sufficiently reliable substitutes.

```powershell
py -3.14 -m evaluation.qasper_answer_qa `
  --database evaluation\results\qasper-minilm-directml.sqlite `
  --report evaluation\results\qasper-answer-qa-stratified.json
py -3.14 -m evaluation.qasper_answer_qa --reference-audit `
  --database evaluation\results\qasper-minilm-directml.sqlite `
  --report evaluation\results\qasper-answer-qa-stratified.json
```

## ContractNLI context-expansion pilot

This pilot investigates a hypothesized strength of context expansion:
understanding contract clauses together with nearby qualifications. It is not
a demonstration that Isthmus is generally better or suitable for legal
decisions.

The source is [ContractNLI](https://stanfordnlp.github.io/contract-nli/)
(Koreeda and Manning, 2021; CC BY 4.0), which annotates NDA hypotheses with
document-level Entailment, Contradiction or NotMentioned labels and evidence
spans. We used the official development JSON, SHA-256
`310af7d661d2ab50ee3700169cef524c75f39fb296bbf5a515c229eb0f42e68e`.
The contracts were already identified: retrieval is scoped to one contract,
not the entire corpus. The dataset has a fixed set of 17 hypotheses, and
its reference spans may include redundant evidence rather than a unique
minimal set.

With seed `20261201`, we sampled one hypothesis from each of 30 different
contracts: 20 where two annotated spans within three span indices fall in
different adjacent chunks, five other Contradiction examples, and five
NotMentioned examples. This is an oversampled, exploratory neighbor proxy:
it does not establish that both nearby spans are jointly necessary for the
answer. Gold labels were 19 Entailment, six Contradiction and five
NotMentioned. No test split was used for this pilot.

Document text is split into contiguous chunks of at most 100 whitespace words
and 256 MiniLM tokens; character offsets retain the link to the original
text. All arms use the same local MiniLM/BM25 hybrid ranking within the
contract:

1. The top single chunk.
2. The top three chunks.
3. Those three hits plus a fixed one-chunk window on each side.
4. Full Isthmus with those same three seeds (`global_top_k=3`, not the
   production default of 30).
5. Document chunks in document order, clipped to the cap.

The document arm is a **prefix**, not guaranteed to include the whole
contract: 20/30 larger-cap contexts and 0/30 smaller-cap contexts were
complete. ContractNLI supplies extracted text rather than preserved page
boundaries, so this is not a full-page comparator. Exception links remain
heuristic and are only eligible for exception-oriented queries; the benchmark
does not establish that such links caused any gain.

Each arm received two separately generated answers: a 1,024-token and a
4,096-token maximum on serialized source JSON, including metadata, counted
with `tiktoken`. They share caps, **not identical actual token counts**.
The model was asked to classify the hypothesis using only the supplied
evidence, with Unknown for insufficient evidence and NotMentioned only when
the complete contract was provided.

| Cap | Arm | Agreement with dataset label /30 | Mean tokens | Mean annotated-span recall |
|---|---|---:|---:|---:|
| 1,024 | One chunk | 5 | 177 | 7.4% |
| 1,024 | Hybrid top 3 | 12 | 530 | 29.1% |
| 1,024 | Fixed window | 16 | 998 | 52.9% |
| 1,024 | Isthmus | 12 | 1,024 | 47.5% |
| 1,024 | Document prefix | 13 | 1,022 | 52.9% |
| 4,096 | One chunk | 5 | 177 | 7.4% |
| 4,096 | Hybrid top 3 | 13 | 530 | 29.1% |
| 4,096 | Fixed window | 19 | 1,273 | 67.1% |
| 4,096 | Isthmus | 21 | 2,302 | 89.5% |
| 4,096 | Document prefix | 24 | 3,169 | 100.0% |

Label agreement counts Unknown as a non-match; this does not mean abstention
is unsafe. Mean span recall covers the 25 cases with annotated evidence, and
measures complete annotated-span inclusion, not semantic sufficiency. At the
larger cap, Isthmus used approximately 81% more tokens than the window and
27% fewer than the document prefix. On the 20 neighboring-evidence cases,
agreement was 16/20 for Isthmus, 14/20 for the window and 18/20 for the
document prefix. On all 30 cases, Isthmus versus the window had four wins,
two losses and 24 ties in the larger-cap condition: a +6.7 percentage-point
difference, with a paired, document-resampled 95% percentile bootstrap
interval of **−10.0 to +23.3 points**. At the 1,024-token cap, Isthmus had
four wins, eight losses and 18 ties versus the window. These exploratory
intervals describe this small, stratified sample and fixed hypotheses, not a
population-level guarantee.

For one illustrative, non-representative example, contract 79 asks whether
the agreement's existence is confidential. Under the 1,024-token cap, the
fixed window recovered one of two annotated spans and returned Unknown;
Isthmus recovered both and returned Entailment with citations to the
definition and nondisclosure clause. Both contexts used about 1,024 tokens.
The document-prefix arm also recovered both and returned Entailment. This
shows a plausible mechanism, not a general win; the answer's categorical
wording also omitted qualifications.

These are raw model decisions compared with dataset labels, not human-judged
answer quality or citation entailment. Some partial contexts produced
NotMentioned despite the explicit instruction not to infer document-wide
absence: at each cap, one Isthmus and one window response did so. Excluding
such unsupported absence decisions from the correct counts reduces
larger-cap agreement to 20/30 for Isthmus and 18/30 for the window; the
prefix remains 24/30. The generation path does not use production citation
assessment.

An assistant examined four sampled contracts at both caps with randomized
arm labels, including one case already observed during the smoke test. This
is neither independent human review nor legal review. In one contradiction
case, all ten explanations omitted the annotated preamble's
prior-written-consent exception while citing the narrower return clause.
Other answers matched the reference label while their cited text did not
establish the full stated claim, and some inferred absence from incomplete
contexts. These are qualitative warnings, not sample-wide support rates.

The run used **300 `gpt-4o-mini-2024-07-18` calls**, including the initial
smoke case, with 383,063 input and 22,306 output tokens. At $0.15/$0.60 per
million input/output tokens, estimated cost was **$0.07084305**, excluding
taxes, discounts and local compute; it is not the billed charge. There were
no judge API calls. The analyzer recomputes context hashes, source contents,
token counts, evidence coverage, model IDs and usage from the saved report
and source data.

[Verified analysis](../evaluation/results/contract-nli-context-analysis.json) ·
[Assistant audit](../evaluation/results/contract-nli-context-assistant-audit.json)

To reproduce, obtain the official ContractNLI data and use a new report path:

```powershell
py -3.14 -m evaluation.contract_context_benchmark `
  --data data\benchmarks\contract-nli\dev.json `
  --report evaluation\results\contract-nli-context-new.json `
  --max-estimated-usd 1
py -3.14 -m evaluation.contract_context_analysis `
  --data data\benchmarks\contract-nli\dev.json `
  --report evaluation\results\contract-nli-context-new.json `
  --output evaluation\results\contract-nli-context-analysis-new.json `
  --blind-packet evaluation\results\contract-nli-context-blind-packet-new.json
```

The first command makes paid GPT-4o-mini calls. Future work should test
independently reviewed rule/exception evidence, real page boundaries, a
stronger window baseline, and a reserved test split before claiming an
answer-quality improvement.

### Experimental budget and qualifier controls

The defaults remain unchanged. `Isthmus.query` accepts the opt-in pair
`evidence_budget` and `evidence_token_count`: the callback receives the
entire proposed tuple of chunks and must count its serialized evidence,
including any source metadata. The selector prioritizes ranked seed
neighborhoods, preserves document order within each neighborhood, clips a
chunk when needed, and recomputes coverage from the retained context. It
only reorders or clips chunks already selected by the pipeline; it cannot
recover evidence that graph traversal or earlier selection discarded. The
budget applies to the callback's evidence payload, not the entire prompt.
Clipped chunks are re-embedded for coverage, which can incur additional
embedding-provider calls and costs.

`TraversalConfig(follow_qualifiers_without_intent=True)` separately enables
qualifier traversal when the question does not explicitly request exceptions.
The links are heuristic, can be wrong, and are not a general definition
resolver. `use_qualifies=False` still disables them.
`generate_answer(..., strict_evidence=True)` asks the model assessor to
consider all retrieved passages, not just cited passages, and cautions
against document-wide absence claims from excerpts. This is a model-based
check, not a proof of citation entailment or complete-document coverage.

## Controlled question-only QASPER pilot

This pilot tests whether additional surrounding context helps answers, rather
than treating retrieval recall as answer quality. It is exploratory: 12
validation questions were selected with seed `20261203` (eight answerable,
two mixed and two paper-scoped unanswerable). QASPER revision
`06806e4608976fc2fac0a090ac425d5b2b29caf4` and this validation split have
been used previously. Retrieval and answer generation received the question
alone, not its designated paper title; retrieved source metadata included
titles.

All four arms start with the same hybrid ranking: hybrid chunks, a fixed
neighboring-chunk window, graph-included evidence packages before final
document selection, and full Isthmus-selected context. The graph arm reuses
the full pipeline's candidate and fallback behavior, so it does not isolate
graph expansion alone. Two context conditions were generated:

- **Matched cap:** a common per-question maximum, no more than 1,024 tokens
  and reduced to the shortest larger-cap context where necessary.
- **Larger cap:** each context clipped independently at 4,096 tokens; this
  is not an unlimited natural context.

Token counts use `tiktoken` on serialized evidence JSON including source
metadata, not just passage text or the entire prompt. Clipping preserves
context order. Actual matched counts differed within a question by up to 70
tokens, so these are equal caps, not exactly equal context sizes.

| Metric | Hybrid | Window | Graph | Isthmus |
|---|---:|---:|---:|---:|
| Matched-cap mean evidence tokens | 860 | 865 | 879 | 872 |
| Matched-cap mean evidence recall | 13.3% | 3.3% | 3.3% | 3.3% |
| Larger-cap mean evidence tokens | 3,961 | 4,081 | 3,815 | 2,238 |
| Larger-cap mean evidence recall | 18.3% | 18.3% | 26.7% | 26.7% |

Evidence recall is the average exact normalized reference-evidence match on
the ten answerable/mixed questions. It is neither semantic relevance nor
answer correctness, and the sample is too small to generalize the
differences. The smaller Isthmus context in the larger-cap condition is
descriptive, not proof of greater efficiency at equivalent quality.

An assistant reviewed randomized A–D labels before unblinding, separately
assessing reference correctness and support from cited passages. This was
**not independent human review**. The preselected packet contains all 12
matched cases and four larger-cap cases selected with seed `20261204` (two
answerable, one mixed and one unanswerable). It includes answers and cited
passages; the complete report contains all retrieved evidence.

| Matched-cap assistant label, out of 12 | Hybrid | Window | Graph | Isthmus |
|---|---:|---:|---:|---:|
| Fully correct | 1 | 0 | 2 | 2 |
| Partially correct | 2 | 2 | 0 | 0 |
| Incorrect | 0 | 1 | 1 | 1 |
| Abstained | 3 | 3 | 2 | 3 |
| Reference correctness indeterminate | 6 | 6 | 7 | 6 |
| Claims supported by cited passages | 7 | 6 | 7 | 5 |
| Claims unsupported by cited passages | 2 | 2 | 2 | 3 |
| Support classified as abstained | 3 | 4 | 3 | 4 |

These are label counts, not accuracy or support rates: support for claims
about another paper does not establish relevance to the intended paper.
Some questions such as “What is the best model?” do not identify their
referent. A cited answer about another paper can therefore be supported
without being assessable against the designated reference. QASPER
unanswerability is scoped to the designated paper, not the entire corpus;
both such cases are correctness-indeterminate. One other reference gives a
book count for a question asking for a tag count.

For Isthmus versus hybrid on the ten answerable/mixed matched cases, the
full-correctness comparison has two wins, one loss, three ties and four
indeterminate pairs. “Tie” means both were fully correct or neither was;
partial credit is not distinguished from other non-full outcomes. On the
four reviewed larger-cap cases, graph and Isthmus both answered the
reference's approximately 500 workers correctly in one mixed case while
hybrid and window abstained; the other three cases are
correctness-indeterminate. These are illustrative observations, not an
answer-quality winner or evidence of statistical significance.

The run generated 96 answers with `gpt-4o-mini-2024-07-18`: 224,568 input
and 6,836 output tokens, estimated at **$0.0377868** at $0.15/$0.60 per
million input/output tokens. The eight-call smoke test adds an estimated
$0.0036612, for **$0.041448** total. These estimates are not billed costs,
exclude taxes and local compute, and do not account for discounts. No judge
API calls were made. Answers used the raw generation path, not production's
two-call citation-assessment gate; citation format alone does not establish
entailment.

The [retrieval and usage summary](../evaluation/results/qasper-controlled-qa-summary.json)
and [review summary](../evaluation/results/qasper-controlled-review-summary.json)
are available. Per-case source excerpts and review packets are not published;
the benchmark and review scripts are
[`qasper_controlled_qa.py`](../evaluation/qasper_controlled_qa.py) and
[`qasper_controlled_review.py`](../evaluation/qasper_controlled_review.py);
running the benchmark again requires API calls. The next meaningful test
needs more unambiguous or explicitly paper-scoped questions, broader domains,
and independent blinded reviewers.

## Four-arm paper-aware QASPER comparison

The comparison uses 100 test questions sampled with seed `20261201`: 80
answerable, 10 mixed and 10 unanswerable. It excludes the 30 questions from
the preceding answer-QA sample, but the broader test split has been used
previously; this is not an untouched test set or a population-proportional
sample. The QASPER revision is `06806e4608976fc2fac0a090ac425d5b2b29caf4`
(CC BY 4.0). Each system is given the **designated paper title** along with
the question; it still retrieves across the indexed corpus. This is not a
question-only open-corpus evaluation.

The arms are dense MiniLM top-k, BM25/vector hybrid, that hybrid's 30
candidates reranked by `cross-encoder/ms-marco-MiniLM-L6-v2`, and the default
Isthmus pipeline using the same hybrid candidates. Context is clipped to the
same per-question whitespace-word count for every arm, up to 800 words; this
is not exact model-token matching, and passage metadata can differ. The
matched counts ranged from 723 to 800 words (mean 798.85). All arms use
`gpt-4o-mini-2024-07-18` for raw answer generation, with temperature zero and
a 256-token output cap. This does not measure the production two-call
answer-validation path.

| Arm | Gold paper in context, /100 | Mean evidence-item recall, 87 cases | Judge correct, /90 | Valid citation format, /100 | Median retrieval / generation |
|---|---:|---:|---:|---:|---:|
| Dense | 98 | 18.5% | 34 | 90 | 95 ms / 1,845 ms |
| Hybrid | 100 | 20.6% | 33 | 91 | 408 ms / 1,723 ms |
| Hybrid + reranker | 100 | 17.7% | 33 | 92 | 3,164 ms / 1,698 ms |
| Isthmus | 97 | 21.9% | 40 | 90 | 459 ms / 1,559 ms |

Evidence recall is measured on the 87 answerable or mixed questions with
mapped evidence, by exact normalized evidence-text inclusion; it is not answer
accuracy. On the 80 answerable questions alone, recall was 20.3%, 22.6%,
19.1%, and 23.8% respectively, across 78 evidence-labeled cases. On the 10
mixed questions it was 2.8%, 2.8%, 5.6%, and 5.6%, across nine labeled cases.
Complete evidence-set recall on those 78 answerable cases was 11.5%, 14.1%,
10.3%, and 16.7%; none of the nine mixed cases had the full set recovered by
any arm. The QASPER answerability labels reflect annotator agreement, and
missing/mismatched evidence annotations can affect these scores.

The 90-case judge counts combine answerable and mixed questions. They are
**provisional model labels**, not validated accuracy: the `gpt-4o-2024-08-06`
judge saw randomized per-question A/B/C/D labels, annotations and cited
passages. By stratum, it labeled 30/30/30/35 of the 80 answerable answers
and 4/3/3/5 of the 10 mixed answers correct, in table order. Its supported
citation counts for those 90 cases were 35/33/34/40. For the ten
paper-scoped unanswerable questions, correctness was forcibly marked
indeterminate; the judge labeled 4/4/3/3 answers as abstentions for citation
support. Valid citation format only checks that citations exist and refer to
provided IDs, not that they support the answer.

Assistant spot checks found judge errors. For question
`654306d26ca1d9e77f4cdbeb92b3802aa9961da1`, Isthmus gave no quantitative
answer to a question asking how much, yet was marked correct. For
`641fe5dc93611411582e6a4a0ea2d5773eaf0310`, the reranked answer's
definition agrees with the reference, but the judge called it incorrect
because it cited another paper, conflating correctness and provenance. For
`6911e8724dfdb178fa81bf58019947b71ef8fbe7`, it marked paper-wide negative
claims supported even though the cited excerpts only describe a zero-shot
method and do not establish that no other parsers were evaluated. These
targeted checks are not a representative error-rate estimate. No independent
human review has occurred; the blinded review packet includes all retrieved
passages, answers and references for that purpose.

On the 90 answerable/mixed cases, the paired Isthmus-minus-hybrid gold-paper
hit difference was -3.3 percentage points (2,000-resample 95% bootstrap
interval -7.8 to 0.0). Across the 87 evidence-labeled cases, the paired
evidence-recall difference was +1.3 points (10,000-resample 95% percentile
interval -7.8 to +10.6, seed `20261201`). The difference in lexical reference token F1 was
+0.0066 (2,000-resample interval -0.0211 to +0.0352). Lexical F1 is only an
overlap proxy, not semantic correctness. These intervals resample questions,
not papers, and do not account for test-set reuse. They and the unreliable
judge do not establish an answer-quality advantage. Reranking added substantial CPU
latency here without a demonstrated quality gain. These findings do not
justify changing production defaults based on this reused test sample;
test less aggressive selection and reranking on validation data and obtain
independent answer/citation labels before drawing broader conclusions.

### Context-only recheck

The saved passages were independently re-scored locally against the pinned
QASPER data and indexed chunks, without API calls. All 100 cases retain equal
per-question word budgets across arms. Evidence scores below use the 87
answerable/mixed questions with mapped evidence; a full evidence item counts
only when its normalized text appears in context.

| Context | Evidence-item recall | Complete evidence set | Gold-paper document precision |
|---|---:|---:|---:|
| Dense | 18.5% | 10.3% | 26.2% |
| Hybrid | 20.6% | 12.6% | 31.4% |
| Hybrid + reranker | 17.7% | 9.2% | 33.7% |
| Isthmus | 21.9% | 14.9% | 97.0% |

Isthmus-minus-hybrid evidence recall was +1.29 percentage points, with a
question-level paired bootstrap interval of -8.08 to +10.29 points; Isthmus
won on 17 questions, tied on 54 and lost on 16. The corresponding intervals
versus dense and reranked hybrid also include zero. Gold-paper document
precision is the fraction of distinct context documents that are the designated
paper, averaged over all 100 questions. It is not passage relevance: the paper
title was supplied to every arm, and Isthmus's context in this sample was
much more concentrated in one paper. The gold paper appeared in 97 Isthmus
contexts versus 100 hybrid contexts.

A small, seeded blinded inspection illustrates the tradeoff. For an attention
mechanism question (`84765903b8c7234ca2919d0a40e3c6a5bcedf45d`), Isthmus
included an annotated supporting paragraph while the other three did not.
For a dataset question (`0fe49431db5ffaa24372919daf24d8f84117bfda`), its
context contained no passage from the designated paper, while the other arms
contained at least one annotated passage. These four inspected examples are
illustrative, not independent human labels or a representative accuracy
estimate. Exact text matching can miss valid paraphrased or partial support.
The reused, stratified sample and exploratory multiple comparisons also limit
generalization; bootstrap intervals resample questions rather than papers.
The recheck does not establish better generated answers.

```powershell
py -3.14 -m evaluation.qasper_context_comparison `
  --database evaluation\results\qasper-minilm-directml.sqlite `
  --report evaluation\results\qasper-context-comparison-new.json
```

Retrieval timings are warm-cache CPU measurements that include the shared
embedding and retrieval stages each arm needs; generation latency is
measured separately and includes API latency. They are machine- and
load-specific, not production throughput. The run resumed after a Windows
checkpoint lock; completed API responses were preserved, and the reported
warmup duration is for the resumed process.

The 400 generation calls used 752,530 input and 26,538 output tokens
(estimated $0.12880); the 100 judge calls used 267,210 input and 17,408
output tokens (estimated $0.84211). Total estimated undiscounted API cost
was $0.97091; the separate one-question smoke test cost $0.01243 and a
connectivity check $0.000085, for approximately $0.98342 combined. These
are estimates using the prices recorded in the report, not billed charges;
they exclude cache discounts, taxes, and local compute costs.

```powershell
$env:HF_HUB_OFFLINE = '1'
py -3.14 -m evaluation.qasper_rag_comparison `
  --database evaluation\results\qasper-minilm-directml.sqlite `
  --prior-report evaluation\results\qasper-answer-qa-stratified.json `
  --report evaluation\results\qasper-four-arm-comparison.json `
  --review-packet evaluation\results\qasper-four-arm-blinded-review.json
```

The pinned dataset, index and reranker model must already be available
locally, and the API key must be configured. The runner checkpoints responses
and refuses to resume under a different configuration. Do not send private
corpora to an external API without appropriate authorization.

## Local multi-domain context comparison

These are retrieval-only comparisons: no answers or model judgments were
generated, and **no model API calls were made**. MiniLM runs locally. Each query is
given its correct document or page; this measures evidence selection within
that document, not open-corpus retrieval. Eight arms share hybrid top-three
hits: single hit, hybrid, fixed window, budget-aware fixed window,
document prefix, default Isthmus, budget-aware Isthmus, and budget-aware
Isthmus with experimental qualifier traversal. The latter is called
**experimental Isthmus** below; it is not the default.

The five caps count serialized evidence JSON including metadata. They are
equal maximums, **not equal actual token counts**. Mean span recall is the
fraction of labeled spans recovered completely, averaged over cases;
all-span counts require every labeled span. A long gold passage can overlap
retrieved text without counting as recovered. The unannotated-word fraction
is a **noise proxy**, not the fraction of actually irrelevant text: useful
definitions, conditions, headers and surrounding explanation may be
unlabeled. Labels can be incomplete or redundant, and no generated-answer
quality is established.

| Source | Sample and evidence definition |
|---|---|
| [ContractNLI](https://stanfordnlp.github.io/contract-nli/) | 80 distinct test contracts: 40 adjacent-annotation cases, 20 other contradictions, 20 not-mentioned. Span recall and overlap use the 60 annotated cases; absence requires full-document coverage. Some cases were previously seen in smoke tests. Adjacent spans need not both be necessary. |
| [PrivacyQA](https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP) | 80 positive questions, ten per each of eight policies; a sentence counts if any annotator marked it relevant. Cases share documents. |
| [FinQA](https://github.com/czyssrs/FinQA) | 80 distinct public-test pages; gold text and table rows are reconstructed from the source, with column headers attached to rows. This is not numerical answer or program accuracy. |
| [TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) | 80 distinct support notes sampled from answerable single-note records with one normalized exact answer occurrence. It is not a technical-manual test and exact-answer inclusion is only a proxy. |
| [ObliQA-MP](https://huggingface.co/datasets/RegNLP/ObliQA-MP) | Exploratory 12-question, five-document subset of the test split, limited to single documents with at most 4,000 words. Questions and connectivity selection are synthetic/model-derived, not expert judgments. The actual release lacks the `Connection` fields described in its card. [Structured source documents](https://github.com/RegNLP/ObliQADataset) contain some replacement characters. Cross-document cases were excluded. |
| [MedQuAD](https://github.com/abachaa/MedQuAD) | 80 questions from distinct NIDDK FAQ documents with multiple QA sections. The index is reconstructed from all question and answer sections, so the exact query appears in the source; the full reference answer is the sole labeled span. This is a health-FAQ proxy, not a clinical guideline or clinical-safety test. |

For the PrivacyQA, FinQA, support-note, regulatory and health-FAQ samples, queries and
deterministically generated requirements exceeding MiniLM's 256-token limit
are excluded. A technical run first failed at one oversized generated
requirement; the corrected complete run used the filtered sample. Other
domains' already-completed selections were unaffected. Results are seeded,
and report verification checks dataset and context hashes, source identity,
token counts, caps and recalculated metrics.

### Results by evidence-token cap

The following pairs are **experimental Isthmus / budget-aware window**,
reported as average fully recovered labeled-span percentages. Contract
values exclude the 20 unannotated absence cases.

| Domain | 256 | 512 | 1,024 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|---:|
| Contracts | 16.5 / 16.5 | 34.2 / 35.6 | 55.4 / 64.9 | 85.2 / 76.3 | 97.1 / 76.3 |
| Privacy | 10.1 / 10.0 | 22.3 / 22.1 | 38.2 / 40.1 | 52.2 / 54.2 | 63.0 / 54.2 |
| Finance | 42.5 / 42.5 | 63.5 / 62.3 | 87.9 / 93.5 | 99.4 / 95.2 | 99.4 / 95.2 |
| Support notes | 22.5 / 22.5 | 67.5 / 67.5 | 88.8 / 88.8 | 95.0 / 92.5 | 96.2 / 92.5 |
| Regulation, pilot | 0.0 / 0.0 | 34.2 / 42.5 | 46.9 / 71.9 | 75.0 / 76.1 | 87.5 / 76.1 |
| Health FAQs | 7.5 / 7.5 | 21.2 / 20.0 | 47.5 / 42.5 | 76.2 / 50.0 | 87.5 / 50.0 |

The 4,096-cap contract comparison is +20.9 percentage points against the
window, with a paired question-level bootstrap interval of +13.1 to +29.1
points. Mean actual evidence is 2,236 vs 1,218 tokens; unannotated-word
fractions are 93.1% vs 89.5%. The document-prefix comparator reaches
100% span recall with 2,816 tokens. At 1,024, experimental Isthmus trails
the window by 9.5 points.
Default Isthmus at the 2,048 cap recovered 95.2% versus the window's
76.3%, a +18.9-point difference (paired interval +11.4 to +26.9), with
1,803 versus 1,218 mean tokens. The document prefix recovered 93.9% at
1,868 tokens; default Isthmus's +1.3-point difference versus that prefix
had an interval from -5.8 to +8.3 points.

For privacy at 4,096, the difference is +8.8 points and mean actual tokens
are 2,115 vs 1,361; unannotated-word fractions are 78.4% vs 76.0%.
The document prefix reaches 78.7% recall at 3,388 tokens. An exploratory
5,000-resample document-cluster bootstrap (seed 921) gives +2.3 to +15.6
points versus the window, but only eight policies are sampled. At 256,
the +0.08-point difference is driven by one case and is not a reliable win.

For finance at 2,048, experimental Isthmus exceeds the window by 4.2
points (paired question-level interval +1.3 to +7.9), with 1,321 vs 1,036
tokens and 93.2% vs 91.6% unannotated words; document prefix reaches 100%
at 1,490 tokens. At 1,024, Isthmus is 5.6 points below the window.
Support-note differences against the window have intervals including zero:
at 4,096 the difference is +3.8 points (interval -1.3 to +10.0), with
1,098 vs 878 tokens; document prefix reaches 100% at 1,193.

The regulatory pilot is especially small: at 4,096 experimental Isthmus
exceeds the window by 11.4 points, but uses 2,898 vs 1,206 tokens and its
unannotated fraction is 91.0% vs 80.1%; three questions improve and nine
tie. At 1,024 it trails by 25.0 points. Only five documents contribute,
so neither the pilot nor its bootstrap interval establishes a general
regulatory winner. Zero exact-span recall at 256 does not mean zero useful
evidence: portions of long annotated passages were retrieved.

On the reconstructed health FAQs, experimental Isthmus at 2,048 recovered
the entire reference answer in 61/80 cases versus 40/80 for the window:
+26.2 points, paired interval +13.8 to +38.8. It used 1,958 vs 1,262
tokens, with 85.5% vs 82.8% unannotated words. The prefix recovered 50/80
at 1,984 tokens; the experimental difference versus prefix was +13.8
points (interval +3.8 to +23.8). Because the exact source question is
indexed and complete reference answers are sometimes lengthy, this favors
FAQ section retrieval and rewards complete-answer inclusion rather than
measuring minimal evidence, medical correctness or clinical usability.

These are exploratory comparisons across several budgets and previously
used datasets, not preregistered tests. A small positive difference is
potentially valuable, but one case, overlapping intervals, higher context
cost, or a stronger full-document baseline prevents an unconditional win.
The selection mechanism can plateau before filling the cap; a win at a
larger cap is not a clean equal-token efficiency result.

### Assistant inspection

Two seeded questions per domain were inspected with permuted A-D arm
labels; the assistant had access to quantitative overlap, and labels were
unblinded in the same inspection. This is **not independent human review**
or a representative estimate. In contracts, the hybrid context sometimes
missed a labeled provision that expanded neighborhoods recovered, although
the larger neighborhoods also included background. In privacy, a context missed several labeled
sharing provisions while retaining broadly related retention and security
material. In finance, table headers and rows helped interpret the figures,
but surrounding descriptive text increased the unannotated fraction. In
regulation, one query's window and hybrid captured the labeled reporting
rules while Isthmus selected adjacent risk-management text; on another,
window and experimental Isthmus captured both labeled capital/liquidity
passages. In support notes, a partial excerpt missed the exact full answer
even though it contained related technical detail. In the two inspected
health FAQs, several arms contained partial answer-relevant information
but none fully recovered the long reference at the 1,024 cap. These illustrate why the
overlap proxy is not equivalent to irrelevant text or answer correctness.

The previous paper-aware QASPER context recheck above yielded 21.9% evidence
recall for Isthmus versus 20.6% for hybrid, but its paired interval included
zero and paper titles were provided. In question-only QASPER validation,
Isthmus was below hybrid. Neither is evidence of improved answers.

The aggregate reports are [contracts](../evaluation/results/contract-nli-retrieval-only-test-aggregate.json),
[privacy](../evaluation/results/privacy-retrieval-only-aggregate.json),
[finance](../evaluation/results/finance-retrieval-only-aggregate.json),
[support notes](../evaluation/results/technical-retrieval-only-filtered-aggregate.json),
[regulation](../evaluation/results/regulatory-retrieval-only-aggregate.json), and
[health FAQs](../evaluation/results/medical-retrieval-only-aggregate.json).
Per-case source excerpts are not published; reproduce them locally and check
source-specific licenses and rights before redistribution. The ObliQA-MP and support-note cards state Apache-2.0;
verify rights for the underlying sources separately. PrivacyQA and FinQA
source-document terms also require checking.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
py -3.14 -m evaluation.evidence_domains --domain privacy `
  --report evaluation\results\privacy-reproduction.json
py -3.14 -m evaluation.evidence_domains --domain privacy `
  --report evaluation\results\privacy-reproduction.json --verify
```

Change the domain and report path to verify the other reports. The source
datasets, cached local embedding model, tokenizer and dependencies must be
present. The previous interrupted paid GPT-4o-mini answer experiments had
approximately $0.1070 in recorded estimated costs; in-flight calls might
not have been recorded. Those incomplete results are not part of this
local comparison.
