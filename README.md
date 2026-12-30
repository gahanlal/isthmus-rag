# Isthmus

Isthmus is an experimental retrieval-augmented generation (RAG) system that
finds candidate documents, expands around passage hits, and reranks
document-level evidence packages before assembling context to support a cited
LLM answer.

**Research question:** can this end-to-end flow find the right documents and
preserve more useful surrounding evidence than simpler chunk-based RAG, without
sending entire documents to the model?

Initial search and evidence inclusion still operate on chunks. Document-level
reranking compares their expanded evidence packages; it does not guarantee
that every neighboring passage is retained.

**Current finding:** targeted experiments show evidence-recall gains over a
fixed-window baseline in some settings, usually with more context. Broad
retrieval tests also expose substantial document-recall losses. Better LLM
answers are **not established**. Isthmus is a research prototype; citations
do not guarantee correctness.

## What I learned

**Isthmus's clearest advantage is recovering more of the surrounding
evidence when the right document is already known.** In these experiments:

- On contracts, default Isthmus recovered **95.2% of annotated evidence
  spans**, compared with **76.3%** for a fixed window at the 2,048-token cap.
- On financial reports, experimental Isthmus recovered **99.4%**, compared
  with **95.2%** for the window at the same cap.
- On health FAQs, experimental Isthmus included the complete reference answer
  in **61 of 80 cases**, compared with **40** for the window and **50** for
  the document prefix. The indexed FAQ included the exact question, so this
  is not a clinical-guideline test.

These are useful evidence-retrieval gains, not universal wins: Isthmus often
used more tokens, a document prefix sometimes recovered more evidence, and
broad searches missed relevant documents. I have not established that its
contexts contain less irrelevant text or produce better LLM answers.
The [research results](#research-at-a-glance) explain the comparisons and
their limits.

## Where Isthmus is intended to help

Isthmus is designed for questions where a relevant passage may need nearby
definitions, conditions, exceptions or table context to be understood:

- **Contracts and policies:** connect a rule with surrounding qualifications.
- **Financial reports and regulations:** keep related clauses, figures and
  their context together.
- **Technical support and research documents:** bring neighboring explanations
  or procedures into the evidence package rather than relying on one hit.
- **Long-form FAQs:** retrieve an answer that spans more than one chunk.

These are intended use cases, not guarantees. The clearest targeted gains so
far are from tests where the correct document was already known. Support notes
and health FAQs are only proxies; actual technical manuals and clinical
guidelines have not been tested.

**Isthmus is not meant to win every RAG task.** If one chunk answers the
question, a simpler retriever may be faster and use fewer tokens. Broad
cross-document discovery is also a current weakness: in several tests
Isthmus missed documents that hybrid retrieval found.

## Research at a glance

I evaluated the hypothesis in two stages:

1. **Broad retrieval:** search across document collections and measure whether
   the correct document and annotated evidence appear in the context.
2. **Targeted context expansion:** provide the correct document, hold the
   initial hybrid hits fixed, and compare passage selection at several
   evidence-token caps. This isolates context assembly, not document discovery.

The second stage evaluates **412 cases and 16,480 contexts** across contracts,
privacy policies, financial reports, support notes, regulations and health
FAQs. It uses local embeddings and makes no model API calls. These studies
measure retrieval, not whether an LLM answers correctly.

### 1. Broad retrieval: where selection can lose evidence

| Test | Comparison | Result |
|---|---|---|
| BEIR SciFact, 300 questions | Hybrid document hit@10 vs Isthmus context hit@10 | **84.7% vs 57.3%** |
| BEIR NFCorpus, 323 questions | Same | **71.8% vs 45.5%** |
| BEIR ArguAna, 1,406 questions | Same | **81.4% vs 26.7%** |
| QASPER, 1,309 eligible questions | Hybrid vs Isthmus gold-paper hit, natural context | **44.8% vs 21.7%** |

BEIR contexts are not size-matched, and selected-context order is not a
conventional ranking. ArguAna has long-query embedding limits and five missing
positive-label documents. On QASPER, at the same per-question word count,
Isthmus recovered **1.50 percentage points more** annotated evidence than
hybrid, but its gold-paper hit was **16.73 points lower**. These metrics answer
different questions; higher evidence recall does not erase missed documents.
[QASPER method](docs/qasper-evaluation.md) ·
[BEIR method](docs/cross-domain-evaluation.md#beir-retrieval)

### 2. Targeted retrieval: where neighboring context may help

Retrieval arms start from the same top-three hybrid hits; the document-prefix
arm instead starts at the beginning of the document. All arms use the same
maximum serialized evidence budget, including metadata. The table compares **experimental
Isthmus**—budget-aware packing with opt-in qualifier traversal—against a
**budget-aware fixed window**. This is not the default Isthmus configuration.
Cells show average fully recovered annotated-span recall, **Isthmus / window**:

| Use case | Cases | 256 tokens | 512 | 1,024 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| Contracts | 80 | 16.5 / 16.5 | 34.2 / 35.6 | 55.4 / 64.9 | 85.2 / 76.3 | 97.1 / 76.3 |
| Privacy policies | 80 | 10.1 / 10.0 | 22.3 / 22.1 | 38.2 / 40.1 | 52.2 / 54.2 | 63.0 / 54.2 |
| Financial reports | 80 | 42.5 / 42.5 | 63.5 / 62.3 | 87.9 / 93.5 | 99.4 / 95.2 | 99.4 / 95.2 |
| Technical support notes | 80 | 22.5 / 22.5 | 67.5 / 67.5 | 88.8 / 88.8 | 95.0 / 92.5 | 96.2 / 92.5 |
| Regulatory pilot | 12 | 0.0 / 0.0 | 34.2 / 42.5 | 46.9 / 71.9 | 75.0 / 76.1 | 87.5 / 76.1 |
| Health FAQs | 80 | 7.5 / 7.5 | 21.2 / 20.0 | 47.5 / 42.5 | 76.2 / 50.0 | 87.5 / 50.0 |

For contracts, recall uses the 60 cases with annotated spans; the other 20
are not-mentioned examples with no annotated spans. Absence cannot be inferred
from a partial document. A span counts
only when fully recovered: partial support scores zero for that span.

**A higher cap is not the same as an equal-sized context.** The next table
shows the 2,048-token cap alongside actual mean token counts, a document-prefix
baseline and a noise proxy:

| Use case | Recall: Isthmus / window / prefix | Mean tokens: Isthmus / window | Unannotated words: Isthmus / window |
|---|---:|---:|---:|
| Contracts | 85.2 / 76.3 / 93.9% | 1,825 / 1,218 | 92.6 / 89.5% |
| Privacy | 52.2 / 54.2 / 60.3% | 1,641 / 1,361 | 78.9 / 76.0% |
| Finance | 99.4 / 95.2 / 100.0% | 1,321 / 1,036 | 93.2 / 91.6% |
| Support notes | 95.0 / 92.5 / 98.8% | 1,000 / 878 | 88.1 / 87.2% |
| Regulation | 75.0 / 76.1 / 14.2% | 2,032 / 1,206 | 87.7 / 80.1% |
| Health FAQs | 76.2 / 50.0 / 62.5% | 1,958 / 1,262 | 85.5 / 82.8% |

Unannotated words are **not necessarily irrelevant**: definitions, table
headers and qualifications may be useful without being labeled. Fractions
are pooled over retrieved words; for contracts they exclude unannotated absence
cases. Evidence recall is not answer accuracy, and the document-prefix arm is
not always a complete document.

#### Interpretation and uncertainty

- At 2,048 tokens, experimental Isthmus is **4.2 points higher** than the
  window on financial reports; the exploratory paired 95% interval is
  **+1.3 to +7.9 points**. It uses 1,321 vs 1,036 tokens on average; the
  prefix reaches 100% recall using 1,490. At 1,024, Isthmus is 5.6 points
  below the window.
- On health FAQs at 2,048, it recovers the complete reference answer in
  **61/80 cases vs 40/80** for the window. The paired difference is
  **+26.2 points** (interval +13.8 to +38.8); the prefix recovers 50/80.
  The exact question is already present in the indexed FAQ, and these are
  not clinical guidelines or a clinical-safety evaluation.
- On contracts at 4,096, experimental Isthmus exceeds the window by
  **20.9 points** (interval +13.1 to +29.1), using 2,236 vs 1,218 tokens.
  The prefix reaches 100% recall at 2,816 tokens. **Default** Isthmus at
  2,048 scores 95.2% vs the window's 76.3%, using 1,803 vs 1,218 tokens;
  its +1.3-point difference against the prefix is uncertain.
- Privacy at 4,096 improves by **8.8 points** over the window, but uses
  2,115 vs 1,361 tokens; its 80 questions cover only eight policies. Support
  note differences have intervals that include zero. The regulatory pilot
  has only 12 questions across five short documents.

Intervals are exploratory bootstrap intervals, generally resampling questions
rather than documents. The samples are nonrepresentative, some test cases
were reused, and multiple comparisons were examined. An assistant inspected
small samples; this was **not independent human or expert review**. Actual
technical manuals and clinical guidelines remain untested. These findings do
not establish a universal winner, lower semantic noise, or better answers.
[Full methods, uncertainty and inspection](docs/cross-domain-evaluation.md#local-multi-domain-context-comparison)
· [Saved results](#reports-and-data)

## How it works

```mermaid
flowchart LR
    Q[Question] --> H[Global hybrid search<br/>BM25 + dense vectors]
    H --> S[Sector scoring and<br/>candidate documents]
    S --> E[Per-document graph expansion<br/>from ranked passage seeds]
    E --> G[Evidence inclusion gate]
    G --> P[Document evidence packages]
    P --> M[Marginal-coverage selection]
    M --> C[Assembled context]
    C --> A[Optional cited answer]
```

Global hybrid search combines lexical and vector rankings; vector-only
retrieval is also available for comparison. Each ranked seed begins a
breadth-first traversal of nearby chunks. A chunk may be **visited** to reach
other evidence without being **included** in the answer context. Inclusion
uses relevance, requirement support and token limits; document relevance is
scored from included evidence, not traversed-only chunks. A seed's section
heading is also included when the token limit allows; sibling sections are not
expanded from it. The default
similarity cutoff is 0.62, with a limit of 1,800 per document package. That limit
and the overall context budget (4,500) count whitespace-separated words, not
model tokens.

The parser can infer `QUALIFIES` links from rules to nearby exception text using
signals such as “except”, “unless” or “exclusions”. In PDFs the link may cross a
page break. Exception questions can follow these
links at a lower 0.42 similarity threshold. The links are heuristic, not
verified semantic relationships: a 40-edge assistant-reviewed sample found
obvious false links and did not measure missed links.

By default, the selector combines 55% marginal requirement coverage with 45%
relevance, selecting up to five document packages. After the first choice, it
can skip a package that adds no supported requirement and has marginal gain
below 0.05. Such a package is still kept, up to the three-document target, if
it has at least partial support and its relevance is within 0.03 of the best
(`document_relevance_margin`; `None` disables this). These scores are internal
proxies, not ground-truth evidence labels. Coverage treats a normalized cosine
similarity of 0.55 or lower as no semantic support and 0.80 or higher as full
support; this range was checked only with MiniLM. Results reported below predate
this calibration and the margin rule.

Answer generation permits the exact uncited response “Insufficient evidence to
answer the question.” Otherwise, citations must name retrieved sources and
the model-based support assessor sees only cited passages. That assessment can
still make errors and is not proof of factual support.

<details>
<summary>Historical evaluations: detailed results and limitations</summary>

## Answer comparison with ordinary RAG

200 questions (50 per domain), answered by GPT-4o-mini with the same prompt and
evidence budget for every system. Score: correct = 1, partial = 0.5. The
[Excel workbook](evaluation/results/isthmus-vs-rag.xlsx) has every question with
each system's answer beside it.

| Domain | Normal (vector) RAG | Hybrid (BM25 + vector) RAG | Isthmus default | Isthmus document-first |
|---|---:|---:|---:|---:|
| Finance (FinQA) | 36% | **54%** | 48% | 48% |
| Contracts (ContractNLI) | 68% | 72% | 72% | 72% |
| Tech support (TechQA) | 44% | 43% | 44% | **47%** |
| Medical FAQ (MedQuAD) | 66% | 70% | 70% | 70% |
| All | 53.5% | **59.8%** | 58.5% | 59.3% |

- Against vector-only RAG, document-first was 5.8 points ahead overall (paired
  bootstrap 95% interval 1.0 to 10.5). The default was 5 points ahead with an
  interval reaching zero. No single domain showed a clear difference.
- **Against hybrid RAG there was no gain** (default -1.2, document-first -0.5
  points). The advantage over normal RAG is largely explained by hybrid search.
- The default pipeline used about 16% less evidence than the other systems
  (1,499 tokens on average), mostly in tech support.
- Contracts search a single document per question, so Isthmus and hybrid RAG
  did not differ there.

These are small samples with one answer model; tech and medical answers were
graded by the same model. To rerun (needs `OPENAI_API_KEY`, the evaluation
dependencies and the datasets listed below; about 1M input tokens):

```powershell
$env:PYTHONPATH = 'src;.'
python -m evaluation.answer_comparison
```

## Historical evaluation results

### ContractNLI: context-sensitive contract review

I tested 30 **different** development-set contracts from
[ContractNLI](https://stanfordnlp.github.io/contract-nli/): 20 cases selected
because annotated evidence occurs in neighboring chunks, five other
contradiction cases, and five not-mentioned cases. A contract was already
identified for every question; this does not evaluate finding the right
contract in a corpus. Each system shared the same three hybrid seed hits.
GPT-4o-mini classified each hypothesis against the retrieved excerpts.

| Cap on serialized evidence | Baseline | Label agreement /30 | Mean evidence tokens |
|---|---|---:|---:|
| 1,024 | One chunk | 5 | 177 |
| 1,024 | Hybrid top 3 | 12 | 530 |
| 1,024 | Fixed neighbor window | 16 | 998 |
| 1,024 | Isthmus | 12 | 1,024 |
| 1,024 | Document prefix | 13 | 1,022 |
| 4,096 | One chunk | 5 | 177 |
| 4,096 | Hybrid top 3 | 13 | 530 |
| 4,096 | Fixed neighbor window | 19 | 1,273 |
| 4,096 | Isthmus | 21 | 2,302 |
| 4,096 | Document prefix | 24 | 3,169 |

These are **equal caps, not equal-sized contexts**. In the 4,096-token
condition Isthmus used 81% more evidence tokens than the window; its paired
comparison was four wins and two losses, with 24 ties. The estimated
Isthmus-minus-window label-agreement difference was +6.7 points, with an
exploratory paired 95% bootstrap interval of −10.0 to +23.3 points. At the
smaller cap, the window scored higher. The document prefix contained the full
document for only 20 of 30 larger-cap cases; it was not a full-page baseline.
Unknown/abstained answers count as not matching a dataset label.

These are small, deliberately stratified, previously public development
cases, not a population-wide accuracy estimate. The answers are compared to
one dataset annotation per contract, not independent human evaluations of
the generated reasoning. Annotated spans can be redundant; matching a label
does not prove a cited answer is supported. In a four-contract blinded
assistant audit, some answers omitted a prior-consent exception or claimed
absence from incomplete context. This is not legal advice.

The run used **300 GPT-4o-mini calls**, estimated at **$0.07084**, including
the first-case smoke test; no judge API was used. This is an estimate, not a
billed charge. [Details and audit](docs/cross-domain-evaluation.md#contractnli-context-expansion-pilot)
· [Results](evaluation/results/contract-nli-context-analysis.json)
· [Assistant audit](evaluation/results/contract-nli-context-assistant-audit.json)

### QASPER: controlled context-expansion pilot

I compared four contexts built from the same hybrid hits: ranked chunks,
fixed neighboring chunks, graph-included chunks before final document
selection, and Isthmus's selected context. GPT-4o-mini answered each question
using each context, once under a shared per-question evidence-token cap and
once under a larger 4,096-token cap. The question alone was supplied; the
designated paper title was not supplied as part of the question.

An assistant, **not an independent human reviewer**, reviewed all 12
matched-cap cases and four preselected larger-cap cases with randomized arm
labels. At the matched cap, full-reference-correct answers were 1/12 for
hybrid, 0/12 for the window, 2/12 for graph and 2/12 for Isthmus. These
are **not accuracy rates**: 6–7 answers per arm were indeterminate, often
because a question did not identify its paper. On the ten answerable or
mixed cases, Isthmus versus hybrid had two full-correctness wins, one loss,
three ties and four indeterminate comparisons. A tie means neither arm was
fully correct or both were; partial answers are not counted as fully correct.
In one of four reviewed larger-cap cases, graph and Isthmus answered the
reference question correctly while hybrid and the window abstained; the
other three cases were correctness-indeterminate.

| Context condition | Hybrid | Window | Graph | Isthmus |
|---|---:|---:|---:|---:|
| Matched-cap mean serialized evidence tokens | 860 | 865 | 879 | 872 |
| Matched-cap exact evidence recall | 13.3% | 3.3% | 3.3% | 3.3% |
| Larger-cap mean serialized evidence tokens | 3,961 | 4,081 | 3,815 | 2,238 |
| Larger-cap exact evidence recall | 18.3% | 18.3% | 26.7% | 26.7% |

Recall averages ten answerable/mixed cases with reference evidence; exact
text matching is only a retrieval proxy. Equal caps did not produce identical
token counts: within-question matched spreads reached 70 tokens. Graph
packages reuse the full pipeline's candidate and fallback behavior, so the
graph arm is not a pure graph-only intervention. The validation split has
been used before. These tiny samples, ambiguous questions, and a single
assistant reviewer cannot establish a winner or statistical significance.
Generation used the raw answer path rather than production citation
validation; citation support and reference correctness were reviewed
separately.

The pilot used 96 GPT-4o-mini calls, with an estimated cost of **$0.03779**;
including the eight-call smoke test, the estimate is **$0.04145**. Estimates
are not billed charges and exclude taxes and local compute. No judge-model
API calls were used in this pilot.
[Methodology and review](docs/cross-domain-evaluation.md#controlled-question-only-qasper-pilot)
· [Review summary](evaluation/results/qasper-controlled-review-summary.json)

### QASPER: four RAG systems at matched context sizes

This comparison used 100 test questions: 80 answerable, 10 mixed and 10
unanswerable. Every system received the **designated paper title** as well as
the question while searching the indexed corpus. It is therefore paper-aware,
not question-only open-corpus retrieval. The sample excluded an earlier
30-question QA sample, but the broader test split had already been used.

Each arm received the same context word count for each question, capped at
800 words; actual matched contexts ranged from 723 to 800 words. Word matching
is not exact model-token matching. Dense embeddings and the cross-encoder
reranker ran locally. GPT-4o-mini generated answers and a separate GPT-4o
judge evaluated randomized arm labels.

| System | Gold paper in context /100 | Evidence recall | Judge correct /90 | Valid citation format /100 | Median retrieval / generation |
|---|---:|---:|---:|---:|---:|
| Dense top-k | 98 | 18.5% | 34 | 90 | 95 ms / 1,845 ms |
| Hybrid BM25 + vector | 100 | 20.6% | 33 | 91 | 408 ms / 1,723 ms |
| Hybrid + cross-encoder | 100 | 17.7% | 33 | 92 | 3,164 ms / 1,698 ms |
| Isthmus | 97 | 21.9% | 40 | 90 | 459 ms / 1,559 ms |

Evidence recall is mean exact normalized evidence-text recall across the 87
answerable/mixed cases with mapped evidence; it is not answer accuracy. The
paired Isthmus-minus-hybrid difference was **+1.3 percentage points**, with a
95% bootstrap interval of **−7.8 to +10.6**. For gold-paper hit across the 90
answerable/mixed cases, the difference was **−3.3 points** (interval −7.8 to
0.0). These intervals resample questions, not papers, and do not account for
test-set reuse.

The judge counts are **provisional model labels**, not validated accuracy.
Spot checks found false-positive, false-negative and citation-support errors.
The ten paper-scoped unanswerable cases were marked indeterminate for
reference correctness and excluded from the /90 counts. Citation-format
validity only checks for known source IDs, not whether the text supports an
answer. This experiment measured raw generated answers, not the production
two-call validation path. Latencies are warm-cache CPU and API measurements
on one machine, not production throughput.

**Cost of this historical experiment:** 400 GPT-4o-mini generation calls
were estimated at **$0.12880**; 100 GPT-4o judge calls were estimated at
**$0.84211**. The comparison total was **$0.97091**; with its separate smoke
test and connectivity check, the combined estimate was **$0.98342**. These
are undiscounted estimates, not billed charges, and exclude taxes and local
compute. The $0.98 was **not** the cost of GPT-4o-mini alone.

[Methodology and limitations](docs/cross-domain-evaluation.md#four-arm-paper-aware-qasper-comparison)
· [Context-only summary](evaluation/results/qasper-context-comparison-2026-12-01.json)

### QASPER: full retrieval test

The full corpus contains 1,585 papers. The retrieval evaluation covered
1,309 answerable or mixed test questions with evidence mapped exactly to
source paragraphs. These are retrieval results, not answer-quality scores:

| Natural, unequal context | Gold-paper hit | Evidence-item recall | Complete evidence set | Mean context words |
|---|---:|---:|---:|---:|
| Hybrid | 44.8% | 17.0% | 11.1% | 1,676 |
| Isthmus | 21.7% | 15.4% | 12.1% | 824 |

At the same per-question word budget, averaging 803 words, Isthmus had
**+1.50 points** evidence-item recall (paired 95% interval +0.04 to +2.91)
and **+2.98 points** complete evidence-set recall (+1.53 to +4.43), but
**−16.73 points** gold-paper hit (−18.79 to −14.67) relative to hybrid.
The separate paper-aware experiment above supplies the title and is not
directly comparable.

Increasing candidate depth to 60 improved hybrid paper hit but did not
reliably improve the full pipeline. Validation ablations did not justify
changing the default selector at comparable context size.
[Details and reproducibility](docs/qasper-evaluation.md).

### BEIR: cross-domain document retrieval

Document hit@10 for hybrid's ranked results versus documents in Isthmus's
selected context:

| Dataset | Test questions | Hybrid | Isthmus context |
|---|---:|---:|---:|
| SciFact | 300 | 84.7% | 57.3% |
| NFCorpus | 323 | 71.8% | 45.5% |
| ArguAna | 1,406 | 81.4% | 26.7% |

These contexts were **not size-matched**, and selected-context ordering is
not a conventional ranking. In ArguAna, 513 queries exceeded the embedding
model's input limit and five positive labels named documents absent from the
corpus. The experiment indicates a selection/recall tradeoff, not an
answer-quality comparison. [Scoring and limitations](docs/cross-domain-evaluation.md#beir-retrieval).

### RepLiQA: compact context and answer QA

This earlier **dense-vector-only** run sampled 100 questions from an index
covering 3,590 documents. It is not a controlled evaluation of the current
hybrid default. Gold-document hit uses 73 answerable questions; passage-word
recall uses 68 reference passages verified in their source documents.

| Natural context metric | Dense top-k | Isthmus marginal |
|---|---:|---:|
| Mean context words | 1,505 | 724 |
| Mean documents | 18.98 | 1.02 |
| Gold-document hit | 91.8% | 80.8% |
| Reference passage words recovered | 86.2% | 81.5% |

In a separate equal-word-context answer test, both scored 3.30/4 correctness
on 64 answerable questions. The same GPT-4o-mini model generated and judged
the answers; top-k had higher model-scored citation support, and marginal
selection abstained on none of the sampled unanswerable questions. Equal
context does **not** measure the cost or answer quality of the shorter
natural output. [Full RepLiQA report](docs/repliqa-evaluation.md).

### Docugami: document and passage checks

The current three-arm comparison covered 171 eligible questions about SEC
filings, from an index of 77 PDFs. It matches retrieved document filenames to
source patterns, not answer-supporting passages. Two PDFs could not be parsed,
so 24 questions were excluded.

| Method | Document recall | Document F1 | Mean natural context words |
|---|---:|---:|---:|
| Dense top-k | 94.6% | 47.4% | 4,255 |
| Isthmus fixed-target | 32.2% | 35.3% | 4,468 |
| Isthmus marginal | 32.2% | 35.4% | 1,827 |

The document metrics above were calculated after all three contexts were
matched per question, averaging 1,826 words; the last column describes their
**natural, unmatched** output. Marginal selection was compact but missed
many expected filename patterns. A seven-question matched-context answer pilot
favored the selective arms according to GPT-4o-mini, but its assistant-authored
labels and same-model judge were not independently reviewed.

An earlier audit found 69.4% of word-based chunks exceeded MiniLM's 256-token
limit. Token-aware re-indexing produced no chunks over that limit. A separate
historical sector-selector test changed document F1 by only +0.01 points while
adding about 1.36 seconds median latency for the LLM selector. These are
single-experiment observations, not general guarantees.
[Docugami report](docs/docugami-evaluation.md)
· [Passage review](docs/docugami-passage-review.md).

### CRAG: citation prompt smoke test

On a 10-question public example, reinforcing the citation instruction
increased citation-bearing answers from 0/20 to 10/20 on the same examples.
This is a small, unheld-out prompt ablation, not a measure of citation
support or an official CRAG score. The model judge made errors.
[CRAG details](docs/cross-domain-evaluation.md#crag-answer-quality-smoke-test).

</details>

## What remains

1. Obtain independent, blinded human labels for answer correctness,
   claim-level citation support and abstention; audit the model judges against
   them. Generate a review packet locally from authorized source material.
2. Test less aggressive selection and candidate depth on validation data,
   including multi-document questions, before changing defaults.
3. Repeat question-only, cross-domain comparisons with enough unambiguous
   questions and independent review, measuring matched- and larger-context
   end-to-end answer quality, token usage and cost.
4. Evaluate exception links with both positive and missed examples; test
   segmented long-query handling on realistic queries and investigate difficult
   PDF extraction.
5. Test actual technical manuals and clinical guidelines, rather than treating
   support notes or health FAQs as equivalents. Replicate promising gains on
   held-out documents with comparable actual token usage.

These are proposed next steps, not completed or proven improvements.

## Reproduce the targeted evaluation

The local comparison runs without an LLM provider or API key. It requires the
benchmark dependencies, the pinned source dataset and cached ONNX MiniLM and
`tiktoken` encoding files. The recorded runs used Python 3.14 on CPU. The
model and tokenizer may need to be downloaded before an offline run.
First install the dependencies in [Run locally](#run-locally), then obtain the
[PrivacyQA test file](https://raw.githubusercontent.com/AbhilashaRavichander/PrivacyQA_EMNLP/master/data/policy_test_data.csv)
and save it as `data\benchmarks\privacyqa\policy_test_data.csv`. The runner
checks the input SHA-256 and rejects a different version.

From the repository root in PowerShell, generate and verify an 80-case report:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
python -m evaluation.evidence_domains --domain privacy `
  --report evaluation\results\privacy-reproduction.json
python -m evaluation.evidence_domains --domain privacy `
  --report evaluation\results\privacy-reproduction.json --verify
```

Verification checks source identity, content hashes, token caps and recomputed
metrics. Use a **new** report path for another run. A partial `--case-limit`
run cannot be verified as a complete report. For the other domains, obtain the source files and place them
at these paths:

| Domain | Source | Required local input |
|---|---|---|
| `finance` | [FinQA public test](https://github.com/czyssrs/FinQA) | `data\benchmarks\finqa\test.json` |
| `technical` | [TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) | `data\benchmarks\techqa-rag\train.json` |
| `regulatory` | [ObliQA-MP test](https://huggingface.co/datasets/RegNLP/ObliQA-MP) and [structured documents](https://github.com/RegNLP/ObliQADataset) | `data\benchmarks\obliqa\test.json` and `data\benchmarks\obliqa\documents.zip` |
| `medical` | [MedQuAD repository archive](https://github.com/abachaa/MedQuAD) | `data\benchmarks\medquad\medquad.zip` |
| Contracts | [ContractNLI](https://stanfordnlp.github.io/contract-nli/) test split | `data\benchmarks\contract-nli\test.json` |

Change `--domain` and the report path for each domain; contracts use
`python -m evaluation.contract_retrieval_only` instead of `evidence_domains`
and do not take a `--domain` argument.
Input locations and pinned hashes are defined in
[`evidence_domains.py`](evaluation/evidence_domains.py) and
[`contract_retrieval_only.py`](evaluation/contract_retrieval_only.py).
See the [full evaluation protocol](docs/cross-domain-evaluation.md#local-multi-domain-context-comparison)
for sources, sampling and limitations. Check dataset and source-document
rights before redistribution; saved reports contain retrieved text.

## Run locally

Python 3.11 or newer is required. From PowerShell:

```powershell
git clone https://github.com/gahanlal/isthmus-rag.git
cd isthmus-rag
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
streamlit run frontend\streamlit_app.py
```

The UI and CLI require an OpenAI-compatible **embedding endpoint and model
ID**. Configure `ISTHMUS_EMBEDDING_MODEL` and the endpoint's key in a local
`.env` file; use `ISTHMUS_ANSWER_MODEL=gpt-4o-mini` for GPT-4o-mini answers.
Never commit provider keys.
GPT-4o-mini is a text-generation model and does
[not support the embeddings endpoint](https://platform.openai.com/docs/models/gpt-4o-mini);
it cannot by itself replace the embedding component. The official model page
currently marks GPT-4o-mini deprecated, so check provider availability before
relying on it. API calls may incur charges and send document text to the
provider. The local HTTP API has no authentication; do not expose it publicly.

The recorded QASPER evaluation used Python 3.14 and CPU ONNX because the
Python 3.11 ONNX/Chroma stack crashed on that machine; this is not a general
Python 3.11 compatibility conclusion. Benchmark datasets, indexes and
models must be prepared separately; see the linked evaluation guides.
For programmatic use, `PipelineConfig(long_query_strategy="segment")` enables
the experimental long-query path with a token-aware embedding provider. It
retains the full lexical query and rejects inputs needing more than eight
segments; the default remains `error`. See the
[validation details](docs/cross-domain-evaluation.md#synthetic-long-query-validation).

For exploratory document discovery, set
`PipelineConfig(document_diversity=True, document_selection_policy="retrieval_evidence", context_packing_policy="seed_first")`.
This overfetches hybrid or vector hits, limits repeated documents in the
shortlist, combines candidate order with expanded evidence scores, and, when
an evidence budget is supplied, gives selected documents' seeds priority over
neighbors. These settings are experimental; defaults are unchanged. Supplied
`global_hits` must themselves contain the desired overfetched pool. They do
not guarantee the correct document or better answers.

`PipelineConfig(retrieval_strategy="document_first")` takes the
`target_documents` documents with the best hybrid (or vector) hits and fills the
context only with the best-ranked chunks inside them. It skips sector routing,
graph expansion (including linked exceptions and qualifiers), and the document
and context selection policies. It also ranks the whole index on each query, so
cost grows with corpus size. It is opt-in; test it on your own documents first.
In an exploratory held-out check on 150 FinQA test questions (page-level
corpus, retrieval only), all annotated evidence was recovered within a
2048-token cap for 61% of questions, against 52% for hybrid and 56% for the
default pipeline (78%, 61% and 66% at 4096). On 40-question samples it recovered
less than the default on technical support and medical FAQ data at 2048 tokens,
and less than hybrid on privacy policies.

**Historical runner warning:** the four-arm comparison script currently
specifies GPT-4o as its judge. Do not start a new run expecting GPT-4o-mini
only without first changing that configuration; existing reports retain
their original model settings and costs. Using GPT-4o-mini for a future judge
would be a different experiment and still requires independent validation.

## Reports and data

- [QASPER retrieval methodology](docs/qasper-evaluation.md) ·
  [Full retrieval results](evaluation/results/qasper-retrieval-2026-11-30.json) ·
  [Validation funnel](evaluation/results/qasper-funnel-validation.json)
- [Cross-domain and answer-QA methodology](docs/cross-domain-evaluation.md) ·
  [Context-only recheck](evaluation/results/qasper-context-comparison-2026-12-01.json) ·
  [Long-query stress test](evaluation/results/long-query-nfcorpus-dev.json)
- Targeted aggregate results: [contracts](evaluation/results/contract-nli-retrieval-only-test-aggregate.json) ·
  [privacy](evaluation/results/privacy-retrieval-only-aggregate.json) ·
  [finance](evaluation/results/finance-retrieval-only-aggregate.json) ·
  [technical support](evaluation/results/technical-retrieval-only-filtered-aggregate.json) ·
  [regulation](evaluation/results/regulatory-retrieval-only-aggregate.json) ·
  [health FAQs](evaluation/results/medical-retrieval-only-aggregate.json).
  Per-case source excerpts are not included; reproduce them locally.
- [RepLiQA report](docs/repliqa-evaluation.md) ·
  [Results](evaluation/results/repliqa-4-gpt4o-mini-qa.json) ·
  [Human-review CSV](evaluation/results/repliqa-4-gpt4o-mini-qa.human-review.csv)
- [Docugami report](docs/docugami-evaluation.md) ·
  [Passage review](docs/docugami-passage-review.md)

Datasets: [QASPER](https://huggingface.co/datasets/allenai/qasper),
[BEIR](https://github.com/beir-cellar/beir),
[RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa),
[Docugami KG-RAG-datasets](https://github.com/docugami/KG-RAG-datasets), and
the public example from [CRAG](https://github.com/facebookresearch/CRAG).
Targeted evaluations use [ContractNLI](https://stanfordnlp.github.io/contract-nli/),
[PrivacyQA](https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP),
[FinQA](https://github.com/czyssrs/FinQA),
[TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval),
[ObliQA-MP](https://huggingface.co/datasets/RegNLP/ObliQA-MP), and
[MedQuAD](https://github.com/abachaa/MedQuAD).
Check each dataset's license before use or redistribution; CRAG is CC BY-NC
4.0 and source webpages may have separate rights.

## Code map

- [`src/isthmus/`](src/isthmus) — indexing, hybrid search, graph expansion,
  selection, generation, CLI and API.
- [`src/isthmus/evaluation/`](src/isthmus/evaluation) — reusable evaluation
  datasets, metrics and runners.
- [`evaluation/`](evaluation) — dataset-specific benchmark scripts.
- [`frontend/`](frontend) — Streamlit interface.
- [`tests/`](tests) — automated checks; these are not a substitute for
  benchmark review.
- [Ingestion and index compatibility](docs/ingestion.md) — document
  identity, sectors and token-aware chunking.
