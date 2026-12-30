# QASPER retrieval evaluation

## Scope and reproducibility

QASPER measures paragraph-level evidence retrieval over a single-domain paper
corpus. The local snapshot is `allenai/qasper` revision
`06806e4608976fc2fac0a090ac425d5b2b29caf4`, stored under
`data/benchmarks/qasper/` (CC BY 4.0). All 1,585 papers are indexed. The
reported held-out evaluation uses all 1,309 test questions with answerable or
mixed answers and exactly mapped evidence.

Evidence labels contain paragraph text rather than coordinates. The evaluator
maps labels only when Unicode NFKC, case-folding, and whitespace normalization
produce an exact paragraph match. It reports unmatched labels and does not
infer evidence locations. Metrics cover evidence text and paragraph recall,
complete evidence-set retrieval, gold-paper hit rate, context size, and
retrieval efficiency. These are retrieval measurements, not answer-quality
judgments; answer generation and paid model calls are disabled.
The separate, sampled answer-quality experiment is described in the
[cross-domain evaluation](cross-domain-evaluation.md).

The recorded run used local MiniLM embeddings through ONNX Runtime on CPU and
reused `evaluation/results/qasper-minilm-directml.sqlite`. In this environment,
Python 3.14 was used because the Python 3.11 ONNX/Chroma stack crashed during
the earlier test attempt. The report records its embedding provider and full
pipeline configuration.

## Held-out results

The default Isthmus document-reranking configuration and the hybrid retrieval
baseline show different tradeoffs:

| Method | Gold-paper hit | Evidence-item recall | Complete evidence set | Gold-word precision | Context words |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isthmus document reranking | 21.7% | 15.4% | 12.1% | 2.56% | 824 |
| Hybrid BM25 + vector | 44.8% | 17.0% | 11.1% | 1.43% | 1,676 |

At the same per-question whitespace-word budget (803 words on average),
Isthmus has higher evidence-item recall by 1.50 percentage points (paired
95% CI: +0.04 to +2.91), higher complete evidence-set recall by 2.98 points
(+1.53 to +4.43), and higher gold-word precision by 0.41 points (+0.09 to
+0.74). Its gold-paper hit rate is 16.73 points lower (−18.79 to −14.67).
Intervals use a paired bootstrap over the 1,309 test questions.

Increasing retrieval depth to `global_top_k=60`, candidate pool 10, and
fallback pool 20 increased hybrid's gold-paper hit rate by 6.04 points on the
test split, but did not improve the full pipeline: its evidence-item recall
changed by +0.17 points (95% CI −0.49 to +0.82), gold-paper hit changed by
−0.38 points (−0.99 to +0.15), and average context grew by 94 words. The
primary bottleneck therefore remains document selection/reranking rather than
the availability of more hybrid candidates.

The default selection settings were retained: the tested alternatives did not
show a reliable improvement at comparable context size. An experimental
`retrieval_rank` policy is exposed for further evaluation, but it is not the
default. On validation it gained 3.5 points of evidence recall and 6 points of
paper hit when returning roughly 2,817 words instead of 976; gold-word
precision fell by 0.73 points. With the context matched per question, the
three- and five-document caps both had lower evidence recall than marginal
selection. This is a recall-versus-context tradeoff, not a validated default
improvement.

## Validation tuning

Selector tuning used a deterministic random sample of 100 questions from the
888 eligible validation questions (seed `20261130`); the test split was not
used to select the settings. The report
`evaluation/results/qasper-validation-ablation-2026-11-30.json` contains the
per-question outcomes and paired intervals.

Increasing the candidate pool from 5 to 10 did not change evidence recall or
gold-paper hit, while adding about 53 context words. A pool of 20 slightly
reduced recall and paper hit. The `marginal_gain_per_token` policy reduced
evidence recall by 9 points and complete evidence-set recall by 8 points while
using 736 fewer words. `fixed_target` increased raw paper hit by 3 points and
evidence recall by 0.5 points, but used about 1,062 more words and reduced
gold-word precision; at an identical per-question context size its retrieval
metrics matched the marginal policy.

The top-k 60 / pool 10 validation configuration had a small evidence-recall
increase (+0.83 points; paired 95% CI 0.00 to +2.17) and no paper-hit change,
with about 142 more words. On the full held-out test this gain did not
replicate, so it was not adopted as the default. The validation ablation is a
screening result, not a claim of broad-domain generalization; QASPER has only
one sector and cannot measure sector-routing quality.

### Retrieval funnel and hybrid-first experiment

A separate fixed-seed (`20261201`) sample of 100 of the 888 eligible
validation questions traces evidence through the pipeline. Natural, uncapped
gold-paper hit fell from 42% among the 30 hybrid hits to 33% among hits in
candidate documents and 24% among selected packages. The sector-eligible
stage remained at 42%; QASPER has only one sector. Graph traversal raised
evidence-item recall from 13.7% in candidate hits to 25.2% among visited
chunks, but inclusion reduced it to 20.0% and selected packages to 17.0%.
Visited chunks are not necessarily usable answer context. These are aggregate
stage measurements, not causal estimates.

An evaluation-only variant prepended the top hybrid chunk to Isthmus context.
At identical per-question budgets, capped at 800 whitespace words and averaging
576 words, hybrid, Isthmus and hybrid-first had gold-paper hits of 34%, 23%
and 23%, and evidence-item recalls of 11.20%, 6.12% and 7.03%, respectively.
Hybrid-first versus Isthmus gained 0.91 percentage points of evidence recall
(paired 95% bootstrap interval -0.40 to +3.14) and no paper-hit gain. This
small validation sample does not establish an improvement, so no selection
default was changed. The report records per-question stages, matching and
intervals; exact normalized text matching remains an imperfect evidence proxy.

### Exploratory document-discovery follow-up

On the same reused 100-question validation sample, I tested overfetching and
document diversification, retrieval-aware package selection, and seed-first
packing. The raw gold-paper hit rose from 42% among 30 hybrid hits to 55%
among 90. After diversification, candidate selection and reranking, however,
the combined variant retained the paper in only 27% of uncapped selected
packages. More retrieved candidates did not solve evidence selection.

At independent 800-word caps (not matched actual sizes), default Isthmus
had 23% gold-paper hit and 9.06% evidence-item recall, averaging 578 words.
The combined variant with seed-first packing had 27% hit and 6.28% recall,
averaging 715 words; hybrid had 37% hit and 12.70% recall, averaging 788
words. The combined variant without seed-first had 25% hit and 6.65% recall.
Compared with hybrid, the seed-first variant's evidence-recall difference
was -6.43 percentage points (paired 95% bootstrap interval -12.18 to -1.08).
These results do not justify enabling the new heuristics by default. Exact
item matching misses partial evidence, the intervals resample questions
rather than papers, and this reused validation sample is exploratory.
These are context measurements, not generated-answer results.

[Exploratory results](../evaluation/results/qasper-document-discovery-validation.json).

```powershell
py -3.14 -m evaluation.qasper_document_discovery `
  --database evaluation\results\qasper-minilm-directml.sqlite `
  --report evaluation\results\qasper-document-discovery-new.json `
  --checkpoint evaluation\results\qasper-document-discovery-checkpoint.json
```

```powershell
py -3.14 -m evaluation.qasper_funnel `
  --database evaluation\results\qasper-minilm-directml.sqlite `
  --report evaluation\results\qasper-funnel-validation-new.json `
  --sample-size 100
```

## Run

Install the evaluation extra, then run from the repository root. The test split
is the default; use validation for tuning and reserve test for final reporting.

```powershell
py -3.14 -m pip install -e ".[evaluation]"
py -3.14 -m evaluation.qasper_benchmark `
  --evaluation-split test `
  --embedding-backend onnx `
  --execution-provider cpu `
  --database evaluation/results/qasper-minilm-directml.sqlite `
  --report evaluation/results/qasper-retrieval-2026-11-30.json
```

To reproduce the held-out top-k 60 comparison, add:

```powershell
--global-top-k 60 --candidate-document-pool 10 --fallback-document-pool 20
```

The runner supports `--evaluation-split validation`, candidate-pool and
selection-policy options, and a small `--question-limit 10` smoke test. Smoke
tests still build or resume the full corpus index. Use a separate database
whenever changing the embedding model or chunking configuration.
