# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**ERAST** (Efficient Retrieval-Augmented Search Tool, Tencent AI Lab Healthcare) is a framework for
billion-scale **homology search** over both **protein and nucleotide** sequences using a
retrieval-augmented architecture. It replaces classical alignment-based homology search
(BLASTp/BLASTn, HMMER) with **language-model embeddings + vector retrieval + cross-encoder
reranking**.

This local repo is the user's working copy; the project is intended as a **methodology source**
to upgrade the homology-search and host-prediction stages of `../iphop/` (see
"Relevance to iPHoP" below). When editing here, prioritise changes that make individual ERAST
components (encoder, Pfam pre-filter, reranker) reusable from outside the `pipeline/` entry
script.

A hosted version of the billion-scale vector DB is at https://ai4s.tencent.com/erast.

## Repository Layout

```
ERAST/
├── pipeline/                   # local inference pipeline (small, self-contained)
│   ├── encode.py               # FASTA -> .npy embeddings (ESM2 for protein, Caduceus for DNA)
│   ├── pfam_scan.py            # vendored aziele/pfam_scan; HMMER cut_ga -> JSON
│   ├── predict.py              # similarity_search + Pfam/clan filter + optional rerank
│   ├── utils.py                # FASTA I/O, Pfam set logic, rerank batching
│   ├── models/                 # Caduceus (Mamba-based) DNA model definition only
│   │   ├── configuration_caduceus.py
│   │   ├── modeling_caduceus.py     # depends on mamba_ssm
│   │   └── modeling_rcps.py         # reverse-complement-parameter-sharing layers
│   └── example/                # q.fa, t.fa, pfam_*.json, out.jsonl reference output
└── erast_training/             # training code only (no checkpoints, no data loaders runnable as-is)
    ├── DNA/                    # Caduceus fine-tuned on NCBI Taxonomy (phylum classification)
    │   ├── datasets/           # genus-partition strategy: dataset2fasta.py, fasta2frag.py
    │   ├── model/              # same Caduceus definition as pipeline/models/
    │   └── training/phy_trainer.py
    └── Protein/                # cross-encoder reranker fine-tuned on SCOPe40withScore
        ├── datasets/save_pairwise.py
        ├── model/embedding_model.py
        └── training/score_model_trainer.py
```

**Total code surface is ~1.6k LOC** — every file matters; do not assume a module exists in
both `pipeline/` and `erast_training/` (e.g. the Protein encoder is *only* defined in
training code; inference reuses HuggingFace's ESM2 directly).

## Architecture: the three-stage retrieval pipeline

The protein flow in `predict.py:pipeline` is the canonical reference. Both DNA and protein modes
share stages 2-3; only protein mode does stage 1 (Pfam pre-filter):

1. **Pre-retrieval — Pfam/clan filter** (protein only, `pfam_scan.py` + `utils.get_search_result`)
   - Run `hmmscan --cut_ga` against Pfam-A, dump to JSON per protein.
   - Build `q_clan_dict`, `q_pfam_dict`, same for targets.
   - Candidates that share at least one **clan** are kept; among those, candidates that share at
     least one **family** are promoted further. This is implemented as set intersection in
     `utils.get_search_result` and `utils.filter` (clan first, then family).

2. **Retrieval — embedding similarity search** (`predict.similarity_search`)
   - Load `.npy` embeddings produced by `encode.py`.
   - L2-normalize, then `q @ t.T` cosine similarity, then `argsort` per query.
   - Output is a `(n_query, n_target)` index matrix sorted by descending similarity.
   - **Caveat**: this is dense O(Q·T) — fine for the demo with a few hundred targets, but for
     billion-scale you need a real vector DB (FAISS/ScaNN). The hosted Tencent endpoint is what
     makes the "1 billion" claim true; the local pipeline does *not* scale on its own.

3. **Post-retrieval — cross-encoder rerank** (`predict.rerank_batch` + `utils.infer_batch`)
   - Optional, controlled by `--reranker <model_path>`.
   - For each query, take the *post-Pfam-filter* candidates beyond the top-1, concatenate
     `q + [SEP] + t`, feed to `AutoModelForSequenceClassification` with 4 labels (0=non-homolog
     up to 3=strong homolog), and re-sort by label rank.
   - The first hit and the Pfam-family hits are kept in front; only the tail of the list is
     reranked. See `utils.rerank_batch` for the exact slicing — preserve this invariant.

The DNA flow skips stage 1 because Pfam is protein-only; `predict.pipeline` short-circuits
to `res = indices` for `mode="n"`.

## Models

### Protein encoder
Pretrained `facebook/esm2_t33_650M_UR50D` from HuggingFace, used **as-is** (no fine-tuning in
this repo for inference). `encode.py:infer_seq` does
`mean(last_hidden_state, dim=0)` to get a sequence-level embedding, max length 512 tokens.

### DNA encoder
Custom **Caduceus** model (Mamba SSM-based, bidirectional, optional reverse-complement
parameter sharing) defined in `pipeline/models/`. Fine-tuned on NCBI Taxonomy as a
**phylum-level classification** task (34 labels). Loads from local `model_path` with
`mamba.bin` state dict; max length 131072 tokens. The classification head
(`model.score`) is loaded onto GPU separately because of how `CaduceusForSequenceClassification`
is wired in `encode.py:load_model`. Inference uses `model.inference(...)` returning
`(pooled_hidden_states, pred_label)` — only the pooled embedding is used downstream.

Both encoders **require CUDA** (`model.cuda()` is hardcoded); CPU inference needs code edits.

### Cross-encoder reranker
Trained from `erast_training/Protein/training/score_model_trainer.py` on **SCOPe40withScore**
(a SCOPe40-derived pairwise dataset with similarity scores mapped to 4 classes). The
checkpoint is on Zenodo (https://zenodo.org/records/16879060), not in the repo.

## Common Commands

There is no `setup.py`, no test harness, no linter, no CI. Everything runs as direct
`python <script>.py` invocations from `pipeline/`.

### Environment
```bash
pip install numpy torch transformers tqdm datasets
# plus mamba-ssm (with CUDA toolkit matching torch) for DNA mode
# plus HMMER 3.x on PATH for protein mode
```

### Protein homology search (full pipeline)
```bash
export PFAMDB=/path/to/pfamdb              # contains Pfam-A.hmm + hmmpress outputs
export MODEL_PATH=/path/to/esm2_t33_650M_UR50D

cd pipeline
python pfam_scan.py -out example/pfam_q.json -outfmt json example/q.fa "$PFAMDB"
python pfam_scan.py -out example/pfam_t.json -outfmt json example/t.fa "$PFAMDB"
python encode.py   --res_path example/q_emb.npy --model_path "$MODEL_PATH" --fa_path example/q.fa
python encode.py   --res_path example/t_emb.npy --model_path "$MODEL_PATH" --fa_path example/t.fa
python predict.py  --reranker /path/to/EHSM_checkpoint   # reranker is optional
```

### DNA homology search
```bash
export MODEL_PATH=/path/to/caduceus_phylum_finetuned
cd pipeline
python encode.py  --res_path example/q_emb.npy --model_path "$MODEL_PATH" --fa_path example/q.fa --mode n
python encode.py  --res_path example/t_emb.npy --model_path "$MODEL_PATH" --fa_path example/t.fa --mode n
python predict.py --mode n                  # no Pfam, no rerank by default
```

Output is JSONL at `example/out.jsonl`: one line per query, `{"query": qid, "res": [tid, ...]}`
sorted by descending homology confidence. See `example/out.jsonl` for the expected shape.

## Relevance to iPHoP improvement

The user maintains `../iphop/` (a github mirror of bitbucket.org/srouxjgi/iphop) and intends to
use ERAST methods to upgrade it. Keep these mapping points in mind when proposing changes —
ERAST's design is essentially a drop-in replacement for several iPHoP stages:

| iPHoP component (from iphop/CLAUDE.md) | Underlying method | ERAST replacement |
| --- | --- | --- |
| `blast_genomes.py` (blastn vs host genomes) | BLASTn alignment | DNA Caduceus embedding + vector retrieval (stage 2) |
| `wish.py` (k-mer Markov models) | host-specific k-mer LL | Same — DNA embedding similarity ≈ k-mer composition signal but learned |
| `vhm.py` (s2* DNA composition) | tetranucleotide z-score | DNA embedding similarity |
| `php.py` (PHP k-mer profiles) | sliding-window k-mer | DNA embedding similarity |
| `rafah.py` (Perl + HMMER protein) | HMM-based virus protein classifier | ESM2 protein embedding + Pfam pre-filter + cross-encoder rerank |
| `aai_to_ref.py` (AAI to RaFAH ref proteins) | average amino-acid identity | Direct ESM2 embedding similarity, *much* faster than all-vs-all blastp |
| `blast_crispr.py` (blastn vs CRISPR spacers) | short-read alignment | Likely **keep as-is** — spacers are 20-50 nt, below ERAST's effective resolution; embeddings of fragments this short are noisy |
| `runmodels.py` + `runaggregatormodel.py` (Conv/Dense + RF ensemble) | per-tool classifier + final RF | Reranker-style cross-encoder could subsume the per-tool classifier stage |

**Key reusable design patterns for iPHoP:**
1. **Pre-retrieval filter as recall booster, not precision filter** — Pfam clan/family
   intersection in `utils.filter` is OR-style: candidates that share *any* clan are kept and
   merely promoted. iPHoP currently treats each tool as an independent signal that must pass
   its own threshold; ERAST's model says "use cheap signals to rank, not to gate."
2. **Cross-encoder reranker over top-K only** — `predict.pipeline` only reranks the post-Pfam
   tail, not the whole candidate set. For iPHoP, this maps to running a heavy
   genome-pair-classifier only on candidates that already passed the cheap embedding-similarity
   stage — much faster than running every tool on every pair.
3. **Decoupled encoder / retrieval / rerank** — each stage has its own `.npy` or `.json`
   artifact, so swapping the encoder doesn't touch retrieval, and adding a reranker doesn't
   touch encoding. iPHoP's `Wdir/` step-idempotency convention already supports this; the
   ERAST flow can plug in cleanly as additional `Wdir/erast_*.parsed.csv` files consumed by
   `dataprep.py`.

When proposing ERAST→iPHoP integrations, do **not** silently rewrite iPHoP's `master_predict.py`
flow — iPHoP's classifier ensemble is trained against specific per-tool score distributions
(`Empirical_FDRs.pkl`), and replacing a tool's score column without retraining the aggregator
will produce calibrated-looking nonsense. The safe integration path is to add ERAST scores as
**new** columns and either retrain `Model_Final_RF-24` or build a parallel ERAST-only
aggregator.

## Things to know before editing

- **CUDA-only**: `encode.py:load_model` calls `model.cuda()` unconditionally. The DNA path also
  needs `mamba-ssm` compiled against the CUDA in `torch`. There is no CPU fallback.
- **`get_embs` signature drift**: `encode.py` defines `get_embs(model, tokenizer, seqs)` (3
  args, hardcoded protein path) but `__main__` calls it with `args.mode` (4 args). Either the
  signature or the caller is wrong — verify before relying on the DNA path in `encode.py`.
- **`predict.py` is missing `import torch`** at the top; the `@torch.no_grad()` decorator on
  `infer` will fail at import time. Same file imports `torch` only inside `if mode=="p"` via
  `transformers`. If you exercise the reranker path, add `import torch`.
- **`utils.py` also imports `torch` lazily**: `@torch.no_grad()` on `infer`/`infer_batch`
  requires `torch` to be available. Verify before reusing `utils.py` outside `predict.py`'s
  import chain.
- **`encode.py` reads `mamba.bin` directly** rather than using `from_pretrained` — DNA model
  checkpoints must be saved as a raw `state_dict` named exactly `mamba.bin` in `model_path/`,
  with a `module.` prefix in keys (DataParallel-saved). The loader strips `module.` via
  `OrderedDict` comprehension.
- **No batching in `get_embs`**: it loops sequence-by-sequence (`tqdm` per seq). For large
  inputs, batch this. The reranker (`utils.infer_batch`) *is* batched (DataLoader,
  `num_workers=4`).
- **Pfam JSON shape mismatch**: `pfam_scan.py` writes `dict[seq_id, list[Domain._asdict()]]`
  with key `hmm_acc` like `"PF00004.32"`. `utils.get_pfam_res` strips the version (`.split(".")[0]`).
  Preserve this when introducing new Pfam-aware code.
- **`example/` includes a working out.jsonl** — use it as a regression reference when
  touching `predict.pipeline`. There is no formal test suite.
- **The hosted billion-scale DB is not reproducible from this repo** — the training code is
  here but the production index, the SCOPe40withScore mapping, and the EHSM reranker
  checkpoint are external artifacts (Zenodo / huggingface / Tencent endpoint).
- **No formatter / linter**; match surrounding style (4-space indent, snake_case, mixed
  Chinese inline comments). The existing code has rough patches (typo `q_emb.npy` reused for
  both query and target in the readme quick-start, etc.) — fix them in passing only when
  touching the same lines.

## Knowledge base — KnowledgeFusion Line G

ERAST is a method-source for the iPHoP-v2 capstone in Jinlong's KnowledgeFusion learning
track. The retrieval architecture documented in `pipeline/predict.py` underlies a cluster
of concept notes; consult them for the methodology background that complements this
codebase's "how to run it" focus.

### Entry points

- `~/KnowledgeFusion/lines/line-G-phage-host-prediction/` — full Line G track
- `~/KnowledgeFusion/concepts/deep-learning/approximate-nearest-neighbor-search-overview.md` — ANN MOC, embeds 192K-scale PoC numbers and explicitly flags `pipeline/predict.py`'s dense matmul as toy-only

### ERAST-relevant atomic notes (in `~/KnowledgeFusion/concepts/deep-learning/`)

- `approximate-nearest-neighbor-search-overview.md` — three-stage retrieval framework matches ERAST's pre-/retrieval/post-retrieval architecture
- `hnsw-navigable-small-world.md` — likely ERAST's production index ("advanced indexing" in the Nat Biotech paper is unspecified; HNSW is the most probable choice)
- `faiss-architecture.md` — Meta toolbox; ERAST's billion-scale claim implies FAISS-GPU or ScaNN at the storage layer
- `scann-anisotropic-quantization.md` — possibly more apt for DNA-LM embedding (Caduceus output is anisotropic due to codon bias / low-complexity regions)
- `product-quantization-codebook-design.md` — required for the 1B-scale memory compression ERAST's hosted DB must use
- `ivf-inverted-file-index.md` — IVF prefilter, complements HNSW for memory-constrained scale
- `ann-benchmarks-evaluation.md` — recall-vs-latency Pareto evaluation protocol, the right way to back up ERAST's "50× faster than Foldseek" claim

### How this fits the iPHoP integration story

- ERAST's three-stage architecture (Pfam pre-filter → embedding retrieval → cross-encoder rerank) is the **template** for iPHoP-v2's prefilter-augmented version
- The DNA Caduceus path (`pipeline/encode.py` `--mode n`) is the entry point for replacing iPHoP's `blast_genomes` / WIsH / VHM / PHP with a single DNA-LM retrieval (Line G overview §4, Phase 3)
- See `~/KnowledgeFusion/concepts/deep-learning/blast-acceleration-for-host-prediction.md` for the critical assessment of "ERAST drop-in for iPHoP" — currently **unverified** (the premise that BLAST is the iPHoP bottleneck is unprofile)
- Cross-encoder reranker (`erast_training/Protein/training/score_model_trainer.py`) maps to the "Level-2 per-tool NN" of iPHoP — see `~/KnowledgeFusion/concepts/deep-learning/iphop-stacked-ensemble.md` §2 for the calibration constraints that prevent silent drop-in replacement
