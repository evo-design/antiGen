# antiGen-data: training and test corpora from a phylogeny

`antigen` turns a Nextstrain phylogeny plus a queue of newer aligned sequences into the
examples antiGen trains and is evaluated on. It:

1. reads a **Nextstrain v2 dataset JSON** (the mutation-annotated tree) and its
   **root-sequence sidecar**;
2. computes parsimony-consistent **allele sets** at every (node, site) (Hartigan);
3. **places** newer sequences on the tree by parsimony (date-ordered, deterministic for a
   given `--seed`, multithreaded);
4. writes the **examples file**: one record per internal node, holding its sequence and the
   mutations to its children (the training target). Each record also lists **which
   train/test cutoffs it falls after**, so one test tree serves every cutoff.

It is C++17 with OpenMP and needs no GPU.

```bash
cd antiGen-data && make          # builds ./antigen
./antigen                        # usage: commands and every option
```

## Commands

| command | does |
|---|---|
| `tree` | read the tree and report it |
| `sets` | + allele sets; `--out-examples` writes examples from the tree alone |
| `prepare` | select the sequences eligible for placement (date cutoff, coverage, molecular-clock filter) from an aligned FASTA + metadata |
| `place` | append `prepare`'s sequences to the tree; write the tree, examples, count matrices |

The options that matter most:

* `--tree`, `--root-seq`: the dataset JSON and its sidecar (`{"S": "MFVF…*"}`; each gene's
  terminal stop is dropped). `--gene` picks the CDS (default `S`; `HA1,HA2` for flu).
* `prepare --fasta <aligned.fasta> --metadata <strain⇥date tsv> --date-cutoff YYYY-MM-DD`:
  keeps sequences collected before the cutoff (`none` keeps all). `--no-clock` and
  `--min-covered` relax the filters.
* `place --prepared <prepare's output> --out-examples <file>`;
  `--post-cutoff d1,d2,…` labels each record with the cutoffs every sequence below it is
  at or after (the test tree); with one cutoff, `--post-cutoff-edges` writes the test set by
  edge instead, each record listing only its child edges whose sequences below all date after
  it; `--variant BA.2` flags a clade root; `--out-counts` and
  `--out-variant-counts` write (site × 20) residue count matrices; `--out-genotypes` and
  `--out-tips` write the genotype tree and each sequence's genotype (below).
* `--alphabet 20|22|nuc`, `--threads`, `--seed`.

## Output: the examples file

```
EXAMPLE_ID: 5
PARENT_EXAMPLE_ID: 4
MUTATION_FROM_PARENT:
Q,21,R                      # from-residue, 0-based position, to-residue
POST_CUTOFF:
2020-08-15,True             # one line per cutoff this record is after (none in a train corpus)
IS_DESCENDED_FROM_VARIANT:
IS_VARIANT_ROOT:
MTEYKLVVVGAGGVGKSTLTVRLIQ   # the record's sequence
MUTATIONS_TO_CHILDREN:
4,N                         # 0-based position, to-residue; one line per child edge
5,F
```

(This is a record of the toy example's test tree below.) antiGen reads it with `antiGen.load.load_examples`.

## Output: the genotype tree and its sequences

`--out-genotypes <p>` and `--out-tips <p>` (for `sets` and `place`, alongside
`--out-examples`) write the mutation tree the examples come from, the *childless*
genotypes included, and which genotype every sequence belongs to. They are written
from the same resolve/collapse/split pass, so a genotype that has children has
`genotype_id == EXAMPLE_ID`. Childless genotypes are numbered after them, and a parent's
id is always below its child's. Under several `--examples-seed`s each seed gets its own
pair, `<p>.seed<n>`.

```
#genotype_id  parent_id  mutation  has_children  n_tips  n_backbone  first_tip  last_tip  subtree_first  backbone_date
5             4          Q,21,R    1             1       1           2020.66803 2020.66803 2020.66803     2020.67000
```

* `mutation` is from-residue, 0-based position, to-residue, as in the examples file.
* `n_tips` counts placed sequences (attached or matched). `n_backbone` counts the input
  tree's own tips.
* `first_tip`, `last_tip` and `subtree_first` cover placed sequences only. They are
  decimal years, `NA` if there are none.
* `backbone_date` is the earliest Nextstrain `num_date` among the tree nodes collapsed
  into the genotype. That is an inference, not an observation, and `NA` for a split
  intermediate.

The tips file has one row per sequence: `strain`, ISO `date` (`NA` for a backbone tip),
`date_decimal`, `genotype_id`, and `how`. `how` is `attached` (placed as a leaf),
`matched` (counted against an existing node) or `backbone` (an input-tree tip). A
strain can appear both as a backbone tip and as a placed sequence. The genotype
frequency model reads these with `antiGen.frequency.data.load` and uses placed
sequences only (NOTES s202).

**Train and test come from two separate runs.** For a cutoff D:

* the **train corpus** is an *earlier* tree (the last build before D) plus only the
  sequences collected before D (`prepare --date-cutoff D`, `place` without
  `--post-cutoff`). Its records list no cutoffs: every one is training data.
* the **test tree** is a *later* tree plus the sequences collected up to a later date,
  placed with `--post-cutoff` listing the cutoffs. The test set at D is its records that
  list D. A test tree's other records are **not training data at any cutoff**: the later
  tree and the sequences below them carry information from after D. `antiGen-train` refuses any file that holds a post-cutoff record.

Reading a test tree needs the split named: `--split-date D` on `antiGen-eval`,
`antiGen-validate-examples` and the list evals. Every model, statistical baselines
included, is fitted on the train corpus alone.

## Toy example (seconds, CPU)

`example/` holds a 25-residue toy phylogeny as two Nextstrain builds, `tree.json` (dated
2020-06-01) and `tree_late.json` (2020-11-15, the same tree plus a clade sampled in
August and September), their sidecar, seven newer sequences and their dates. Three are
dated before the 2020-08-15 cutoff and four after it.

```bash
# train corpus: the earlier tree + the sequences before 2020-08-15
./antigen prepare --tree example/tree.json --root-seq example/root-sequence.json \
    --fasta example/seqs.fasta --metadata example/metadata.tsv \
    --date-cutoff 2020-08-15 --no-clock --out train_prepared.tsv
./antigen place --tree example/tree.json --root-seq example/root-sequence.json \
    --prepared train_prepared.tsv --out train_tree.tsv --out-examples train_examples.txt

# test tree: the later tree + the sequences before 2020-11-15, labelled against 2020-08-15
./antigen prepare --tree example/tree_late.json --root-seq example/root-sequence.json \
    --fasta example/seqs.fasta --metadata example/metadata.tsv \
    --date-cutoff 2020-11-15 --no-clock --out test_prepared.tsv
./antigen place --tree example/tree_late.json --root-seq example/root-sequence.json \
    --prepared test_prepared.tsv --post-cutoff 2020-08-15 --out test_tree.tsv \
    --out-examples test_examples.txt
#   2020-08-15: 2 records at or after it, 5 before it

antiGen-validate-examples train_examples.txt --alphabet ACDEFGHIKLMNPQRSTVWY
antiGen-validate-examples test_examples.txt --split-date 2020-08-15 --alphabet ACDEFGHIKLMNPQRSTVWY
```

## The paper's SARS-CoV-2 corpora

Inputs: the Nextstrain trees and sidecars under `data/` (fetch with `fetch_trees.py` and
`fetch_snapshots.py`; every file's source, date and integrity checks are in
[`PROVENANCE.md`](PROVENANCE.md)), and the open (GenBank) spike alignment and metadata
(`$HOME/sc2-open-data/spike.fasta`, `metadata.tsv`; override with `ANTIGEN_FASTA` /
`ANTIGEN_META`).

| corpus (under `output/`) | built by | what |
|---|---|---|
| `sc2-<D>/train/` | `sbatch --array=… slurm/run_series.sbatch` | the train corpus of each quarterly cutoff D in `slurm/cutoffs.tsv` (2020-04-01 … 2026-01-01): the build just before D, plus every sequence collected before D |
| `sc2-test/` | `sbatch slurm/run_all.sbatch` | **the** test tree: every sequence on the 2026-03-15 all-time build, each record labelled against every cutoff. Also `counts_ba2/counts_<D>.tsv`, the BA.2-clade residue counts dated ≥ D |
| `sc2-2021/train/`, `sc2-2021/test/` | `slurm/run_2021.sbatch`, `slurm/place_full.sbatch` | the 2021-01-01 arm on the 2020-12-29 `/ncov/global` build |
| `sc2-2023-01-01/train/msa_*.fasta` | `slurm/msa_2023-01-01.sbatch` | the 2023-01-01 alignment the EVE / Tranception models train on |

`slurm/run_arms*.sbatch` (with `arms*.tsv`) build the H3N2, RSV-A and DENV2 corpora the
same way. `check_examples.py` and `check_variant_counts.py` audit a corpus;
`seed_study.py` rebuilds one under other seeds; `bench/` is the placement benchmark
behind `antiGen-figures/figs/supp_usher_benchmark.png`.

