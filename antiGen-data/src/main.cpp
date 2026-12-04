// antiGen-data-revised: annotate the Nextstrain tree with parsimony-consistent
// allele sets over one gene, or a concatenation of several, place new sequences
// on it, then resolve and collapse the result into a mutation tree of training
// examples. Nothing is collapsed and no node is committed to a genotype until
// that last step.
#include "alphabet.hpp"
#include "examples.hpp"
#include "hartigan.hpp"
#include "tree.hpp"
#include "placement.hpp"
#include "sequences.hpp"

#include <sys/stat.h>

#include <cerrno>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

const char* kUsage =
    "usage: antigen <command> --tree <dataset.json> --root-seq <root-sequence.json> [options]\n"
    "\n"
    "commands:\n"
    "  tree       read the Nextstrain tree and report it, uncollapsed\n"
    "  sets       the above, plus Hartigan allele sets at every (node, site)\n"
    "  prepare    select the open-data sequences eligible for placement\n"
    "  place      append prepared sequences to the tree by parsimony placement\n"
    "\n"
    "options:\n"
    "  --tree <path>      Nextstrain v2 dataset JSON (tree, sets, place)\n"
    "  --root-seq <path>  root-sequence sidecar JSON (required)\n"
    "  --out <path>       TSV out: the tree, the allele sets, or the prepared\n"
    "                     sequences\n"
    "  --out-tree <path>  for 'sets' and 'place', also write the tree here\n"
    "  --out-examples <p> for 'sets' and 'place', also write the examples file:\n"
    "                     one allele drawn per (node, site), one mutation per edge,\n"
    "                     positions 0-based\n"
    "  --gene <names>     the CDS to read, or a comma-separated list of them,\n"
    "                     concatenated in the order given: the sidecar's entries,\n"
    "                     the tree's branch mutations and --fasta all follow it.\n"
    "                     Default 'S'. The seasonal-flu build has no 'HA' key, so\n"
    "                     its headline gene is '--gene HA1,HA2'\n"
    "  --fasta <paths>    for 'prepare': the aligned FASTA, one per --gene, in the\n"
    "                     same order. Several are joined by strain name, not by\n"
    "                     position: the per-CDS translations are neither in the\n"
    "                     same order nor over quite the same strains\n"
    "  --metadata <path>  for 'prepare': strain/date TSV alongside it\n"
    "  --prepared <path>  for 'place': what 'prepare' wrote\n"
    "  --seed <n>         the within-day shuffle and tie-breaking for 'place', and\n"
    "                     the allele draw and mutation order for --out-examples\n"
    "  --examples-seed <n[,n...]> for --out-examples: seed the allele draw and the\n"
    "                     mutation order separately from --seed. With several, the\n"
    "                     same tree is written once per seed, to <path>.seed<n>\n"
    "  --tie-seed <n>     for 'place': seed the placement tie-break separately from\n"
    "                     the queue shuffle, to isolate the two sources of variation\n"
    "  --limit <n>        for 'place': stop after n sequences\n"
    "  --threads <n>      for 'place': cores to run the placement scan on, which\n"
    "                     is ~85% of the work. The tree written does not depend\n"
    "                     on the count: results are merged in tree order, not in\n"
    "                     completion order (default 1)\n"
    "  --date-cutoff <d>  for 'prepare': keep collection dates before YYYY-MM-DD,\n"
    "                     or 'none' to keep every dated sequence (default 2021-01-01)\n"
    "  --date-impute <m>  for 'prepare': 'month' takes a YYYY-MM collection date as\n"
    "                     the 15th of that month; 'none' (the default) drops it. A\n"
    "                     year on its own is dropped either way -- the cutoff and\n"
    "                     the clock both work at the resolution of a month, so an\n"
    "                     imputed day cannot move a record across either\n"
    "  --no-clock         for 'prepare': drop the clock filter entirely\n"
    "  --min-covered <f>  for 'prepare': the fraction of sites a sequence must have\n"
    "                     data at to be kept, 0..1 (default 0.9). 0 keeps everything\n"
    "  --keep-order       for 'prepare' and 'place': keep the FASTA's order instead\n"
    "                     of sorting by date and shuffling within a day. Give it to\n"
    "                     both, to place in exactly the order another tool does\n"
    "  --progress-every <n> for 'place': print a progress line, with the running\n"
    "                     parsimony score, every n placements (default 10000)\n"
    "  --clock-tol <n>    for 'prepare': how many months the collection date may be\n"
    "                     off by before the divergence counts against it (default 3)\n"
    "  --clock-slack <n>  for 'prepare': substitutions of slack on the envelope's\n"
    "                     upper edge (default 3)\n"
    "  --out-clock <p>    for 'prepare': the calibrated envelope, month by month\n"
    "  --variant <name>   for 'sets' and 'place': the clade whose root to flag in the\n"
    "                     examples, e.g. 'BA.2'. Matched as the whole clade label or\n"
    "                     as '(name)' inside it; it must begin at exactly one node\n"
    "  --post-cutoff <d>  for 'sets' and 'place': a date, or a comma-separated list\n"
    "                     of them, the examples' POST_CUTOFF flags are taken\n"
    "                     against; repeatable. A record lists each one every\n"
    "                     observed date below it is at or after, as '<d>,True'.\n"
    "                     Default: none at all, and the field is written empty --\n"
    "                     which is what a train tree wants, since it stops before\n"
    "                     its own cutoff. Give the whole series here on the test\n"
    "                     tree, which holds every sequence and so can answer for\n"
    "                     every cutoff at once\n"
    "  --post-cutoff-edges with one --post-cutoff D: write the test set by edge\n"
    "                     instead. Each record is a stand-alone query listing only\n"
    "                     the child edges every observed date below which is at or\n"
    "                     after D, so the step from a pre-D genotype into a new\n"
    "                     clade is a target too\n"
    "  --out-counts <p>   for 'prepare' and 'place': a (site x 20) count matrix over\n"
    "                     the sequences that got through the filters, one increment\n"
    "                     per standard residue. Missing data counts for nothing\n"
    "  --out-variant-counts <dir>\n"
    "                     for 'place': one (site x 20) count matrix per --post-cutoff\n"
    "                     date, written into <dir> as 'counts_<date>.tsv'. The matrix\n"
    "                     for date D counts every placed sequence whose collection\n"
    "                     date is at or after D and whose placement sits at or below\n"
    "                     the --variant root -- the test-side residue distribution of\n"
    "                     the variant over exactly the window the train arm at D does\n"
    "                     not see. Needs --variant and --post-cutoff\n"
    "  --out-msa <path>   for 'prepare' and 'place': those same sequences as a FASTA,\n"
    "                     gaps and stops included -- the alignment the matrix counts\n"
    "  --out-genotypes <p> for 'sets' and 'place', with --out-examples: the genotype\n"
    "                     tree, every node of the mutation tree including the\n"
    "                     childless ones the examples leave out. A genotype with\n"
    "                     children has id == its EXAMPLE_ID. Columns: id, parent,\n"
    "                     mutation (from,pos,to; 0-based), has_children, n_tips\n"
    "                     (placed sequences), n_backbone (input-tree tips),\n"
    "                     first/last_tip, subtree_first (placed only), backbone_date\n"
    "  --out-tips <p>     for 'sets' and 'place', with --out-examples: one row per\n"
    "                     sequence -- strain, date, decimal date, genotype id, and\n"
    "                     how it got there (attached, matched, backbone)\n"
    "  --out-matches <p>  for 'place': TSV of the sequences that matched a node's\n"
    "                     allele sets exactly and were counted there, not attached\n"
    "  --attach-matches   for 'place': attach those as leaves anyway, as the rule\n"
    "                     before 2026-10-22 did. Slower, and a much larger tree\n"
    "  --verify           for 'place': recompute the sets from scratch after every\n"
    "                     placement and compare (small --limit only)\n"
    "  --verify-final     for 'place': the same, once, after the last placement\n"
    "  --alphabet <n>     20 (default), 22 or nuc. At 20, '-', '*' and X are all\n"
    "                     missing data. At 22, '-' and '*' are states of their own and\n"
    "                     only X is missing. nuc is A, C, G, T, with N, '-' and every\n"
    "                     IUPAC partial code missing; use it with --gene nuc. The same\n"
    "                     value must be given to every command in one arm; 'place'\n"
    "                     refuses a queue prepared under another\n"
    "  --max-gap-run <n>  for 'prepare' with --alphabet 22: the longest run of '-'\n"
    "                     still read as a deletion, default 10. A run touching either\n"
    "                     end of a gene, or longer than this, is missing coverage and\n"
    "                     is rewritten to X before the coverage test sees it\n"
    "\n"
    "Each gene's terminal stop codon is dropped -- that is where S's 1,274 sidecar\n"
    "characters become 1,273 sites. Gaps, stop codons and X are missing data unless\n"
    "--alphabet 22 says otherwise.\n"
    "Observations are the input tree's leaves and the placed sequences; the root is\n"
    "pinned to the sidecar; every other node is free. The mutation tree exists only\n"
    "in the examples file.\n";

struct Options {
    std::string command;
    std::string tree;
    std::string rootSeq;
    std::string out;
    std::string outTree;
    std::string outExamples;
    std::vector<std::string> genes{"S"};
    std::vector<std::string> fasta;
    std::string metadata;
    std::string prepared;
    std::string outMatches;
    std::string outGenotypes;  // for 'sets'/'place', with --out-examples
    std::string outTips;       // for 'sets'/'place', with --out-examples
    std::string outCounts;
    std::string outVariantCounts;  // for 'place': a directory, one matrix per cutoff
    std::string outMsa;
    bool        attachMatches = false;
    long long   dateCutoff    = 20210101;  // for 'prepare'; 0 means keep every date
    int         dateImputeDay = 0;         // for 'prepare'; 0 drops year-month dates
    bool        noClock       = false;     // for 'prepare'
    double      minCovered    = -1.0;      // for 'prepare'; < 0 means the default
    bool        keepOrder     = false;     // for 'prepare' and 'place'
    long long   progressEvery = 10000;     // for 'place'
    long long   clockTol      = -1;        // for 'prepare'; < 0 means the default
    long long   clockSlack    = -1;        // for 'prepare'; < 0 means the default
    std::string outClock;                  // for 'prepare': dump the calibration
    std::string variant;                   // for 'sets'/'place': the clade to flag
    std::vector<std::string> postCutoffs;  // for 'sets'/'place': the POST_CUTOFF dates;
                                           // empty means the field is written empty
    bool        postCutoffEdges = false;   // for 'sets'/'place': test targets by child edge
    int         alphabet  = 20;   // 20, 22, or 4 for nuc; 22 makes '-' and '*' states
    int         maxGapRun = -1;   // for 'prepare' with --alphabet 22; < 0 means
                                  // the default, kDefaultMaxGapRun
    uint64_t    seed   = 0;
    long long   tieSeed = -1;  // < 0 means "follow --seed"
    // For --out-examples: the seed(s) of the allele draw and the mutation order.
    // Empty means "follow --seed". More than one writes one file per seed.
    std::vector<uint64_t> examplesSeeds;
    long long   limit  = -1;
    long long   threads = 1;   // for 'place': cores on the scan
    bool        verify = false;
    bool        verifyFinal = false;  // for 'place': one full recompute at the end
};

// The coordinate frame every other line of output is in: which CDSs were read,
// in which order, and where each one starts in the concatenation. One gene is
// the usual case and prints as one line; HA1+HA2 prints where the seam is,
// because every site number downstream is on the far side of it.
void reportGenes(const GeneLayout& layout) {
    std::printf("gene         : %s -- %zu %s in the sidecar, %d sites kept\n",
                layout.label().c_str(), layout.raw, numStates() == 4 ? "nt" : "aa",
                layout.nSites());
    if (layout.name.size() > 1) {
        for (size_t i = 0; i < layout.name.size(); ++i) {
            std::printf("               %-8s %d sites at %d..%d\n", layout.name[i].c_str(),
                        layout.length[i], layout.offset[i] + 1,
                        layout.offset[i] + layout.length[i]);
        }
    }
}

// The variant root, resolved once from the input tree and reported. Throws out
// of findCladeRoot if the clade is absent or begins at more than one node, which
// is a stop rather than a choice: a clade with two entry points is not a variant
// root and nothing downstream could read it as one.
ExampleOptions exampleOptions(const Options& opt, const std::vector<RawNode>& raw) {
    ExampleOptions eo;
    eo.seed   = opt.seed;
    eo.byEdge = opt.postCutoffEdges;
    for (const std::string& d : opt.postCutoffs) {
        const int32_t code = parseDateCode(d.c_str(), d.size());
        if (!code) throw std::runtime_error("--post-cutoff wants YYYY-MM-DD, got '" + d + "'");
        eo.cutoffs.push_back({d, decimalYearStart(code)});
    }
    // Ascending and deduplicated, which is what makes the flags a record carries
    // a prefix of this list rather than an arbitrary subset of it.
    std::sort(eo.cutoffs.begin(), eo.cutoffs.end(),
              [](const Cutoff& a, const Cutoff& b) { return a.when < b.when; });
    eo.cutoffs.erase(std::unique(eo.cutoffs.begin(), eo.cutoffs.end(),
                                 [](const Cutoff& a, const Cutoff& b) { return a.label == b.label; }),
                     eo.cutoffs.end());
    if (eo.cutoffs.empty()) {
        std::printf("post-cutoff  : none given -- POST_CUTOFF is written empty on every record\n");
    } else {
        std::printf("post-cutoff  : %zu cutoffs, %s (%.4f) .. %s (%.4f) -- each record lists\n"
                    "               the ones every observed date below it is at or after\n",
                    eo.cutoffs.size(), eo.cutoffs.front().label.c_str(), eo.cutoffs.front().when,
                    eo.cutoffs.back().label.c_str(), eo.cutoffs.back().when);
    }
    if (!opt.variant.empty()) {
        std::string      label;
        int              nMatched = 0;
        std::vector<int> entries;
        eo.variantRoot  = findCladeRoot(raw, opt.variant, &label, &nMatched, &entries);
        eo.variantLabel = label;
        std::printf("variant      : '%s' matches clade '%s' on %d nodes, which begin at\n"
                    "               exactly one of them: node %d (%s)\n",
                    opt.variant.c_str(), label.c_str(), nMatched, eo.variantRoot,
                    raw[eo.variantRoot].name.c_str());
    }
    return eo;
}

void reportExamples(const Tree& t, const AlleleSets& sets, const std::string& rootS,
                    const ExampleOptions& eo, const std::string& path) {
    const ExampleStats e = writeExamples(t, sets, rootS, eo, path);
    std::printf("examples     : %lld records, %lld mutations, one per edge\n", e.examples,
                e.mutations);
    std::printf("               %lld childless nodes left out, carrying nothing to predict\n",
                e.leafRecords);
    std::printf("               %lld resolved nodes (%lld edges collapsed to nothing),\n",
                e.resolvedNodes, e.collapsedEdges);
    std::printf("               %lld split from %lld multi-mutation edges (longest %d),\n",
                e.intermediates, e.splitEdges, e.maxEdgeMut);
    std::printf("               %lld (node, site) alleles drawn from more than one option\n",
                e.drawn);
    for (size_t k = 0; k < eo.cutoffs.size(); ++k) {
        std::printf("               %s: %lld records at or after it, %lld before it\n",
                    eo.cutoffs[k].label.c_str(), e.postCutoff[k],
                    e.examples - e.postCutoff[k]);
    }
    if (eo.variantRoot >= 0) {
        std::printf("               %lld inside the variant, %lld of them the variant root\n",
                    e.descended, e.variantRoots);
    }
    std::printf("wrote        : %s\n", path.c_str());
}

// --out-examples under --examples-seed: the writer only reads the tree and its
// sets, so one placement can be written under several draws. One seed, or none,
// writes the path as given; several write <path>.seed<n>, one per seed.
void writeExamplesPerSeed(const Tree& t, const AlleleSets& sets, const std::string& rootS,
                          const Options& opt, ExampleOptions eo) {
    auto withGeno = [&](const std::string& suffix) {
        eo.geno.genotypesPath = opt.outGenotypes.empty() ? "" : opt.outGenotypes + suffix;
        eo.geno.tipsPath      = opt.outTips.empty() ? "" : opt.outTips + suffix;
    };
    if (opt.examplesSeeds.size() <= 1) {
        if (!opt.examplesSeeds.empty()) eo.seed = opt.examplesSeeds[0];
        withGeno("");
        reportExamples(t, sets, rootS, eo, opt.outExamples);
        return;
    }
    for (uint64_t k : opt.examplesSeeds) {
        eo.seed = k;
        withGeno(".seed" + std::to_string(k));
        reportExamples(t, sets, rootS, eo, opt.outExamples + ".seed" + std::to_string(k));
    }
}

// The matrix is a summary of the queue, so what is worth printing is the two
// numbers that say the queue is the one it was meant to be: how many sequences
// went in, and how much of them was actually readable.
void reportCounts(const ResidueCounts& counts) {
    const double perSeq = counts.sequences ? static_cast<double>(counts.residues) /
                                                 static_cast<double>(counts.sequences)
                                           : 0.0;
    std::printf("counts       : %lld sequences, %lld residues in the alphabet (mean %.1f of\n"
                "               %d per sequence); %s count for nothing\n",
                counts.sequences, counts.residues, perSeq, counts.nSites,
                numStates() == 22  ? "X and nothing else"
                : numStates() == 4 ? "N, gaps and IUPAC partial codes"
                                   : "gaps, stops and X");
}


// mkdir -p, so that --out-variant-counts names a directory the run creates
// rather than one the caller has to have made first.
void ensureDir(const std::string& path) {
    for (size_t i = 1; i <= path.size(); ++i) {
        if (i != path.size() && path[i] != '/') continue;
        const std::string part = path.substr(0, i);
        if (::mkdir(part.c_str(), 0777) != 0 && errno != EEXIST) {
            throw std::runtime_error("cannot create directory " + part);
        }
    }
}

// Two matrices over the same sites, added cell by cell.
void addInto(ResidueCounts& dst, const ResidueCounts& src) {
    for (size_t i = 0; i < dst.n.size(); ++i) dst.n[i] += src.n[i];
    dst.sequences += src.sequences;
    dst.residues  += src.residues;
}

// --- the variant's count matrices, one per cutoff ---------------------------
//
// One (site x 20) matrix per --post-cutoff date D, over the placed sequences
// that are **inside the variant** -- their placement sits at or below the
// variant root -- and are dated **at or after D**. A train arm at D keeps the
// dates strictly before D, so M_D is the residue distribution of the variant
// over exactly the window that arm does not see: the test side's own summary,
// written beside the test examples it belongs to.
//
// Who is inside is settled incrementally rather than by walking to the root per
// placement. A node's answer is its parent's, except at the variant root, where
// it is True; placement only ever appends nodes, and an appended node's parent
// already has its answer, so one lookup per new node keeps the whole array
// current. Splicing a node into a branch cannot change any existing node's
// answer -- it lengthens the path to the root without altering what is on it --
// which is what makes a once-computed answer safe to keep.
//
// Which matrices a sequence belongs to is a **prefix** of the ascending cutoff
// list, by the same argument POST_CUTOFF rests on: raising D can only turn
// "at or after D" into "before D". So a sequence is added once, to the bucket
// B_m where m is how many cutoffs it is at or after, and M_k is the suffix sum
// over m > k, formed once at the end. That is one pass over a sequence's 1,273
// sites instead of up to 24 -- the difference between a rounding error and
// hours, over millions of sequences.
struct VariantCounts {
    std::vector<int32_t>       code;       // the cutoffs as YYYYMMDD, ascending
    std::vector<std::string>   label;      // and as they are written
    std::vector<ResidueCounts> bucket;     // size code.size() + 1; B_m is prefix m
    std::vector<char>          inVariant;  // per node: at or below the variant root
    long long                  counted = 0;  // sequences that fell inside the variant

    // The initial tree's answers, by one walk down from the variant root.
    void init(const Tree& t, int variantRoot, const std::vector<Cutoff>& cutoffs, int nSites) {
        for (const Cutoff& c : cutoffs) {
            const int32_t d = parseDateCode(c.label.c_str(), c.label.size());
            if (!d) throw std::runtime_error("cannot read cutoff date '" + c.label + "'");
            code.push_back(d);
            label.push_back(c.label);
        }
        bucket.resize(code.size() + 1);
        for (ResidueCounts& b : bucket) b.init(nSites);

        inVariant.assign(static_cast<size_t>(t.size()), 0);
        std::vector<int> stack{variantRoot};
        while (!stack.empty()) {
            const int v = stack.back();
            stack.pop_back();
            inVariant[static_cast<size_t>(v)] = 1;
            for (int c : t.children[v]) stack.push_back(c);
        }
    }

    // The nodes placement has just appended, in the order it appended them, so
    // a split node's own answer is in hand before the leaf below it asks for it.
    void grow(const Tree& t) {
        for (int n = static_cast<int>(inVariant.size()); n < t.size(); ++n) {
            inVariant.push_back(inVariant[static_cast<size_t>(t.parent[n])]);
        }
    }

    // `where` is the leaf the sequence became, or the node it matched exactly:
    // either way, the place on the tree the sequence was found to belong.
    void add(int where, int32_t dateCode, const char* seq) {
        if (where < 0 || !inVariant[static_cast<size_t>(where)]) return;
        const size_t m = static_cast<size_t>(
            std::upper_bound(code.begin(), code.end(), dateCode) - code.begin());
        bucket[m].add(seq);
        ++counted;
    }

    // B_m summed over m > k, walked down so each matrix is the one above it
    // plus one bucket. Reports and writes as it goes.
    void finish(const std::string& dir) const {
        ensureDir(dir);
        ResidueCounts run;
        run.init(bucket.front().nSites);
        std::printf("variant counts: %lld sequences inside the variant, bucketed by how many\n"
                    "               cutoffs they are at or after\n", counted);
        for (size_t k = code.size(); k-- > 0;) {
            // B_{k+1} is the bucket of the sequences at or after cutoff k and no
            // later cutoff, so adding it turns M_{k+1} into M_k.
            addInto(run, bucket[k + 1]);
            const std::string path = dir + "/counts_" + label[k] + ".tsv";
            writeResidueCounts(run, path);
            std::printf("               %s: %lld sequences, %lld residues\n", label[k].c_str(),
                        run.sequences, run.residues);
        }
        std::printf("wrote        : %s/counts_<date>.tsv, %zu of them\n", dir.c_str(),
                    code.size());
    }
};

double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// "a,b,c" -> {"a", "b", "c"}, empty fields dropped. --gene, --fasta and
// --post-cutoff all take a list, and a list is one `paste -sd,` away in the
// shell, so none of them makes the caller loop.
std::vector<std::string> splitCommas(const std::string& v) {
    std::vector<std::string> out;
    for (size_t b = 0; b <= v.size();) {
        const size_t e = std::min(v.find(',', b), v.size());
        if (e > b) out.push_back(v.substr(b, e - b));
        b = e + 1;
    }
    return out;
}

bool needValue(int argc, char** argv, int i, const char* flag, std::string& dst) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "error: %s needs a value\n", flag);
        return false;
    }
    dst = argv[i + 1];
    return true;
}

// The tree, as given. Input node ids are tree node ids; the only thing derived
// here is each leaf's sequence, from the mutation path down to it.
Tree loadTree(const Options& opt, const GeneLayout& layout, std::string& rootS,
              std::vector<RawNode>* rawOut) {
    const int            nSites = layout.nSites();
    std::vector<RawNode> raw    = parseNextstrainTree(opt.tree, layout);

    // The pin is the root node's own sequence, not the sidecar's: see pinnedRoot.
    std::vector<std::string> bad;
    rootS = pinnedRoot(raw, layout.seq, &bad);

    size_t rawTips = 0, rawEdgesWithMut = 0, rawMutCount = 0, maxDeg = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i].children.empty()) ++rawTips;
        maxDeg = std::max(maxDeg, raw[i].children.size());
        if (i > 0 && !raw[i].mut.empty()) ++rawEdgesWithMut;
        if (i > 0) rawMutCount += raw[i].mut.size();
    }
    reportGenes(layout);
    {
        size_t off = 0;
        for (int s = 0; s < nSites; ++s) if (rootS[s] != layout.seq[s]) ++off;
        if (off) {
            std::printf("root node    : %zu branch mutations put the tree's root %zu residues\n"
                        "               off the sidecar; the pin is the root node, not the\n"
                        "               sidecar -- see NOTES, pinnedRoot\n",
                        raw[0].mut.size(), off);
        }
    }
    std::printf("tree         : %zu nodes, %zu tips, %zu edges, largest multifurcation %zu\n",
                raw.size(), rawTips, raw.size() - 1, maxDeg);
    std::printf("               %zu edges carry gene mutations (%zu total); the other\n",
                rawEdgesWithMut, rawMutCount);
    std::printf("               %zu carry none and are kept -- nothing is collapsed here\n",
                raw.size() - 1 - rawEdgesWithMut);

    Tree t = buildTree(raw, rootS, nSites, &bad);

    size_t observed = 0, obsEntries = 0, missingObs = 0;
    for (int i = 0; i < t.size(); ++i) {
        if (t.observed(i)) ++observed;
        obsEntries += t.obs[i].size();
        for (const ObsAllele& o : t.obs[i]) if (isMissing(o.aa)) ++missingObs;
    }
    std::printf("observations : %zu nodes (%zu leaves plus the pinned root); %d free\n",
                observed, rawTips, t.size() - static_cast<int>(observed));
    std::printf("               %zu residues recorded against the root, %zu of them missing\n",
                obsEntries, missingObs);
    if (bad.empty()) {
        std::printf("               every branch's from-allele matches the path above it\n");
    } else {
        std::printf("               %zu from-allele mismatches, first few:\n", bad.size());
        for (size_t i = 0; i < bad.size() && i < 5; ++i)
            std::printf("                 %s\n", bad[i].c_str());
    }
    if (observed != rawTips + 1) throw std::runtime_error("tips were lost building the tree");
    if (rawOut) *rawOut = std::move(raw);
    return t;
}

int runTree(const Options& opt) {
    const GeneLayout layout = parseRootSequence(opt.rootSeq, opt.genes);
    const int        nSites = layout.nSites();

    std::string rootS;
    Tree t = loadTree(opt, layout, rootS, nullptr);

    std::unordered_set<std::string> distinct;
    std::string                     seq;
    for (int i = 0; i < t.size(); ++i) {
        if (!t.observed(i)) continue;
        seq.assign(rootS.begin(), rootS.begin() + nSites);
        for (const ObsAllele& o : t.obs[i]) seq[o.site - 1] = o.aa;
        distinct.insert(seq);
    }
    std::printf("sequences    : %zu distinct observed sequences\n", distinct.size());

    if (!opt.out.empty()) {
        writeTree(t, opt.out);
        std::printf("wrote        : %s\n", opt.out.c_str());
    }
    return 0;
}

int runSets(const Options& opt) {
    const GeneLayout layout = parseRootSequence(opt.rootSeq, opt.genes);
    const int        nSites = layout.nSites();

    std::vector<RawNode> raw;
    std::string          rootS;
    Tree t = loadTree(opt, layout, rootS, &raw);

    size_t nsMut = 0, missingMut = 0;
    for (size_t i = 1; i < raw.size(); ++i) {
        nsMut += raw[i].mut.size();
        for (const Mutation& m : raw[i].mut) {
            if (isMissing(m.from) || isMissing(m.to)) ++missingMut;
        }
    }

    AlleleSets sets = computeAlleleSets(t, rootS, nSites);

    size_t active = 0;
    for (int s = 0; s < nSites; ++s) if (sets.siteActive[s]) ++active;
    size_t deltas = 0, nodesWithDelta = 0;
    for (int i = 0; i < t.size(); ++i) {
        deltas += sets.delta[i].size();
        if (!sets.delta[i].empty()) ++nodesWithDelta;
    }

    std::printf("allele sets  : %zu of %d sites carry more than one allele (the rest are\n",
                active, nSites);
    std::printf("               a single fixed state everywhere, at zero storage cost)\n");
    std::printf("               parsimony score %lld changes, against %zu Nextstrain\n",
                sets.parsimonyScore, nsMut);
    std::printf("               mutations on the same tree (%zu of them touch missing data,\n",
                missingMut);
    std::printf("               which is free here)\n");
    std::printf("               %zu set-deltas over %zu of %d nodes, %zu bytes of payload\n",
                deltas, nodesWithDelta, t.size(), deltas * sizeof(SetDelta));
    size_t v12s = 0, nodesWithV12 = 0;
    for (int i = 0; i < t.size(); ++i) {
        v12s += sets.v12[i].size();
        if (!sets.v12[i].empty()) ++nodesWithV12;
    }
    std::printf("               %zu V1/V2 entries over %zu nodes, %zu bytes of payload\n",
                v12s, nodesWithV12, v12s * sizeof(V12Delta));

    // Materialise every node to check the sets and count the ambiguity. The
    // observations must be inside their own sets; Nextstrain's genotype at a free
    // node is an inference this tree does not honour, so how often it lands inside
    // the set is a statistic, not a check.
    const std::vector<std::string> nsGeno = nextstrainGenotypes(raw, rootS, nSites);
    size_t ambigPairs = 0, ambigNodes = 0, violations = 0, nsOutside = 0, nsOutsideNodes = 0;
    size_t hist[kMaxStates + 1] = {0};
    std::vector<std::string> examples;
    walkMaterialised(t, sets, [&](int node, const AaSet* cur) {
        size_t here = 0, outside = 0;
        for (int s = 0; s < nSites; ++s) {
            int n = setSize(cur[s]);
            ++hist[n];
            if (n > 1) {
                ++here;
                if (examples.size() < 6) {
                    examples.push_back("node " + std::to_string(node) + " site " +
                                       std::to_string(s + 1) + " = {" + setToString(cur[s]) +
                                       "}, Nextstrain says " + std::string(1, nsGeno[node][s]));
                }
            }
            if (t.observed(node)) {
                const char a = alleleAt(t, node, s + 1, rootS);
                if (!isMissing(a) && !(cur[s] & aaBit(a))) ++violations;
            }
            const char g = nsGeno[node][s];
            if (!isMissing(g) && !(cur[s] & aaBit(g))) ++outside;
        }
        ambigPairs += here;
        if (here) ++ambigNodes;
        nsOutside += outside;
        if (outside) ++nsOutsideNodes;
    });

    std::printf("ambiguity    : %zu of %lld (node, site) pairs admit more than one allele\n",
                ambigPairs, static_cast<long long>(t.size()) * nSites);
    std::printf("               spread over %zu of %d nodes\n", ambigNodes, t.size());
    std::printf("               set sizes:");
    for (int n = 1; n <= numStates(); ++n) if (hist[n]) std::printf("  %d:%zu", n, hist[n]);
    std::printf("\n");
    for (const std::string& e : examples) std::printf("                 %s\n", e.c_str());
    std::printf("check        : %zu observations outside their own allele set\n", violations);
    std::printf("               %zu (node, site) pairs where Nextstrain's own reconstruction\n",
                nsOutside);
    std::printf("               is outside the set, over %zu nodes -- a statistic: the interior\n",
                nsOutsideNodes);
    std::printf("               is free here, so that reconstruction is not binding\n");

    if (!opt.outExamples.empty()) {
        ExampleOptions eo = exampleOptions(opt, raw);
        eo.geno.nBackbone = t.size();  // 'sets' places nothing: every node is the input's
        writeExamplesPerSeed(t, sets, rootS, opt, eo);
    }

    if (!opt.outTree.empty()) {
        writeTree(t, opt.outTree);
        std::printf("wrote        : %s\n", opt.outTree.c_str());
    }
    if (!opt.out.empty()) {
        writeAlleleSets(t, sets, opt.out);
        std::printf("wrote        : %s\n", opt.out.c_str());
    }
    return 0;
}


int runPrepare(const Options& opt) {
    const GeneLayout layout = parseRootSequence(opt.rootSeq, opt.genes);
    reportGenes(layout);
    PrepareConfig cfg;
    cfg.fasta         = opt.fasta;
    cfg.geneLength    = layout.length;
    cfg.metadata      = opt.metadata;
    cfg.nSites        = layout.nSites();
    cfg.rootSeq       = layout.seq;
    cfg.cutoff        = static_cast<int32_t>(opt.dateCutoff);
    cfg.dateImputeDay = opt.dateImputeDay;
    cfg.gapsAreStates = opt.alphabet == 22;
    cfg.maxGapRun     = opt.maxGapRun < 0 ? kDefaultMaxGapRun : opt.maxGapRun;
    cfg.useClock      = !opt.noClock;
    cfg.keepOrder     = opt.keepOrder;
    if (opt.minCovered >= 0) cfg.minCoveredFrac = opt.minCovered;
    if (opt.clockTol   >= 0) cfg.clockTolMonths = opt.clockTol;
    if (opt.clockSlack >= 0) cfg.clockSlack     = opt.clockSlack;

    const auto    t0 = std::chrono::steady_clock::now();
    PrepareStats  st;
    ClockEnvelope env;
    PreparedSet   set = prepareSequences(cfg, &st, &env);

    if (cfg.cutoff) {
        std::printf("metadata     : %lld rows, %lld dated, %lld before %d\n", st.metadataRows,
                    st.dated, st.beforeCutoff, cfg.cutoff);
    } else {
        std::printf("metadata     : %lld rows, %lld dated, no date cutoff\n", st.metadataRows,
                    st.dated);
    }
    if (cfg.fasta.size() > 1) {
        std::printf("fasta        : %lld records over %zu files, joined by strain into %lld\n",
                    st.fastaRecords, cfg.fasta.size(), st.joined);
        std::printf("               dated sequences (%lld of them missing a gene, which is\n"
                    "               missing data), %lld in the date window\n",
                    st.partial, st.beforeCutoff);
    } else {
        std::printf("fasta        : %lld records, %lld of them dated, %lld in the date window\n",
                    st.fastaRecords, st.matched, st.beforeCutoff);
    }
    if (st.badLength) std::printf("               %lld of a length other than their gene's\n",
                                  st.badLength);
    if (cfg.gapsAreStates) {
        const GapCalls& g = st.gaps;
        std::printf("gaps         : %lld runs of '-' read as deletions (%lld sites, longest\n"
                    "               run allowed %d)\n",
                    g.keptRuns, g.keptSites, cfg.maxGapRun);
        std::printf("               %lld masked to X at a gene's end (%lld sites), %lld masked\n"
                    "               as too long to be one (%lld sites)\n",
                    g.terminalRuns, g.terminalSites, g.longRuns, g.longSites);
    }
    std::printf("filters      : %lld fail coverage (<%d of %d sites, %.0f%%)\n",
                st.failCoverage, cfg.minCovered(), cfg.nSites, 100.0 * cfg.minCoveredFrac);
    if (cfg.useClock) {
        std::printf("               %lld too diverged for their date, %lld too ancestral\n",
                    st.failClockHigh, st.failClockLow);
        std::printf("clock        : %d months of calibration, +-%d months of tolerance,\n"
                    "               %d substitutions of slack on the upper edge\n",
                    env.empty() ? 0 : static_cast<int>(env.hi.size()), cfg.clockTolMonths,
                    cfg.clockSlack);
    } else {
        std::printf("               the clock is off\n");
    }
    std::printf("attached     : %lld (%.2f%%)\n", st.kept,
                st.beforeCutoff
                    ? 100.0 * static_cast<double>(st.kept) / static_cast<double>(st.beforeCutoff)
                    : 0.0);
    if (!opt.outClock.empty() && !env.empty()) {
        writeClockEnvelope(env, opt.outClock);
        std::printf("wrote        : %s\n", opt.outClock.c_str());
    }
    if (st.kept) {
        std::printf("missing sites: mean %.2f, %lld of the kept are fully covered (%.1f%%)\n",
                    static_cast<double>(st.missingTotal) / static_cast<double>(st.kept),
                    st.fullyCovered,
                    100.0 * static_cast<double>(st.fullyCovered) / static_cast<double>(st.kept));
    }
    std::printf("read         : %.1f s\n", secondsSince(t0));

    if (!opt.outCounts.empty()) {
        // The kept set is already in memory, so this is a pass over it rather
        // than a second pass over the FASTA.
        ResidueCounts counts;
        counts.init(set.nSites);
        for (size_t i = 0; i < set.size(); ++i) counts.add(set.seq(i));
        reportCounts(counts);
        writeResidueCounts(counts, opt.outCounts);
        std::printf("wrote        : %s\n", opt.outCounts.c_str());
    }

    if (!opt.outMsa.empty()) {
        writeMsa(set, opt.outMsa);
        std::printf("msa          : %zu sequences x %d sites, as they arrived\n", set.size(),
                    set.nSites);
        std::printf("wrote        : %s\n", opt.outMsa.c_str());
    }

    if (!opt.out.empty()) {
        writePrepared(set, opt.out);
        std::printf("wrote        : %s\n", opt.out.c_str());
    }
    return 0;
}

// Everything known about one (node, site), from both the incremental state and
// the recompute, so a verification failure says what actually diverged.
void dumpSite(const Tree& t, const AlleleSets& a, const AlleleSets& b, int n, int site1,
              const std::string& rootS) {
    auto wOf = [&](const AlleleSets& st, int node) {
        AaSet w = st.rootSet[site1 - 1];
        std::vector<int> up;
        for (int x = node; x != -1; x = t.parent[x]) up.push_back(x);
        for (size_t i = up.size(); i-- > 0;) {
            for (const SetDelta& d : st.delta[up[i]]) if (d.site == site1) w = d.set;
        }
        return w;
    };
    auto v12Of = [&](const AlleleSets& st, int node) {
        for (const V12Delta& d : st.v12[node]) {
            if (d.site == site1) return std::string("{") + setToString(d.v1) + "}/{" +
                                        setToString(d.v2) + "}";
        }
        return std::string("{") + setToString(aaBit(alleleAt(t, node, site1, rootS))) +
               "}/{} (default)";
    };
    auto line = [&](int node) {
        std::printf("    node %7d  parent %7d  kids %2zu  %s %c  "
                    "W %-6s vs %-6s  V1/V2 %-28s vs %s\n",
                    node, t.parent[node], t.children[node].size(),
                    t.observed(node) ? "obs" : "free", alleleAt(t, node, site1, rootS),
                    setToString(wOf(a, node)).c_str(), setToString(wOf(b, node)).c_str(),
                    v12Of(a, node).c_str(), v12Of(b, node).c_str());
    };
    std::printf("  site %d, incremental vs recomputed:\n", site1);
    if (t.parent[n] >= 0) {
        if (t.parent[t.parent[n]] >= 0) line(t.parent[t.parent[n]]);
        line(t.parent[n]);
        for (int c : t.children[t.parent[n]]) if (c != n) line(c);
    }
    line(n);
    for (int c : t.children[n]) line(c);
}

// Every stored value, not just the W sets: v12 is what lets the next placement
// resume the upward pass, so a drift there is a real defect even when W agrees.
bool sameSets(const AlleleSets& a, const AlleleSets& b, std::string& why, int& badNode,
              int& badSite) {
    badNode = -1;
    badSite = -1;
    char buf[256];
    if (a.rootSet != b.rootSet) { why = "root sets differ"; return false; }
    if (a.parsimonyScore != b.parsimonyScore) {
        std::snprintf(buf, sizeof buf, "score %lld incremental vs %lld recomputed",
                      a.parsimonyScore, b.parsimonyScore);
        why = buf;
        return false;
    }
    if (a.delta.size() != b.delta.size()) { why = "node counts differ"; return false; }
    for (size_t i = 0; i < a.delta.size(); ++i) {
        if (a.delta[i].size() != b.delta[i].size()) {
            {
                const std::vector<SetDelta>& big =
                    a.delta[i].size() > b.delta[i].size() ? a.delta[i] : b.delta[i];
                const SetDelta& e = big[std::min(a.delta[i].size(), b.delta[i].size())];
                std::snprintf(buf, sizeof buf,
                              "node %zu: %zu deltas vs %zu; first extra at site %u = {%s} "
                              "(active %d/%d)",
                              i, a.delta[i].size(), b.delta[i].size(), e.site,
                              setToString(e.set).c_str(), (int)a.siteActive[e.site - 1],
                              (int)b.siteActive[e.site - 1]);
                badNode = static_cast<int>(i);
                badSite = e.site;
            }
            why = buf;
            return false;
        }
        for (size_t k = 0; k < a.delta[i].size(); ++k) {
            if (a.delta[i][k].site != b.delta[i][k].site ||
                a.delta[i][k].set != b.delta[i][k].set) {
                std::snprintf(buf, sizeof buf, "node %zu site %u: {%s} vs {%s}", i,
                              a.delta[i][k].site, setToString(a.delta[i][k].set).c_str(),
                              setToString(b.delta[i][k].set).c_str());
                badNode = static_cast<int>(i);
                badSite = a.delta[i][k].site;
                why = buf;
                return false;
            }
        }
    }
    for (size_t i = 0; i < a.v12.size(); ++i) {
        for (size_t k = 0; k < a.v12[i].size() && k < b.v12[i].size(); ++k) {
            if (a.v12[i][k].site != b.v12[i][k].site || a.v12[i][k].v1 != b.v12[i][k].v1 ||
                a.v12[i][k].v2 != b.v12[i][k].v2) {
                std::snprintf(buf, sizeof buf,
                              "node %zu site %u vs %u: V1={%s} V2={%s} vs V1={%s} V2={%s} (active %d/%d)",
                              i, a.v12[i][k].site, b.v12[i][k].site,
                              setToString(a.v12[i][k].v1).c_str(),
                              setToString(a.v12[i][k].v2).c_str(),
                              setToString(b.v12[i][k].v1).c_str(),
                              setToString(b.v12[i][k].v2).c_str(),
                              (int)a.siteActive[a.v12[i][k].site - 1],
                              (int)b.siteActive[b.v12[i][k].site - 1]);
                badNode = static_cast<int>(i);
                badSite = a.v12[i][k].site;
                why = buf;
                return false;
            }
        }
        if (a.v12[i].size() != b.v12[i].size()) {
            {
                const std::vector<V12Delta>& big =
                    a.v12[i].size() > b.v12[i].size() ? a.v12[i] : b.v12[i];
                const V12Delta& e = big[std::min(a.v12[i].size(), b.v12[i].size())];
                std::snprintf(buf, sizeof buf,
                              "node %zu: %zu V1/V2 entries vs %zu; first extra at site %u "
                              "V1={%s} V2={%s} (active %d/%d)",
                              i, a.v12[i].size(), b.v12[i].size(), e.site,
                              setToString(e.v1).c_str(), setToString(e.v2).c_str(),
                              (int)a.siteActive[e.site - 1], (int)b.siteActive[e.site - 1]);
                badNode = static_cast<int>(i);
                badSite = e.site;
            }
            why = buf;
            return false;
        }
    }
    return true;
}

int runPlace(const Options& opt) {
    const GeneLayout layout = parseRootSequence(opt.rootSeq, opt.genes);
    const int        nSites = layout.nSites();

    std::vector<RawNode> raw;
    std::string          rootS;
    Tree       t    = loadTree(opt, layout, rootS, &raw);
    AlleleSets sets = computeAlleleSets(t, rootS, nSites);
    std::printf("allele sets  : parsimony score %lld over %d nodes\n", sets.parsimonyScore,
                t.size());

    PreparedSet queue = readPrepared(opt.prepared);
    if (queue.nSites != nSites) throw std::runtime_error("prepared sites do not match the tree");
    // The queue's residues only mean what the alphabet that read them says they
    // mean, and nothing downstream could notice the mismatch on its own.
    if (queue.alphabet != gAlphabet) {
        throw std::runtime_error("the prepared file was written under alphabet '" +
                                 queue.alphabet + "', this run is '" + gAlphabet + "'");
    }
    std::printf("prepared     : %zu sequences, %s .. %s\n", queue.size(),
                queue.size() ? std::to_string(queue.rec.front().dateCode).c_str() : "-",
                queue.size() ? std::to_string(queue.rec.back().dateCode).c_str() : "-");

    // Chronological, with the order inside one collection day shuffled: the file
    // is already sorted by date, so only the equal-date runs need permuting.
    std::vector<size_t> order(queue.size());
    std::iota(order.begin(), order.end(), size_t{0});
    if (opt.keepOrder) {
        std::printf("order        : the prepared file's own order, unshuffled\n");
    } else {
        std::mt19937_64 rng(opt.seed);
        size_t i = 0;
        while (i < order.size()) {
            size_t j = i;
            while (j < order.size() && queue.rec[order[j]].dateCode == queue.rec[order[i]].dateCode)
                ++j;
            std::shuffle(order.begin() + i, order.begin() + j, rng);
            i = j;
        }
    }

    // Resolved before the loop rather than at step 4, because the variant root
    // and the cutoff list are what the per-cutoff matrices are keyed by and the
    // matrices are filled as the queue is consumed. It is the same object step 4
    // gets, built from the same arguments, so the two cannot disagree about
    // which node is the variant root or which dates the cutoffs are.
    ExampleOptions eo = exampleOptions(opt, raw);
    // --out-genotypes / --out-tips: the input tree is nodes [0, nBackbone); every
    // placed sequence is recorded with the node it became or matched.
    eo.geno.nBackbone = t.size();
    std::vector<TipRec> placedTips;
    const bool wantTips = !opt.outGenotypes.empty() || !opt.outTips.empty();
    eo.geno.placed = &placedTips;

    VariantCounts variantCounts;
    const bool    wantVariantCounts = !opt.outVariantCounts.empty();
    if (wantVariantCounts) {
        if (eo.variantRoot < 0) throw std::runtime_error("--out-variant-counts needs --variant");
        variantCounts.init(t, eo.variantRoot, eo.cutoffs, nSites);
        std::printf("variant counts: one matrix per cutoff over the sequences placed at or\n"
                    "               below node %d, into %s\n",
                    eo.variantRoot, opt.outVariantCounts.c_str());
    }

    Placer     placer(t, sets, rootS,
                      opt.tieSeed < 0 ? opt.seed : static_cast<uint64_t>(opt.tieSeed),
                      !opt.attachMatches, static_cast<int>(opt.threads));
    if (opt.threads > 1) {
        std::printf("threads      : %lld on the placement scan; the written tree does not\n"
                    "               depend on how many\n", opt.threads);
    }

    // The sequences that are not attached are still provenance: where each one
    // matched is written as it goes, so nothing has to be held in memory.
    std::FILE* matchesFile = nullptr;
    if (!opt.outMatches.empty()) {
        matchesFile = std::fopen(opt.outMatches.c_str(), "wb");
        if (!matchesFile) throw std::runtime_error("cannot write " + opt.outMatches);
        std::fprintf(matchesFile, "#strain\tnode\n");
    }

    // The alignment is written as the queue is consumed, for the same reason:
    // it is the input to this run, record by record, and nothing has to be held.
    std::FILE* msaFile = nullptr;
    if (!opt.outMsa.empty()) {
        msaFile = std::fopen(opt.outMsa.c_str(), "wb");
        if (!msaFile) throw std::runtime_error("cannot write " + opt.outMsa);
    }

    // Counted over the queue as it is consumed, so --limit cuts the matrix at
    // the same place it cuts the run.
    ResidueCounts counts;
    counts.init(nSites);

    const auto t0      = std::chrono::steady_clock::now();
    long long  costSum = 0;
    size_t     done    = 0;
    const size_t total =
        opt.limit < 0 ? order.size() : std::min<size_t>(order.size(), static_cast<size_t>(opt.limit));

    for (size_t k = 0; k < total; ++k) {
        const size_t    i = order[k];
        if (!opt.outCounts.empty()) counts.add(queue.seq(i));
        if (msaFile) writeMsaRecord(msaFile, queue.rec[i].strain, queue.seq(i), nSites);
        const Placement p = placer.place(queue.seq(i), queue.rec[i].strain,
                                              decimalYear(queue.rec[i].dateCode));
        if (wantVariantCounts) {
            variantCounts.grow(t);
            variantCounts.add(p.attached >= 0 ? p.attached : p.matchedNode,
                              queue.rec[i].dateCode, queue.seq(i));
        }
        costSum += p.cost;
        ++done;
        if (wantTips) {
            if (p.attached >= 0)
                placedTips.push_back({queue.rec[i].strain, decimalYear(queue.rec[i].dateCode),
                                      queue.rec[i].dateCode, p.attached, 'a'});
            else if (p.skipped)
                placedTips.push_back({queue.rec[i].strain, decimalYear(queue.rec[i].dateCode),
                                      queue.rec[i].dateCode, p.matchedNode, 'm'});
            else
                throw std::runtime_error("sequence " + queue.rec[i].strain +
                                         " was neither attached nor matched");
        }
        if (matchesFile && p.skipped) {
            std::fprintf(matchesFile, "%s\t%d\n", queue.rec[i].strain.c_str(), p.matchedNode);
        }

        if (opt.verify) {
            AlleleSets  ref = computeAlleleSets(t, rootS, nSites);
            std::string why;
            int         badNode = -1, badSite = -1;
            const std::string descWhy = placer.checkDesc();
            if (!descWhy.empty()) {
                std::printf("VERIFY FAILED after %zu placements (%s): search-bound mask %s\n",
                            done, queue.rec[i].strain.c_str(), descWhy.c_str());
                return 1;
            }
            if (!sameSets(sets, ref, why, badNode, badSite)) {
                std::printf("VERIFY FAILED after %zu placements (%s, cost %d, attached %d,%s): %s\n",
                            done, queue.rec[i].strain.c_str(), p.cost, p.attached,
                            p.split ? " split" : (p.skipped ? " skipped" : (p.exactMatch ? " exact" : "")),
                            why.c_str());
                if (badNode >= 0 && badSite > 0) dumpSite(t, sets, ref, badNode, badSite, rootS);
                return 1;
            }
        }
        if (!opt.verify && (done % static_cast<size_t>(opt.progressEvery) == 0)) {
            std::printf("  %7zu placed, %d nodes, score %lld, %.1f s\n", done, t.size(),
                        sets.parsimonyScore, secondsSince(t0));
            std::fflush(stdout);
        }
    }

    if (matchesFile) {
        std::fclose(matchesFile);
        std::printf("wrote        : %s\n", opt.outMatches.c_str());
    }
    if (msaFile) {
        const bool bad = std::ferror(msaFile) != 0;
        std::fclose(msaFile);
        if (bad) throw std::runtime_error("write failed: " + opt.outMsa);
        std::printf("wrote        : %s\n", opt.outMsa.c_str());
    }

    const Placer::Stats& st = placer.stats();
    std::printf("placed       : %lld sequences in %.1f s, tree now %d nodes\n", st.placements,
                secondsSince(t0), t.size());
    if (opt.attachMatches) {
        std::printf("               %lld split a branch, %lld hung straight off a node whose\n"
                    "               allele sets were already the sequence's own;\n",
                    st.splits, st.placements - st.splits);
    } else {
        std::printf("               %lld split a branch, %lld carried allele sets a node\n"
                    "               already had and were counted there, not attached;\n",
                    st.splits, st.skipped);
    }
    std::printf("               largest multifurcation now %lld\n", st.maxDegree);
    std::printf("               added %lld to the parsimony score (mean %.3f per sequence)\n",
                costSum, done ? static_cast<double>(costSum) / static_cast<double>(done) : 0.0);
    std::printf("scan         : %lld node visits (%.0f per placement), %lld subtrees cut by\n"
                "               the search bound\n", st.scanned,
                done ? static_cast<double>(st.scanned) / static_cast<double>(done) : 0.0,
                st.pruned);
    {
        const long long scans = st.seeded;
        std::printf("               bound seeded at %.2f on average; a recent placement beat\n"
                    "               the root's cost on %lld of %lld scans\n",
                    scans > 0 ? static_cast<double>(st.seedSum) / static_cast<double>(scans) : 0.0,
                    st.seedFromHint, scans);
        std::printf("               %.1f task groups per scan, %.1f spine nodes scored inline;\n"
                    "               %.0f deltas re-applied per scan moving workers between items\n",
                    scans > 0 ? static_cast<double>(st.tasks) / static_cast<double>(scans) : 0.0,
                    scans > 0 ? static_cast<double>(st.spine) / static_cast<double>(scans) : 0.0,
                    scans > 0 ? static_cast<double>(st.pathSteps) / static_cast<double>(scans) : 0.0);
        std::printf("time         : %.1f s before the scan, %.1f s scan serial, %.1f s scan\n"
                    "               parallel, %.1f s merge, %.1f s attaching and refreshing\n",
                    st.tPre, st.tScanSerial, st.tScanPar, st.tMerge, st.tPost);
        std::printf("balance      : the largest group did %.1f%% of a scan's parallel node visits\n"
                    "               (all groups %.0f per scan, the largest %.0f)\n",
                    st.workTotal ? 100.0 * static_cast<double>(st.workMaxGroup) /
                                       static_cast<double>(st.workTotal) : 0.0,
                    scans > 0 ? static_cast<double>(st.workTotal) / static_cast<double>(scans) : 0.0,
                    scans > 0 ? static_cast<double>(st.workMaxGroup) / static_cast<double>(scans) : 0.0);
    }
    std::printf("update       : %lld upward and %lld downward (node, site) steps, %lld set writes\n",
                st.upSteps, st.downSteps, st.setWrites);
    std::printf("               %lld ancestors actually moved, longest chain %lld\n",
                st.upHops, st.upHopsMax);
    const double pc = done ? 100.0 / static_cast<double>(done) : 0.0;
    std::printf("ties         : %lld placements matched an existing node exactly (%.2f%%)\n",
                st.exactHits, st.exactHits * pc);
    if (!opt.attachMatches) {
        std::printf("               %lld of those were settled by the match cache without a\n"
                    "               scan, over %lld probes (%.2f%% of probes hit)\n",
                    st.cacheHits, st.cacheProbes,
                    st.cacheProbes ? 100.0 * static_cast<double>(st.cacheHits) /
                                         static_cast<double>(st.cacheProbes) : 0.0);
    }
    // The draw statistics describe the placements that were actually drawn for:
    // a match is not a draw at all under the skip rule.
    const long long drawn = st.placements - (opt.attachMatches ? 0 : st.skipped);
    const double    dpc   = drawn ? 100.0 / static_cast<double>(drawn) : 0.0;
    std::printf("               of the %lld that did not match:\n", drawn);
    std::printf("               %lld had a single best candidate (%.2f%%)\n",
                st.unique, st.unique * dpc);
    std::printf("               %lld tied, but every candidate hangs the leaf in one place (%.2f%%)\n",
                st.tieOneAnchor, st.tieOneAnchor * dpc);
    std::printf("               %lld tied between different places (%.2f%%)\n",
                st.tieAnchors, st.tieAnchors * dpc);
    // The anchor is parent(v) for a tied branch, v itself for an exact match.
    std::printf("               draw size mean %.1f max %lld; distinct anchors mean %.3f max %lld\n",
                drawn ? static_cast<double>(st.candSum) / static_cast<double>(drawn) : 0.0,
                st.candMax,
                drawn ? static_cast<double>(st.anchorSum) / static_cast<double>(drawn) : 0.0,
                st.anchorMax);
    if (opt.verify) std::printf("verify       : every placement matches a full recompute\n");
    if (opt.verifyFinal) {
        // One recompute of the whole tree as it stands, against what the
        // incremental updates arrived at: cheap enough for any run size, where
        // --verify is per placement and only for a small --limit.
        AlleleSets  ref = computeAlleleSets(t, rootS, nSites);
        std::string why;
        int         badNode = -1, badSite = -1;
        const bool  same = sameSets(sets, ref, why, badNode, badSite);
        const std::string descWhy = placer.checkDesc();
        std::printf("verify-final : incremental score %lld, recomputed %lld; sets %s; search-bound\n"
                    "               masks %s\n",
                    sets.parsimonyScore, ref.parsimonyScore,
                    same ? "identical" : ("DIFFER: " + why).c_str(),
                    descWhy.empty() ? "all cover their subtrees" : descWhy.c_str());
        if (!same || sets.parsimonyScore != ref.parsimonyScore || !descWhy.empty()) return 1;
    }

    // Same materialised walk as 'sets', over the tree as it stands after placement.
    // Only the active sites are looked at: a site with exactly one allele observed
    // anywhere holds that one allele at every node, so it can only add to the
    // size-1 count, and it adds exactly one per node. A site observed nowhere at
    // all is inactive too but holds every state everywhere, so it is kept -- its
    // root set is not a single state. At 30k nucleotide sites and a million nodes
    // the full scan is most of a minute; the counts and the examples, which are
    // listed in site order, come out the same.
    std::vector<int> activeSites;
    for (int s = 0; s < nSites; ++s) {
        if (sets.siteActive[s] || setSize(sets.rootSet[s]) != 1) activeSites.push_back(s);
    }
    const size_t inactive = static_cast<size_t>(nSites) - activeSites.size();
    size_t ambigPairs = 0, ambigNodes = 0, ambigLabelled = 0;
    size_t hist[kMaxStates + 1] = {0};
    std::vector<std::string> examples;
    walkMaterialised(t, sets, [&](int node, const AaSet* cur) {
        size_t here = 0;
        hist[1] += inactive;
        for (int s : activeSites) {
            int n = setSize(cur[s]);
            ++hist[n];
            if (n > 1) {
                ++here;
                if (examples.size() < 12)
                    examples.push_back("node " + std::to_string(node) + " site " +
                                       std::to_string(s + 1) + " = {" + setToString(cur[s]) + "}");
            }
        }
        ambigPairs += here;
        if (here) {
            ++ambigNodes;
            if (t.observed(node)) ++ambigLabelled;
        }
    });
    const long long pairs = static_cast<long long>(t.size()) * nSites;
    std::printf("ambiguity    : %zu of %lld (node, site) pairs admit more than one allele (%.6f%%)\n",
                ambigPairs, pairs,
                pairs ? 100.0 * static_cast<double>(ambigPairs) / static_cast<double>(pairs) : 0.0);
    std::printf("               spread over %zu of %d nodes (%zu of them observed)\n", ambigNodes,
                t.size(), ambigLabelled);
    std::printf("               set sizes:");
    for (int n = 1; n <= numStates(); ++n) if (hist[n]) std::printf("  %d:%zu", n, hist[n]);
    std::printf("\n");
    for (const std::string& e : examples) std::printf("                 %s\n", e.c_str());

    if (!opt.outExamples.empty()) {
        writeExamplesPerSeed(t, sets, rootS, opt, eo);
    }

    if (wantVariantCounts) variantCounts.finish(opt.outVariantCounts);

    if (!opt.outCounts.empty()) {
        reportCounts(counts);
        writeResidueCounts(counts, opt.outCounts);
        std::printf("wrote        : %s\n", opt.outCounts.c_str());
    }

    if (!opt.outTree.empty()) {
        writeTree(t, opt.outTree);
        std::printf("wrote        : %s\n", opt.outTree.c_str());
    }
    if (!opt.out.empty()) {
        writeAlleleSets(t, sets, opt.out);
        std::printf("wrote        : %s\n", opt.out.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0) {
        std::fputs(kUsage, stdout);
        return argc < 2 ? 1 : 0;
    }

    Options opt;
    opt.command = argv[1];
    if (opt.command != "tree" && opt.command != "sets" && opt.command != "prepare" &&
        opt.command != "place") {
        std::fprintf(stderr, "error: unknown command '%s'\n\n%s", opt.command.c_str(), kUsage);
        return 1;
    }
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        bool ok = true;
        if      (a == "--tree")      ok = needValue(argc, argv, i++, "--tree", opt.tree);
        else if (a == "--root-seq")  ok = needValue(argc, argv, i++, "--root-seq", opt.rootSeq);
        else if (a == "--out")       ok = needValue(argc, argv, i++, "--out", opt.out);
        else if (a == "--out-tree")  ok = needValue(argc, argv, i++, "--out-tree", opt.outTree);
        else if (a == "--gene") {
            std::string v;
            ok = needValue(argc, argv, i++, "--gene", v);
            if (ok) opt.genes = splitCommas(v);
        }
        else if (a == "--fasta") {
            std::string v;
            ok = needValue(argc, argv, i++, "--fasta", v);
            if (ok) opt.fasta = splitCommas(v);
        }
        else if (a == "--metadata")  ok = needValue(argc, argv, i++, "--metadata", opt.metadata);
        else if (a == "--prepared")  ok = needValue(argc, argv, i++, "--prepared", opt.prepared);
        else if (a == "--out-examples")
            ok = needValue(argc, argv, i++, "--out-examples", opt.outExamples);
        else if (a == "--out-matches")
            ok = needValue(argc, argv, i++, "--out-matches", opt.outMatches);
        else if (a == "--out-genotypes")
            ok = needValue(argc, argv, i++, "--out-genotypes", opt.outGenotypes);
        else if (a == "--out-tips")
            ok = needValue(argc, argv, i++, "--out-tips", opt.outTips);
        else if (a == "--attach-matches") opt.attachMatches = true;
        else if (a == "--no-clock")  opt.noClock = true;
        else if (a == "--keep-order") opt.keepOrder = true;
        else if (a == "--min-covered") {
            std::string val;
            ok = needValue(argc, argv, i++, "--min-covered", val);
            if (ok) {
                char* end = nullptr;
                opt.minCovered = std::strtod(val.c_str(), &end);
                if (end == val.c_str() || *end || opt.minCovered < 0 || opt.minCovered > 1) {
                    std::fprintf(stderr, "error: --min-covered wants a fraction in 0..1\n");
                    return 1;
                }
            }
        }
        else if (a == "--progress-every") {
            std::string val;
            ok = needValue(argc, argv, i++, "--progress-every", val);
            if (ok) opt.progressEvery = std::atoll(val.c_str());
            if (ok && opt.progressEvery < 1) {
                std::fprintf(stderr, "error: --progress-every wants a positive count\n");
                return 1;
            }
        }
        else if (a == "--threads") {
            std::string val;
            ok = needValue(argc, argv, i++, "--threads", val);
            if (ok) opt.threads = std::atoll(val.c_str());
            if (ok && opt.threads < 1) {
                std::fprintf(stderr, "error: --threads wants a positive count\n");
                return 1;
            }
        }
        else if (a == "--clock-tol") {
            std::string val;
            ok = needValue(argc, argv, i++, "--clock-tol", val);
            if (ok) opt.clockTol = std::atoll(val.c_str());
        }
        else if (a == "--clock-slack") {
            std::string val;
            ok = needValue(argc, argv, i++, "--clock-slack", val);
            if (ok) opt.clockSlack = std::atoll(val.c_str());
        }
        else if (a == "--out-clock") ok = needValue(argc, argv, i++, "--out-clock", opt.outClock);
        else if (a == "--out-counts")
            ok = needValue(argc, argv, i++, "--out-counts", opt.outCounts);
        else if (a == "--out-variant-counts")
            ok = needValue(argc, argv, i++, "--out-variant-counts", opt.outVariantCounts);
        else if (a == "--out-msa")
            ok = needValue(argc, argv, i++, "--out-msa", opt.outMsa);
        else if (a == "--variant")   ok = needValue(argc, argv, i++, "--variant", opt.variant);
        else if (a == "--post-cutoff") {
            std::string v;
            ok = needValue(argc, argv, i++, "--post-cutoff", v);
            // Repeatable as well as comma-separated: 24 quarterly cutoffs are
            // one `cut -f1 ... | paste -sd,` away, so the shell need not loop.
            if (ok) {
                for (const std::string& d : splitCommas(v)) opt.postCutoffs.push_back(d);
            }
        }
        else if (a == "--post-cutoff-edges") opt.postCutoffEdges = true;
        else if (a == "--alphabet") {
            std::string val;
            ok = needValue(argc, argv, i++, "--alphabet", val);
            if (ok) {
                if      (val == "20")  opt.alphabet = 20;
                else if (val == "22")  opt.alphabet = 22;
                else if (val == "nuc") opt.alphabet = 4;
                else {
                    std::fprintf(stderr, "error: --alphabet wants '20', '22' or 'nuc'\n");
                    return 1;
                }
            }
        }
        else if (a == "--max-gap-run") {
            std::string val;
            ok = needValue(argc, argv, i++, "--max-gap-run", val);
            if (ok) {
                opt.maxGapRun = std::atoi(val.c_str());
                if (opt.maxGapRun < 0) {
                    std::fprintf(stderr, "error: --max-gap-run wants a count, got '%s'\n",
                                 val.c_str());
                    return 1;
                }
            }
        }
        else if (a == "--date-impute") {
            std::string val;
            ok = needValue(argc, argv, i++, "--date-impute", val);
            if (ok) {
                if      (val == "month") opt.dateImputeDay = 15;
                else if (val == "none")  opt.dateImputeDay = 0;
                else {
                    std::fprintf(stderr, "error: --date-impute wants 'month' or 'none'\n");
                    return 1;
                }
            }
        }
        else if (a == "--date-cutoff") {
            std::string val;
            ok = needValue(argc, argv, i++, "--date-cutoff", val);
            if (ok) {
                if (val == "none" || val == "None" || val == "0") opt.dateCutoff = 0;
                else {
                    const int32_t d = parseDateCode(val.c_str(), val.size());
                    if (!d) {
                        std::fprintf(stderr, "error: --date-cutoff wants YYYY-MM-DD or 'none'\n");
                        return 1;
                    }
                    opt.dateCutoff = d;
                }
            }
        }
        else if (a == "--verify")    opt.verify = true;
        else if (a == "--verify-final") opt.verifyFinal = true;
        else if (a == "--examples-seed") {
            std::string val;
            ok = needValue(argc, argv, i++, "--examples-seed", val);
            if (ok) {
                for (const std::string& v : splitCommas(val)) {
                    if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos) {
                        std::fprintf(stderr, "error: --examples-seed wants non-negative integers\n");
                        return 1;
                    }
                    opt.examplesSeeds.push_back(std::strtoull(v.c_str(), nullptr, 10));
                }
            }
        }
        else if (a == "--seed" || a == "--limit" || a == "--tie-seed") {
            std::string val;
            ok = needValue(argc, argv, i++, a.c_str(), val);
            if (ok) {
                if      (a == "--seed")     opt.seed = std::strtoull(val.c_str(), nullptr, 10);
                else if (a == "--tie-seed") opt.tieSeed = std::strtoll(val.c_str(), nullptr, 10);
                else                        opt.limit = std::strtoll(val.c_str(), nullptr, 10);
            }
        }
        else {
            std::fprintf(stderr, "error: unknown argument '%s'\n\n%s", a.c_str(), kUsage);
            return 1;
        }
        if (!ok) return 1;
    }
    if (opt.rootSeq.empty()) {
        std::fprintf(stderr, "error: --root-seq is required\n\n%s", kUsage);
        return 1;
    }
    if (opt.command != "prepare" && opt.tree.empty()) {
        std::fprintf(stderr, "error: --tree is required for '%s'\n\n%s", opt.command.c_str(),
                     kUsage);
        return 1;
    }
    if (opt.genes.empty()) {
        std::fprintf(stderr, "error: --gene wants at least one CDS name\n\n%s", kUsage);
        return 1;
    }
    if (opt.command == "prepare" && (opt.fasta.empty() || opt.metadata.empty())) {
        std::fprintf(stderr, "error: --fasta and --metadata are required for 'prepare'\n\n%s",
                     kUsage);
        return 1;
    }
    // One FASTA per gene, in the order the genes were named: the files are what
    // the concatenation is assembled from, so a count that does not line up is a
    // frame error and there is no sane guess to make about which gene is which.
    if (opt.command == "prepare" && opt.fasta.size() != opt.genes.size()) {
        std::fprintf(stderr, "error: --fasta wants one path per --gene, %zu genes and %zu paths\n",
                     opt.genes.size(), opt.fasta.size());
        return 1;
    }
    // The gap rule is a property of how the queue is read, and the queue is only
    // read once, by 'prepare'. It is also meaningless while '-' is missing data.
    if (opt.maxGapRun >= 0 && opt.command != "prepare") {
        std::fprintf(stderr, "error: --max-gap-run is for 'prepare', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    if (opt.maxGapRun >= 0 && opt.alphabet != 22) {
        std::fprintf(stderr, "error: --max-gap-run needs --alphabet 22; at 20 every '-' is\n"
                             "       missing data already\n\n%s", kUsage);
        return 1;
    }
    if (opt.minCovered >= 0 && opt.command != "prepare") {
        std::fprintf(stderr, "error: --min-covered is for 'prepare', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    if (opt.keepOrder && opt.command != "prepare" && opt.command != "place") {
        std::fprintf(stderr, "error: --keep-order is for 'prepare' and 'place', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    if (opt.dateImputeDay && opt.command != "prepare") {
        std::fprintf(stderr, "error: --date-impute is for 'prepare', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    if (opt.command == "place" && opt.prepared.empty()) {
        std::fprintf(stderr, "error: --prepared is required for 'place'\n\n%s", kUsage);
        return 1;
    }
    // The matrix counts sequences, and 'tree' and 'sets' read none: silently
    // writing an all-zero one would be worse than saying so.
    if (!opt.outCounts.empty() && opt.command != "prepare" && opt.command != "place") {
        std::fprintf(stderr, "error: --out-counts is for 'prepare' and 'place', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    // Only the placement scan is threaded, so asking for cores anywhere else is
    // a misunderstanding worth naming rather than ignoring.
    if (opt.threads > 1 && opt.command != "place") {
        std::fprintf(stderr, "error: --threads is for 'place', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    if (!opt.outClock.empty() && opt.command != "prepare") {
        std::fprintf(stderr, "error: --out-clock is for 'prepare', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    if (!opt.outMsa.empty() && opt.command != "prepare" && opt.command != "place") {
        std::fprintf(stderr, "error: --out-msa is for 'prepare' and 'place', not '%s'\n\n%s",
                     opt.command.c_str(), kUsage);
        return 1;
    }
    // Both halves of the matrix's definition are arguments: which sequences are
    // in it is --variant, and which matrix a sequence lands in is --post-cutoff.
    // Without either there is nothing to write, and writing nothing quietly is
    // the failure mode this whole option exists to avoid.
    if ((!opt.outGenotypes.empty() || !opt.outTips.empty()) &&
        (opt.outExamples.empty() || opt.postCutoffEdges ||
         (opt.command != "sets" && opt.command != "place"))) {
        std::fprintf(stderr, "error: --out-genotypes and --out-tips are for 'sets' and 'place', need\n"
                             "--out-examples, and do not combine with --post-cutoff-edges\n\n%s", kUsage);
        return 1;
    }
    if (opt.postCutoffEdges && (opt.postCutoffs.size() != 1 || opt.outExamples.empty())) {
        std::fprintf(stderr, "error: --post-cutoff-edges needs --out-examples and exactly one "
                             "--post-cutoff\n\n%s", kUsage);
        return 1;
    }
    if (!opt.outVariantCounts.empty()) {
        if (opt.command != "place") {
            std::fprintf(stderr, "error: --out-variant-counts is for 'place', not '%s'\n\n%s",
                         opt.command.c_str(), kUsage);
            return 1;
        }
        if (opt.variant.empty() || opt.postCutoffs.empty()) {
            std::fprintf(stderr,
                         "error: --out-variant-counts needs --variant and --post-cutoff\n\n%s",
                         kUsage);
            return 1;
        }
    }

    // Before any parse: aaBit, isMissing and every loop bound below read this.
    setAlphabet(opt.alphabet == 22  ? AlphabetKind::Aa22
                : opt.alphabet == 4 ? AlphabetKind::Nuc
                                    : AlphabetKind::Aa20);
    std::printf("alphabet     : %d tokens, %s%s\n", numStates(), gAlphabet,
                opt.alphabet == 22  ? " -- only X is missing data"
                : opt.alphabet == 4 ? " -- N, '-' and IUPAC partial codes are missing data"
                                    : " -- '-', '*' and X are all missing data");

    try {
        if (opt.command == "tree") return runTree(opt);
        if (opt.command == "sets")     return runSets(opt);
        if (opt.command == "prepare")  return runPrepare(opt);
        return runPlace(opt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
