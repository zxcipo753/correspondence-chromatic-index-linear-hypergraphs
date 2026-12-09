# Quantitative correspondence coloring of nearly disjoint graphs and linear hypergraphs

Qian Peng and Peiwei Wu. Preprint, December 10, 2026. [10.5281/zenodo.25016112](https://doi.org/10.5281/zenodo.25016112)

Corresponding author · [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

Suppose a graph is a union of pieces that meet pairwise in at most one vertex, each vertex belongs to at most $k$ pieces, and each token has at most $D$ matched neighbors in any one piece. For fixed $k\ge2$, lists of size $D+O_k(D^{1-1/k}(\log(2D))^{5/2})$ suffice for correspondence coloring. The bound applies to the correspondence chromatic index of linear hypergraphs of rank at most $k$ and maximum degree $D$. In rank two it gives a square-root error, up to logarithms, for both edge and total correspondence coloring of simple graphs.

The proof compares the joint survival of endpoint events in one random round with the product of their marginals. A triangle book attains the order of the comparison error. Appendix A gives a self-contained proof of the finite-product concentration inequality used in the argument.

[Read the paper](correspondence_chromatic_index_linear_hypergraphs.pdf) · [LaTeX source with TikZ figures](manuscript/correspondence_chromatic_index_linear_hypergraphs.tex) · [Python verifier](verification/verify_dp_linear_hypergraphs.py) · [Exact check results](verification/summary.json)

## Reproduce the finite checks

From the repository root, run Python 3.8 or later with assertions enabled.

```sh
OMP_NUM_THREADS=1 PYTHONHASHSEED=1 python3 verification/verify_dp_linear_hypergraphs.py
```

The program uses only the standard library and writes `verification/summary.json`. It accounts for 2,195,014 raw proposal assignments on thirteen boards, tests 293,061 ordered certificate perturbations, and certifies 19,068 integer transitions across five ranks. Hash seeds 1 and 42 produce byte-identical summaries. The manuscript proves the uniform statements for arbitrary boards and ranks.

## Build and check the files

```sh
SOURCE_DATE_EPOCH=1796860800 tectonic manuscript/correspondence_chromatic_index_linear_hypergraphs.tex
```

The PDF in the root is identical to the one in `manuscript/`. Verify the distributed files from the root of the unmodified archive.

```sh
shasum -a 256 -c SHA256SUMS.txt
```

The manuscript, figures and documentation use CC BY 4.0. The Python code and its JSON output use the MIT License. [License terms](LICENSE)
