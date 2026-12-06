# WSOA hybrid benchmark

This experiment measures the best objective value reached in 6,000 evaluations. It uses the public Python API, 20 dimensions, two new shifted and rotated instances per function, and ten seeds per instance (30–39). Each instance has a known minimum of zero. The baseline WSOA and the hybrid submit exactly the same first 4,500 candidate points. The remaining 1,500 evaluations test whether refining the current incumbent improves on continuing population search.

| Function | Instance | WSOA median error | Hybrid median error | Hybrid wins vs WSOA | Hybrid wins vs DE |
|---|---:|---:|---:|---:|---:|
| Rastrigin | 14013 | 31.156 | 28.356 | 10/10 | 10/10 |
| Rastrigin | 31817 | 33.928 | 29.849 | 10/10 | 10/10 |
| Griewank | 14013 | 0.6918 | 0.01608 | 10/10 | 10/10 |
| Griewank | 31817 | 0.7776 | 0.03698 | 10/10 | 10/10 |
| Rosenbrock | 14013 | 19.525 | 18.052 | 10/10 | 9/10 |
| Rosenbrock | 31817 | 17.366 | 15.847 | 10/10 | 9/10 |

The comparator is this repository's DE/rand/1/bin. These results cover six problem instances at one dimension and budget. They do not establish performance against adaptive DE or CMA-ES. Coordinate search can also spend the remaining budget refining a suboptimal basin.

Run from the repository root. Specify a fresh output directory to keep the published data intact.

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/hybrid_holdout.py --workers 3 --output reproduced
```

[Protocol](HOLDOUT.txt) · [Individual runs](hybrid_holdout.csv) · [Summary statistics](hybrid_holdout_summary.csv) · [Experiment code](hybrid_holdout.py)
