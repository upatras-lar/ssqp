# Parameter Search

`ssqp::param_search` (`ssqpy.solvers.search` in Python) provides `HyperParamSearch`, which searches over a set of
candidate `ssqpParams` across a set of `Model` problems to find the configuration that performs best:

```python
from ssqpy.solvers import search

hp_search = search.HyperParamSearch(candidate_params_list, model_list)
best_params = hp_search.search()
```

or build it up incrementally with `addHyperparams(params)` / `addProblem(model)` before calling `search()`.
