# Contributing to online-cp

## Setup and pull requests

From the repository root, use [uv](https://docs.astral.sh/uv/) to install the test dependencies
and establish a baseline before changing code.

```bash
uv sync --extra ci
uv run pytest tests/ -x
```

The `ci` extra used by the [test workflow](.github/workflows/test.yml) includes `scikit-learn`,
which the test suite imports directly.

Fork the repository if you lack write access. Create a branch and keep the change focused.
Before opening a pull request, rerun the tests above and run `uv run ruff check src tests`. In
the PR, explain the behavior change, report the checks you ran, and cite any references that
justify a mathematical change.

## Public API and references

Use the tracked implementation in `src/online_cp/`, the [API documentation](docs/api/), and
the tests as the contract for contributions. Follow any relevant design decisions documented in
the repository. If these sources disagree on behavior your change depends on, flag the
discrepancy in the issue or PR. Local `.roadmap/` files may provide additional context when
available. Any requirement that contributors are expected to follow belongs in the tracked
repository.

For mathematical changes, state the assumptions and invariants your implementation relies on.
Start with the references in the affected module and the
[README bibliography](README.md#references), then consult a verifiable source such as a
published paper, a public preprint, or the relevant section of *Algorithmic Learning in a
Random World* (Vovk, Gammerman, and Shafer, 2022). Cite the source and the relevant section,
theorem, or page where available. ResearchRAG and local copies of the literature are optional.
Flag any assumption you could not verify before relying on it in an implementation.

## Model changes

Preserve public method signatures and existing behavior unless the task explicitly changes
them. Use the affected model and its tests to confirm its exact signature, result types, and
update semantics.

- Regressors and classifiers expose `__init__`, `learn_initial_training_set`, `learn_one`,
  and `predict`.
- For conformal regressors and classifiers, support both scalar and array-like `epsilon`. Use
  `ContinuousPredictionSet` for regression and `DiscretePredictionSet` for classification at a
  single level. Use `MultiLevelPredictionSet` for multiple levels. These types live in
  [`online_cp.prediction_set`](docs/api/prediction_set.md). Preserve legacy names where they
  are exposed for compatibility.
- Conformal predictive systems expose `predict_cpd` and return a
  `ConformalPredictiveDistributionFunction` subtype. Follow the [CPS API](docs/api/cps.md) for
  the model-specific contract.
- Where `return_update` is supported, `return_update=True` returns `(result, precomputed_dict)`
  for streaming updates. Treat the supplied precomputed cache as read-only and create new
  objects for updates.

For a new predictor or martingale, follow the conventions in its module, add the appropriate
`__init__.py` export and API documentation, and include runnable `>>>` examples for public
methods. Preserve public imports when refactoring. For a bug fix, reproduce the failure with an
existing test or add a regression test before changing the implementation.

## Model verification

- Add a functional test on a small synthetic example and cover any changed invariants in
  `tests/test_properties.py`. Examples include p-value bounds and nesting across significance
  levels.
- Use LeanCheck in `tests/test_properties_adversarial.py` to check symmetry and numerical
  stability. Compare predictions from permuted copies of the same training data where the
  predictor requires permutation invariance. Exercise empty and undersized training sets,
  duplicate rows, and collinear features where applicable.
- Check the effect of ties when using `np.argsort`, `np.argpartition`, or `np.sort`. When
  ties can change predictions with row order, use a tie-break based on the data, such as
  `np.lexsort((y, distances))` where appropriate.
- Handle singular matrix operations and suggest regularization where supported. Guard
  divisions, square roots, and logarithms at the boundaries of their domains. Preserve the
  method's mathematical behavior when choosing safeguards. For ridge and kernel ridge leverage,
  use `np.sqrt(np.clip(1 - H_diag, 1e-12, None))` to protect against roundoff.
- When using `@njit`, put the core logic in a pure function. Keep the public API in Python and
  verify that the accelerated and pure Python paths agree.

Check that homotopy updates recompute `v_full` after the active set changes, Lasso predictions
use the `epsilon` supplied to `predict`, and parallel kNN classification handles undefined
distances consistently across execution paths when changing those areas.

Run the relevant property and adversarial tests during development. The default suite includes
both files and excludes tests marked `slow`. Run `uv run pytest -m slow` when checking
statistical validity. See [the test guide](tests/README.md) for the test lanes and optional
dependencies.
