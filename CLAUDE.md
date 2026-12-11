# flowdiv — working rules

- Package code, docstrings, tests, README, CHANGELOG and commit messages are in English.
  Explanations to the maintainer (채문) are in Korean, short.
- `docs/dev/` is the knowledge base (Korean). Read it before changing behaviour:
  design.md, formulas.md, pipeline.md, models.md, decisions.md.
  Record every design change in decisions.md (date — decision — reason).
- Hard rules from the design:
  - Forward passes only. No backpropagation through the generative model.
  - Every estimate is returned with its standard error.
  - Never evaluate the model at a sigma the sampler does not use.
  - Do not import lrw (latent-riemannian-world); geometry/metrics are out of scope.
- The maintainer runs GPU tests locally (Windows / RTX 3060 Ti 12GB, Ubuntu / RTX 5060 Ti 16GB).
  CI runs CPU tests only.
- Release order: commit → push → tag → GitHub Release → TestPyPI → PyPI.
  Bump the version in both pyproject.toml and src/flowdiv/__init__.py.
