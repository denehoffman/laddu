# Changelog

## [0.35.2](https://github.com/denehoffman/laddu/compare/v0.35.1...v0.35.2) (2026-12-17)


### Bug Fixes

* **ci:** Build Linux ARM64 wheels on native runners ([41571bb](https://github.com/denehoffman/laddu/commit/41571bb6238a035934ac3bbe112c4e2d1825fe3d))

## [0.35.1](https://github.com/denehoffman/laddu/compare/v0.35.0...v0.35.1) (2026-12-17)


### Bug Fixes

* **io:** Use froot for ROOT files and preserve existing output on abort ([f2582fd](https://github.com/denehoffman/laddu/commit/f2582fdde17adb0a107333599a0de30e70d7dee2))

## [0.35.0](https://github.com/denehoffman/laddu/compare/v0.34.1...v0.35.0) (2026-12-15)


### ⚠ BREAKING CHANGES

* **expr:** Unknown labels and ambiguous nonlinear projections now fail. Untagged summands follow the selector. Expression projections return Result, and named Rust components use TagSelection.

### Features

* **expr:** Project nested amplitude tags with Boolean selectors ([1fe084e](https://github.com/denehoffman/laddu/commit/1fe084e80b2ca8f68f216976f3e1c4f44a9174ab))

## [0.34.1](https://github.com/denehoffman/laddu/compare/v0.34.0...v0.34.1) (2026-12-14)


### Bug Fixes

* **amplitudes:** Preserve production tags and complex inputs in coupled-channel solves ([bafce4d](https://github.com/denehoffman/laddu/commit/bafce4d0f350cee3403e587a0cd9074c6f7ea2d8))

## [0.34.0](https://github.com/denehoffman/laddu/compare/v0.33.0...v0.34.0) (2026-12-14)


### ⚠ BREAKING CHANGES

* **physics:** Full factors now retain the phase of the explicit momentum power. This changes the continuation for negative and complex momenta. Tensor factors remain finite at threshold, and the order-six denominator uses the corrected constant.
* **bootstrap:** Bootstrap artifacts without population checksums support parameter recovery but cannot replay deterministic datasets.
* **uncertainty:** Combining draw-bearing estimates requires matching sources and ordered draw IDs. Use checked arithmetic in Rust for recoverable mismatch errors.
* **interval:** Exhaustive Rust matches on IntervalError or GenerationError must handle the new MatrixVerification variant.
* **generation:** Rust struct literals for UnweightedConfig, ProvenEnvelopeReport, and GenerationReport require the new proof-budget or evaluation-count fields. Existing UnweightedConfig::new calls use the default budget.
* **physics:** theta takes only the edge and polar axis in Rust and Python.
* **expr:** sqrt() and log() now take real expressions. Use csqrt() and clog() for complex continuation. Migrate saved complex Sqrt and Log JSON operation tags to ComplexSqrt and ComplexLog.

### Features

* **compile:** Preserve Gram matrices and projectors in bounded kernels ([143e996](https://github.com/denehoffman/laddu/commit/143e9969dbb82e7bf9e41a3d34908b3aacb7fcc0))
* **expr:** Split real and complex square roots and logarithms ([8c11b74](https://github.com/denehoffman/laddu/commit/8c11b745730ec491a6ff08fd37a8ab09b4800fd2))
* **generation:** Budget envelope proofs across transfer and angles ([d65a8b1](https://github.com/denehoffman/laddu/commit/d65a8b150fcec93d7cce39e363ad4982cd13e0d2))
* **generation:** Certify polarized photoproduction models ([99e0fcc](https://github.com/denehoffman/laddu/commit/99e0fcc7c04573af9841ee050971729de9809fe8))
* **interval:** Verify matrix properties in bounded models ([87a1fe0](https://github.com/denehoffman/laddu/commit/87a1fe0819b4f51062f0d4f53f10c6212b3e08d6))
* **physics:** Bound momentum-transfer mixtures on clipped support ([1488dcf](https://github.com/denehoffman/laddu/commit/1488dcf04aced95a5307be124ceabcb44382483b))
* **physics:** Enclose generated azimuths on subintervals of a turn ([369f4af](https://github.com/denehoffman/laddu/commit/369f4af7ea1f7fb5bd9e03ad0d0dbd37cfb52ed4))
* **python:** Add likelihood profiles, named fit selections and ensemble predictions ([657e1ba](https://github.com/denehoffman/laddu/commit/657e1ba7211963a13222ca0a05b87c60e23b5a2e))
* **python:** Generate overloads and ship shared stubs in every distribution ([698f1e3](https://github.com/denehoffman/laddu/commit/698f1e381ab8d531db8d7f3769361acf6cb95a71))
* **python:** Simplify dataset construction and expose bin centers and widths ([c3e1b4c](https://github.com/denehoffman/laddu/commit/c3e1b4c4258938d6cf246a360b74348cd4e7a60e))
* **runtime:** Tighten interval bounds for squared overlaps ([ddf8e8e](https://github.com/denehoffman/laddu/commit/ddf8e8e99ecee08cd8fa6541c243a3de71a34667))


### Bug Fixes

* **bootstrap:** Validate the population before replaying saved replicas ([2886bdb](https://github.com/denehoffman/laddu/commit/2886bdb5bdfdfd09a1106ccec65c1e16315698a2))
* **ci:** Install docutils for Python type checking ([b28dc0a](https://github.com/denehoffman/laddu/commit/b28dc0ad4254de983aef7359a51292a0bd075df8))
* **examples:** Use real invariant masses for timelike projections ([7ff04ed](https://github.com/denehoffman/laddu/commit/7ff04eda1bf7f26d5df0aa27675765388c95aeb7))
* **physics:** Preserve Blatt-Weisskopf phases and the tensor threshold limit ([165d1c0](https://github.com/denehoffman/laddu/commit/165d1c075d68fe57c3b57a9335632577f118c86c))
* **physics:** Select the Chew-Mandelstam upper rim for real inputs ([31cbb7a](https://github.com/denehoffman/laddu/commit/31cbb7a838a996a1715d8f6be86b37d1cb18891b))
* **physics:** Use division-free frame angles ([59bee20](https://github.com/denehoffman/laddu/commit/59bee209b8bd60d55a3f15e0808d4147b3b7e92a))
* **runtime:** Enclose signed-zero atan2 results ([d454515](https://github.com/denehoffman/laddu/commit/d45451517baa73a7b8cd365247908e548bf30f6d))
* **uncertainty:** Preserve signed responses and paired draw identities ([5d26344](https://github.com/denehoffman/laddu/commit/5d263449ae6e2823cf8c0625eaaec2c36140145b))

## [0.33.0](https://github.com/denehoffman/laddu/compare/v0.32.0...v0.33.0) (2026-12-11)


### ⚠ BREAKING CHANGES

* **python:** Replace Likelihood.fit_stochastic(fraction=...) with Likelihood.fit(batch_fraction=...) and FitResult.raw_ganesh_summary with FitResult.raw. FitError has a new EvaluationLimit variant.
* **fit:** LikelihoodError has a new UnsupportedResidualTerm variant.
* **fit:** FitError has new variants for likelihood bounds and certified optimizer errors.
* **deps:** laddu::fit::ganesh now re-exports ganesh 0.32.0. Downstream callers using ganesh types directly should align their dependency version.
* **amplitudes:** solve coupled-channel amplitudes in pole space

### Features

* Add interval model evaluation ([06afa7a](https://github.com/denehoffman/laddu/commit/06afa7adbdb6e609a57266e004b6a1375d0221f3))
* **amplitudes:** Solve coupled-channel amplitudes in pole space ([6839a57](https://github.com/denehoffman/laddu/commit/6839a5794147113a33e782ec052d8cc529a36834))
* **fit:** Add least-squares likelihood adapters ([105f3cf](https://github.com/denehoffman/laddu/commit/105f3cf35f36270ccf5d41ca986d01191d6b073d))
* **fit:** Add resumable certified likelihood fits ([b61b1cc](https://github.com/denehoffman/laddu/commit/b61b1cc40a545449ab38d6a6c21acc09dc7c8e39))
* **generation:** Certify model-weight envelopes and rejection decisions ([2dd914a](https://github.com/denehoffman/laddu/commit/2dd914acc972f115e790715c6a808f47e19902b5))
* **interval:** Enclose likelihood values and derivatives ([0b38c80](https://github.com/denehoffman/laddu/commit/0b38c80336c795a8c76d83de7070a73d558a1c4f))
* **python:** Unify likelihood fitting and sampling ([1144973](https://github.com/denehoffman/laddu/commit/114497390254776c8a4984670cf3af1bfaca0904))


### Bug Fixes

* **ci:** Resolve CodeQL and Python type-check failures ([816d3e8](https://github.com/denehoffman/laddu/commit/816d3e87c4b4f51516503a368c5c7b0169795770))
* Preserve complex branches through channel thresholds ([bf34258](https://github.com/denehoffman/laddu/commit/bf34258a7abb6a2fe1246dfe27b534b2f87c3dcd))


### Miscellaneous Chores

* **deps:** Upgrade ganesh to 0.32.0 ([0b56e94](https://github.com/denehoffman/laddu/commit/0b56e94f36bb878856fe717496b9e083f9cb89e2))

## [0.32.0](https://github.com/denehoffman/laddu/compare/v0.31.0...v0.32.0) (2026-12-08)


### ⚠ BREAKING CHANGES

* exhaustive matches on LikelihoodError must handle the new error variants.

### Features

* Add information criteria and Gaussian likelihoods ([62be1a5](https://github.com/denehoffman/laddu/commit/62be1a55064dade085e009b7336727ae59800513))

## [0.31.0](https://github.com/denehoffman/laddu/compare/v0.30.3...v0.31.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* **python:** Angular momentum projections, vector components, and real and imaginary expression parts are properties. SelectionRules and RuleSet use a and b for daughter keywords, and max_l is keyword-only.

### Features

* **python:** Simplify quantum and expression APIs ([d6067d1](https://github.com/denehoffman/laddu/commit/d6067d1293a7085fb47d5b65065378b6eaaeda0b))


### Bug Fixes

* Complete particle metadata and Python channel inspection ([6f4d1d0](https://github.com/denehoffman/laddu/commit/6f4d1d0107ec372a94598e0fba6c713853759f82))

## [0.30.3](https://github.com/denehoffman/laddu/compare/v0.30.2...v0.30.3) (2026-12-01)


### Features

* Add symbolic linear algebra helpers ([662d2b5](https://github.com/denehoffman/laddu/commit/662d2b5d84c6b99379d9ee9c778b9ca16efc4b78))
* Add symbolic matrix and vector updates ([97b8dd3](https://github.com/denehoffman/laddu/commit/97b8dd30e94d334ced4164747136b932da1f7af3))
* Support NumPy-style expression slicing ([1ca421b](https://github.com/denehoffman/laddu/commit/1ca421ba80250f632a252c10f4d4214449cd9c9b))

## [0.30.2](https://github.com/denehoffman/laddu/compare/v0.30.1...v0.30.2) (2026-11-26)


### Bug Fixes

* **physics:** Correct angular momentum evaluations ([5e8c3fb](https://github.com/denehoffman/laddu/commit/5e8c3fb0f4ff26ae7878a8ba546d00cfaf1c7109))

## [0.30.1](https://github.com/denehoffman/laddu/compare/v0.30.0...v0.30.1) (2026-11-08)


### Bug Fixes

* **fit:** Correct one-ulp roundoff in exported endpoints ([7040e4f](https://github.com/denehoffman/laddu/commit/7040e4f5c416a70a3d3bc62fa59e3b61eadd0b22))
* **fit:** Preserve native endpoints through scaled coordinates ([ad926b2](https://github.com/denehoffman/laddu/commit/ad926b25ec6f1bfd81f7e00325ada2e288d7b575))

## [0.30.0](https://github.com/denehoffman/laddu/compare/v0.29.0...v0.30.0) (2026-11-08)


### ⚠ BREAKING CHANGES

* recover invalid likelihood trials and retain bootstrap outcomes

### Bug Fixes

* Recover invalid likelihood trials and retain bootstrap outcomes ([a92a46c](https://github.com/denehoffman/laddu/commit/a92a46c6449ecbcad022dec2722a906194995df4))

## [0.29.0](https://github.com/denehoffman/laddu/compare/v0.28.1...v0.29.0) (2026-11-03)


### ⚠ BREAKING CHANGES

* **bootstrap:** the public Rust Python-binding helpers read_parquet and read_root now require bootstrap_groups and bootstrap_namespace arguments.

### Features

* **bootstrap:** Optionally return native replica fit results ([c54e55b](https://github.com/denehoffman/laddu/commit/c54e55b2e806d4cb25d4e11f860fe4ec9fb750b2))
* **bootstrap:** Support exact integer groups through dataset keywords ([4ff1b07](https://github.com/denehoffman/laddu/commit/4ff1b07302add5afe485f21396d234ea188e40c1))


### Bug Fixes

* **bootstrap:** Mark grouped dataset readers as a breaking Rust API change ([5faeb47](https://github.com/denehoffman/laddu/commit/5faeb4701b45167ffebb3ba424cd4396a888ab0e))
* **bootstrap:** Omit zero-multiplicity groups before likelihood validation ([dcb434c](https://github.com/denehoffman/laddu/commit/dcb434c3a7962df7a08e088d55f7f11daac3b5a8))
* **docs:** Avoid release optimization in Read the Docs builds ([3af3c36](https://github.com/denehoffman/laddu/commit/3af3c363668ff04c8a439434c9d18d82ddae9eaa))

## [0.28.1](https://github.com/denehoffman/laddu/compare/v0.28.0...v0.28.1) (2026-10-24)


### Bug Fixes

* Update ganesh and require full release CI ([cf4ebaf](https://github.com/denehoffman/laddu/commit/cf4ebafe0464b9f61ad25ec8a9fc7d2648da9773))

## [0.28.0](https://github.com/denehoffman/laddu/compare/v0.27.0...v0.28.0) (2026-10-16)


### ⚠ BREAKING CHANGES

* **deps:** The re-exported Ganesh LineSearch trait now requires search_from. More-Thuente step expansion and upper-limit acceptance follow the corrected upstream behavior.

### Bug Fixes

* **deps:** Bump ganesh to 0.29.0 ([d72589d](https://github.com/denehoffman/laddu/commit/d72589dd5836b1a02e08c8109de543d1d864f9fe))

## [0.27.0](https://github.com/denehoffman/laddu/compare/v0.26.0...v0.27.0) (2026-10-15)


### ⚠ BREAKING CHANGES

* **likelihood:** likelihood objectives and gradients now use -2 ln L. Custom likelihood terms must use the same convention. Artifacts from the previous convention remain readable but cannot bind to the new likelihood identities.

### Features

* Expose ganesh controls and Python crate version ([1a5ff67](https://github.com/denehoffman/laddu/commit/1a5ff67c8f8b43718a33455e59ec44caa9321f1e))
* **likelihood:** Use minus-two log-likelihood convention ([f722bf7](https://github.com/denehoffman/laddu/commit/f722bf7c3479f747138a91f63cacc75670669c94))


### Bug Fixes

* **ci:** Install actionlint from its verified release ([4721aab](https://github.com/denehoffman/laddu/commit/4721aab8b7ea45049b3a4561955798c7991898bf))

## [0.26.0](https://github.com/denehoffman/laddu/compare/v0.25.0...v0.26.0) (2026-10-08)


### ⚠ BREAKING CHANGES

* **data:** Rust generation configurations include optional index configuration and implement Clone instead of Copy. ColumnType now includes an Integer variant, requiring updates to exhaustive matches.
* **io:** Dataset.write_to returns WriteResult and defaults to sharded output under MPI. LadduDataError gains an External variant.

### Features

* **data:** Add exact integer columns and batched expression evaluation ([db49c7c](https://github.com/denehoffman/laddu/commit/db49c7ce3840dd087fdf4e06029bd80485523e34))
* **io:** Add Python format specs and universal dataset streaming ([9a8d510](https://github.com/denehoffman/laddu/commit/9a8d5103561f5191817dbe203260084d141f7a70))


### Bug Fixes

* **ci:** Install mpi4py for Python development checks ([00f4499](https://github.com/denehoffman/laddu/commit/00f44991c3aabbd4b7eb8f7e15968bc80ac08247))


### Performance Improvements

* **benchmarks:** Add generated CPU workflow baselines ([30eabf7](https://github.com/denehoffman/laddu/commit/30eabf7883a147fde9d40583941eee5cb40548e7))
* **likelihood:** Bound temporary replica yield preparation ([daa9987](https://github.com/denehoffman/laddu/commit/daa99871325768f9848d5a6293fa41a44f6c3033))
* **likelihood:** Share cross-section total and projection evaluation ([22e2969](https://github.com/denehoffman/laddu/commit/22e2969b9b9f99a5e0bf1f68c7a4aaf38bbc4544))
* **runtime:** Reuse CPU event-block workspaces across tiles ([43bbfa3](https://github.com/denehoffman/laddu/commit/43bbfa36c620bf8eb832f85a85b2d42a8aeaca3d))

## [0.25.0](https://github.com/denehoffman/laddu/compare/v0.24.1...v0.25.0) (2026-10-01)


### ⚠ BREAKING CHANGES

* **compiler:** Model compilation now uses greedy extraction unless an exact solver timeout is explicitly configured.

### Features

* **compiler:** Default to greedy extraction ([4f75200](https://github.com/denehoffman/laddu/commit/4f75200c7d6365526be0b1ea96833729de05ee20))

## [0.24.1](https://github.com/denehoffman/laddu/compare/v0.24.0...v0.24.1) (2026-09-30)


### Bug Fixes

* **fit:** Use fixed-size chunks to decode artifact payloads ([dbeb8da](https://github.com/denehoffman/laddu/commit/dbeb8dae1747311a1403870da8addd6d0a67c3ad))
* **projections:** Reuse component preparation across streamed bootstrap draws ([1392db2](https://github.com/denehoffman/laddu/commit/1392db22a9da4bc5a663d6dbcaf5efa5448ac74d))

## [0.24.0](https://github.com/denehoffman/laddu/compare/v0.23.0...v0.24.0) (2026-09-29)


### ⚠ BREAKING CHANGES

* Minimum supported Rust version is now 1.96.0.
* **cas:** rebuild optimizer and support tensor scalar arithmetic
* **cross-section:** make fitted intensity the sole API
* **python:** expose cross-section and fit artifact workflows
* **fit:** add versioned fit artifacts and model binding
* **cross-section:** add typed yields and uncertainty budgets

### Features

* Add bounded joint histograms ([f94afbd](https://github.com/denehoffman/laddu/commit/f94afbdbfd6920ed35cf337197db27e4b6b98637))
* Add cross-section diagnostics and central yield projections ([a977300](https://github.com/denehoffman/laddu/commit/a9773001956087fe11deab1cc1fa3f165c01e1f6))
* Add model-only component yield projections ([7f6caa4](https://github.com/denehoffman/laddu/commit/7f6caa479c5df1c4ce8c31964aebfbdc36def609))
* **analysis:** Add dataset histograms and scalar yields ([4f71fbd](https://github.com/denehoffman/laddu/commit/4f71fbdee96487ac4ee995bba129a70e659f0d8f))
* **analysis:** Add weighted diagnostics and expressive edges ([b5ec9d8](https://github.com/denehoffman/laddu/commit/b5ec9d8c6e27fd9ba15ebd8deec73c56d208f9fd))
* **analysis:** Batch scalar yield totals ([3c0969b](https://github.com/denehoffman/laddu/commit/3c0969bdcf2b1ad539455a29a79050825692995a))
* **analysis:** Share bootstrap total preparation ([8b6cac8](https://github.com/denehoffman/laddu/commit/8b6cac84ed6553fda07a6511b34671d4509fa22d))
* **cas:** Rebuild optimizer and support tensor scalar arithmetic ([fd93daa](https://github.com/denehoffman/laddu/commit/fd93daabd445abcc2e85e345b91caa1be0b5fa77))
* **cross-section:** Add typed yields and uncertainty budgets ([8d0dbe6](https://github.com/denehoffman/laddu/commit/8d0dbe6fe0ec208eb37a3ed53289501dde5f05b5))
* **cross-section:** Bound integral preparation retention ([99b91c4](https://github.com/denehoffman/laddu/commit/99b91c496ef7290f6e808efd9b252c79ad60d1da))
* **cross-section:** Make fitted intensity the sole API ([9fd4e13](https://github.com/denehoffman/laddu/commit/9fd4e13beb0c8886f66ad341183d039221c54193))
* **fit:** Add versioned fit artifacts and model binding ([648fb3e](https://github.com/denehoffman/laddu/commit/648fb3e16064eaeb9e94854745c6c832307efa9c))
* **likelihood:** Add reference-corrected yields ([f500f71](https://github.com/denehoffman/laddu/commit/f500f7132edc4d68192be28b940a369b50370421))
* **likelihood:** Preserve paired ensemble projections and arithmetic ([e402978](https://github.com/denehoffman/laddu/commit/e4029785f90d83518a0cd4e600b47da8bd86cf53))
* **python:** Add complex parameter shorthand ([cb70a9c](https://github.com/denehoffman/laddu/commit/cb70a9c75be07aef0fc1144c165334a2710a17a8))
* **python:** Expose cross-section and fit artifact workflows ([a77b223](https://github.com/denehoffman/laddu/commit/a77b2234d3dc8fbe1b08a3ce7325879c29110cc7))
* Unify histogram arithmetic and binning ([ba9289a](https://github.com/denehoffman/laddu/commit/ba9289ab1d60b60a2a6b3c7bf120770f1e5dd205))


### Bug Fixes

* **cross-section:** Aggregate combined integral limits ([3578b24](https://github.com/denehoffman/laddu/commit/3578b24150b379e563e83f0320474590d9347d1e))
* **cross-section:** Evict retained integrals on budget pressure ([94da018](https://github.com/denehoffman/laddu/commit/94da018f6b3471a380a357aebb6024b610044c6c))
* **docs:** Exclude gitignored local sources ([efbb0d3](https://github.com/denehoffman/laddu/commit/efbb0d386b390a48b518663ba290aafbe2a3a78a))
* **expr:** Document matrix conjugation panic invariant ([a758db8](https://github.com/denehoffman/laddu/commit/a758db84c281c6989f8014c0a823785cade0e823))
* Support tensor conjugation and Python 3.11 docs ([3967e13](https://github.com/denehoffman/laddu/commit/3967e1323b7a45f2b3da335855e0f09adc61ddce))


### Miscellaneous Chores

* Prepare release checks and update dependencies ([9ca0da5](https://github.com/denehoffman/laddu/commit/9ca0da513e9e334bb8e9b58af40bbcb0b452e7a1))

## [0.23.0](https://github.com/denehoffman/laddu/compare/v0.22.0...v0.23.0) (2026-08-29)


### ⚠ BREAKING CHANGES

* **parameters:** Replace compiled-model and expression-graph fix/free APIs with atomic parameter updates. Remove Python Model.fix and Model.free.

### Features

* **parameters:** Add model parameter updates and inspection ([b36ad17](https://github.com/denehoffman/laddu/commit/b36ad17a11ee79d7154508b3f771f8328e508629))

## [0.22.0](https://github.com/denehoffman/laddu/compare/v0.21.6...v0.22.0) (2026-08-28)


### ⚠ BREAKING CHANGES

* **amplitudes:** remove built-in Kopf amplitudes

### Code Refactoring

* **amplitudes:** Remove built-in Kopf amplitudes ([d3951d9](https://github.com/denehoffman/laddu/commit/d3951d964d5974e75a4523a8899c0073ae342cd5))

## [0.21.6](https://github.com/denehoffman/laddu/compare/v0.21.5...v0.21.6) (2026-08-28)


### Features

* **amplitudes:** Support expression-valued barrier scales ([6ff8d17](https://github.com/denehoffman/laddu/commit/6ff8d171a3a105e091f2d0c150b3ab4aca85dbfc))
* **python:** Evaluate scalar models without a dataset ([f7fecb3](https://github.com/denehoffman/laddu/commit/f7fecb3e984c44d6b27b5f0687a906f5b7690d93))


### Bug Fixes

* **runtime:** Gate CPU test patterns on wgpu support ([bbb0e1f](https://github.com/denehoffman/laddu/commit/bbb0e1fcd1465b91e7ac0285a3b8ea4e16c6b75a))


### Performance Improvements

* **runtime:** Cache CPU plans to reuse JIT compilations ([084031a](https://github.com/denehoffman/laddu/commit/084031afd82c0422347a875ffd106697098287b9))

## [0.21.5](https://github.com/denehoffman/laddu/compare/v0.21.4...v0.21.5) (2026-08-26)


### Features

* **execution:** Add multi-output queries and structured WGPU runtime ([c562cd3](https://github.com/denehoffman/laddu/commit/c562cd310ec36480af1ea2b916b6bd699ea22573))
* **likelihood:** Support combined projection sets ([282bdff](https://github.com/denehoffman/laddu/commit/282bdff16190ff302e8282e7fce0b2914957751c))
* **projections:** Add single-member projection sets ([7badf21](https://github.com/denehoffman/laddu/commit/7badf215485a3441a716fb207ce66979b7ee0afe))


### Performance Improvements

* **projections:** Deduplicate canonical selections ([8d903aa](https://github.com/denehoffman/laddu/commit/8d903aa582afe8087d80846ee6badf049fa7a532))
* **projections:** Establish deterministic benchmark baseline ([16c806e](https://github.com/denehoffman/laddu/commit/16c806efa2d8ffc5e293b89196fa30ef1fa0d747))
* **projections:** Parallelize prepared event rows ([7251fe6](https://github.com/denehoffman/laddu/commit/7251fe622fbdcfaa6c82f226539c9634566a89fb))
* **projections:** Reuse bin assignments during accumulation ([4c32479](https://github.com/denehoffman/laddu/commit/4c324792d888a9e11ad5633ceef3474337f1afe3))
* **projections:** Reuse prepared blocks across differential draws ([edaae58](https://github.com/denehoffman/laddu/commit/edaae581762f601159be5a613e49bb43212615ef))

## [0.21.4](https://github.com/denehoffman/laddu/compare/v0.21.3...v0.21.4) (2026-08-19)


### Features

* Add `Dataset.from_batches` to enable downstream crates with Python bindings to implement their own readers ([df237a7](https://github.com/denehoffman/laddu/commit/df237a769ea2eb6a2f23d8531f97549d6434a945))

## [0.21.3](https://github.com/denehoffman/laddu/compare/v0.21.2...v0.21.3) (2026-08-18)


### Features

* Refine serialization pipeline for generated scalars ([4a16622](https://github.com/denehoffman/laddu/commit/4a16622f5ad05ec36a07d3e71e7280ecd8f7bd21))

## [0.21.2](https://github.com/denehoffman/laddu/compare/v0.21.1...v0.21.2) (2026-08-17)


### Features

* Classify free-parameter validation errors ([9599be9](https://github.com/denehoffman/laddu/commit/9599be95e203a1a7b51dd0c907eaf645658255cf))
* **data:** Harden batch I/O and memory planning ([29e4ded](https://github.com/denehoffman/laddu/commit/29e4dedbab40eaf5efbd0962cce2414870dbf8ec))
* **generation:** Add proven phase-space envelope support ([d5d3f30](https://github.com/denehoffman/laddu/commit/d5d3f303000bd452b99ce80c3b4fc9798a533d96))
* **generation:** Add proven phase-space rejection envelopes ([3b246ea](https://github.com/denehoffman/laddu/commit/3b246eaa36ac6e03d5ed42e5a6bcdf4f7ba5ef1d))
* **generation:** Tighten proven envelopes with branch and bound ([b6681bc](https://github.com/denehoffman/laddu/commit/b6681bc07251e31784e16124ec21711de6660c57))
* **kernel:** Expose instruction metadata and check matrix widths ([7e51508](https://github.com/denehoffman/laddu/commit/7e515087bf93827649828f1ac4e2377741169fe2))
* **python:** Add JSON serialization helpers ([ee1ef56](https://github.com/denehoffman/laddu/commit/ee1ef569f6d3f2215949e908da20c77b88530c7d))
* Separate laddu-data into smaller submodules ([e67fdb9](https://github.com/denehoffman/laddu/commit/e67fdb97edb9c2442f6558fe18a5e578c697b663))
* **visualization:** Add expression rendering styles ([dfab904](https://github.com/denehoffman/laddu/commit/dfab9042a1b1a940aa9c002defa8224b883909f1))


### Bug Fixes

* Clippy lints ([bbe9fc8](https://github.com/denehoffman/laddu/commit/bbe9fc8d5c5f1ff8173148f9929822639ef38dfe))
* **data:** Preserve batch lengths during empty and row-based assembly ([ee99827](https://github.com/denehoffman/laddu/commit/ee9982766ca0e42213e0d3253b63f59c7fffa432))
* **ir:** Enforce wrapper-specific kernel IR validation ([0ee3ca7](https://github.com/denehoffman/laddu/commit/0ee3ca7e3b78d4d5eedb621d4e632d06a27af309))
* Replace recursive expression traversal with iterative walks ([a5eeeb9](https://github.com/denehoffman/laddu/commit/a5eeeb99256f15f6c6ea4ec752e3e6d3a8d92cd6))

## [0.21.1](https://github.com/denehoffman/laddu/compare/v0.21.0...v0.21.1) (2026-08-11)


### Features

* **compiler:** Add normalization analysis pass ([cce8b93](https://github.com/denehoffman/laddu/commit/cce8b93cf36a6968d423265f29104a57822751f0))


### Bug Fixes

* **ci:** Handle feature-gated warnings and benchmark triggers ([2f8b91b](https://github.com/denehoffman/laddu/commit/2f8b91b9cbd37097a90664c27ddc703ef52a6d49))


### Performance Improvements

* **runtime:** Optimize transformed likelihood pipelines ([25fe4f3](https://github.com/denehoffman/laddu/commit/25fe4f332fff84698abf2f162841f471a8b61e2f))

## [0.21.0](https://github.com/denehoffman/laddu/compare/v0.20.0...v0.21.0) (2026-08-08)


### ⚠ BREAKING CHANGES

* fit, fit_stochastic, bootstrap_fit, and sample now accept configuration through a keyword-only config argument.
* Multi-argument Python constructors and helpers now require descriptive keyword arguments for non-primary inputs.
* Python likelihood and cross-section constructors now use keyword-only arguments for dataset and normalization inputs.

### Features

* Clarify Python call signatures ([6d42e5d](https://github.com/denehoffman/laddu/commit/6d42e5de6dd5af6fca882068107cf018813f34b5))
* Streamline likelihood optimization ([dc78419](https://github.com/denehoffman/laddu/commit/dc784191344f62d09cb3b990f4ac6803063ad447))
* Support absolute-rate cross sections ([d870c57](https://github.com/denehoffman/laddu/commit/d870c572255bced807d3b5955fe13b875cf7630c))


### Bug Fixes

* **ci:** Avoid unsupported release JSONPath function ([2c3b2cb](https://github.com/denehoffman/laddu/commit/2c3b2cb43dfc0ccbfd20d6c4c813d69d61b88689))
* **ci:** Synchronize workspace releases ([98fe14b](https://github.com/denehoffman/laddu/commit/98fe14bcc3e91f9cdeda5bf956a20d8ebe566d53))
* **release:** Make Rust crates publishable ([ea7918a](https://github.com/denehoffman/laddu/commit/ea7918ad9caafce27ce09b7b974d2bf2040869ab))

## [0.20.0](https://github.com/denehoffman/laddu/compare/v0.19.6...v0.20.0) (2026-07-29)


### ⚠ BREAKING CHANGES

* major rewrite of laddu to use expression trees for amplitudes
* replace legacy laddu code with expression-based rewrite
* remove legacy tree after migration
* make memory budgets first-class
* **physics:** Four-vector constructors, conversions, public fields, and positional arrays now use (E, px, py, pz) order.
* expose direct ganesh fit and generation APIs
* add metadata-aware fitting and closure projections
* **generation:** UnweightedConfig::new now takes only the requested event count, and max_proposals is Option<usize>; use with_max_proposals to opt into a limit.
* **generation:** remove FixedInitialState and InitialStateSampler; initial momentum sources now belong to channel edges and ChannelGenerator::new accepts only a Channel.
* **runtime:** integrate WGPU likelihood execution
* **runtime:** unify execution and likelihood APIs
* **runtime:** unify dataset execution policies
* **runtime:** add full primal CPU JIT
* **expr:** lower complex parameters to expressions
* **likelihood:** port K-matrix NLL benchmark
* **amplitudes:** rename scalar kinematics and Breit-Wigner helpers to the expression-oriented API.
* move Breit-Wigner functions to amplitudes
* **compile:** the default optimizer now runs canonicalization and rewrite passes until graph shape converges, further changing optimized graph shape and operation order.
* **compile:** the default optimizer now reassociates canonical Add/Mul trees and merges exp products, further changing optimized graph shape and floating-point operation order.
* **compile:** expression graphs now include first-class Complex nodes and the default compile pipeline performs aggressive canonicalization/CSE.
* **expr:** rebuild expression graph pipeline
* replace the old laddu implementation with the new typed-kernel rewrite foundation.
* replace Clebsch-Gordan helper API
* redesign channel topology and generation APIs

### Features

* Add assignment operators to Expressions in Rust ([f3f672e](https://github.com/denehoffman/laddu/commit/f3f672ecd4ef7364f8b0797b09e465ebfbdcf0ab))
* Add aux columns to generation and formalize MPI standards for generation ([df80f7c](https://github.com/denehoffman/laddu/commit/df80f7c66f57a6f626459a84d876ee21fc686377))
* Add channel kinematics and p4 event expressions ([d9d4c81](https://github.com/denehoffman/laddu/commit/d9d4c813cdc434c3097ed085a679e82afa3234f9))
* Add channel species and quantum number APIs ([6755359](https://github.com/denehoffman/laddu/commit/6755359af91b0bca370a0f91fa5fbabc2b8fcdd3))
* Add configurable graph visualization ([d1d947e](https://github.com/denehoffman/laddu/commit/d1d947ec7c412930eab3005f5873296c68cd3454))
* Add histogram uncertainty controls ([17ff935](https://github.com/denehoffman/laddu/commit/17ff9351508dd92b158d2dc643b4342d3b43794f))
* Add lazy dataset queries and projections ([fbfde99](https://github.com/denehoffman/laddu/commit/fbfde995b7903e04833b1633cffb9f458d8f6f1d))
* Add manual photoproduction model examples ([40db370](https://github.com/denehoffman/laddu/commit/40db3709000e4dde6577fd13a6f22a92f17e31d8))
* Add metadata-aware fitting and closure projections ([f6d7857](https://github.com/denehoffman/laddu/commit/f6d78577b2c2f6cb6f6d707e58be03e8a9327eca))
* **amplitudes:** Add composable K-matrix amplitudes ([07edf50](https://github.com/denehoffman/laddu/commit/07edf5034a82b9a7d9521ad1cdf54a6ea5af8199))
* **autodiff:** Add forward gradients ([c98dba9](https://github.com/denehoffman/laddu/commit/c98dba948578b4c1d95d98598e5717d7cea671a2))
* **compile:** Add canonical CSE and complex IR ([8c660ca](https://github.com/denehoffman/laddu/commit/8c660ca657c3e52e97e31bcbc6f4caf45740d20c))
* **compile:** Gate norm-sqr expansion by optimizer cost ([ff4b774](https://github.com/denehoffman/laddu/commit/ff4b774cc3df10aae54787ab1c2353b68d145e1d))
* **compile:** Iterate optimizer to fixed point ([3a2b38a](https://github.com/denehoffman/laddu/commit/3a2b38a3971d014967cae59c4a27671f522745e8))
* **compile:** Merge exponential products ([5e91de5](https://github.com/denehoffman/laddu/commit/5e91de5ad9d2a0df6a293d7e6e14bed9bafcf144))
* Derive generation from channel annotations ([ca84552](https://github.com/denehoffman/laddu/commit/ca845525e0eb875aa99a4a08d392fa6019866862))
* Expose direct ganesh fit and generation APIs ([4525a01](https://github.com/denehoffman/laddu/commit/4525a01feac3855232de9a2aad7713336d90dd3c))
* **expr:** Rebuild expression graph pipeline ([fa3a3ed](https://github.com/denehoffman/laddu/commit/fa3a3ed71a1b76f118b41813489d17e0a2f82590))
* **fit:** Accept named initial values and seed walkers ([582e63a](https://github.com/denehoffman/laddu/commit/582e63a11fd7c95dc091f806016d9e8c7bce3f82))
* **fit:** Add generation closure workflow ([4556eaa](https://github.com/denehoffman/laddu/commit/4556eaa4c358ad05beee3482e218354108a75f63))
* **fit:** Integrate ganesh optimization and sampling ([79abcca](https://github.com/denehoffman/laddu/commit/79abcca5e12aa734c2616e93bcce6fc52cf3eed2))
* **generation:** Add channel-driven event generation ([bdc0bd2](https://github.com/denehoffman/laddu/commit/bdc0bd212cbc72cee6637d9ddf78f1db59549737))
* Improve public Rust API ergonomics ([86ce01b](https://github.com/denehoffman/laddu/commit/86ce01b6758e4db875aec021e40d9ed635f02199))
* **likelihood:** Add cached normalized intensity fits ([6b90132](https://github.com/denehoffman/laddu/commit/6b90132584c4a3b7964164b20b8884924c948150))
* **likelihood:** Add cross-section analysis API ([dd34c80](https://github.com/denehoffman/laddu/commit/dd34c80fd7f2e049369d285eeaa2b8c5aa66886d))
* **likelihood:** Support custom additive terms ([1d33285](https://github.com/denehoffman/laddu/commit/1d332858adb80ffe69403a98346db7f4a33c9dd4))
* Major rewrite of laddu to use expression trees for amplitudes ([5774f78](https://github.com/denehoffman/laddu/commit/5774f78b20b7a351222f8bc5e6bba1e154a7566a))
* Make memory budgets first-class ([171e658](https://github.com/denehoffman/laddu/commit/171e658ed8cc1a69330f9a68d488e3061e498a55))
* Periodic parameters, objectives, and a between query, as well as organizational changes to prepare for Python API ([b1e004f](https://github.com/denehoffman/laddu/commit/b1e004f1aa0b8c16075bbb1e19c580377ecc3317))
* **physics:** Unify four-vector component order ([ad50eca](https://github.com/denehoffman/laddu/commit/ad50eca17b6a3e992494deb6b2794a8acd6e97dc))
* **python:** Add native package ecosystem ([20df1fb](https://github.com/denehoffman/laddu/commit/20df1fbad711534e84564040bef5b659c2a034a1))
* **quantum:** Expose selection rules in Python ([9091f5b](https://github.com/denehoffman/laddu/commit/9091f5b551ef87b300835cb800051fbc9ef5efc8))
* Redesign channel topology and generation APIs ([9d3e3a4](https://github.com/denehoffman/laddu/commit/9d3e3a44467a6ac14192e064430b1e4932770714))
* Replace Clebsch-Gordan helper API ([5aa660b](https://github.com/denehoffman/laddu/commit/5aa660bf28aaf9dbafb22cc7a98481c3394516aa))
* Replace legacy laddu code with expression-based rewrite ([1ccc1a3](https://github.com/denehoffman/laddu/commit/1ccc1a3c000adcd7d8e41182bcc8f0b72401b0cc))
* **runtime:** Add dataset-resident event caches ([fa52ebc](https://github.com/denehoffman/laddu/commit/fa52ebcdf2c52c544a1f79b2e7fc96a73b1793a3))
* **runtime:** Add full primal CPU JIT ([58c40c9](https://github.com/denehoffman/laddu/commit/58c40c942b49ca4c4502165bdc5d8ace4c80fa08))
* **runtime:** Add JIT gradient execution ([4ec096a](https://github.com/denehoffman/laddu/commit/4ec096a757750a9879fda1c99def667bcbda6db5))
* **runtime:** Integrate WGPU likelihood execution ([05673fc](https://github.com/denehoffman/laddu/commit/05673fcee7dc5e44c7bac952e0681d630ca94f11))
* **runtime:** Unify dataset execution policies ([3c85961](https://github.com/denehoffman/laddu/commit/3c85961909dab88f82cb2ff2d37171dc6e2c5408))
* Start breaking laddu kernel rewrite ([8051e64](https://github.com/denehoffman/laddu/commit/8051e6444bba62877abdb62c2a06fbd002a0334d))
* Update K-matrix benchmark to include all current evaluator pathways ([ceecc2d](https://github.com/denehoffman/laddu/commit/ceecc2ddeae3f57099f80f5e1c8f3eaa5933a50d))
* Update quantum helpers to use typed inputs, remove Wigner3J amplitude, add operation overloads for M, Charge, and Parity and orbital_parity for L ([3d979ca](https://github.com/denehoffman/laddu/commit/3d979cacc4b348a7aaa744ec0dd738e38e4ce446))
* **wgpu:** Add scalar gradient reductions ([9061b6a](https://github.com/denehoffman/laddu/commit/9061b6a3920253add7ee36c37d908501ebeb6253))


### Bug Fixes

* Clean up benchmarks, tests, and a few other gradient-related spots ([612376b](https://github.com/denehoffman/laddu/commit/612376bbbde51b86e28c143e14a55dceaebc716e))
* Clear clippy lints, especially Errors/Panics sections in docstrings ([2f998db](https://github.com/denehoffman/laddu/commit/2f998db89faeeed9ed70822c3a1d25081873e1b1))
* **python:** Improve generated type stubs ([35edd26](https://github.com/denehoffman/laddu/commit/35edd26ab72de8080475280cac7a30d22af8114b))
* Reorganize all crates and provide convenience methods for dealing with parameters ([1751265](https://github.com/denehoffman/laddu/commit/1751265ba5473cad0a92eedbde6286afe60c8b92))


### Performance Improvements

* **generation:** Accelerate adaptive event sampling ([c978429](https://github.com/denehoffman/laddu/commit/c9784296cb89c2d1618a4336f741ab2f0d59b141))
* **likelihood:** Port K-matrix NLL benchmark ([05d213d](https://github.com/denehoffman/laddu/commit/05d213d8d10ac73b8311af7a6c13e01395f2334d))
* **runtime:** Cache selected solve rows ([a613067](https://github.com/denehoffman/laddu/commit/a613067cfa345442918069f5cdd41d9acbd86b09))
* **runtime:** Execute scalar graphs with typed tape ([b5eac31](https://github.com/denehoffman/laddu/commit/b5eac31bb0e70a16954de6e9bd0831e1a142ac07))
* **runtime:** Reuse f32 gradient kernels ([d03118c](https://github.com/denehoffman/laddu/commit/d03118cd3ba5302ac991eaac88ec9233cfe9d507))
* **runtime:** Validate caches once per batch ([11316f4](https://github.com/denehoffman/laddu/commit/11316f42d112db4fb350a96a9a9084d2b60b68df))


### Miscellaneous Chores

* Remove legacy tree after migration ([cf43319](https://github.com/denehoffman/laddu/commit/cf43319bbee4357e2697857bdb2be69edfd10a83))


### Code Refactoring

* **expr:** Lower complex parameters to expressions ([5c528d2](https://github.com/denehoffman/laddu/commit/5c528d28aeb1afeb6678e76a8c329ad9f8efa453))
* Move Breit-Wigner functions to amplitudes ([e990266](https://github.com/denehoffman/laddu/commit/e990266160ff779928411a73358b6c906b4a6a02))
* **runtime:** Unify execution and likelihood APIs ([758b038](https://github.com/denehoffman/laddu/commit/758b03884caa0d690fb9beaa9f2e270c72c24a81))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * laddu-amplitudes bumped from 0.19.6 to 0.20.0
    * laddu-autodiff bumped from 0.19.6 to 0.20.0
    * laddu-compile bumped from 0.19.6 to 0.20.0
    * laddu-data bumped from 0.19.6 to 0.20.0
    * laddu-expr bumped from 0.19.6 to 0.20.0
    * laddu-fit bumped from 0.19.6 to 0.20.0
    * laddu-generation bumped from 0.19.6 to 0.20.0
    * laddu-kernel bumped from 0.19.6 to 0.20.0
    * laddu-likelihood bumped from 0.19.6 to 0.20.0
    * laddu-physics bumped from 0.19.6 to 0.20.0
    * laddu-runtime bumped from 0.19.6 to 0.20.0
    * laddu-wgpu bumped from 0.19.6 to 0.20.0

## [0.19.6](https://github.com/denehoffman/laddu/compare/v0.19.5...v0.19.6) (2026-05-22)


### Bug Fixes

* Use truncated t distributions in generation ([3961faf](https://github.com/denehoffman/laddu/commit/3961fafe40d56b75eb20be294760a3ce91b328e8))

## [0.19.5](https://github.com/denehoffman/laddu/compare/v0.19.4...v0.19.5) (2026-05-21)


### Bug Fixes

* Generating Mandelstam-t from an exponential distribution produced unphysical (positive) values due to sign error ([f221a71](https://github.com/denehoffman/laddu/commit/f221a7188c7ad6aca2cbdd49bcc779f3200ad2be))

## [0.19.4](https://github.com/denehoffman/laddu/compare/v0.19.3...v0.19.4) (2026-05-21)


### Features

* Add checked/unchecked versions of particle properties ([865d269](https://github.com/denehoffman/laddu/commit/865d2698ecc140950475ab1e4167792168130b85))


### Bug Fixes

* Remove production frame selection ([09a548e](https://github.com/denehoffman/laddu/commit/09a548e68f93d047e9ba890e33c488751cd40127))

## [0.19.3](https://github.com/denehoffman/laddu/compare/v0.19.2...v0.19.3) (2026-05-21)


### Features

* Add expression rejection sampling ([1b57229](https://github.com/denehoffman/laddu/commit/1b57229073948ae35de7e0f2b65e6d0653058f10))
* Add production vertex reaction API ([f9c0c70](https://github.com/denehoffman/laddu/commit/f9c0c70353a606d76ff2989b1d972f7f209fe856))

## [0.19.2](https://github.com/denehoffman/laddu/compare/v0.19.1...v0.19.2) (2026-05-19)


### Bug Fixes

* Handle reused amplitude use sites in NLL ([6bc45c8](https://github.com/denehoffman/laddu/commit/6bc45c896536d010ae6db06dda1f0f3bcbb5507d))

## [0.19.1](https://github.com/denehoffman/laddu/compare/v0.19.0...v0.19.1) (2026-05-18)


### Features

* Add selection rules and more complex quantum state handling, plus a few minor renames and API changes ([6922866](https://github.com/denehoffman/laddu/commit/6922866998d1fa0c8114efc3abb862b155a77baa))
* Simplify helicity surface, add python API for quantum numbers ([01a95c2](https://github.com/denehoffman/laddu/commit/01a95c29d4e518c46894435e0b5a65e8c8fff274))


### Bug Fixes

* Correct parameter behavior in complex likelihood expressions ([6bdab33](https://github.com/denehoffman/laddu/commit/6bdab333ed7412ce152d4474647feaafcd33a4cd))

## [0.19.0](https://github.com/denehoffman/laddu/compare/v0.18.0...v0.19.0) (2026-05-07)


### ⚠ BREAKING CHANGES

* split core amplitude module
* share dataset storage for derived views
* stream dataset event iteration
* replace amplitude names with tags
* expose canonical parameter maps
* add explicit dataset column mutation APIs
* clarify dataset event APIs
* make dataset access explicit
* redesign generation particle API
* gate mandelstam by reaction topology
* query reaction particles by id

### Features

* Add appendable dataset api ([14d7b51](https://github.com/denehoffman/laddu/commit/14d7b51ffb88f509c226c85707671c89d307fc21))
* Add deterministic generated batch iterator ([5e7f7e3](https://github.com/denehoffman/laddu/commit/5e7f7e322f8c798b1c0085dd1dde88a55625e609))
* Add explicit dataset column mutation APIs ([0c2ac58](https://github.com/denehoffman/laddu/commit/0c2ac58c9b2a9dc2804c4ce6cd52fc338a44a92f))
* Add fixed-envelope rejection sampler ([6c7b5f0](https://github.com/denehoffman/laddu/commit/6c7b5f071337f7a7bc0e805a35c90abae470f254))
* Add generated batch metadata ([656fdfa](https://github.com/denehoffman/laddu/commit/656fdfa947d09a346c30346d143bf7e6c179ad91))
* Add generated layout query helpers ([490f8f3](https://github.com/denehoffman/laddu/commit/490f8f34e0c9ec54a79132f261d32c4872c129c5))
* Add generated p4 storage projection ([c9285b0](https://github.com/denehoffman/laddu/commit/c9285b04f0c8fc822f1317639d89d371b641762a))
* Add generated particle layout ids ([533ed3d](https://github.com/denehoffman/laddu/commit/533ed3dd43eb6dfb17f976ca33ed0d610c2114d0))
* Add generated particle species metadata ([e8bc310](https://github.com/denehoffman/laddu/commit/e8bc3109400af5c4ee7a4bab34b756d7d9ea4744))
* Add generation crate to workspace ([aa19e3f](https://github.com/denehoffman/laddu/commit/aa19e3ff9c5fb716a5c0767b57fb9a5ad3837869))
* Add index and __iter__ to Python ParameterMap ([1ce8d3f](https://github.com/denehoffman/laddu/commit/1ce8d3f1393a5ebc5c9bbd648927a77433dad5a9))
* Add reusable histogram api ([30c11b0](https://github.com/denehoffman/laddu/commit/30c11b08990cf63b1c465be916925d51ddcc8559))
* Add vertex layouts to generation ([2cecde7](https://github.com/denehoffman/laddu/commit/2cecde7991273590e669db678e90e1e77d2f82ca))
* Clarify dataset event APIs ([ea99bad](https://github.com/denehoffman/laddu/commit/ea99bad056f5adda8a105aaac46b6d78ba84aa28))
* Expose canonical parameter maps ([4f54cf3](https://github.com/denehoffman/laddu/commit/4f54cf30d7f053d3ea0ddfab629bd16c565c7c8e))
* Expose decay reaction in Python ([56848f5](https://github.com/denehoffman/laddu/commit/56848f5a2654a377521f5a2e22e01dd4f4ffeeac))
* Expose generation bindings to python ([c2d1a5a](https://github.com/denehoffman/laddu/commit/c2d1a5a7b2ccba6ae962c2169c9c18ae2483f5b7))
* Expose python from_columns ([2d79d46](https://github.com/denehoffman/laddu/commit/2d79d4646cbc9eb2ee71868554fa423836da3b59))
* First step of reorganization pass, moved laddu-core into smaller submodules and updated cargo fmt settings ([13f7a24](https://github.com/denehoffman/laddu/commit/13f7a24fd2c70adf5221ba36830455ceb49cfaa8))
* Gate mandelstam by reaction topology ([5e88f33](https://github.com/denehoffman/laddu/commit/5e88f33a6a96407fc17184830cc56f8ab8c3369d))
* Make dataset access explicit ([7c003d4](https://github.com/denehoffman/laddu/commit/7c003d460ad87da00dffef2e80d3de2e8bda5ad4))
* More reorganization, laddu-extensions no longer exports any PyO3 ([ff2c9b7](https://github.com/denehoffman/laddu/commit/ff2c9b7426c571797e414c7d5313115c16603ef3))
* Query reaction particles by id ([a7a2938](https://github.com/denehoffman/laddu/commit/a7a29385cfe84cef3198aa71c090b3f3c2c5a86e))
* Redesign generation particle API ([48a9857](https://github.com/denehoffman/laddu/commit/48a9857f6db59b530f2de2434aa7420b60dc4a57))
* Replace amplitude names with tags ([93b2dde](https://github.com/denehoffman/laddu/commit/93b2dde9ed0f85212d653c95d029ea78b4beebfa))
* Share dataset storage for derived views ([09a0f34](https://github.com/denehoffman/laddu/commit/09a0f34a5a1c0928137570a8e87ad0a04c05ef8f))
* Split reaction graph from topology ([fad69bf](https://github.com/denehoffman/laddu/commit/fad69bf93a75c120a7277191a74e7ff28636d34f))
* Stream dataset event iteration ([3f9647f](https://github.com/denehoffman/laddu/commit/3f9647f59da30df6f34b05aba150383bb96da7ec))


### Bug Fixes

* Add matplotlib as dev-dependency and fix ty errors ([4d279a3](https://github.com/denehoffman/laddu/commit/4d279a371d3c43758a38033b2b402c60c863b639))
* Adjust feature gate to pass CI ([dc0b5d4](https://github.com/denehoffman/laddu/commit/dc0b5d4baedb49ea995c0f9f1a1497927d339bae))
* Align python api parity ([d6f8ab8](https://github.com/denehoffman/laddu/commit/d6f8ab89eed283a7bf43fb3cb0368fab914d344c))
* Change brackets to parentheses ([699b500](https://github.com/denehoffman/laddu/commit/699b5007aa8de2c6222a749db59b7eb5109aaec0))
* Correct feature gate in tests ([5948e6b](https://github.com/denehoffman/laddu/commit/5948e6b9a2f70c25051ea2268a835e81d6f5a4f1))
* Remove microbenchmarks from CI ([37157d8](https://github.com/denehoffman/laddu/commit/37157d8decf7756e3da89180f9c187a7b9c92679))
* Update check-mpi script ([168efcc](https://github.com/denehoffman/laddu/commit/168efccfa84725fb8635636b138a8f7a3c09a074))
* Update example_1 to handle some of the newer syntax ([61a42f0](https://github.com/denehoffman/laddu/commit/61a42f079fa1d7a17a5be41abd3b0d7dfe126dd2))
* Update non-rayon call to removed method in precompute ([574a3d5](https://github.com/denehoffman/laddu/commit/574a3d5a2e48023db802f4fbc9470009458c00cb))


### Performance Improvements

* Simplify expression identities ([f153875](https://github.com/denehoffman/laddu/commit/f1538755575d4128fc6ed4f2b6855ed49c174d5c))


### Code Refactoring

* Split core amplitude module ([add6e70](https://github.com/denehoffman/laddu/commit/add6e70bbfafe7721ada82457998ec100eaf443f))

## [0.18.0](https://github.com/denehoffman/laddu/compare/v0.17.1...v0.18.0) (2026-04-22)


### ⚠ BREAKING CHANGES

* **common:** add automatic parameter naming methods to common amplitudes
* overhaul parameter fixing/freeing/renaming

### Features

* Add metadata to Parameters and remove ParameterLike wrapper type ([bf38895](https://github.com/denehoffman/laddu/commit/bf3889545a0216f338b02d1b26499abde1a57862))
* **common:** Add automatic parameter naming methods to common amplitudes ([dd1f981](https://github.com/denehoffman/laddu/commit/dd1f9813a060640f0ff2c6aaf950a085a046d712))
* First draft of parameter with interior mutability and shared references ([fed640b](https://github.com/denehoffman/laddu/commit/fed640b0660d4923a41663c4e6e9dad7bad7a76b))
* Implement constant conversion for expressions ([52386dd](https://github.com/denehoffman/laddu/commit/52386dd377e620eb94c4a7c810f0a05097e91aa7))
* Let set_threads and threads take None as an argument equivalent to 0 ([c5ad5aa](https://github.com/denehoffman/laddu/commit/c5ad5aa2c29c8c049b06d98546e39762eee2c2b3))
* Overhaul parameter fixing/freeing/renaming ([a58275a](https://github.com/denehoffman/laddu/commit/a58275a0e7c4c194d65edbd8bbdc5d3d5c4bac71))


### Bug Fixes

* Make parameter name outputs immutable tuples instead of lists ([e025ff1](https://github.com/denehoffman/laddu/commit/e025ff19afbfc1a8017bf141c2dd50b038e1955b))

## [0.17.1](https://github.com/denehoffman/laddu/compare/v0.17.0...v0.17.1) (2026-04-20)


### Bug Fixes

* Make orthogonality conditions less strict ([88d1cc7](https://github.com/denehoffman/laddu/commit/88d1cc7c4783c948cddb981eb75af8b1f584a294))

## [0.17.0](https://github.com/denehoffman/laddu/compare/v0.16.1...v0.17.0) (2026-04-19)


### ⚠ BREAKING CHANGES

* the normalization of standard relativistic Breit-Wigner amplitude is now unity.

### Features

* Rework kinematics API to allow for full Helicity/Canonical coupling terms, and other changes and improvements ([d6d49a5](https://github.com/denehoffman/laddu/commit/d6d49a5a66da6119b286c73637951954d77c2efb))

## [0.16.1](https://github.com/denehoffman/laddu/compare/v0.16.0...v0.16.1) (2026-04-10)


### Bug Fixes

* Ensure evaluators always use internal fixed parameter counts ([a9f4be0](https://github.com/denehoffman/laddu/commit/a9f4be07574f9d4341be640ca78e7f144c3f8c9c))

## [0.16.0](https://github.com/denehoffman/laddu/compare/v0.15.0...v0.16.0) (2026-04-08)


### ⚠ BREAKING CHANGES

* Renames NLL projection APIs in Rust and Python to weights-focused names and removes old method names.

### Features

* Large updates to main APIs and backend performance/memory ([a9049ba](https://github.com/denehoffman/laddu/commit/a9049ba51c324a9ca7abaec2395d03c2722c4e9d))

## [0.15.0](https://github.com/denehoffman/laddu/compare/v0.14.1...v0.15.0) (2026-02-10)


### ⚠ BREAKING CHANGES

* change `Variable` trait methods to operate on `&Dataset` rather than `&Arc<Dataset>`

### Features

* Add 'threads' argument to pretty much everything in Python API ([ed5502a](https://github.com/denehoffman/laddu/commit/ed5502a97e20483caf26d6b4a3361db4bb2ad01a))
* Add `__radd__` implementations wherever `__add__` is implemented ([150c068](https://github.com/denehoffman/laddu/commit/150c06853f653fe12952a1cc2b312f274506c12c))
* Add `__sub__`, `__rsub__`, and `__neg__` implementations to Python `Vector3` and `Vector4` ([59367c0](https://github.com/denehoffman/laddu/commit/59367c095b4e8fb4ed61b167abf915f2a9dcc240))
* Add `BinnedGuideTerm` under new `experimental` module ([8d0c626](https://github.com/denehoffman/laddu/commit/8d0c626ffb14980ecf60155cd15eebc7fe94ff13))
* Add `conj` operator to `Amplitude`s and `Expression`s ([62dfe28](https://github.com/denehoffman/laddu/commit/62dfe28c044c41deb9542b8390c35874fe51c691))
* Add `Dataset::weighted_bootstrap` ([9f638fb](https://github.com/denehoffman/laddu/commit/9f638fbd3a1af9b8784ff3a647d73314a18aa717))
* Add `Debug` and `Display` to every `Variable` (and require them for new ones) ([ab8ec68](https://github.com/denehoffman/laddu/commit/ab8ec682aa82c1f28dfb5e0e57ec4f20db323855))
* Add `evaluate(Variable)` method to `Dataset` and `Event` ([764bd7f](https://github.com/denehoffman/laddu/commit/764bd7f49df4000700a926d91d9a699586b55737))
* Add `NLL::project_with` to do projecting and isolation in one step ([38a495c](https://github.com/denehoffman/laddu/commit/38a495c7a05280d08242e1e13304fe7143d4d5e5))
* Add `PhaseSpaceFactor` amplitude ([a439b99](https://github.com/denehoffman/laddu/commit/a439b9910ad443369e7686898ed0cdc0214dd834))
* Add `PiecewiseScalar`, `PiecewiseComplexScalar`, and `PiecewisePolarComplexScalar` amplitudes ([dd1f657](https://github.com/denehoffman/laddu/commit/dd1f657b215392e67d81637fdc6e06a3eee0f46a))
* Add `PolPhase` amplitude ([07ebd06](https://github.com/denehoffman/laddu/commit/07ebd06f226eaeb2662dc6af54899cd26c8cc999))
* Add `project_gradient` and `project_gradient_with` methods to `NLL` ([98327dd](https://github.com/denehoffman/laddu/commit/98327ddc49019950fc80d8cd0b11484dd548d694))
* Add available_parallelism function to python API ([b06d620](https://github.com/denehoffman/laddu/commit/b06d620f9c569ceaeb6bbc991f21af7ff684bf5e))
* Add basic implementation to read directly from ROOT files ([0e3a4a6](https://github.com/denehoffman/laddu/commit/0e3a4a6df73646db4775d58fe8216a104459b332))
* Add evaluate_gradient functions where evaluate is available in python API ([092fc1f](https://github.com/denehoffman/laddu/commit/092fc1f55b8823d4e0de29e1a2793378d8a712d3))
* Add experimental Regularizer likelihood term ([de4ae47](https://github.com/denehoffman/laddu/commit/de4ae47dc2c0a7c74817a6f319e5b7884caebcfe))
* Add gamma factor calculation to 4-momentum ([1975fee](https://github.com/denehoffman/laddu/commit/1975fee36329b8834f3e0eb9ee4aac80c2501a2a))
* Add gradient evaluation to `NLL` and `LikelihoodExpression` in Python API ([3c45181](https://github.com/denehoffman/laddu/commit/3c4518194636b4e5a51f639635aafbbadceb2d61))
* Add intermediate `Model` and serialization updates ([561753b](https://github.com/denehoffman/laddu/commit/561753b41de9270571415768949093291df8b83d))
* Add MCMC samplers from `ganesh` to `laddu` ([5cb213a](https://github.com/denehoffman/laddu/commit/5cb213ad8b1e25d09941bb58c189da597ec99644))
* Add method for boosting an event or a dataset to a given rest frame ([1efab27](https://github.com/denehoffman/laddu/commit/1efab274e9ca7dd2196b163b08cada194fea7fdb))
* Add method for opening a dataset boosted to the rest frame of the given p4 indices ([2d10626](https://github.com/denehoffman/laddu/commit/2d10626fa69b2fc1ea17375db64441040519e776))
* Add methods to serialize/deserialize fit results ([ffd1b03](https://github.com/denehoffman/laddu/commit/ffd1b03c61d61cc3cf2f5085368ba2fe19356c72))
* Add no-op implementations for adding 0 to add-able types ([a8f6323](https://github.com/denehoffman/laddu/commit/a8f6323161a545f8bd356711549b14459a6ee9d6))
* Add perf commands to justfile ([3c27f69](https://github.com/denehoffman/laddu/commit/3c27f69b1352ed138e5a3b5ca708e098826043a9))
* Add python versions of Point, Particle, SwarmObserver, and Swarm from ganesh ([59a84eb](https://github.com/denehoffman/laddu/commit/59a84eb6edf114b60c274116be7907152107ed76))
* Add PyVariable to simplify python functions which need to take generic `Variable`s ([348deb2](https://github.com/denehoffman/laddu/commit/348deb2c19f2dead6f2366f7d9407a5d92e8a2f7))
* Add subtraction, division, and negation operations for all Amplitudes and Expressions ([c9b3b3f](https://github.com/denehoffman/laddu/commit/c9b3b3f0f86fc7457255a19ce0773a51caa6526e))
* Add Swarm methods to Python API and update other algorithm initialization methods ([ddc6813](https://github.com/denehoffman/laddu/commit/ddc68134f10075f9c53d20198febf0d329c9c015))
* Add the ability to name likelihood terms and convenience methods for null and unit likelihood terms, sums, and products ([c5352d7](https://github.com/denehoffman/laddu/commit/c5352d7107d858759ad4403bda522eef7d08492b))
* Add unit-valued `Expression` and define convenience methods for summing and multiplying lists of `Amplitude`s ([c1297eb](https://github.com/denehoffman/laddu/commit/c1297ebc5af6b836f9cabd18f775534f6fc71703))
* Add VariableExpressions to handle Dataset filtering ([3f01968](https://github.com/denehoffman/laddu/commit/3f01968574c6e87705dedca92951252302c09364))
* Add vector indexing and `Event.get_p4_sum` to python API ([8b97865](https://github.com/denehoffman/laddu/commit/8b9786552bd48c6b68a58979e6d54a9da10277b5))
* Allow for the use of `sum(list[Dataset])` in Python code ([631fe49](https://github.com/denehoffman/laddu/commit/631fe4999426b1b2bf84df4a2b6e55fc9484616c))
* Allow users to add `Dataset`s together to form a new `Dataset` ([ef6f80e](https://github.com/denehoffman/laddu/commit/ef6f80e72ac0e49363a45bd2ad034d701f13e969))
* **amplitudes:** Add `From` impl for `AmplitudeID` to `Expression` conversion ([a0cd045](https://github.com/denehoffman/laddu/commit/a0cd0451da5645e68f37d364abff48467242a00a))
* **bench:** Updated benchmark to run over available parallelism ([0b62180](https://github.com/denehoffman/laddu/commit/0b6218054f80043b5bce7fc7968893dd2223cab4))
* Bump `ganesh`  to add "skip_hessian" minimization option to skip calculation of Hessian matrix ([fd1eea8](https://github.com/denehoffman/laddu/commit/fd1eea897af6c72051b6644f0f64709796d83eb2))
* Bump MSRV (for bincode) and bump all dependency versions ([5c7aab8](https://github.com/denehoffman/laddu/commit/5c7aab8ac02098cbbfc50880004ceb7959e82668))
* Bump versions on `ganesh`, `pyo3`, and (rust) `numpy` and make appropriate updates for each ([3f2d67a](https://github.com/denehoffman/laddu/commit/3f2d67ae9a27ad2aa5c234d7ad37ba2da7067ae4))
* Change MSRV to 1.84.0 and resolver to 3 ([31e9172](https://github.com/denehoffman/laddu/commit/31e917236552453a12835239957489ae9cd54399))
* Change swarm repr if the swarm is uninitialized to not confuse people ([aaaf144](https://github.com/denehoffman/laddu/commit/aaaf1440848b3c91e0d309c029230b6e80b16ee6))
* Change the way NLLs are constructed to allow the user to specify a generated dataset ([7755ff6](https://github.com/denehoffman/laddu/commit/7755ff68148ee87176f2a0a2342913dafd135e50))
* Change the way NLLs are constructed to allow the user to specify a generated dataset ([a210106](https://github.com/denehoffman/laddu/commit/a210106e74aabe171b2cb11ad5d3e0930b810373))
* Create example_2, a moment analysis ([7dd7c01](https://github.com/denehoffman/laddu/commit/7dd7c01173ea14433a599589d8f6824e84a261dc))
* **data:** Create `test_dataset` method for testing purposes as well as add `Default` impl to `Event` ([1aff54c](https://github.com/denehoffman/laddu/commit/1aff54c5ba6cdf034648d649b44d6ea18bea19b6))
* **data:** Make `Event::get_p4_sum` generic over its argument ([4f93af6](https://github.com/denehoffman/laddu/commit/4f93af6bf7ce89cd28c16c6b5e4d6dc40188fa80))
* Display the AmplitudeID's name and ID together ([d1a0f1c](https://github.com/denehoffman/laddu/commit/d1a0f1c2c7cd856aa90ff23adb706f20074f67be))
* **enums:** Add `Channel` enum ([417eb99](https://github.com/denehoffman/laddu/commit/417eb990401e1d31abd2cb63dae3fecffbf860d4))
* **enums:** Add equality comparison to enums and convert to lowercase before string conversion ([de3b205](https://github.com/denehoffman/laddu/commit/de3b20514d5026c2ea1012a7705422b7af63d152))
* **enums:** Add serde to enums ([5ab8b13](https://github.com/denehoffman/laddu/commit/5ab8b139dc68cf6cf9556788af9f19db61cda4fb))
* First pass implementation of MPI interface ([16d8391](https://github.com/denehoffman/laddu/commit/16d8391cddad9b3db3780c1ffbc7fa7b238fe6f6))
* Implement custom gradient for `BinnedGuideTerm` ([0945647](https://github.com/denehoffman/laddu/commit/09456476f947fb6394d5ee78f73f90ddba9c1c65))
* Improve error handling by getting rid of `unwrap`s wherever possible ([7968904](https://github.com/denehoffman/laddu/commit/7968904f09f503381ca2993427c919a6f5cc5b17))
* Improvements to `Dataset` conversions and opening methods ([1264ef2](https://github.com/denehoffman/laddu/commit/1264ef26f5a67694396b22afcc70e0fe71132bd1))
* Make `mpi` a feature in `py-laddu` to allow people to build the python package without it ([ae23bb2](https://github.com/denehoffman/laddu/commit/ae23bb24f77f9a88049c4cf1bb00313954b2cbea))
* Move binning functions to `utils` ([f7fe352](https://github.com/denehoffman/laddu/commit/f7fe3521e4139af6418a8a0e6f46eb7ed4773ae5))
* Redefine eps-&gt;aux in `Event` definition ([45df457](https://github.com/denehoffman/laddu/commit/45df4578c76c7093ec7ee516c017d6847eb9277b))
* Restructure the minimizer/mcmc methods to no longer take kwargs ([c88feea](https://github.com/denehoffman/laddu/commit/c88feeaf98867fd64e33f7a8047454110c42c96f))
* Separate parameter logic into a new struct and unify fixing/freeing/renaming ([834a4e7](https://github.com/denehoffman/laddu/commit/834a4e7cfd68b0eba444bf1788d1aa66ac025580))
* Split `laddu` python package into two, with and without MPI support ([e488b46](https://github.com/denehoffman/laddu/commit/e488b46fda4ec723ab1ef452ffc4a411cdcebf78))
* Switch API for acceptance correction to not process genmc till projection ([1d404a5](https://github.com/denehoffman/laddu/commit/1d404a55624e88d49f036761732d5b029d47a906))
* Switch the MPI implementation to use safe Rust via a RwLock ([58ecc24](https://github.com/denehoffman/laddu/commit/58ecc24ecb29cedb01cadc844d960fb7e9f16e1f))
* Unify binning functions and add ([f914e58](https://github.com/denehoffman/laddu/commit/f914e585d0843a79b442145d6a4ba409143c4fd3))
* Update `ganesh` version and add Global move to ESS ([a5bcf4c](https://github.com/denehoffman/laddu/commit/a5bcf4cda8f9c0944e45c5b994c0f674edd7b192))
* Update ganesh, numpy, and pyo3 ([ebf42ad](https://github.com/denehoffman/laddu/commit/ebf42ad6db6a0bf31c9dfe9bb417ecb07d62dffc))
* Update MPI code to use root-node-agnostic methods ([109846e](https://github.com/denehoffman/laddu/commit/109846efd384f8abed59c6c8a0f9bd1b4137c9b3))
* Update type hints with __ropts__ and add magic methods to easily pickle `Status` ([e4bd21b](https://github.com/denehoffman/laddu/commit/e4bd21b0b1b9d13a799d29f365e82ba1a584f320))
* Use absolute value of mass and width in Breit-Wigner amplitude ([1d07b92](https://github.com/denehoffman/laddu/commit/1d07b92a7699d59efb9165023377fbe55503c2b9))
* **variables:** Add Mandelstam variables ([29f0b19](https://github.com/denehoffman/laddu/commit/29f0b1953dd531f4e682c50527f28ee020a5db7f))


### Bug Fixes

* Add a few more missed pyclasses to the py-laddu exports ([d143fb8](https://github.com/denehoffman/laddu/commit/d143fb89099d9b6878b6cac3f828ca0c80820081))
* Add better feature guards so all features can technically be used independently ([ff4205d](https://github.com/denehoffman/laddu/commit/ff4205d181d82c903d7f09c9625efcd68843fa57))
* Add fallback overloads to several amplitudes ([3559264](https://github.com/denehoffman/laddu/commit/35592640d91f822e63b29c4c5c0eb831419c338e))
* Add feature flag to `laddu-python` and update MSRV for `mpisys` compatibility ([5c0fb32](https://github.com/denehoffman/laddu/commit/5c0fb3298fda47a22c5d6d7c8a80fdf3ce28374f))
* Add feature flag to benchmark to allow it to be run with "f32" feature ([13ae5f3](https://github.com/denehoffman/laddu/commit/13ae5f318fc0f3dca4b9318b05afaf4bbbfa9a4f))
* Add more precision to covariance matrices to ensure positive definiteness ([49e43ae](https://github.com/denehoffman/laddu/commit/49e43ae61414448aa4b48584ec4415e0afd31bf6))
* Add mpi feature for laddu-python to py-laddu ([02dc5ed](https://github.com/denehoffman/laddu/commit/02dc5edec9dd9a437d22b828a61fd3819f00c859))
* Add non-MPI failing functions for MPI calls on non-MPI python builds ([6be7e24](https://github.com/denehoffman/laddu/commit/6be7e245e5d5e346fa697e28bd900011088c971c))
* Add python feature gate to likelihood-related methods ([5719813](https://github.com/denehoffman/laddu/commit/5719813560dad9ee3bec11ed2568ca8fffa8a1ce))
* Add sentry dependency for which to force the version, not sure what the best fix really is, but this should work for now ([36e938a](https://github.com/denehoffman/laddu/commit/36e938aa3c2e0774ce4fa9d1be01c8ab44e0e5cc))
* Add type hints to `__doc__` and `__version__` ([0c9ffe2](https://github.com/denehoffman/laddu/commit/0c9ffe2e79cedbe43a02efd37e3326b1609ef50d))
* Calling get_world before use_mpi causes errors ([54df1af](https://github.com/denehoffman/laddu/commit/54df1afe255bb0feb190d5e15038ecf40af4ff2d))
* Change `LikelihoodTerm` naming to happen at registration time ([ca3516d](https://github.com/denehoffman/laddu/commit/ca3516db402d19851ad4137b81cb24684f574243))
* Change `NLL` to always use len(accmc) for `n_mc` ([4a9dc38](https://github.com/denehoffman/laddu/commit/4a9dc388773eff651ed6dfdf0d9d9e7c8168f655))
* Change unwrap to print error and panic ([c2dfa88](https://github.com/denehoffman/laddu/commit/c2dfa88174102db684dfc4c987accd325aca0ecd))
* Convert range to list ([63cc88b](https://github.com/denehoffman/laddu/commit/63cc88be95789cb3ca4ed0c626138d332a15be4c))
* Correct arguments to fix open_amptools method ([8c1b4d8](https://github.com/denehoffman/laddu/commit/8c1b4d86ef1119eab8994009f44ee5bc2f053978))
* Correct for out-of-bounds errors in MPI bootstrap ([ab173b1](https://github.com/denehoffman/laddu/commit/ab173b1ccd275470f83a84490faa3d7fdd0d7c8b))
* Correct gradients of zero and one by adding the number of parameters into `GradientValues` ([d37346e](https://github.com/denehoffman/laddu/commit/d37346eadcfcb44225b43c2b0525990d7fdf3a72))
* Correct justfile path ([6feea91](https://github.com/denehoffman/laddu/commit/6feea919aaa4a874d2ada44fb89ce196aa8efe74))
* Correct parallelism to allow for proper codspeed benchmarking ([27a61a1](https://github.com/denehoffman/laddu/commit/27a61a172c2df2e3e041be8b21d96886ab2ac8c1))
* Correct python method to get energy from 4-vector ([fc3be63](https://github.com/denehoffman/laddu/commit/fc3be63eeba9e577ec404203f71533e0d04a7f71))
* Correct some issues with conversion scripts ([e7a1099](https://github.com/denehoffman/laddu/commit/e7a1099f39acc25376558226d6e64ce70bb3cc04))
* Correct the open method and counts/displs methods ([d4b3ff5](https://github.com/denehoffman/laddu/commit/d4b3ff5daf2cedd6d166e3dee85547adef32fbab))
* Correct typo AIES-&gt;AEIS in python type checking files ([88dfbc5](https://github.com/denehoffman/laddu/commit/88dfbc50eb44127497e07e6211defb8c19a8245e))
* Corrected signature in methods that read from AmpTools trees ([d751c37](https://github.com/denehoffman/laddu/commit/d751c37027868b4f2e0273a4ba83bd5fb974d406))
* Corrected signature in methods that read from AmpTools trees ([b93ae60](https://github.com/denehoffman/laddu/commit/b93ae60367e5362727344c8d59ecf6381c223099))
* Corrected typo where the `VerboseMCMCObserver` implemented `SwarmObserver<()>` rather than the `VerboseSwarmObserver` ([4751377](https://github.com/denehoffman/laddu/commit/4751377331cb69f1d51e9cd159466364016a0d06))
* Ensure LikelihoodEvaluators report parameter names in fit/mcmc summaries ([b90b230](https://github.com/denehoffman/laddu/commit/b90b230c8b8f52d4e00c8a743257ec6f67898496))
* **enums:** Gottfried-Jackson string conversions were accidentally being redirected to Helicity ([d57f078](https://github.com/denehoffman/laddu/commit/d57f0784e48ccbb768c96febb36c7cf84eec90f0))
* Fixed python examples and readme paths ([56f35a4](https://github.com/denehoffman/laddu/commit/56f35a41b2d7b72fbc887a1b92485b49e4554f2a))
* Forgot to bump all versions ([1284f2e](https://github.com/denehoffman/laddu/commit/1284f2e07109de30c6717bc62c99e9e0c113234d))
* Forgot to export MCMC moves ([da899fd](https://github.com/denehoffman/laddu/commit/da899fd8822af8c51f3ef46b90dd0335f8b26e4d))
* Forgot to remove the error types for data reading ([a0b7ea9](https://github.com/denehoffman/laddu/commit/a0b7ea9ba9b5f40a469f94672316eb49c67bc4fb))
* Forgot to switch one coverage attribute to nightly ([100c0b1](https://github.com/denehoffman/laddu/commit/100c0b15bc8d6608fba276415bc159fee845f09a))
* Forgot to update the `laddu-python` `use_mpi` function to have a trigger arg ([1a10c3d](https://github.com/denehoffman/laddu/commit/1a10c3da94d957da678d2222acdb8a91c49746dc))
* Get rid of unused variable warning ([bd26682](https://github.com/denehoffman/laddu/commit/bd266821c853e4912748e372f4156e31edf413a8))
* Improve summation and product methods to only return a Zero or One if the list is empty ([54afa62](https://github.com/denehoffman/laddu/commit/54afa6206a1bd01f5a978c21acbbd2686bd15643))
* Major bug/typo in boost method and tests to check for it ([efa1a24](https://github.com/denehoffman/laddu/commit/efa1a243e15950e252ce3f7fc368a7c5fee12ac6))
* Make some small corrections to the python example_1 and test out the built-in autocorrelation observer ([5e31018](https://github.com/denehoffman/laddu/commit/5e310186fca3665c41e5b7b7757f8bf50ff97580))
* Make sure code works if no pol angle/magnitude are provided ([9bd054c](https://github.com/denehoffman/laddu/commit/9bd054c1f26ead820d4d38f2b18356234e7d3196))
* Minor fixes for building without rayon/pyo3 ([9a8f23a](https://github.com/denehoffman/laddu/commit/9a8f23ad1a3944149428a08ec408022cf8b4b1ec))
* Minor modification to allow for MSRV of 1.70 ([ac553cd](https://github.com/denehoffman/laddu/commit/ac553cdc135e2d4ab6e7ff7ac6b5a5dcb1d8e6b5))
* Missed a changed path in some ganesh code hidden behind a feature gate ([2816e41](https://github.com/denehoffman/laddu/commit/2816e417525d05bb6213e54996b5ca15f9827e45))
* Missed AEISMove-&gt;AIESMove and condensed the lib.rs file for py-laddu ([a6e9afc](https://github.com/denehoffman/laddu/commit/a6e9afcd9830ebc7a4d9ff01929ebdd80cf493f3))
* Modify tests and workflows to new structure ([33f456c](https://github.com/denehoffman/laddu/commit/33f456c1bc97442792afd4cd55c19ec5aea88b3e))
* More fixes for newest ganesh version ([4d493e3](https://github.com/denehoffman/laddu/commit/4d493e3fb0cfa6fb24ca87c0542b8400a407b211))
* Move `rayon` feature bounds inside methods to clean up the code and avoid duplication ([ff7c47e](https://github.com/denehoffman/laddu/commit/ff7c47e1f42c920899fe9812494cda73def66757))
* Move some imports under the python feature flag ([3970a67](https://github.com/denehoffman/laddu/commit/3970a67c2fd76135a9ef2783e5030f5eaf15cf7c))
* Remove  from the rayon-free  calls for  and ([5bf105e](https://github.com/denehoffman/laddu/commit/5bf105e686e706fde4cad92dd06f5b44af915941))
* Remove  on trait ([45a7292](https://github.com/denehoffman/laddu/commit/45a72922d4fad21cfbccc3b227c88931e147211b))
* Remove `PyResult` on methods which no longer produce errors ([f453907](https://github.com/denehoffman/laddu/commit/f4539072c4b0c097ac061d0cd6a5aa1dd7265ac5))
* Remove loguru and pandas dependencies and add pyarrow dependency ([8048674](https://github.com/denehoffman/laddu/commit/804867484b827659d675e6cb522c5ffba30be5d4))
* Remove requirement that pickled files end in ".pickle" or ".pkl" ([65b5513](https://github.com/denehoffman/laddu/commit/65b551314cc72b317715d0bdee5560db489468ff))
* Reorganize package structure ([6020e1d](https://github.com/denehoffman/laddu/commit/6020e1dceb5679a27d279dd381894dcc7beb3671))
* Replace `f64` with `Float` in `generate_bin_edges` ([26bd863](https://github.com/denehoffman/laddu/commit/26bd86377b5618bbcd58069b50beb58a074e15ac))
* Revert MSRV to 1.70.0 ([ef57f9d](https://github.com/denehoffman/laddu/commit/ef57f9dd29e137d4fad04228e29c0216b0b477f1))
* Sync all versions with a single release ([fc7569a](https://github.com/denehoffman/laddu/commit/fc7569a1a441346279149c17bd7f383419b40fb6))
* Sync versions across crates/libraries ([65967cf](https://github.com/denehoffman/laddu/commit/65967cfc4df772c2232c0516bd6ece84ed0e3f84))
* The last commit fixed the typo the wrong way, it is AIES ([bc193d6](https://github.com/denehoffman/laddu/commit/bc193d630b9d149240876d7e614a867207133826))
* Unwrap call_method so that it reports the stack trace if the method fails ([e673c5c](https://github.com/denehoffman/laddu/commit/e673c5cd5cc5364d86482142276b893f36edb140))
* Update CI to properly upload artifacts ([58a75ca](https://github.com/denehoffman/laddu/commit/58a75ca6625f98596d8011ecc03b9aa9f4a9286a))
* Update coverage to reflect new layout ([dc0378c](https://github.com/denehoffman/laddu/commit/dc0378c9483991205ea2214b5024ea90be7a01c4))
* Update GradientValues in non-default feature branches ([0bd9560](https://github.com/denehoffman/laddu/commit/0bd9560589aeda76e187173a1909093f31d9f85f))
* Update GradientValues in non-default feature branches (missed one) ([023dffc](https://github.com/denehoffman/laddu/commit/023dffc8778cfdaa56d1c504a24ec17939ff0cdc))
* Update Python vector names (closes [#57](https://github.com/denehoffman/laddu/issues/57)) ([d0f8ee0](https://github.com/denehoffman/laddu/commit/d0f8ee0129333c4dafb04c2804e41aa16145faec))
* Use correct enum in L-BFGS-B error method ([2ae0d45](https://github.com/denehoffman/laddu/commit/2ae0d459e166774c8be34182dc65811e4a11d951))
* Use proper ownership in setting algorithm error mode ([001505a](https://github.com/denehoffman/laddu/commit/001505a77cb9bcf2772490f844e83b41912f808d))
* Use proper path in `laddu-mpi` entrypoint ([8919d64](https://github.com/denehoffman/laddu/commit/8919d64b0107493dca45f2952450a56a7ff60f2a))


### Reverts

* Remove weighted_bootstrap ([891926f](https://github.com/denehoffman/laddu/commit/891926fac9035f18f7c33900ac2632ce32d88529))


### Code Refactoring

* Change `Variable` trait methods to operate on `&Dataset` rather than `&Arc<Dataset>` ([e6b2842](https://github.com/denehoffman/laddu/commit/e6b2842d0cfa43c2f6849366559f01c6c7d4f940))
