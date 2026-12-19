# Changelog

All notable changes to `transformers-mic` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Transformers no longer pins the fleet in `tests/contracts.lock` (transformers#52129): `tmic export --execute`
  no longer writes that file, `--transformers-checkout` is accepted and ignored, and the selector no longer
  selects the whole fleet when the file changes. `tmic pin` still writes it on request.

### Added

- `known_failures` entries can be scoped to integrations (`"integrations": ["vllm"]`), like `variants` and
  `platforms`: a target that fails in one integration of a contract and passes in another is xfail in the first
  only, instead of the passing one being reported as "listed in known_failures but passes".
- A `known_failures` value can be a list of entries, one per bug, when a target has several bugs in different
  runs (e.g. one per integration and input case). Each run is covered by the entry that matches it, so each
  xfail names its own issue and "remove it" names the bug that was fixed. The runner refuses a lock where two
  entries of one target can cover the same run. Like scoped entries, a list cannot be stored in the fleet tables.

## [0.1.5] - 2026-12-04

### Added

- Input cases: an integration may declare input cases (e.g. `text`, `image`, `text_image`) next to its
  variants; every case runs for every target and variant, with `MIC_CASE` set, and has its own baseline (#277).
- `copy_assets` can name files in a subfolder (e.g. `tokenizer-compat/tokenizer.json`), and those files are
  hashed in `build.json` and verified like top-level ones, so they reach cloud baselines and fleet runs
  (#288, #289). The Qwen4 MIC (`huggingface-mic/Qwen4-35B-A3B-mic`) needs this release.
- Whisper contract: sampled assisted generation through cache rollbacks (#283).
- MIC impact: merged PRs through the contracts gate, flagged real or false positive, with a Still broken
  column (#276, #280, #281); a sticky onset upstream's bisect called flaky is not replayed (#284).
- Nested integrations: `integrations/vllm/transformers/` (vLLM's Transformers backend) and
  `integrations/vllm/vllm/` (vLLM's own model code) are two integrations of one framework, each with its own
  usage and expectations (`--integration vllm/transformers`). A contract with only these is built and
  published with the first declared one as the primary (#282).

### Changed

- The usage planner calls the Inference Providers router's `/v1` endpoint and no longer asks for
  `json_object` mode, which stripped code blocks from `usage.md` drafts (#287).

## [0.1.4] - 2026-11-25

### Added

- `tmic.pr_record` (record-mic): re-records a Transformers PR's expected values into a PR overlay on the
  fleet dataset, applied to that PR's runs only by `tmic check --fleet-pr <N>` (#265). `measure --cases`
  records exactly the cases a contracts gate report marks `blocked`; `publish --models/--merge-sha` publishes
  only the requested contracts of a record of that commit (#267, #272); `merge` / `discard` settle a merged or
  closed PR's overlay.
- Fleet history (`<fleet>/history.csv`): `tmic check --code-revision <sha>` makes a run meet, per contract, the
  newest revision whose Transformers commit the code contains, plus the overlays of PRs already merged into it
  but not reconciled yet (#269, #271).
- `tools/audit_fixture_dtypes.py` lists fleet fixtures a rebuild would change, from safetensors headers only.

### Changed

- Every fleet pin move writes a history row: `pr_record merge --since` is required, `tmic export --execute`
  needs `--since <Transformers commit>` or `--since always` when it moves an existing contract's pins (also
  `tmic run --since`), and `tmic reserialize` writes `always` rows (#271).
- Fixtures keep the checkpoint's per-tensor float dtypes where they differ from its main float dtype
  (#266), and their `config.json` names the fixture's dtype, keeping null sub-config dtypes (#268, #270).

## [0.1.3] - 2026-11-20

### Added

- `vllm` and `sglang` integrations are accepted by `tmic check`, `record` and `review` and by the runner
  (`example/run.py --framework`), so a contract can declare `integrations/vllm/usage.md`.
- Ruff lint and format configuration, `make format` / `make lint`, and a `lint` CI job.

### Changed

- Fixture builds and `shrink_view` read a model's small test config from the literal
  `small_config_overrides` and base-tester `defaults` dicts (transformers#50462), merged and derived as
  `get_small_config_defaults()` does, including a model's own arithmetic derivations there
  (transformers#50916). Testers not yet migrated are still parsed from `__init__`.
- A tester's own `get_small_config_defaults()` is followed further: locals, `kwargs` filled before `super()`
  (llava_next, hunyuan_vl), displays, comprehensions and pure builtins such as `len` (transformers#50944).
  Nothing is imported or run; a statement it cannot follow is skipped.
- The static tester reader follows the older-style testers moved onto the mixin (transformers#50972, #50976):
  parent testers in the same or another test module (cohere2 on cohere, `pocket_tts.PocketTTSModelTester`)
  with their inherited `small_config_overrides`, `defaults` and overrides chained as `super()` runs them;
  `X.defaults` / `X.small_config_overrides` of any such tester; a sibling tester's
  `get_small_config_defaults(**text_kwargs)`; an override's own parameters; `math` functions, `+=`,
  `dict.pop`, plain class attributes (`cls.base`) and constant arithmetic in a dict. A value a skipped
  statement would have set is now left unknown instead of keeping the value from before it (NeoMME's
  `layer_types` read as `None`).
- `position_embedding_size` is kept at the checkpoint's value: it is a table of positions (Gemma 4's
  vision tower), not a width, so the tester's 128 is no longer adopted.
- Fixtures keep the head widths vLLM's attention kernels accept: an MLA config (any node with a latent
  `kv_lora_rank`) keeps DeepSeek's `kv_lora_rank` 512, `qk_nope_head_dim` 128, `qk_rope_head_dim` 64,
  `v_head_dim` 128 and `index_head_dim` 128, and DeepSeek-V4, EmbeddingGemma2, DiffusionGemma and Flint keep a
  head width with a kernel. Model-tester sizes no longer override them, in sub-configs too. Published fixtures
  change only on `tmic build --rebuild --reshrink`, and reviewed `config_overrides` still win (GLM-5.3).

## [0.1.2] - 2026-11-12

### Added

- `tmic fixture org/model`: shrink a Hub checkpoint into a tiny config and weights, with no contract or LLM.
- `tmic run` reviews the tiny model first, and keeps a reviewed `tmic fixture` recipe.
- `tmic environment --set PKG=VER`: move both fleets' pinned environment in one dataset commit.
- `tmic reserialize`: store a published `pytorch_model.bin` fixture as `model.safetensors`, tensors unchanged.
- `tmic check --allow-missing-baseline`, `--run-declared` and `--diff-base`.
- Sentence Transformers integrations, fleet and nightly.
- Result records name the fixture and baseline as Hub locations.
- `known_failures` entries can be scoped to `variants` and `platforms`.

### Changed

- Pinned environment: torch 2.15.0, torchvision 0.29.2, torchaudio 2.11.1, CUDA cu132.
- Fixtures are always `model.safetensors`.
- Composite models record each sub-config's attention implementation in `runtime.attn_implementations`.
- The `runtime` extra adds torchvision, accelerate, sentencepiece, protobuf, sacremoses, mistral-common,
  fugashi, unidic-lite, timm and num2words.
- A cloud run's local factory check stops with the `pip install` to run when the local environment
  differs from the cloud runners'.
- `tmic publish` carries over an unchanged non-Transformers integration without re-checking it.
- Default planner model: `deepseek-ai/DeepSeek-V4-Pro-0813`.
- Planner: more draft checks (media inputs, audio waveforms, transducers, frozen models, every batch row,
  output fields), all rejections reported at once.
- A bfloat16 case on an x86 CPU without native bfloat16 is skipped as wrong hardware.

### Fixed

- Shrink: OneFormer, mrope/LongRoPE, Kimi K2.5 vision widths, OPT/ELECTRA projection sizes, tied tensor names.
- Fixture build leaves out parameters of dropped layers.

## [0.1.1] - 2026-11-03

### Added

- The CLI guide opens with a section for coding agents: a copy-paste prompt for a local `tmic run --mode agent`,
  the exit codes, the answer format and who decides each question kind (#19).
- `tmic shrink` shows the model's own Transformers tester config next to the fixture (#160).

### Changed

- Planner: the first draft is greedy (temperature 0), and its example is the closest approved contract in the
  fleets (by architecture, `model_type`, sub-configs, family, input modality and head) instead of BERT. It also
  receives one real parameter-name pattern per layer kind (#159).
- Shrink takes the model tester's widths for size fields the rule left at the checkpoint's value, and rebuilds
  with the rule's sizes when the tester's fail to build (#160, #161).
- Chat templates see a fixed date while recording and checking, and the date is stored with each baseline, so
  templates that insert today's date no longer change baselines from day to day (#166).

### Fixed

- Cloud baselines refuse a CPU host without native bf16/fp16 before measuring and cancel the run. A collection
  already measured on the wrong CPU class is set aside, so a retry dispatches again (#162, #163).
- SentencePiece-only tokenizers are detected when `sentencepiece` is not installed (#144).

## [0.1.0] - 2026-11-02

First release on PyPI. `tmic` is alpha: generated contracts still need code review, and the cloud baseline and
publication paths are for maintainers of the `huggingface-mic` organization.

### Added

- `tmic run`: one command from a real checkpoint to a validated MIC. It drafts or reuses a contract, builds the
  slim fixture, records and reviews baselines, checks every declared variant and, for maintainers, publishes the
  model and updates the fleet. `--local-only` measures on your machine and uploads nothing. Human mode asks in the
  terminal; `--mode agent` speaks a JSON question/answer protocol. Runs resume from `.mic/automation.json`.
- Step-by-step commands: `create`, `update`, `build`, `record`, `review`, `check`, `status`, `replay`,
  `publish`, `export`, `pin`, `retire` and `batch`.
- Contract drafting through Hugging Face Inference Providers (default `deepseek-ai/DeepSeek-V4.1-Flash-1017` on
  Together), billed to the `huggingface` organization unless `--bill-to` says otherwise. Drafts that enable
  `trust_remote_code`, import names Transformers does not export, or train on `no_grad` outputs are rejected.
  Bounded contract repair proposes a fix for a failing draft and applies it only after approval.
- The fixture builder: shrinks the real config while keeping every layer kind the checkpoint builds, copies
  processor files byte for byte, keeps the checkpoint's tensor names and file format, keeps sources of 20M
  parameters or fewer whole, and refuses test checkpoints as sources. Weights are random when they pass the
  input-sensitivity gate and overfit on the contract's batch otherwise.
- `tmic shrink`: a page comparing the fixture's layer stacks, parameters and config with its checkpoint.
- Baselines per platform (`cpu-arm64`, `cpu-x86_64`, `cpu-x86_64-bf16`, CUDA) and variant. `review --approve`
  accepts only new and unchanged values; changed values need a person.
- The fleet as CSV tables in the `huggingface-mic/transformers-fleet` dataset, converted to and from the JSON
  lock the runners read. Transformers pins a dataset commit in `tests/contracts.lock`.
- Cloud baseline collections on CPU and CUDA runners (`tmic baselines`), through the dashboard or directly
  through GitHub Actions.
- `tmic auth` for the Transformers CI dashboard.
