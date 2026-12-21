# Changelog

Notable changes to this kit. Newest first.

## Unreleased

### Fixed
- **`NGRAM_MATCH_MIN` / `NGRAM_CORPUS` were not forwarded to `Generator(...)`**
  in `tools/serve_openai.py` (`build_model`): the CLI flags were parsed by
  `model_init.add_args` but omitted from the `Generator` constructor, leaving
  host-side n-gram drafting inactive.
- **SSRF in `image_url` (security audit F-1):** client-supplied http(s) image
  URLs are now validated before fetch — http(s) only, host must resolve, and
  every resolved address must be globally routable (loopback, private,
  link-local/cloud-metadata, multicast and reserved ranges refused); redirects
  are re-checked per hop. Restored `tests/test_url_guard.py` covers it.
- **Insecure default bind (security audit F-2):** `tools/serve_openai.py` and
  `.env.example` now default to `HOST=127.0.0.1`; `0.0.0.0` remains available
  in `.env` for trusted LANs only. The README Pi Agent example no longer
  ships a real LAN address.
- **Harness token exposure in logs and status (security audit F-4):** the
  launch token is redacted (`token=****`) in dsh's echoed output, the
  launcher log, `simplex status` and `status --json`. The full address is
  revealed on demand by `simplex harness open`.
- **`simplex harness <action>` crashed** with `AttributeError: 'Namespace'
  object has no attribute 'port'` — the subcommand never defined `--port`.
- **Documentation vs reality for `DSH_VERSION` (security audit F-3):** a
  pinned version npm does not have fails the launch (nothing runs) — the
  stale comment claiming a silent fallback to `latest` is corrected, and an
  explicit `latest` now prints a warning that npm decides what code runs.
- Console setup (`SETUP=console`) installs the prebuilt engine wheel before
  compiling, like the browser setup; fixes a failed compile on machines whose only
  CUDA toolkit is newer than torch's CUDA line (#3).
- `linux/start.sh` no longer crashes with an arithmetic error under a non-English
  locale: `free` is read by row position under `LC_ALL=C` (#4).
- `CUDA_HOME` is detected (PATH, `/usr/local/cuda`, `/opt/cuda`, versioned
  installs) instead of assumed to be `/usr/local/cuda` (#5).
- Source builds stop early, with the `CC=gcc-13 CXX=g++-13` hint, when the host
  compiler is GCC 14+ and CUDA is 12.x; `SKIP_COMPILER_CHECK=1` disables it (#6).
- A model folder missing `tokenizer.json` is no longer reported complete, so an
  interrupted download is resumed instead of failing at start (#8).
- `max_tokens` is clamped to what the KV cache can admit, so a client's large
  `max_tokens` on a long prompt no longer fails with "Job requires N pages (only M
  available)"; a prompt that cannot fit is a clear error (#11).
- Requests that omit `max_tokens` now default to 32768 instead of 1024, which cut
  off long summaries with `finish_reason=length` (#14).
- A `#` inside a quoted `.env` value is kept by the environment readers, the profile
  writer and the harness launcher. Thanks to Sasha Mitchell (PR #12).

### Added
- Per-request stats: one ` == stats` line per request, live ` .. ` progress lines
  (`PROGRESS_EVERY`), and `last_request` in `/health`. Thanks to Ivan Ribeiro Rocha
  (PR #7).
- `tests/` (stdlib `unittest` and one bash script) for the `.env` readers, the
  token budget, the downloader's completeness check and the Linux pre-flight
  helpers.

### Changed
- **DeepSeek Harness pin raised to `0.2.3-alpha.4`** (`DSH_VERSION`,
  `tools/dsh.py DEFAULT_VERSION`, `.env.example`, `.env`).
- **ExLlamaV3 1.7.0 is now the default engine**, replacing 1.6.7 (adds Qwen4
  variant support, ROCm dense-model fix, and improved dense prefill
  performance; same prebuilt wheel matrix). Updated in `linux/start.sh`,
  `tools/wheels.py`, `tools/dflash2.py`, `.env.example`, and the docs.
- **Context window raised to 245,760 tokens (240k)** in the kit `.env`/`.env.example`
  (native model frame is 262,144), with `GPU_MEM_GB` at the 15.7 GB headless budget.
  Live-verified: server boots the 240k cache (13.85 GiB reserved) and prefilled a
  165,845-token prompt at 848 tok/s cold, peak 15,340/16,376 MiB, zero OOM.
- **DeepSeek Harness pin raised `0.1.3-alpha.2` → `0.2.2-rc.3`** (`DSH_VERSION`,
  `tools/dsh.py DEFAULT_VERSION`). Verified: npx fetched 0.2.2-rc.3, the regenerated
  `.dsh/settings.yaml` is accepted, the UI serves and chat round-trips.
- **ExLlamaV3 1.6.7 is now the default engine**, replacing 1.6.6 (patch release,
  same prebuilt wheel matrix). Updated in `linux/start.sh`, the `tools/wheels.py`
  fallback, `tools/dflash2.py` and the docs.
- **N-gram drafting knobs** (`NGRAM_MATCH_MIN`, `NGRAM_CORPUS`, `NGRAM_RAM`,
  `NGRAM_LOCK` in `.env`, forwarded by `linux/start.sh` and
  `tools/serve_openai.py`): host-side SAM drafting from the engine's v1.6.7
  flags — no extra weights, no VRAM, works at the full context window. The
  passthrough probes the engine and stays silent on older versions.
- **ExLlamaV3 1.6.6 is now the default engine**, replacing 1.6.0. v1.6.6 publishes
  the same prebuilt wheel matrix (cu128: torch 2.8.0–2.11.0; cu132: torch
  2.11.0–2.13.0), so no platform or torch version is newly restricted. An
  existing `.env` pinned to `EXL3_VERSION=1.6.0` still resolves (identical
  matrix); `linux/start.sh` upgrades an already-installed wheel to 1.6.6 on
  the next start.
- **ExLlamaV3 1.6.0 is now the default engine for every `DRAFT` value**
  (`mtp`, `none`, `dflash2`), replacing 1.4.4. All values share one `.venv`.
  - `tools/wheels.py`: the 1.6.0 release table is the default; the 1.4.4 table is
    kept as legacy for `wheels.py --engine-version 1.4.4`. The find-links route
    always pins `exllamav3==<engine>`.
  - `linux/start.sh`: pin v1.6.0 and check for compatibility.
  - `transformers` is always installed. 1.6.0's chat template imports it and the
    engine no longer pulls it in; without it every chat request returned HTTP 500.
  - `DRAFT=dflash2` keeps its 32 GB gate and measured settings, but no longer
    builds a separate `.venv-dflash2`.
- README benchmark tables are labelled against the previous default (1.4.4 + MTP);
  the depth table shows 1.6.0 + MTP as the current default. dflash2 needs about
  2.4 GiB more VRAM than the default.

### Upgrading
Delete the old `.venv` folder (and `.venv-dflash2` if present) and start again. The
first run reinstalls the engine and `transformers`. Models in `models/` are kept.
Do not set `EXL3_REPO` to work around the version error: it skips the prebuilt wheel
and forces a source compile.

### Not validated
- The 12 / 16 / 24 GB profiles were tuned on 1.4.4 and have not been re-measured on
  1.6.0.
- transformers is installed unpinned.

## 2026-10-09

### Added
- Opt-in `DRAFT=dflash2` (ExLlamaV3 1.6.0 + DFlash2 drafter) for 32 GB cards,
  in its own `.venv-dflash2` (PR #15).

## 2026-09-10

### Fixed
- Harness: `DSH_PORT` in `.env` was fatal to the current `dsh`; renamed and spawned
  from `.dsh` (PR #2).
