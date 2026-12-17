# Changelog

All notable changes to photo-fx are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the version numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor release
may change the public API.

`uv run poe release` writes each release's section from the Conventional Commits since the previous release (see
"Releasing" in [CONTRIBUTING.md](CONTRIBUTING.md)); a section already written by hand for that version is kept, and
its `Unreleased` becomes the release date.

## [Unreleased]

### Added

- A `seed` set by value takes any number and holds the nearest whole seed (a half away from zero), so a signal can drive it;
  every other whole number still refuses a fraction. Each entry of a palette (`gradient_map.stops`, `halftone.inks`,
  `gradient.colors`...) is a colour parameter at its index, `gradient_map.stops[1]`, listed by `parameters()` and set by
  `with_values`; the length of the list is not settable.
- `read_bytes` and `read_map_bytes` read a picture or a map from bytes (a file a web page hands over), by the same rules as `read` and `read_map`.

### Changed

- `bt-image install onnx` (and a download the library allows) takes ONNX Runtime 1.23.2 from Microsoft's wheel on PyPI:
  the GitHub releases it came from are gone (404). No wheel of 1.23.2 exists for Windows on arm64, so none is pinned there:
  set `BT_IMAGE_ONNX_LIB`. Rust: `Runtime.entry` (the library's path in the wheel) replaces `file` and `archive`;
  `Archive` is gone.
- **BREAKING:** a colour of a step (`point_light.color`, `bloom.color`) has an address: it is a settable kind, not three numbers.
  Rust `Recipe::numbers`, `number`, `Number` and `Located::number` are `parameters`, `parameter`, `Parameter` and
  `Located::parameter`; `with_values` takes `&[(&str, Setting)]` (a number or a colour). Python and WebAssembly `parameters()`
  gain `kind` (`number` or `color`) and `nullable`, and `with_values` / `withValues` take a colour as text or `[r, g, b]`.
  A palette has no address yet.
- **BREAKING:** `displace` `amount` is the standard deviation of a pixel's move, not the longest move (a few moves reach
  about 3 times it); the default is 4 (was 12) and the preset and example are rescaled.
- **BREAKING:** `fog` `coverage` is the expected share the cloud covers; a given seed varies about 0.1 either way.
- The noise effects (`grain`, `vhs`, `paper_texture`, `flow_lines`, `fog`, `noise_field` value, `displace`, `flow_warp`,
  `melt`, `aurora`, torn `edge`) draw position-stable noise, so their pictures changed.

- **BREAKING:** pydantic is no longer a dependency. `Step`, `Each`, `Recipe`, the regions, `Framing` and `Drive` are frozen
  dataclasses that the Rust core checks when they are made. `model_dump`, `model_validate*`, `model_copy`, `model_construct`,
  `model_fields`, `parse`, `documentation()` and `fields_doc()` are gone: `to_dict()` and `Class.from_dict(data)` are the one
  serialisation pair of a step and a recipe, `replace(...)` copies, `help(Class)` lists the fields. An unknown keyword is a
  `TypeError` (in `from_dict`, a `RecipeError` naming the key); `Recipe([...])` takes `Step`s and `Each`s, not dicts.
- **BREAKING:** a plugin's `EffectParams` is a plain frozen class, not a pydantic model. Its values are checked by the
  core; it has `to_dict()` and `replace()`; `core="x"`, a positional params object in an effect call, a picture field's
  colour default (a picture field defaults to none), `tuple[str, ...]` fields and cyclic whole numbers are gone. An effect
  the Rust core runs has no Python class: `registry.parameters(name)` is its parameter table.
- **BREAKING:** `Framing` `angle` is kept as written (the core wraps it when it renders).
- Constructing a step is ten times cheaper (`fx.grade(...)` 86 to 8.5 microseconds, a five-step `Recipe` 95 to 33).
- `_core.register` requires a `table=`; the `foreign` arguments of `numbers` and `locate` are gone.

### Added

- **The GPU backend is supported on macOS and in the browser; elsewhere it is an experimental opt-in.** `Gpu::request` and
  `Gpu::new` (Python `Gpu()`) on any other system fail at once with `Error::Gpu` (`GpuError`) naming it and the switch ("the GPU
  backend supports macOS and the browser; this is linux: render on the CPU, or set BT_GPU_EXPERIMENTAL=1 to try the GPU at your
  own risk"); an app that wants the GPU where it exists catches it and renders on the CPU. Setting `BT_GPU_EXPERIMENTAL=1` (exactly
  `1`) in the environment allows a context on Linux, Windows and the rest at the caller's own risk: bounds are measured on Metal
  only. CI's software-Vulkan job sets it too.
- `GpuImage::buffer` and `Gpu::adopt` (feature `gpu`): another library on the same wgpu device reads a picture's storage
  buffer (`vec4<f32>` a pixel, straight alpha) and hands one back as a `GpuImage`, so a chain between libraries needs no
  readback.
- **A GPU backend** (Rust feature `gpu`, in the wheel): `Gpu` (`request`, or `new` on a caller's wgpu device), `GpuImage`,
  `Gpu::render` and `render_from` (pictures kept on the device, alpha kept), `Gpu::download`, `Gpu::transfers`; every GPU
  call is `async` (block with `pollster::block_on`); `Options` holds no GPU. `ErrorKind::Gpu` means only that this
  machine's GPU cannot; an option a GPU render does not take is a `Recipe` error. Python: `Gpu()`,
  `render(..., gpu=)`, `GpuError`, `fx.<effect>.gpu`, `Gpu.largest_picture`. Kernels (each within its stated bound of the CPU, 1e-4
  unless said): 30 effects (`fx.<effect>.gpu` says which) and a step's blend mode, opacity and mask; a step or a setting
  with no kernel runs on the CPU inside a GPU render, counted (`Gpu.transfers`). The dither tool's looks run whole on the
  device: `dither`'s ordered and noise methods with any palette, `halftone`'s grid and wave screens in every separation;
  its serial methods, `rings`, `spiral`, `rays` and `specks` stay on the CPU. `Gpu::reduce` and `Gpu::histogram` (Rust):
  sum, extremes and counts of a channel with a fixed reduction tree. `poe bench-gpu` times every kernel effect and the
  dither tool's recipes at 1920 x 1080.

- `Recipe::close_band_margin`: the rows of margin a window needs when its rows need only look the same as the whole render's
  (within 32 of 65,535 on a value of 0 to 1), which also clears steps that sum a blur by a Fourier transform or round a
  position by its row; `band_margin` stays exact.
- `Options::with_band(rows)` and Python `band=`: render in bands of rows, the whole render's pixels (within float rounding, 1e-4), and
  memory no longer grows with the picture.

## [0.1.0] - 2026-10-23

The first release, 0.1.0.

### Added

- **Effects**, 13 of them, each a pure function on a float RGB picture with a Pydantic parameter model (a description,
  unit, range and default for every field): colour `grade`, `gradient_map`, `hue_shift` and `split_tone`; light
  `clarity` and `glow`; texture `grain`; stylised `halftone`; text `ascii`; `glitch`; subject `fill` (masked to the
  background, this removes it); animation `disperse` and `evaporate`.
- **Recipes**: an ordered list of steps in TOML or Python (`fx.<effect>(...)`), each step optionally masked to the
  subject or background and blended at an opacity. Misspelt names and out-of-range values fail when a recipe loads,
  naming the file, the step, the field and the value.
- **Animation**: any numeric parameter can change over a clip, with named or cubic-bezier easing and holds at both
  ends; output as `.mp4` (H.264, BT.709) or `.gif`, plus a filmstrip PNG.
- **Subject finding**: Apple Vision on macOS, or IS-Net on ONNX Runtime anywhere (the model is downloaded on first
  use and checked against a pinned SHA-256), or a matte file you already have (`--matte`).
- **Pipeline** (`photo-fx run`): many photos times many recipes, cached on disk and redone only when something
  changed, with automatic checks (subject coverage, blank results, frozen animations), several output sizes and
  formats, a `manifest.json` and a browsable `index.html`.
- **Command line**: `render`, `sheet`, `cutout`, `animate`, `run`, `steps` (the picture after every step), `init`
  and `effects` (every parameter, documented).
- **Image files**: any format and mode Pillow reads, EXIF rotation and ICC profiles applied, converted to sRGB;
  saved stills embed an sRGB profile, carry no EXIF or GPS data from the input.
- **Plugins**: third-party packages add effects through the `photo_fx.effects` entry point, written against
  `photo_fx.plugin`.
- **Errors**: every mistake a caller, recipe or photo can make raises a `PhotoFxError` subclass; the command line
  prints one line for it, never a traceback.
- Python 3.12, 3.13 and 3.14 on macOS, Linux and Windows.

## [0.1.0rc1] - 2026-10-23

The first release, 0.1.0.

### Added

- **Effects**, 13 of them, each a pure function on a float RGB picture with a Pydantic parameter model (a description,
  unit, range and default for every field): colour `grade`, `gradient_map`, `hue_shift` and `split_tone`; light
  `clarity` and `glow`; texture `grain`; stylised `halftone`; text `ascii`; `glitch`; subject `fill` (masked to the
  background, this removes it); animation `disperse` and `evaporate`.
- **Recipes**: an ordered list of steps in TOML or Python (`fx.<effect>(...)`), each step optionally masked to the
  subject or background and blended at an opacity. Misspelt names and out-of-range values fail when a recipe loads,
  naming the file, the step, the field and the value.
- **Animation**: any numeric parameter can change over a clip, with named or cubic-bezier easing and holds at both
  ends; output as `.mp4` (H.264, BT.709) or `.gif`, plus a filmstrip PNG.
- **Subject finding**: Apple Vision on macOS, or IS-Net on ONNX Runtime anywhere (the model is downloaded on first
  use and checked against a pinned SHA-256), or a matte file you already have (`--matte`).
- **Pipeline** (`photo-fx run`): many photos times many recipes, cached on disk and redone only when something
  changed, with automatic checks (subject coverage, blank results, frozen animations), several output sizes and
  formats, a `manifest.json` and a browsable `index.html`.
- **Command line**: `render`, `sheet`, `cutout`, `animate`, `run`, `steps` (the picture after every step), `init`
  and `effects` (every parameter, documented).
- **Image files**: any format and mode Pillow reads, EXIF rotation and ICC profiles applied, converted to sRGB;
  saved stills embed an sRGB profile, carry no EXIF or GPS data from the input.
- **Plugins**: third-party packages add effects through the `photo_fx.effects` entry point, written against
  `photo_fx.plugin`.
- **Errors**: every mistake a caller, recipe or photo can make raises a `PhotoFxError` subclass; the command line
  prints one line for it, never a traceback.
- Python 3.12, 3.13 and 3.14 on macOS, Linux and Windows.

[0.1.0rc1]: https://github.com/jcakstins/photo-fx/releases/tag/v0.1.0rc1
[0.1.0]: https://github.com/jcakstins/photo-fx/releases/tag/v0.1.0
