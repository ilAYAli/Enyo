<p align="center">
  <img src="docs/logo.png" alt="Enyo logo">
</p>

<p align="center">
  <em>
    <a href="https://en.wikipedia.org/wiki/Enyo">Enyo</a>, the Greek goddess of war and destruction.
  </em>
  <br>
  by Petter Wahlman
  <br><br>
  <br>
  <a href="https://github.com/ilAYAli/Enyo/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ilAYAli/Enyo/ci.yml?branch=main&style=flat&labelColor=555&label=CI" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPLv3-3d5a80?style=flat&labelColor=555" alt="license GPLv3"></a>
  <img src="https://img.shields.io/badge/language-C%2B%2B-3d5a80?style=flat&labelColor=555&logo=cplusplus&logoColor=white" alt="language C++">
  <img src="https://img.shields.io/badge/protocol-UCI-3d5a80?style=flat&labelColor=555" alt="protocol UCI">
  <img src="https://img.shields.io/badge/evaluation-NNUE-b8862b?style=flat&labelColor=555" alt="evaluation NNUE">
</p>

# Enyo

Enyo is a UCI chess engine with its own NNUE evaluation, in development since 2021.

## Evaluation

The default evaluator is Enyo's own NNUE.
It is trained from scratch; training uses self-play/generated positions and
binpack datasets.

Nets are trained with [Enyo NNUE](https://github.com/ilAYAli/nnue).

## Board Representation

Enyo was originally written from first principles rather than modeled after another engine.
One notable example is its board representation: squares are indexed starting from `h1`.

Internally, `h1` is 0, `g1` is 1, and `a8` is 63—a layout chosen so a 64-bit mask visually maps directly to the board layout. This differs from the `a1`-indexed layout used by most chess libraries and tablebase APIs, so Enyo converts square and bitboard layouts at external boundaries such as Syzygy and Pyrrhic probing, NNUE export/import, FEN, PGN, and UCI handling.


<p align="center">
  <img src="docs/board.png" alt="Square indices from h1" width="640">
  <br>
  H1 indexed: white king = 3, black king = 59
</p>

## Features

- UCI engine with configurable options through `setoption` and `settings.json`.
- Iterative deepening, aspiration windows, quiescence search, and transposition
  table support.
- Selective search with razoring, null-move pruning, ProbCut, futility pruning,
  late-move pruning and reductions, singular extensions, and SEE.
- Move ordering in stages: TT move, captures by SEE and capture history, then
  quiets by main, pawn, low-ply and continuation histories; static-eval
  correction histories.
- Syzygy WDL/DTZ probing through Pyrrhic when tablebases are enabled.
- Evaluation by Enyo's own NNUE.

## Install

Enyo is a UCI engine: load it in a chess GUI such as Cute Chess, En Croissant
or Arena.

macOS (Apple Silicon, macOS 14 or later):

```sh
brew install ilAYAli/enyo/enyo
```

Windows and Linux: download the build for your CPU from the
[latest release](https://github.com/ilAYAli/Enyo/releases/latest).
Pick the fastest one your CPU runs:

| Build | CPUs |
|---|---|
| `avx512-vnni` | AMD Zen 4 and 5; Intel with AVX-512 (Ice Lake, Rocket Lake, Sapphire Rapids) |
| `avx512` | Intel Skylake-X and other AVX-512 CPUs without VNNI |
| `avx2-vnni` | Intel 12th generation and later desktops and laptops |
| `avx2` | Intel Haswell and later, AMD Zen 1 to 3 |
| `x86-64-v2` | older x86-64 CPUs |
| `armv8-dotprod` | Linux ARM64 with dot product (most ARM servers, Raspberry Pi 5) |
| `armv8` | older Linux ARM64, such as Raspberry Pi 4 |

A build the CPU cannot run exits at once with an illegal-instruction error.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This builds for the machine it runs on. For other machines, pick a CPU level
with `-DENYO_ARCH=` (`x86-64-v2`, `avx2`, `avx2-vnni`, `avx512`,
`avx512-vnni`, `armv8`, `armv8-dotprod`, `apple-m1`).

The net is embedded in the binary. Configure downloads the published net
([releases](https://github.com/ilAYAli/Enyo/releases)) unless
`-DENYO_EVAL_NET=<path>` names another Enyo net.

## Configuration

Enyo can read UCI options from JSON before accepting normal UCI commands. The
config file must contain a single `uci_options` object:

```json
{
  "uci_options": {
    "Threads": 4,
    "Hash": 1024,
    "nnue_file": "~/assets/nnue/default.nn",
    "logfile": "/tmp/enyo.log",
    "use_syzygy": true,
    "SyzygyPath": "~/assets/tablebases"
  }
}
```

Config lookup uses the explicit `--config` path when provided. Without
`--config`, Enyo checks:

- `~/.config/enyo/settings.json` for personal defaults.
- `settings.json` next to the engine binary when shipped with a build.

Every configured entry is validated and applied through the same path as a UCI
`setoption` command. Options absent from the file keep their compiled defaults,
and later UCI commands take precedence.

Example UCI override:

```text
setoption name nnue_file value ~/assets/nets/enyo.nn
```

## Acknowledgments

Thanks to the many open-source chess engines, and the people behind them,
whose ideas make it possible to build a competitive modern engine and have
inspired this one.
