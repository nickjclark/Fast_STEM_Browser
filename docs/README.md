# Documents

Using and building the viewer:

- [viewer.md](viewer.md): the user manual.
- [windows_build.md](windows_build.md), [mac_build.md](mac_build.md),
  [linux_build.md](linux_build.md): building, installing and what to check on each system.

Working on the code:

- [code_map.md](code_map.md): where each part is in the code.
- [engine_features.md](engine_features.md): the measurement, lattice and metadata engines.
- [spectrum_engine.md](spectrum_engine.md): spectrum images.
- `crates/pca/README.md`, `crates/save/README.md`, `crates/n2v_train/README.md`: each of those parts.

Designs and plans, with the decisions made and the options set aside:

- [interface_design.md](interface_design.md): the main screen.
- [tool_views.md](tool_views.md): what each tool shows while its settings are changed.
- [4dstem_design.md](4dstem_design.md): 4D-STEM.
- [bragg_design.md](bragg_design.md): the Bragg filter and lattice tools.
- [n2v_plan.md](n2v_plan.md): Noise2Void, including how the viewer talks to its trainer.
- `../PLANNING.md`: the first decisions, the experiments behind them, and the build order.
- `../TODO.md`: the status list.

[archive/](archive/) holds dated notes and reviews, kept for reference. The speed measurements,
the checks of the numbers against other programs and the early experiments that
`PLANNING.md` mentions (`docs/timings.md`, `docs/bench_results/`, `experiments/`) are kept
outside the repository.
