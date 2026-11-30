# Releasing

Releases are built by GitHub Actions (`.github/workflows/release.yml`) on Windows, macOS
(Apple silicon) and Linux.

1. Set the version in every `Cargo.toml` (`app/` and `crates/*/`). Bring both `Cargo.lock`
   files up to date (`cargo update --workspace` in the project folder and in `crates/n2v_train`),
   as the builds use `--locked`. Commit.
2. Tag and push:

   ```
   git tag v0.1.0
   git push origin v0.1.0
   ```

3. The workflow builds and runs the tests on each platform; a failing test stops the release.
   When it finishes (about 20 minutes), a draft release has three downloads. Check them, write
   the notes, and publish it under **Releases**.

To build without releasing, run the workflow from the **Actions** tab.

| Download | Contents |
|---|---|
| `...-windows-x64.zip` | `fast_stem_browser.exe`, `n2v_train.exe`, Microsoft's C++ runtime DLLs |
| `...-macos-arm64.zip` | `Fast STEM Browser.app`, with the trainer inside. Not signed by a registered developer |
| `...-linux-x64.tar.gz` | `fast_stem_browser`, `n2v_train`, `install_linux.sh`. Ubuntu 22.04 or newer |

Each also holds `LICENSE` and `THIRD_PARTY_NOTICES.md`. Noise2Void's libraries aren't
included: the viewer downloads them (Settings › Noise2Void add-on). On Linux,
`bash install_linux.sh .` in the unpacked folder installs it for every user.
