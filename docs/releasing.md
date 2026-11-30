# Releasing

Releases are built by GitHub Actions (`.github/workflows/release.yml`) on Windows, macOS
(Apple silicon) and Linux.

1. Set the version in the root `Cargo.toml` (`[workspace.package]`) and in
   `crates/n2v_train/Cargo.toml`, which is outside the workspace. Bring both `Cargo.lock` files up
   to date (`cargo update --workspace` in the project folder and in `crates/n2v_train`), as the
   builds use `--locked`. In `CHANGELOG.md`, turn Unreleased into the version and its date.
   Commit.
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
| `fast-stem-browser_..._amd64.deb` | The Linux package: installs for everyone on the computer, with an app menu entry. Ubuntu 22.04 or newer |
| `...-linux-x64.tar.gz` | `fast_stem_browser` and `n2v_train` on their own, for other Linux systems |

Each also holds `LICENSE` and `THIRD_PARTY_NOTICES.md`. Noise2Void's libraries aren't
included: the viewer downloads them (Settings › Noise2Void add-on). Installing the Linux
package: `docs/linux_build.md`.
