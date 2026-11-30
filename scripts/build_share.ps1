# Builds a copy of the viewer that is safe to send to someone (Windows), with the Noise2Void
# trainer (n2v_train.exe) beside it. The C runtime is built in, and folder paths from this PC
# are removed from the programs. Stops with an error if one of those folders, or the user name
# as a folder name, is still in one.
# The trainer is built against libtorch: set LIBTORCH to an unzipped libtorch 2.9.0, or leave it
# unset to use C:\STEM Viewer\libtorch\2.9.0-cu128\libtorch. Without libtorch the trainer is left
# out, with a warning. Users get libtorch's libraries from the viewer itself (the add-on).
# MP4 export needs x264, built in: from vcpkg (x264:x64-windows-static), found through X264_DIR,
# VCPKG_ROOT or VCPKG_INSTALLATION_ROOT, or else C:\STEM Viewer\vcpkg (docs/windows_build.md).
#
#   .\scripts\build_share.ps1
#
# The result is in the "release" folder of the build folder (default: build-share next to the
# everyday build folder, so C:\STEM Viewer\build-share on Nick's PC), kept apart from everyday
# builds so a running copy is never overwritten.

param(
    [string]$Project = (Split-Path $PSScriptRoot -Parent),
    [string]$Target = $(if ($env:CARGO_TARGET_DIR) { Join-Path (Split-Path $env:CARGO_TARGET_DIR -Parent) 'build-share' } else { 'C:\STEM Viewer\build-share' })
)
$ErrorActionPreference = 'Stop'

$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
$rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $HOME '.rustup' }

# When several prefixes match a path, the last one listed wins.
$flags = @(
    '-Ctarget-feature=+crt-static',
    '-Clink-arg=/PDBALTPATH:%_PDB%',
    "--remap-path-prefix=$HOME=/home",
    "--remap-path-prefix=$Target=/target",
    "--remap-path-prefix=$cargoHome=/cargo",
    "--remap-path-prefix=$rustupHome=/rustup",
    "--remap-path-prefix=$Project=/src"
)

# These apply to this build only: the terminal gets its own values back afterwards.
$names = 'CARGO_TARGET_DIR', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTFLAGS', 'LIBTORCH', 'CXXFLAGS', 'CC_SHELL_ESCAPED_FLAGS', 'VCPKG_ROOT'
$before = @{}
foreach ($n in $names) { $before[$n] = [Environment]::GetEnvironmentVariable($n, 'Process') }

Push-Location $Project
try {
    $env:CARGO_TARGET_DIR = $Target
    # The encoded form allows spaces in paths (the Dropbox folder has them).
    $env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]0x1f
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    if (-not ($env:X264_DIR -or $env:VCPKG_ROOT -or $env:VCPKG_INSTALLATION_ROOT)) { $env:VCPKG_ROOT = 'C:\STEM Viewer\vcpkg' }
    cargo build --release --locked -p fsb_app --features mp4
    if ($LASTEXITCODE -ne 0) { throw 'The build failed.' }
    # The trainer: its own workspace, the same build folder and flags.
    if (-not $env:LIBTORCH) { $env:LIBTORCH = 'C:\STEM Viewer\libtorch\2.9.0-cu128\libtorch' }
    $libtorch = $env:LIBTORCH
    if (Test-Path (Join-Path $env:LIBTORCH 'include')) {
        $flags += "--remap-path-prefix=$env:LIBTORCH=/libtorch"
        $env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]0x1f
        # Its C++ part too, or the folders of libtorch and of Rust's downloaded libraries stay in
        # its error messages. Each flag is quoted, so paths may have spaces.
        $env:CC_SHELL_ESCAPED_FLAGS = '1'
        $env:CXXFLAGS = ($Project, $Target, $cargoHome, $rustupHome, $env:LIBTORCH, $HOME |
            ForEach-Object { "'/d1trimfile:$($_.TrimEnd('\'))\'" }) -join ' '
        Push-Location (Join-Path $Project 'crates\n2v_train')
        try {
            cargo build --release --locked
            if ($LASTEXITCODE -ne 0) { throw 'The trainer build failed.' }
        } finally { Pop-Location }
        # libtorch's libraries need Microsoft's C++ runtime, which not every PC has. Microsoft
        # lets it be shipped beside the program; Windows looks there first.
        $vs = Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\x64\Microsoft.VC14*.CRT' -Directory -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -Last 1
        if (-not $vs) { throw "Can't find Microsoft's C++ runtime (Visual Studio's VC\Redist folder) to put beside the trainer." }
        foreach ($dll in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
            Copy-Item (Join-Path $vs.FullName $dll) (Join-Path $Target 'release') -Force
        }
        "Microsoft's C++ runtime copied from $($vs.FullName)"
    } else {
        # A trainer from an earlier build would be shared with this viewer, which refuses it.
        Remove-Item -LiteralPath (Join-Path $Target 'release\n2v_train.exe') -ErrorAction SilentlyContinue
        Write-Warning "No libtorch at $($env:LIBTORCH): the Noise2Void trainer is left out."
    }
} finally {
    Pop-Location
    foreach ($n in $names) { [Environment]::SetEnvironmentVariable($n, $before[$n], 'Process') }
}

# What must not be left: each folder whose path was removed, with either slash, and the user name
# as a folder name. Not the name on its own: Rust's own messages say "panicked", which holds
# "nick", and on GitHub's machines the name is runneradmin. Paths aren't case-sensitive, and may
# be stored as UTF-16 starting on an odd byte.
$user = $env:USERNAME
$folders = @($HOME, $Project, $Target, $cargoHome, $rustupHome, $libtorch) | Where-Object { $_ } | ForEach-Object { $_.TrimEnd('\') }
$needles = @($folders) + @($folders | ForEach-Object { $_.Replace('\', '/') }) + @("\$user\", "/$user/")
foreach ($exe in Get-ChildItem (Join-Path $Target 'release') -Filter *.exe) {
    $bytes = [IO.File]::ReadAllBytes($exe.FullName)
    # UTF-8 as Rust stores paths (also finds a name with accents), and UTF-16 at both byte offsets.
    $texts = @([Text.Encoding]::UTF8.GetString($bytes), [Text.Encoding]::Unicode.GetString($bytes), [Text.Encoding]::Unicode.GetString($bytes, 1, $bytes.Length - 1))
    $found = @($needles | Where-Object { $n = $_; @($texts | Where-Object { $_.IndexOf($n, [StringComparison]::OrdinalIgnoreCase) -ge 0 }).Count -gt 0 })
    if ($found.Count -gt 0) { throw "$($exe.Name) still contains $($found -join ', '). Don't share it." }
    '{0}  ({1:N1} MB): clean, ready to share' -f $exe.FullName, ($exe.Length / 1MB)
}
