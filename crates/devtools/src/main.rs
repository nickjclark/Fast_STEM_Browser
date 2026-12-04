//! The timing runs and checks against real files, as one program: the first argument names the
//! tool, the rest go to it. Each tool's file in `tools/` says at the top what it does and how to
//! run it. Without a name, the program lists the tools.
//!   cargo run --release -p fsb_devtools -- <tool> <arguments>

#![recursion_limit = "512"]

mod tools;

/// Memory from mimalloc on Windows, as the viewer (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// The program's arguments as the tool sees them: the program's own path, then what follows the
/// tool's name.
pub fn args() -> impl Iterator<Item = String> {
    std::env::args().take(1).chain(std::env::args().skip(2))
}

fn main() {
    let name = std::env::args().nth(1).unwrap_or_default();
    match tools::ALL.iter().find(|(n, _)| *n == name) {
        Some((_, run)) => run(),
        None => {
            if !name.is_empty() {
                eprintln!("no tool called {name}");
            }
            eprintln!("usage: fsb_devtools <tool> <arguments>; the tools:");
            for (n, _) in tools::ALL {
                eprintln!("  {n}");
            }
            std::process::exit(2);
        }
    }
}
