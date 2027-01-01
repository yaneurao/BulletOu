use std::{env, fs, path::PathBuf, process::Command};

fn git_output(args: &[&str]) -> Option<String> {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").ok()?;
    let output = Command::new("git").arg("-C").arg(manifest_dir).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    Some(text.trim().to_string())
}

fn git_path(name: &str) -> Option<PathBuf> {
    git_output(&["rev-parse", "--path-format=absolute", "--git-path", name]).map(PathBuf::from)
}

fn emit_git_rerun_hints() {
    // In a submodule or linked worktree .git is a file. A missing Cargo
    // input makes every build dirty, so resolve paths through Git itself.
    let Some(head) = git_path("HEAD").filter(|p| p.is_file()) else { return };
    println!("cargo:rerun-if-changed={}", head.display());
    let Ok(contents) = fs::read_to_string(head) else { return };
    let Some(reference) = contents.trim().strip_prefix("ref: ") else { return };
    let Some(path) = git_path(reference) else { return };
    if path.is_file() {
        println!("cargo:rerun-if-changed={}", path.display());
    } else {
        // A commit on a packed branch creates a loose ref in this directory.
        if let Some(dir) = path.ancestors().find(|p| p.is_dir()) {
            println!("cargo:rerun-if-changed={}", dir.display());
        }
        if let Some(packed) = git_path("packed-refs").filter(|p| p.is_file()) {
            println!("cargo:rerun-if-changed={}", packed.display());
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=BULLETOU_GIT_COMMIT");
    println!("cargo:rerun-if-env-changed=BULLETOU_GIT_DIRTY");
    emit_git_rerun_hints();

    let commit = env::var("BULLETOU_GIT_COMMIT")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| git_output(&["rev-parse", "HEAD"]))
        .unwrap_or_else(|| "unknown".to_string());
    let commit_short = if commit == "unknown" { "unknown".to_string() } else { commit.chars().take(12).collect() };
    let dirty = env::var("BULLETOU_GIT_DIRTY")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let profile = env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let target = env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());

    println!("cargo:rustc-env=BULLETOU_GIT_COMMIT={commit}");
    println!("cargo:rustc-env=BULLETOU_GIT_COMMIT_SHORT={commit_short}");
    println!("cargo:rustc-env=BULLETOU_GIT_DIRTY={dirty}");
    println!("cargo:rustc-env=BULLETOU_BUILD_PROFILE={profile}");
    println!("cargo:rustc-env=BULLETOU_BUILD_TARGET={target}");
}
