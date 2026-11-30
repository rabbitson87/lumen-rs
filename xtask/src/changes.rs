//! What a branch changed, for the `--changed` modes of `cargo xtask test`,
//! `red-green` and `gate`.
//!
//! The diff runs from the merge base of a revision (`main` unless one is
//! given) and `HEAD` to the working tree, so it holds the branch's commits and
//! its staged and unstaged edits; untracked files are added to it.
//!
//! Everything built on this is a guess at what a change can affect: a test's
//! verdict depends on every file it exercises, not only on the ones a diff
//! names. It is for the inner loop. The full gate is what a branch must pass.

use crate::repo_root;
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

/// The revision `--changed` compares against when none is given.
pub const DEFAULT_BASE: &str = "main";

/// Removes `--changed` or `--changed=REV` from `args` and returns the revision.
pub fn take_flag(args: &mut Vec<String>) -> Option<String> {
    let mut rev = None;
    args.retain(|a| {
        if a == "--changed" {
            rev = Some(DEFAULT_BASE.to_string());
            false
        } else if let Some(r) = a.strip_prefix("--changed=") {
            rev = Some(r.to_string());
            false
        } else {
            true
        }
    });
    rev
}

/// The files a branch changed, repository-relative with `/` separators.
pub struct ChangeSet {
    /// The merge base the diff starts from.
    pub base: String,
    pub files: BTreeSet<String>,
}

impl ChangeSet {
    pub fn collect(rev: &str) -> Result<Self, String> {
        // git would read a revision that starts with `-` as one of its own
        // options (`git show --output=FILE` writes a file).
        if rev.is_empty() || rev.starts_with('-') {
            return Err(format!("{rev:?} is not a revision"));
        }
        let base = git_ok(&["merge-base", rev, "HEAD"])?.trim().to_string();
        let mut files: BTreeSet<String> = git_ok(&["diff", "--name-only", "--no-renames", &base])?
            .lines()
            .map(str::to_string)
            .collect();
        files.extend(
            git_ok(&["ls-files", "--others", "--exclude-standard"])?
                .lines()
                .map(str::to_string),
        );
        Ok(Self { base, files })
    }

    /// The first characters of the merge base, for messages.
    pub fn short_base(&self) -> &str {
        &self.base[..self.base.len().min(10)]
    }
}

/// `path` as it is at `rev`.
pub fn show(rev: &str, path: &str) -> Result<String, String> {
    git_ok(&["show", &format!("{rev}:{path}")])
}

/// `git ARGS` at the repository root; a non-zero exit is an error.
fn git_ok(args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .current_dir(repo_root())
        .args(args)
        .output()
        .map_err(|e| format!("git {}: {e}", args.join(" ")))?;
    if !out.status.success() {
        return Err(format!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Files every crate's build reads: a change to one can alter any test.
pub fn is_workspace_wide(file: &str) -> bool {
    matches!(file, "Cargo.toml" | "Cargo.lock")
        || file.starts_with(".cargo/")
        || file.starts_with("rust-toolchain")
}

/// Files that decide how something builds rather than what its source says:
/// manifests (which pin the MLX fork every bit-identity guard depends on), the
/// lock file, build scripts, cargo configuration, the toolchain.
pub fn is_build_input(file: &str) -> bool {
    is_workspace_wide(file) || file.ends_with("/Cargo.toml") || file.ends_with("/build.rs")
}

/// The tracked or untracked Rust sources that contain `name` — how a
/// non-Rust file finds the tests that read it (`include_str!`, a path in a
/// fixture, an assertion on a workflow).
pub fn rust_sources_naming(name: &str) -> Result<Vec<String>, String> {
    let out = Command::new("git")
        .current_dir(repo_root())
        .args(["grep", "-l", "-F", "--untracked", "-e", name, "--", "*.rs"])
        .output()
        .map_err(|e| format!("git grep: {e}"))?;
    match out.status.code() {
        Some(0) => Ok(String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::to_string)
            .collect()),
        Some(1) => Ok(Vec::new()),
        _ => Err(format!(
            "git grep {name}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )),
    }
}

/// A workspace member: where it lives and which members it depends on.
pub struct Package {
    pub name: String,
    /// Repository-relative directory of its `Cargo.toml`.
    pub dir: String,
    /// Workspace members it depends on, of any kind (normal, dev, build).
    pub deps: Vec<String>,
    /// Directories of path dependencies that are not members (a vendored
    /// crate): a change there is a change to this member.
    pub vendored: Vec<String>,
}

/// The workspace members, from `cargo metadata`.
pub fn workspace_packages() -> Result<Vec<Package>, String> {
    let out = Command::new("cargo")
        .current_dir(repo_root())
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .output()
        .map_err(|e| format!("cargo metadata: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "cargo metadata: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    parse_packages(
        &String::from_utf8_lossy(&out.stdout),
        &repo_root().to_string_lossy(),
    )
}

fn parse_packages(json: &str, root: &str) -> Result<Vec<Package>, String> {
    let v: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("cargo metadata output: {e}"))?;
    let list = v["packages"]
        .as_array()
        .ok_or("cargo metadata output has no `packages`")?;
    let names: BTreeSet<&str> = list.iter().filter_map(|p| p["name"].as_str()).collect();
    let prefix = format!("{}/", root.trim_end_matches('/'));
    let mut out = Vec::new();
    for p in list {
        let name = p["name"].as_str().ok_or("a package without a name")?;
        let manifest = p["manifest_path"]
            .as_str()
            .ok_or("a package without a manifest path")?;
        let dir = manifest
            .strip_suffix("/Cargo.toml")
            .and_then(|d| d.strip_prefix(&prefix))
            .ok_or_else(|| format!("{name}: {manifest} is not under {root}"))?;
        let mut deps = Vec::new();
        let mut vendored = Vec::new();
        for d in p["dependencies"].as_array().into_iter().flatten() {
            let (Some(dep), Some(path)) = (d["name"].as_str(), d["path"].as_str()) else {
                continue;
            };
            if names.contains(dep) {
                deps.push(dep.to_string());
            } else if let Some(rel) = path.strip_prefix(&prefix) {
                vendored.push(rel.to_string());
            }
        }
        out.push(Package {
            name: name.to_string(),
            dir: dir.to_string(),
            deps,
            vendored,
        });
    }
    Ok(out)
}

/// The member a file belongs to: the one with the deepest directory holding
/// it, its own or a vendored crate's.
pub fn package_of<'a>(file: &str, pkgs: &'a [Package]) -> Option<&'a Package> {
    pkgs.iter()
        .flat_map(|p| {
            std::iter::once(&p.dir)
                .chain(&p.vendored)
                .map(move |d| (p, d))
        })
        .filter(|(_, d)| file.starts_with(&format!("{d}/")))
        .max_by_key(|(_, d)| d.len())
        .map(|(p, _)| p)
}

/// Package name → directory, for the members.
pub fn dirs(pkgs: &[Package]) -> BTreeMap<String, String> {
    pkgs.iter()
        .map(|p| (p.name.clone(), p.dir.clone()))
        .collect()
}

/// What the test suite has to run for a change.
#[derive(Debug, PartialEq)]
pub enum Scope {
    /// Everything, because of this file.
    Everything(String),
    /// These members: the ones the change touches and the ones that depend on them.
    Packages(BTreeSet<String>),
    /// Nothing a Rust test reads changed.
    Nothing,
}

/// The members a change makes the suite test, and the changed files no Rust
/// source names (so no test can read them, and they select nothing).
///
/// A member's Rust source or its `Cargo.toml` selects that member. Any other
/// file selects the members whose Rust sources name it (`named_by` gives
/// those sources for a file name). A workspace-wide build file selects
/// everything. Every member that depends on a selected one is selected too.
pub fn test_scope(
    files: &BTreeSet<String>,
    pkgs: &[Package],
    named_by: &dyn Fn(&str) -> Result<Vec<String>, String>,
) -> Result<(Scope, Vec<String>), String> {
    let mut touched = BTreeSet::new();
    let mut unread = Vec::new();
    for f in files {
        if is_workspace_wide(f) {
            return Ok((Scope::Everything(f.clone()), unread));
        }
        if let Some(p) = package_of(f, pkgs)
            && (f.ends_with(".rs") || f.ends_with("/Cargo.toml"))
        {
            touched.insert(p.name.clone());
            continue;
        }
        let name = f.rsplit('/').next().unwrap_or(f);
        let readers: Vec<String> = named_by(name)?
            .iter()
            .filter_map(|src| package_of(src, pkgs))
            .map(|p| p.name.clone())
            .collect();
        if readers.is_empty() {
            unread.push(f.clone());
        }
        touched.extend(readers);
    }
    if touched.is_empty() {
        return Ok((Scope::Nothing, unread));
    }
    let mut set = touched;
    loop {
        let before = set.len();
        for p in pkgs {
            if !set.contains(&p.name) && p.deps.iter().any(|d| set.contains(d)) {
                set.insert(p.name.clone());
            }
        }
        if set.len() == before {
            return Ok((Scope::Packages(set), unread));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn pkg(name: &str, dir: &str, deps: &[&str]) -> Package {
        Package {
            name: name.into(),
            dir: dir.into(),
            deps: deps.iter().map(|d| d.to_string()).collect(),
            vendored: Vec::new(),
        }
    }

    /// The flag is taken out of the arguments wherever it stands, with or
    /// without a revision, so the rest pass on unchanged.
    #[test]
    fn the_flag_is_taken_with_or_without_a_revision() {
        let mut a = vec!["-p".into(), "--changed".into(), "x".into()];
        assert_eq!(take_flag(&mut a).as_deref(), Some(DEFAULT_BASE));
        assert_eq!(a, ["-p", "x"]);
        let mut b = vec!["--changed=origin/main".to_string()];
        assert_eq!(take_flag(&mut b).as_deref(), Some("origin/main"));
        assert!(b.is_empty());
        let mut c = vec!["--list".to_string()];
        assert_eq!(take_flag(&mut c), None);
        assert_eq!(c, ["--list"]);
    }

    /// A revision git would take for an option is refused before git sees it.
    #[test]
    fn a_revision_that_reads_as_an_option_is_refused() {
        for rev in ["", "--output=/tmp/x", "-p"] {
            let err = ChangeSet::collect(rev).err().expect("refused");
            assert!(err.contains("is not a revision"), "{err}");
        }
    }

    /// Members and their workspace dependencies are read from `cargo metadata`;
    /// a registry dependency is not an edge.
    #[test]
    fn members_are_read_from_cargo_metadata() {
        let json = r#"{"packages":[
            {"name":"a","manifest_path":"/r/crates/a/Cargo.toml","dependencies":[
                {"name":"serde"},{"name":"b","path":"/r/crates/b"},
                {"name":"tok","path":"/r/vendor/tok"}]},
            {"name":"b","manifest_path":"/r/crates/b/Cargo.toml","dependencies":[]}]}"#;
        let pkgs = parse_packages(json, "/r").unwrap();
        assert_eq!(pkgs[0].dir, "crates/a");
        assert_eq!(pkgs[0].deps, ["b"]);
        assert_eq!(pkgs[0].vendored, ["vendor/tok"]);
        assert!(pkgs[1].deps.is_empty());
        assert_eq!(
            package_of("vendor/tok/src/split.rs", &pkgs).map(|p| p.name.as_str()),
            Some("a"),
            "a vendored crate's source belongs to the member that uses it"
        );
        assert!(parse_packages(json, "/elsewhere").is_err());
    }

    /// Manifests, the lock, build scripts, cargo config and the toolchain are
    /// build inputs; only the workspace-wide ones reach every crate.
    #[test]
    fn build_inputs_are_told_from_sources() {
        for f in [
            "Cargo.toml",
            "Cargo.lock",
            ".cargo/config.toml",
            "rust-toolchain.toml",
        ] {
            assert!(is_workspace_wide(f) && is_build_input(f), "{f}");
        }
        for f in ["crates/a/Cargo.toml", "crates/a/build.rs"] {
            assert!(is_build_input(f) && !is_workspace_wide(f), "{f}");
        }
        assert!(!is_build_input("crates/a/src/lib.rs"));
    }

    /// A source change tests its member and every member that depends on it,
    /// transitively. Another file tests the members whose sources name it; a
    /// file nothing names tests nothing and is reported; a workspace-wide
    /// build file runs everything.
    #[test]
    fn a_change_tests_its_member_and_what_depends_on_it() {
        let pkgs = [
            pkg("core", "crates/core", &[]),
            pkg("mlx", "crates/mlx", &["core"]),
            pkg("server", "crates/server", &["mlx"]),
            pkg("app", "crates/app", &[]),
            pkg("vendored", "crates/mlx/vendor/v", &[]),
        ];
        let named_by = |name: &str| -> Result<Vec<String>, String> {
            Ok(match name {
                "workflow.md" => vec!["crates/mlx/src/a.rs".into()],
                "release.yml" => vec!["crates/server/tests/t.rs".into()],
                "fuzz_only.toml" => vec!["fuzz/fuzz_targets/x.rs".into()],
                _ => Vec::new(),
            })
        };
        let scope = |files: &[&str]| test_scope(&set(files), &pkgs, &named_by).unwrap();
        assert_eq!(
            scope(&["crates/core/src/lib.rs"]).0,
            Scope::Packages(set(&["core", "mlx", "server"]))
        );
        assert_eq!(
            scope(&["crates/mlx/vendor/v/src/a.rs"]).0,
            Scope::Packages(set(&["vendored"])),
            "the deepest member holds the file"
        );
        assert_eq!(
            scope(&["crates/app/Cargo.toml"]).0,
            Scope::Packages(set(&["app"]))
        );
        assert_eq!(
            scope(&["docs/workflow.md"]).0,
            Scope::Packages(set(&["mlx", "server"])),
            "a document a test includes"
        );
        assert_eq!(
            scope(&[".github/workflows/release.yml"]).0,
            Scope::Packages(set(&["server"]))
        );
        let (nothing, unread) = scope(&["docs/other.md", "fuzz/fuzz_only.toml"]);
        assert_eq!(nothing, Scope::Nothing);
        assert_eq!(unread, ["docs/other.md", "fuzz/fuzz_only.toml"]);
        for wide in ["Cargo.lock", ".cargo/config.toml"] {
            assert_eq!(
                scope(&["crates/core/src/lib.rs", wide]).0,
                Scope::Everything(wide.into())
            );
        }
    }
}
