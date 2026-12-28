//! The README's model tables are generated from the model catalog, and these tests fail when the two
//! differ, so that adding, removing or changing a model cannot leave the README behind
//! (`docs/maintainer-workflow.md` §7).
//!
//! Regenerate the tables with
//! `LUMEN_UPDATE_README=1 cargo test -p lumen-server --test readme_models`.

use lumen_server::catalog::{Catalog, ModelFamily, RecommendedModel, catalog};
use std::path::PathBuf;

const BEGIN: &str = "<!-- catalog:begin -->";
const END: &str = "<!-- catalog:end -->";
const REGENERATE: &str = "LUMEN_UPDATE_README=1 cargo test -p lumen-server --test readme_models";

fn readme_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../README.md")
}

fn readme() -> String {
    std::fs::read_to_string(readme_path()).expect("read README.md")
}

/// The README around the generated block: what a person wrote.
fn outside_the_block(readme: &str) -> String {
    let (head, rest) = readme
        .split_once(BEGIN)
        .unwrap_or_else(|| panic!("README.md has no `{BEGIN}` line"));
    let (_, tail) = rest
        .split_once(END)
        .unwrap_or_else(|| panic!("README.md has no `{END}` line"));
    format!("{head}{tail}")
}

/// A Hugging Face repo id as a link; an id that is not a repo (`flux2-dev`) as it is.
fn repo(id: &str) -> String {
    if id.contains('/') {
        format!("[`{id}`](https://huggingface.co/{id})")
    } else {
        format!("`{id}`")
    }
}

/// A chat model's repository; for a model that is one folder of a repository, the folder's page
/// (at the commit the app downloads) and its name.
fn repo_or_folder(id: &str, subfolder: Option<&str>, revision: Option<&str>) -> String {
    match subfolder {
        Some(folder) => format!(
            "[`{id}`](https://huggingface.co/{id}/tree/{}/{folder}), folder `{folder}`",
            revision.unwrap_or("main")
        ),
        None => repo(id),
    }
}

/// A chat model's repository cell: its repository or folder, and the file of another repository
/// the app downloads with it (at the commit the catalog pins). A companion of the model's own
/// repository is part of the model and is not named.
fn chat_repo(m: &RecommendedModel) -> String {
    let mut cell = repo_or_folder(m.id, m.subfolder, m.revision);
    if let Some(c) = m.companion.filter(|c| c.repo != m.id) {
        cell.push_str(&format!(
            ", plus `{}` of [`{}`](https://huggingface.co/{}/tree/{})",
            c.file, c.repo, c.repo, c.revision
        ));
    }
    cell
}

fn family_label(c: &Catalog, family: ModelFamily) -> &'static str {
    c.families
        .iter()
        .find(|f| f.family == family)
        .unwrap_or_else(|| panic!("the catalog recommends a model of {family:?}, not in FAMILIES"))
        .label
}

fn tables(c: &Catalog) -> String {
    let mut out = String::new();
    out.push_str("\n### Chat models\n\n");
    out.push_str("| Model | Repository | Family | Download | Min RAM |\n|---|---|---|---|---|\n");
    for m in &c.recommended {
        out.push_str(&format!(
            "| {} | {} | {} | {} GB | {} GB |\n",
            m.label,
            chat_repo(m),
            family_label(c, m.family),
            m.approx_size_gb,
            m.min_ram_gb
        ));
    }
    out.push_str("\n### Embedding models\n\n");
    out.push_str("| Model | Repository | Download | Min RAM |\n|---|---|---|---|\n");
    for m in &c.embeddings {
        out.push_str(&format!(
            "| {} | {} | {} GB | {} GB |\n",
            m.label,
            repo(m.id),
            m.approx_size_gb,
            m.min_ram_gb
        ));
    }
    out.push_str("\n### Image models (text to image)\n\n");
    out.push_str("| Model | Repository | Download | Min RAM |\n|---|---|---|---|\n");
    for m in &c.image_models {
        out.push_str(&format!(
            "| {} | {} | {} GB | {} GB |\n",
            m.label,
            repo(m.id),
            m.approx_size_gb,
            m.min_ram_gb
        ));
    }
    out.push('\n');
    out
}

#[test]
fn the_readme_model_tables_are_the_catalog() {
    let text = readme();
    let (head, rest) = text
        .split_once(BEGIN)
        .unwrap_or_else(|| panic!("README.md has no `{BEGIN}` line"));
    let (block, tail) = rest
        .split_once(END)
        .unwrap_or_else(|| panic!("README.md has no `{END}` line"));
    let want = tables(&catalog());
    if std::env::var_os("LUMEN_UPDATE_README").is_some() {
        std::fs::write(readme_path(), format!("{head}{BEGIN}{want}{END}{tail}"))
            .expect("write README.md");
        return;
    }
    assert_eq!(
        block, want,
        "README.md's model tables differ from the catalog: run `{REGENERATE}`, then check the \
         prose about the changed model by hand"
    );
}

/// A family the catalog serves is described by hand too (what it does and what it does not):
/// a table row alone does not say that a model reads images or has no `response_format`.
#[test]
fn every_catalog_family_is_described_outside_the_tables() {
    let prose = outside_the_block(&readme());
    for family in &catalog().families {
        assert!(
            prose.contains(family.label),
            "README.md never describes the family `{}` outside the generated tables",
            family.label
        );
    }
}

/// A download command in the README or the getting-started guide names a model the catalog lists,
/// so a retired recommendation cannot stay behind as an instruction.
#[test]
fn every_download_command_names_a_catalog_model() {
    let c = catalog();
    let known: Vec<&str> = c
        .recommended
        .iter()
        .map(|m| m.id)
        .chain(c.embeddings.iter().map(|m| m.id))
        .chain(c.image_models.iter().map(|m| m.id))
        .collect();
    for guide in ["README.md", "docs/getting-started.md"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(guide);
        // A command may continue on the next line after a backslash.
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {guide}: {e}"))
            .replace("\\\n", " ");
        let mut seen = 0;
        for line in text.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            for (i, word) in words.iter().enumerate() {
                let is_cli = matches!(*word, "hf" | "huggingface-cli");
                if is_cli && words.get(i + 1) == Some(&"download") {
                    let id = words.get(i + 2).copied().unwrap_or_default();
                    assert!(
                        known.contains(&id),
                        "{guide} says to download `{id}`, which the catalog does not list"
                    );
                    seen += 1;
                }
            }
        }
        assert!(seen > 0, "{guide} shows no download command to check");
    }
}
