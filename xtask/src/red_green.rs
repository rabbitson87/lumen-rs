//! Proves that every regression guard on this branch would have caught its
//! defect.
//!
//! A guard written *after* a fix is worth nothing until you show it fails
//! without the fix — and that is the easy mistake to make when the fix already
//! works. For each defect this reverts the fix in place, requires the named
//! guards to go RED, and puts the source back. A guard that passes with the
//! defect reintroduced is reported as VACUOUS and the run fails.
//!
//! Green is proved once per guard, on the clean tree, before the first
//! mutation and again after the last; red is proved per entry. Between them
//! the restore is checked by content — every touched file against its
//! original, and the whole tree (`git status`, `git diff`) against how it was
//! after the first clean pass — so an entry costs one build, not three.
//!
//! `--changed[=REV]` runs only the entries a diff touches, `--checkpoint` only
//! the ones that load a real checkpoint.
//!
//! Each entry also records the symptom the defect produced in production, so
//! `--list` doubles as the evidence for "this was already broken".

use crate::{changes, repo_root};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

/// A single in-place edit. Both sides must be non-empty: the reverse direction
/// searches for `replace`, and searching for an empty string matches
/// everywhere. Express a deletion as a sentinel comment instead.
struct Mutation {
    /// The file the edit applies to, relative to the repository root. Each
    /// entry names its own files, so `--changed` can tell from a diff which
    /// entries a change touches. (fastokens is vendored with lumen-rs's fixes:
    /// vendor/fastokens/PATCHES.md.)
    path: &'static str,
    find: &'static str,
    replace: &'static str,
}

struct Guard {
    package: &'static str,
    /// Full test path, matched with `--exact`.
    filter: &'static str,
    /// `--features` value; empty selects the crate default.
    features: &'static str,
    /// Restrict to the lib target — skips building the crate's binaries and
    /// examples for a guard that only needs the library. A crate with no lib
    /// target must leave this false.
    lib_only: bool,
    /// Integration test target for `--test`; empty runs every target.
    test_target: &'static str,
    /// The Metal guards take minutes in a debug build and seconds in release.
    release: bool,
    /// Environment for the guard's test run.
    env: &'static [(&'static str, &'static str)],
}

struct Defect {
    name: &'static str,
    symptom: &'static str,
    revert: &'static [Mutation],
    guards: &'static [Guard],
    /// Sites the fix touches. A fix applied at two render paths is not a moved
    /// anchor; anything other than this count is.
    occurrences: usize,
    needs_checkpoint: bool,
    /// Extra `libtest` arguments, e.g. `--ignored`.
    extra: &'static [&'static str],
}

/// A non-release guard with no extra environment; the constructors below
/// differ only in these.
const fn guard(
    package: &'static str,
    features: &'static str,
    lib_only: bool,
    test_target: &'static str,
    filter: &'static str,
) -> Guard {
    Guard {
        package,
        filter,
        features,
        lib_only,
        test_target,
        release: false,
        env: &[],
    }
}

const fn mlx(filter: &'static str) -> Guard {
    guard("lumen-mlx", "mlx-native", true, "", filter)
}
/// `lumen-mlx` lib guard with no feature and no GPU: the modules that compile under
/// `default = []` (`retained`, `session`, `prefix_cache`, the ungated half of `lib.rs`), so the
/// build takes seconds where an `mlx-native` one takes minutes.
const fn mlx_lib(filter: &'static str) -> Guard {
    guard("lumen-mlx", "", true, "", filter)
}
const fn dif(filter: &'static str) -> Guard {
    guard("lumen-diffusion", "mlx-native", false, "", filter)
}
/// Guard on an integration-test target over the ungated tool-calling surface.
///
/// No feature and no GPU: `gemma4_tool_syntax` and `grammar` both compile under
/// `default = []`, which is the entire reason they were hoisted out of the
/// `mlx-native` gate — so this guard builds in seconds where an `mlx-native`
/// one takes minutes. Also used by the fault sweeps, which are pure
/// bytes-in/`Result`-out and equally GPU-free.
const fn mlx_ungated_test(target: &'static str, filter: &'static str) -> Guard {
    guard("lumen-mlx", "", false, target, filter)
}

/// Integration-test guard that DOES need `mlx-native`.
///
/// Both config parsers have since been hoisted to ungated `qwen35_config` /
/// `gemma4_config`, so their sweeps moved to `mlx_ungated_test`. What is left
/// here genuinely needs the feature — `NativeWeights` holds `Array`, so the
/// safetensors sweep cannot be built without MLX.
const fn mlx_native_test(target: &'static str, filter: &'static str) -> Guard {
    guard("lumen-mlx", "mlx-native", false, target, filter)
}

/// `lumen-server` grew a lib target so its request types could be reached from
/// tests and fuzzing; these guards live in `engine.rs`, which moved with it.
const fn srv(filter: &'static str) -> Guard {
    guard("lumen-server", "mlx-native", true, "", filter)
}

/// `lumen-server` lib guard with no feature and no GPU: the modules that need neither (the
/// listener), so it builds in seconds where the `mlx-native` one takes minutes.
const fn srv_plain(filter: &'static str) -> Guard {
    guard("lumen-server", "", true, "", filter)
}

/// `lumen-app` lib guard: the desktop app's settings and the environment it launches the server
/// with. No feature and no GPU, so it builds in seconds once the app's dependencies are built.
const fn app(filter: &'static str) -> Guard {
    guard("lumen-app", "", true, "", filter)
}

/// `lumen-server` lib guard that loads a real checkpoint. Release, because
/// loading ~16 GB of weights in a debug build spends minutes before the test
/// starts; pair it with `needs_checkpoint` so the run skips without one.
const fn srv_checkpoint(filter: &'static str) -> Guard {
    Guard {
        release: true,
        ..srv(filter)
    }
}

/// `lumen-server` integration test over a real checkpoint (it may start the
/// server binary itself). Release, as `srv_checkpoint`.
const fn srv_checkpoint_test(target: &'static str, filter: &'static str) -> Guard {
    Guard {
        release: true,
        ..srv_test(target, filter)
    }
}

/// `lumen-mlx` lib guard built in release: a test that generates gigabytes of random weights on
/// the host spends minutes doing it in a debug build.
const fn mlx_release(filter: &'static str) -> Guard {
    Guard {
        release: true,
        ..mlx(filter)
    }
}

/// `lumen-mlx` lib guard over a real checkpoint: release, since a debug forward
/// over thousands of tokens takes minutes. Pair with `needs_checkpoint`.
const fn mlx_checkpoint(filter: &'static str) -> Guard {
    Guard {
        release: true,
        ..mlx(filter)
    }
}

/// `lumen-mlx` lib guard run the way `cargo xtask test`'s kernel pass runs it:
/// MLX compiling run-time kernels as Metal 3.1, what macOS 14 compiles with.
const fn mlx_oldest_metal(filter: &'static str) -> Guard {
    Guard {
        release: true,
        env: &[("MLX_METAL_LANGUAGE_VERSION", "3.1")],
        ..mlx(filter)
    }
}

/// `lumen-mlx` lib guard run with the prefill mask kernel off, so a block of any length builds its
/// mask from the composed ops (the kernel's oracle, and what a decode-sized block always uses).
const fn mlx_composed_mask(filter: &'static str) -> Guard {
    Guard {
        env: &[("LUMEN_INKLING2_MASK_KERNEL", "0")],
        ..mlx(filter)
    }
}

/// `lumen-mlx` lib guard that needs **no** feature — `grammar` is ungated
/// (pure llguidance + serde_json), so this builds in seconds where an
/// `mlx-native` lib guard takes minutes.
const fn core_mlx_lib(filter: &'static str) -> Guard {
    guard("lumen-mlx", "", true, "", filter)
}

/// `lumen-server` integration-test guard. Its lib target carries the request
/// types, so no feature is needed for the pure request-policy checks.
const fn srv_test(target: &'static str, filter: &'static str) -> Guard {
    guard("lumen-server", "", false, target, filter)
}

/// `lumen-core` is the FFI-free crate: no feature, no GPU, and the fastest
/// guards in the catalogue.
const fn core(filter: &'static str) -> Guard {
    guard("lumen-core", "", true, "", filter)
}

/// The common case: one site, no checkpoint, no extra `libtest` arguments.
const PLAIN: Defect = Defect {
    name: "",
    symptom: "",
    revert: &[],
    guards: &[],
    occurrences: 1,
    needs_checkpoint: false,
    extra: &[],
};

static DEFECTS: &[Defect] = &[
    Defect {
        name: "hub-download-asks-the-network-first",
        symptom: "after the move to hf-hub 1.0 a model already in the Hugging Face cache could \
                  fail to load: 1.0 asks the Hub before its cache and falls back only on \
                  transient errors, so a stale HF_TOKEN (401), a rate limit (429) or a renamed \
                  repo turned a cached model into a load error; hf-hub 0.5 read the cache first",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "        .maybe_revision(revision.clone())\n        .local_files_only(true)",
            replace: "        .maybe_revision(revision.clone())\n        .local_files_only(false) // defect: network first",
        }],
        guards: &[core_mlx_lib(
            "hf_download_tests::a_cached_hub_file_is_read_before_the_hub_is_asked",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-dense-slot-takes-any-bits",
        symptom: "on the affine 4-bit Gemma 4 build every decode step got slower the longer a \
                  process ran: 11.5 to 15.6 ms a token over about 4,000 steps. The dense-MLP \
                  compile slot traces 8-bit matmuls and was tried on the build's 4-bit dense MLP, \
                  so every call's trace failed and MLX kept one more empty compile-cache entry",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "            l.bits == 8 && l.group_size == 64 && l.mode == MODE_AFFINE && l.biases.is_some()",
            replace: "            l.group_size == 64 && l.mode == MODE_AFFINE && l.biases.is_some() // defect: any bits",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_dense_slot_takes_only_the_weights_it_traces",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-failed-compile-slot-is-retried",
        symptom: "a Gemma 4 compile slot whose trace failed was tried again on every call; MLX \
                  leaves a failed trace as an empty cache entry the next call cannot match, so \
                  each call traced again and the entry list each lookup scans kept growing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "        if slot_failed(slot) {\n            anyhow::bail!",
            replace: "        if false && slot_failed(slot) { // defect: retried\n            anyhow::bail!",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::a_failed_compile_slot_is_not_tried_again",
        )],
        ..PLAIN
    },
    Defect {
        name: "no-overlap-keyed-on-presence",
        symptom: "`LUMEN_MLX_NO_OVERLAP=0` — which reads as \"do not disable \
                  overlap\" — disabled it. The read was \
                  `env::var(..).is_err()`, keyed on the variable being SET at \
                  all, so every value including `0` and the empty string turned \
                  off overlap scheduling and slowed streaming. The comment two \
                  lines above it said `=1` restores the synchronous path",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: r#"        !no_overlap::get()"#,
            replace: r#"        std::env::var("LUMEN_MLX_NO_OVERLAP").is_err()"#,
        }],
        guards: &[mlx(
            "gemma4_backend::imp::tests::zero_does_not_disable_overlap",
        )],
        ..PLAIN
    },
    Defect {
        name: "parallel-tool-calls-not-enforced",
        symptom: "`parallel_tool_calls: false` was accepted and then not applied \
                  — a three-city prompt returned three tool calls either way. \
                  Two wrong fixes before the right one: keying off the grammar \
                  FINISHING lands one token before the `<tool_call|>` closer, so \
                  the turn was cut mid-frame and the client got HTTP 200 with an \
                  empty message; hanging the check off the grammar STATE left it \
                  inert on the imatrix-AWQ family, where `grammar_factory()` \
                  returns None and three calls came back regardless",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#"        self.stops_after_first_call() && token == TOK_TOOL_CALL_CLOSE"#,
            replace: r#"        let _ = token;
        false // defect: the cap never fires"#,
        }],
        guards: &[core_mlx_lib(
            "grammar::tests::the_one_call_stop_fires_on_the_closer_and_needs_no_grammar",
        )],
        ..PLAIN
    },
    Defect {
        name: "mtp-norm-double-fold",
        symptom: "the MTP head's RMSNorm `+1` fold was applied unconditionally, \
                  which is right for a raw HF snapshot and WRONG for every MTPLX \
                  Speed bundle — those ship the head pre-folded, so the load \
                  folded it twice. Invisible by construction: 1.37 + 1 is a \
                  bounded scale change, not the sign inversion the fold exists to \
                  prevent, so output stayed bit-exact lossless and only the \
                  accept rate fell. Measured 5 paired prompts per model, K=2 \
                  GEN=320 greedy: Qwen3.8-27B loses 0.055 accept on 5/5 prompts \
                  (t=12.1), Qwen3.6-27B 0.046 on 4/5. A single prompt cannot see \
                  it — the one prompt measured during the 3.8 port came out 0.018 \
                  the other way and was recorded as no signal",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_mtp.rs",
            find: r#"    mean_of_means < MTP_NORM_RUNG_THRESHOLD"#,
            replace: r#"    let _ = mean_of_means;
    true // defect: fold every checkpoint, including the pre-folded ones"#,
        }],
        guards: &[
            mlx(
                "qwen3_5_mtp::norm_convention_tests::the_two_rungs_are_classified_and_are_far_from_the_threshold",
            ),
            mlx("qwen3_5_mtp::norm_convention_tests::the_boundary_is_pinned"),
        ],
        ..PLAIN
    },
    Defect {
        name: "effort-ungated-in-token-count",
        symptom: "`usage.prompt_tokens` counted a reasoning-effort sentence the \
                  prompt did not contain. The renderer asks `resolved_effort`, \
                  which drops the level on a checkpoint whose chat template never \
                  declares `reasoning_effort`; the token counter used the \
                  client's raw `ov.reasoning_effort` instead. Measured on \
                  Qwen3.5-9B: a `thinking: true` request prefilled 12 tokens and \
                  reported 54, and `reasoning_effort: low` reported 42. The same \
                  figure feeds the context guard, so a request near the limit \
                  could be refused for tokens it never had. Found by driving a \
                  real session, not by any gate",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"            Self::Qwen35Family(m) if m.wants_reasoning_effort => ov.reasoning_effort,"#,
            replace: r#"            Self::Qwen35Family(_) => ov.reasoning_effort, // defect: ungated"#,
        }],
        guards: &[core_mlx_lib(
            "tests::effort_is_gated_on_the_checkpoint_declaring_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "replay-drops-think-block",
        symptom: "`session_id` never reused a single KV token on the Qwen path. \
                  A `thinking: false` generation prompt ends with \
                  `<think>\\n\\n</think>\\n\\n` and the reply follows it, but the \
                  replayed assistant turn was rendered without that block — so \
                  the new prompt was not a token-prefix of what the model had \
                  been fed, `prompt.starts_with(stored)` failed at the first \
                  assistant token, and every turn cold-prefilled the entire \
                  conversation while reporting nothing. Measured on \
                  Qwen3.8-27B: a replayed turn occupied 16 tokens of framing \
                  where generation produced 2. It was also a prompt-fidelity \
                  bug — 3.8's template defaults `preserve_thinking` to true, so \
                  lumen was rendering the non-default branch. With a \
                  6324-token system prompt the fix takes turn 2 from a 48 s \
                  cold prefill to 0.44 s",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"    template.contains("preserve_thinking is undefined")"#,
            replace: r#"    { let _ = template; false } // defect: replay drops the think block"#,
        }],
        guards: &[mlx(
            "tests::a_replayed_assistant_turn_matches_what_the_model_was_fed",
        )],
        ..PLAIN
    },
    Defect {
        name: "reasoning-trace-has-no-wire-field",
        symptom: "a `thinking: true` session could not reuse one KV token. The \
                  generation prompt stops at an open `<think>` block and the \
                  model writes the trace itself, so the tokens in the cache \
                  contain reasoning — but the request type had nowhere to put \
                  it, so the replayed turn re-rendered with an empty block and \
                  diverged from its own KV at that point. The trace was not \
                  even unavailable: the server emits it as \
                  `ChatMessageResponse.reasoning`, so a client handing our own \
                  response object back was returning it and being ignored. \
                  Fixed by reading the three spellings that reach us — \
                  `reasoning_content` (DeepSeek/vLLM, and Qwen's own template's \
                  field name), `reasoning` (ours), and the `<think>` envelope \
                  already inside `content` — and folding them into the one \
                  representation the renderers read",
        revert: &[
            Mutation {
                path: "crates/lumen-server/src/types.rs",
                find: r#"    if !role.eq_ignore_ascii_case("assistant") {"#,
                replace: "    if true {\n        // defect: the trace never reaches the prompt",
            },
            Mutation {
                path: "crates/lumen-mlx/src/lib.rs",
                find: "                crate::chat_io::split_reasoning_envelope(content)\n",
                replace: "                (\"\", content.as_str()) // defect: trace dropped\n",
            },
        ],
        guards: &[
            srv("types::reasoning_round_trip::the_deepseek_field_name_is_accepted"),
            srv("types::reasoning_round_trip::the_field_lumen_emits_is_a_field_lumen_reads"),
            mlx("tests::a_replayed_thinking_turn_matches_what_the_model_was_fed"),
        ],
        ..PLAIN
    },
    Defect {
        name: "anthropic-thinking-block-rejected",
        symptom: "the Anthropic Messages API *requires* a client to replay the \
                  thinking blocks of any assistant turn it sends back once \
                  extended thinking is on. `AnthropicContentBlock` is \
                  deliberately exhaustive, and `thinking` was not one of its \
                  variants — so a client doing exactly what the spec demands \
                  had the whole request rejected with `unknown variant \
                  \"thinking\"`, not just the block dropped. Fixed by accepting \
                  `thinking` (folded into the reasoning envelope so the trace \
                  reaches the prompt) and `redacted_thinking` (accepted and \
                  ignored — the payload is encrypted, and the client had no \
                  choice about receiving it), while an unrecognized type still \
                  fails",
        revert: &[Mutation {
            path: "crates/lumen-server/src/types.rs",
            find: "    Thinking {\n        #[serde(default)]\n        thinking: String,",
            replace: "    #[serde(rename = \"thinking_defect_replay\")]\n    Thinking {\n        \
                      #[serde(default)]\n        thinking: String,",
        }],
        guards: &[srv(
            "types::reasoning_round_trip::an_anthropic_thinking_block_is_accepted_and_kept",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-thinking-trace-served-as-the-answer",
        symptom: "with thinking on, the Qwen *prompt* opens the `<think>` block \
                  and the model writes its trace with no opener of its own, \
                  closing with a bare `</think>`. The parser started in \
                  `Visible` and so never entered the thinking state at all. \
                  Measured on Qwen3.8-27B: a `thinking:true` request came back \
                  with **no `reasoning` field**, the raw chain-of-thought as \
                  `content`, and the stray close tag sitting in the middle of \
                  the answer — `\"We need answer user's simple request: … \
                  red.\\n</think>\\n\\nRed\"`. The default is that `content` \
                  carries the visible answer alone, so every thinking-on turn \
                  ever served violated it. The state cannot be recovered after \
                  the fact: visible text streams as it arrives, so by the time \
                  the close tag shows up the trace has already gone out as \
                  content deltas",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "        Self {\n            state: State::Thinking,\n            \
                   in_think: true,\n            ..Self::new()\n        }",
            replace: "        Self::new() // defect: the prompt's open block is invisible",
        }],
        guards: &[mlx(
            "qwen3_5_tools::tests::a_prompt_opened_think_block_is_reasoning_not_visible_text",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-plain-path-never-split-reasoning",
        symptom: "the no-tools Qwen path runs no parser at all — it returned \
                  the whole decode as `visible` with `reasoning: String::new()` \
                  hardcoded, on both the streaming and non-streaming entry \
                  points. So the trace reached the client as the answer even \
                  though the tool path had separated it correctly for turns \
                  that happened to declare a tool. Fixed with a splitter that \
                  routes trace bytes to `BackendStreamEvent::Reasoning` as they \
                  arrive, holding back any tail that could still grow into \
                  `</think>` across a decode-step boundary. Gating it on the \
                  thinking flag is load-bearing: a thinking-off reply carries \
                  no close tag and is byte-indistinguishable from a trace that \
                  ran out of budget, so an ungated split answered `content: \
                  \"\"`, `reasoning: \"Red\"` — caught by hand against the \
                  running server, after the whole suite was green",
        revert: &[
            Mutation {
                path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
                find: "    let Some(idx) = text.find(\"</think>\") else {\n        \
                       return (text, \"\");",
                replace: "    let Some(idx) = text.find(\"\\u{0}never\") else {\n        \
                          return (\"\", text);",
            },
            Mutation {
                path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
                find: "            phase: if thinking_open {\n                Phase::Trace",
                replace: "            phase: if false {\n                Phase::Trace",
            },
        ],
        guards: &[
            mlx("qwen3_5_tools::tests::the_plain_path_splits_a_prompt_opened_trace"),
            mlx("qwen3_5_tools::tests::the_streaming_splitter_holds_a_tag_split_across_chunks"),
        ],
        ..PLAIN
    },
    Defect {
        name: "qwen-image-reply-serves-its-reasoning-as-the-answer",
        symptom: "a picture sends a Qwen request without tools down a branch of its own, and that \
                  branch never got the split the entry above added to the text one: with reasoning \
                  on, `content` was the whole trace, a bare `</think>` and then the answer, and \
                  there was no `reasoning` field. The same request without the picture, or with a \
                  tool declared, came back right. Found on Qwen4-35B-A3B through the running server",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "                    seq_id,\n                    |t| stops.feed(t),\n                    \
                   effort,\n                )?;\n                \
                   Ok(plain_reply(&visible, thinking, m.take_stop()))",
            replace: "                    seq_id,\n                    |t| stops.feed(t),\n                    \
                      effort,\n                )?;\n                \
                      // defect: the whole decode is the answer\n                \
                      Ok(crate::chat_io::ParsedResponse { visible, stop: m.take_stop(), ..Default::default() })",
        }],
        guards: &[mlx(
            "tests::an_image_reply_keeps_its_reasoning_out_of_the_answer_as_a_text_one_does",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-image-stream-sends-its-reasoning-as-text",
        symptom: "the streaming half of the entry above: every delta of an image reply went out as \
                  answer text. A client cannot take a delta back, so splitting only the final reply \
                  would leave the trace on the stream",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "                let visible = stream_plain_reply(thinking, &mut on_event, |sink| {\n                    \
                   m.chat_streaming_with_images(",
            replace: "                // defect: the stream is not told that the trace is open\n                \
                      let visible = stream_plain_reply(false, &mut on_event, |sink| {\n                    \
                      m.chat_streaming_with_images(",
        }],
        guards: &[mlx(
            "tests::an_image_reply_keeps_its_reasoning_out_of_the_answer_as_a_text_one_does",
        )],
        ..PLAIN
    },
    Defect {
        name: "trace-closed-twice-streams-a-think-close",
        symptom: "the splitter drops a stray `</think>` from the answer, but not from the first \
                  text after the trace, which it released as it was. A model that closed its trace \
                  twice streamed `</think>Blue` to the client, and the same reply taken whole said \
                  `Blue`. Found in review of the image fix above",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "        (reasoning, self.take_visible())",
            replace: "        // defect: the first answer text goes out as it is\n        \
                      (reasoning, std::mem::take(&mut self.held))",
        }],
        guards: &[core_mlx_lib(
            "qwen3_5_tools::tests::a_trace_closed_twice_streams_what_the_whole_reply_says",
        )],
        ..PLAIN
    },
    Defect {
        name: "stray-think-close-reaches-the-answer",
        symptom: "a reasoning-first checkpoint sometimes closes a `<think>` \
                  block it never opened, even on a thinking-OFF turn where the \
                  prompt handed it an already-closed one. Measured on \
                  Qwen3.8-27B: `'Blue\\n</think>\\n\\nBlue'` — never at \
                  temperature 0 (0/16), rarely when sampling (1/32 at 0.8, 2/6 \
                  at the 0.7 default), so it is the model's doing and not a \
                  prompt defect: the rendered generation prompt ends with a \
                  closed `<think>\\n\\n</think>\\n\\n`, checked by rendering it. \
                  The tool-aware parser has dropped an unbalanced close since \
                  it was written, so the identical reply came back one way with \
                  tools attached and another way without — the plain path \
                  handed the raw delimiter to the client. Dropping rather than \
                  re-reading it as a delimiter is deliberate: the text before \
                  it cannot be moved to `reasoning` on the streaming surface \
                  because it has already gone out as content deltas, so \
                  splitting the batch surface alone would make the two \
                  disagree instead. A balanced pair the model quotes is left \
                  alone, and the depth is carried across deltas because such a \
                  pair almost always spans decode steps",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "                out.push_str(&rest[..c]);\n                if *depth > 0 {",
            replace: "                out.push_str(&rest[..c]);\n                \
                      if true { // defect: the stray tag survives",
        }],
        guards: &[
            mlx("qwen3_5_tools::tests::a_stray_close_tag_never_reaches_the_answer"),
            mlx("qwen3_5_tools::tests::the_streaming_splitter_drops_a_stray_close_the_same_way"),
        ],
        ..PLAIN
    },
    Defect {
        name: "inference-error-drops-its-cause",
        symptom: "an inference failure reached the client naming only its \
                  outermost context. A Metal out-of-memory arrived as \
                  `\"inference error: native mlx-rs runner: prefill forward \
                  (seq_id=3)\"` — true, and useless: the link that says the GPU \
                  ran out of memory was one level down and anyhow's plain \
                  `Display` prints only the head of the chain. All three routes \
                  formatted with `{e}` independently, so the loss was in three \
                  places at once. With `{e:#}` the same failure now carries \
                  `[METAL] Command buffer execution failed: Insufficient Memory \
                  (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)` all \
                  the way to the client, on the batch and streaming surfaces of \
                  both APIs. Folded into one shared helper so a fourth route \
                  cannot quietly reintroduce the lossy form",
        revert: &[Mutation {
            path: "crates/lumen-server/src/types.rs",
            find: "    format!(\"inference error: {e:#}\")",
            replace: "    format!(\"inference error: {e}\") // defect: cause dropped",
        }],
        guards: &[srv(
            "types::inference_error_carries_its_cause::the_root_cause_survives_into_the_message",
        )],
        ..PLAIN
    },
    Defect {
        name: "session-reuse-needs-a-nonstandard-field",
        symptom: "KV reuse on the Qwen plain-chat path was reachable only \
                  through `session_id` — a Lumen extension that neither the \
                  OpenAI nor the Anthropic request defines, so no stock client \
                  sends it and every one of them re-prefilled the entire \
                  conversation on every turn. The tool path had auto-keyed \
                  itself from the system hash for ages, and the Gemma arm did \
                  too; only Qwen's flat path still demanded the field. Fixed by \
                  letting the prompt identify its own conversation: a session's \
                  stored tokens are what the model was fed plus what it \
                  generated, so a session whose tokens are a strict prefix of \
                  this prompt IS this conversation one turn earlier. That is \
                  also the gate reuse was always guarded by, so a guessed key \
                  costs a prefill and never an answer — verified by output: the \
                  auto path is byte-identical to the explicit-`session_id` path \
                  on the same conversation. Measured on Qwen3.8-27B with no \
                  `session_id` anywhere: turn 1 4.55 s, then 0.41 s and 0.40 s",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/session.rs",
            find: "        .filter_map(|(k, s)| s.reusable_len(prompt_ids).map(|n| (k, n)))",
            replace: "        .filter_map(|(k, s)| { let _ = (k, s, prompt_ids); None::<(&String, usize)> })",
        }],
        guards: &[core_mlx_lib(
            "session::tests::a_prompt_finds_its_own_conversation_without_being_told_which",
        )],
        ..PLAIN
    },
    Defect {
        name: "anthropic-output-drops-thinking-block",
        symptom: "the Anthropic route emitted no `thinking` content block, on \
                  either surface — the non-streaming assembler simply never \
                  built one, and the SSE loop discarded `ReasoningDelta` under \
                  a comment saying proper wiring was 'deferred'. So an \
                  Anthropic client could not see the trace, and — the part that \
                  costs something — could not hand it back, which is what a \
                  thinking-enabled conversation needs to extend its KV instead \
                  of re-prefilling every turn. Measured on Qwen3.8-27B once the \
                  block existed: a client echoing our own `content[]` back gets \
                  `reuse cached=321 suffix=15` in 283 ms where one that drops \
                  the block gets `divergent prompt` and a 2237 ms re-prefill. \
                  Gated on the request's own thinking flag, which on this API \
                  is the client's alone, so a caller that never opted in sees \
                  exactly the `content[]` it saw before",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: "    if emit_thinking && !reasoning.is_empty() {",
            replace: "    if false && !reasoning.is_empty() { // defect: the trace is dropped",
        }],
        guards: &[srv(
            "engine::anthropic_thinking_blocks::the_trace_comes_first_then_text_then_tools",
        )],
        ..PLAIN
    },
    Defect {
        name: "anthropic-stream-block-indices-pinned",
        symptom: "Anthropic identifies every streaming delta by its index into \
                  the final `content[]`, and the SSE loop hardcoded them: text \
                  was pinned to `index:0` by a `const` prefix and tool blocks \
                  started at 1. That was correct only while nothing could \
                  precede the text — a `thinking` block ahead of it shifts every \
                  later index by one, and a delta carrying the wrong index is \
                  still well-formed JSON, so the failure is a client quietly \
                  assembling one block's bytes into another. Fixed by giving the \
                  indices an owner (`BlockStream`) that emits the block \
                  lifecycle frames and can be read back by a test, which the \
                  loop writing straight to a socket could not be",
        revert: &[Mutation {
            path: "crates/lumen-server/src/routes/messages.rs",
            find: "        self.next_index = idx.saturating_add(1);",
            replace: "        self.next_index = 0; // defect: every block claims index 0",
        }],
        guards: &[
            srv(
                "routes::messages::tests::a_thinking_block_takes_index_zero_and_pushes_the_rest_along",
            ),
            srv(
                "routes::messages::tests::without_a_trace_text_is_still_index_zero_and_tools_start_at_one",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "qwen-tool-stream-drops-the-trace",
        symptom: "the tool-aware Qwen parser accumulated the reasoning for \
                  `finish()` but never emitted it as it arrived, so the \
                  non-streaming answer carried the trace and the streaming one \
                  had none at all. Found against the running server while \
                  verifying the Anthropic thinking block: a thinking-enabled \
                  request WITH tools streamed `text@0, tool_use@1` and nothing \
                  else, where the same request without tools streamed \
                  `thinking@0, text@1`. The tool path is the agentic one, so \
                  this was the case where it mattered most — and it cost the \
                  OpenAI route its `delta.reasoning` on exactly the same turns",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "                events.push(Qwen35ParseEvent::Reasoning(chunk));",
            replace: "                let _ = &chunk; // defect: kept but never streamed",
        }],
        guards: &[mlx(
            "qwen3_5_tools::tests::the_tool_parser_streams_the_trace_instead_of_only_keeping_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "tools-replay-doubles-think-block",
        symptom: "the tool-calling renderer prefixed its own empty `<think>` \
                  block to whatever the assistant turn's text already was. With \
                  `LUMEN_REASONING_IN_CONTENT=1` — or any client echoing that \
                  content back — the trace is already in there, so the turn \
                  rendered as `<think>\\n\\n</think>\\n\\n<think>\\n…`, two \
                  nested blocks in a shape no Qwen template emits, and the \
                  reasoning landed in the visible-text slot. Fixed by splitting \
                  the envelope out and rendering the trace inside the one block \
                  the template defines",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "        split_reasoning_envelope(content)\n    };",
            replace: "        (\"\", content) // defect: block not split\n    };",
        }],
        guards: &[mlx(
            "qwen3_5_tools::tests::a_replayed_tool_turn_carries_the_trace_it_was_given",
        )],
        ..PLAIN
    },
    Defect {
        name: "mtp-drops-sampling-knobs",
        symptom: "the MTP speculative path rebuilt its `SamplingConfig` from a \
                  few scalars with `..default()`, silently dropping `top_k`, \
                  `min_p` and every penalty. MTP auto-enables on a checkpoint \
                  that ships an MTP head, so that was the LIVE decode path: \
                  measured on Qwen3.8-27B, `top_k: 1` at temperature 1.5 \
                  returned 3/3 distinct garbled replies instead of collapsing \
                  to the argmax, and `repeat_penalty: 1.8` changed nothing at \
                  all. Found immediately after wiring request temperature — \
                  fixing the entry points was not enough, because the value \
                  reached a second place that threw most of it away",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"    (c.repeat_penalty - 1.0).abs() < 1e-6"#,
            replace: r#"    true || (c.repeat_penalty - 1.0).abs() < 1e-6 // defect: penalties silently dropped"#,
        }],
        guards: &[mlx(
            "tests::speculative_decode_refuses_sampling_it_cannot_reproduce",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-sampling-discarded",
        symptom: "`temperature` and `top_p` were accepted and ignored on the \
                  entire Qwen family — all four entry points on `MlxBackend` \
                  opened with `let _ = (top_p, temperature, ov)`, so decoding \
                  was greedy whatever the client sent, and no error said so. \
                  Measured on Qwen3.8-27B: `temperature: 1.5, top_p: 1.0` \
                  returned byte-identical text 4/4, with MTP on AND off. The \
                  doc comment above `chat` claimed the opposite (\"its sampling \
                  is configured via REPEAT_PENALTY env and request-level \
                  temperature\") — `REPEAT_PENALTY` was read nowhere on that \
                  path either. It survived because every test and every \
                  by-hand check ran at temperature 0, where correct and broken \
                  emit the same bytes",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"            temperature: temperature.max(0.0),"#,
            replace: r#"            temperature: 0.0, // defect: request temperature discarded"#,
        }],
        guards: &[core_mlx_lib(
            "tests::a_request_asking_for_randomness_gets_a_sampler",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-completion-sampling-dropped",
        symptom: "`/v1/completions` on Qwen still opened with \
                  `let _ = (temperature, top_p, ov)` after the chat entry points \
                  were fixed, and installed no sampling at all. Its decode steps \
                  read whatever the last request installed: a sampled completion \
                  decoded greedily (measured on Qwen3.6-35B-A3B: \
                  `temperature: 0.7` ran at the greedy pipeline's 9.0 ms/token \
                  with identical text on every run), and a greedy completion \
                  after a sampled chat request sampled",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "                // temperature and seed, and never with its own.\n                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(\n                    temperature,\n                    top_p,\n                    ov,\n                ));",
            replace: "                // temperature and seed, and never with its own.\n                let _ = (temperature, top_p, ov); // defect: the request's sampling is dropped",
        }],
        guards: &[core_mlx_lib(
            "tests::a_completion_decodes_with_its_own_sampling",
        )],
        ..PLAIN
    },
    Defect {
        name: "tool-schema-uncounted-in-usage",
        symptom: "`usage.prompt_tokens` omitted the entire tool-schema block. \
                  The counter rendered through the tool-free `build_chat_input` \
                  while the request decoded through the tool-aware renderer, so \
                  the error was zero at zero tools and grew with the client's \
                  schema. Measured on Qwen3.8-27B with ONE tool declared: \
                  OpenAI reported 39 prompt tokens against a 279-token prefill, \
                  Anthropic 20 against 259 — 7x under. An agentic client \
                  shipping thirty tools is billed for a fraction of its prompt, \
                  and `guard_prompt_fits` admits on that same fraction, so a \
                  prompt over the context cap passes the guard and fails deeper \
                  in. Found by driving a real session; every gate was green",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"                m.build_chat_input_with_tools(messages, thinking, tools, tool_choice, effort)
                    .map(|(ids, _prefill)| ids)"#,
            replace: r#"                { let _ = (tools, tool_choice); m.build_chat_input(messages, thinking, effort) } // defect: tool block uncounted"#,
        }],
        guards: &[core_mlx_lib(
            "tests::the_prompt_count_renders_the_tool_block_the_model_is_shown",
        )],
        ..PLAIN
    },
    Defect {
        name: "tool-history-uncounted",
        symptom: "a request carrying tool history — prior assistant \
                  `tool_calls`, `role:\"tool\"` results, Anthropic \
                  `tool_use`/`tool_result` — was counted from its flattened \
                  `(role, content)` pairs while it decoded from `ChatTurn`s. \
                  Qwen's flat renderer drops tool turns and calls, the \
                  Anthropic flattening drops the blocks, and Gemma's rejects \
                  role `tool` (chars/4 fallback). Documented as a turn-framing \
                  gap of \"tens of tokens\"; measured on Qwen3.5-9B it was the \
                  whole tool result — a 34.8K-token prefill reported as 32.7K — \
                  in `usage.prompt_tokens` and in what `guard_prompt_fits` \
                  admitted on. Found by the per-request `[tokenize]` line in \
                  task 016",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"                m.build_chat_input_with_tools_from_history(
                    turns,
                    thinking,
                    tools,
                    tool_choice,
                    effort,
                )
                .map(|(ids, _prefill)| ids)"#,
            replace: r#"                { let flat: Vec<(String, String)> = turns.iter().map(|t| match t { crate::chat_io::ChatTurn::System(s) => ("system".to_string(), s.to_string()), crate::chat_io::ChatTurn::User(s) => ("user".to_string(), s.to_string()), crate::chat_io::ChatTurn::Assistant { text, .. } => ("assistant".to_string(), text.to_string()), crate::chat_io::ChatTurn::Tool { content, .. } => ("tool".to_string(), content.to_string()) }).collect(); m.build_chat_input_with_tools(&flat, thinking, tools, tool_choice, effort).map(|(ids, _prefill)| ids) } // defect: tool history flattened"#,
        }],
        guards: &[core_mlx_lib(
            "tests::the_history_count_renders_the_tool_turns_the_model_is_shown",
        )],
        ..PLAIN
    },
    Defect {
        name: "anthropic-batch-guard-omits-images",
        symptom: "a non-streaming /v1/messages request was admitted on its \
                  rendered text alone: every image's placeholder run (~280 \
                  soft tokens each on Gemma 4) slipped past the prompt cap that \
                  OpenAI and Anthropic streaming enforce, and was added only \
                  afterwards, to `usage` — so the figure a request was admitted \
                  on was not the figure it reported. Found in task 016",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: ") + image_tokens;\n            guard_prompt_fits(&mut self.backend, prompt_tokens)?;",
            replace: ") + image_tokens;\n            // defect: the guard sees the text alone\n            guard_prompt_fits(&mut self.backend, prompt_tokens - image_tokens)?;",
        }],
        guards: &[srv_checkpoint(
            "engine::anthropic_batch_image_admission::the_batch_guard_admits_on_the_count_it_reports",
        )],
        occurrences: 2, // the flat branch and the tool-history branch
        needs_checkpoint: true,
        extra: &["--ignored"],
    },
    Defect {
        name: "server-binds-every-interface",
        symptom: "lumen-app's host scope (\"localhost (127.0.0.1)\" by default) \
                  reached the server as LUMEN_HOST and was never read: every \
                  launch bound 0.0.0.0, putting an API with no auth on the \
                  network, while the README promised a 127.0.0.1 default",
        revert: &[Mutation {
            path: "crates/lumen-server/src/access.rs",
            find: "        .unwrap_or(\"127.0.0.1\");",
            replace: "        .unwrap_or(\"0.0.0.0\"); // defect: every interface",
        }],
        guards: &[srv("access::tests::the_listener_defaults_to_loopback")],
        ..PLAIN
    },
    Defect {
        name: "api-key-not-enforced",
        symptom: "lumen-app's API key reached the server as LUMEN_API_KEY and was \
                  never read: a setup the app showed as key-protected answered \
                  every request without one",
        revert: &[Mutation {
            path: "crates/lumen-server/src/access.rs",
            find: "        if path == \"/health\" || method == \"OPTIONS\" {",
            replace: "        if true {\n            // defect: the key is never checked",
        }],
        guards: &[srv(
            "access::tests::a_configured_key_is_required_everywhere_but_health_and_preflight",
        )],
        ..PLAIN
    },
    Defect {
        name: "cors-setting-ignored",
        symptom: "lumen-app's CORS scope reached the server as LUMEN_CORS and was \
                  never read: no response carried CORS headers, so a browser \
                  client failed under every setting, \"all\" included",
        revert: &[Mutation {
            path: "crates/lumen-server/src/access.rs",
            find: "            Self::All => Some(\"*\".to_string()),",
            replace: "            Self::All => None, // defect: CORS never applied",
        }],
        guards: &[srv("access::tests::all_and_off_ignore_the_origin")],
        ..PLAIN
    },
    Defect {
        name: "completions-unguarded",
        symptom: "/v1/completions was the one surface with no prompt-size guard: \
                  a raw prompt of any size went straight to prefill, where an \
                  oversized prompt is a Metal out-of-memory instead of a refusal",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: "        guard_prompt_fits(&mut self.backend, prompt_tokens)?;\n\n        let ov = req.sampling_overrides();\n        let output_ids = self.backend.generate(",
            replace: "        // defect: no guard\n\n        let ov = req.sampling_overrides();\n        let output_ids = self.backend.generate(",
        }],
        guards: &[srv_checkpoint(
            "engine::completion_admission::a_raw_prompt_over_the_cap_is_refused",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "prompt-refusal-reported-as-server-error",
        symptom: "a prompt the size guard refused went out as HTTP 500 on every \
                  batch route — a server error, which the OpenAI and Anthropic \
                  SDKs retry, resending a prompt that can only be refused again; \
                  the Anthropic body even said invalid_request_error",
        revert: &[Mutation {
            path: "crates/lumen-server/src/types.rs",
            find: "        400\n    } else {\n        500\n    }",
            replace: "        500 // defect: refusals reported as server errors\n    } else {\n        500\n    }",
        }],
        guards: &[srv(
            "engine::prompt_refusal_status::a_refused_prompt_goes_out_as_a_client_error",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma-cached-stream-thought-channel",
        symptom: "a streaming response_format request that carried a system \
                  message — so a prefix-cache key — degenerated on Gemma 4: \
                  both cached streaming routes rendered the prompt with the \
                  thought channel open while the JSON grammar masked from token \
                  0. The gemma-thought-channel fix had reached the uncached \
                  routes only, and the token counter assumed the channel closed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: "            let close_thought_channel = response_schema.is_some();",
            replace: "            let close_thought_channel = false; // defect: channel left open",
        }],
        // The end-to-end test (`engine::gemma_structured_stream`) went green
        // with the defect once sliding-layer attention changed numerics: an
        // open channel under a JSON grammar degenerates or not depending on
        // rounding. The guard checks the ids both cached routes render.
        guards: &[mlx_checkpoint(
            "gemma4_backend::imp::tests::a_cached_route_closes_the_thought_channel_for_a_schema",
        )],
        occurrences: 1, // `cached_prompt_and_prefill`, shared by both cached routes
        needs_checkpoint: true,
        extra: &["--ignored"],
    },
    Defect {
        name: "temperature-zero-is-a-coin-flip",
        symptom: "the same temperature-0 request gave 2-3 different answers \
                  across runs of one Gemma 4 binary: its default repeat \
                  penalty keeps such requests off the greedy path, the sampler \
                  scaled by 1/1e-5 and drew, and an exact bf16 tie at the top \
                  was settled by an RNG seeded from the clock",
        revert: &[Mutation {
            path: "crates/lumen-core/src/sampling.rs",
            find: "    if cfg.temperature <= 0.0 {\n        return argmax_lowest(logits);\n    }\n\n    // Temperature scaling before softmax.\n    let t = cfg.temperature;",
            replace: "    // defect: temperature 0 drawn from the RNG\n\n    // Temperature scaling before softmax.\n    let t = cfg.temperature.max(1e-5);",
        }],
        guards: &[core(
            "sampling::tests::temperature_zero_breaks_a_tie_the_same_way_on_every_seed",
        )],
        ..PLAIN
    },
    Defect {
        name: "top-p-draw-ignores-the-kept-mass",
        symptom: "a top-p draw scaled its uniform by 1 instead of the nucleus \
                  mass, so the mass top-p cut away fell through to the last \
                  token kept and the least likely survivor came up far too \
                  often; every draw was still inside the nucleus, so only a \
                  test of the sampled distribution itself sees it",
        revert: &[Mutation {
            path: "crates/lumen-core/src/sampling.rs",
            find: "    let r = rng.next_f32() * mass;\n    let mut acc = 0.0_f32;\n    for &i in &kept {",
            replace: "    let r = rng.next_f32(); // defect: the kept mass is ignored\n    let mut acc = 0.0_f32;\n    for &i in &kept {",
        }],
        guards: &[core(
            "sampling::nucleus_tests::sampled_tokens_follow_the_nucleus_distribution",
        )],
        ..PLAIN
    },
    Defect {
        name: "rng-seed-plus-position",
        symptom: "an MTP cycle seeded its generator with `seed + offset`, so a \
                  request seeded `s` drew at position `p` exactly what one \
                  seeded `s + 1` drew at `p - 1`: a client retrying with the \
                  next seed got the same draws one token later",
        revert: &[Mutation {
            path: "crates/lumen-core/src/sampling.rs",
            find: "        Self::new(splitmix64(splitmix64(splitmix64(seed) ^ position) ^ stream))",
            replace: "        Self::new(seed.wrapping_add(position).wrapping_add(stream)) // defect: added, not mixed",
        }],
        guards: &[core(
            "sampling::tests::a_position_keyed_generator_is_its_own_sequence",
        )],
        ..PLAIN
    },
    Defect {
        name: "greedy-decode-drops-the-grammar",
        symptom: "on Gemma 4 a grammar was applied only by the sampled decode \
                  branch, so a greedy request (temperature 0, penalties off — \
                  `repeat_penalty: 1.0` from the client is enough) decoded with \
                  no mask: response_format and forced tool calls came back as \
                  free text",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: "                    .or_else(|| grammar.is_some().then(SamplingConfig::default));",
            replace: "                    ; // defect: greedy decode ignores the grammar",
        }],
        guards: &[srv_checkpoint(
            "engine::gemma_greedy_grammar::a_greedy_request_still_gets_its_schema",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma-boundary-prefill-unchunked",
        symptom: "a 35.8K-token Gemma 4 prompt failed: the prefix cache's \
                  boundary snapshot was prefilled in one forward, and a global \
                  layer's attention scores asked Metal for 41 GB; the snapshot \
                  had been stored before anything was evaluated, so every later \
                  request with that system prompt failed too, until restart",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: "        if at < boundary {\n            model\n                .forward_last_token_chunked_by(&prompt[at..boundary], cache, grid)",
            replace: "        if at < boundary {\n            model\n                .forward_last_token(&prompt[at..boundary], cache) // defect: one pass",
        }],
        guards: &[srv_checkpoint(
            "engine::gemma_chunked_prefill::a_long_prompt_is_prefilled_in_chunks",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma-batch-prefill-unchunked",
        symptom: "every non-streaming Gemma 4 request prefilled its prompt in \
                  one forward — only the streaming decode loop chunked — so a \
                  long batch prompt materialized whole-prompt attention scores \
                  and failed where the same prompt streamed fine",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "                self.forward_last_token_chunked(prompt_ids, cache)",
            replace: "                self.forward_last_token(prompt_ids, cache) // defect: one pass",
        }],
        guards: &[srv_checkpoint(
            "engine::gemma_chunked_prefill::a_long_prompt_is_prefilled_in_chunks",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma-drop-leaves-boundary-snapshot",
        symptom: "DELETE /v1/prefix-cache/{key} on Gemma 4 removed the \
                  full-prompt snapshot but not its system-boundary sibling, so \
                  the next request with the key forked the boundary right back \
                  — the route could not evict the entry a failed prefill left",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: "            let boundary = self.prefix_caches.remove(&Self::sys_key(key)).is_some();",
            replace: "            let boundary = false; // defect: the boundary snapshot survives",
        }],
        guards: &[srv_checkpoint(
            "engine::gemma_prefix_cache_drop::dropping_a_key_drops_its_boundary_snapshot_too",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "streams-delivered-in-one-burst",
        symptom: "every streaming response, OpenAI and Anthropic, reached the \
                  client in one burst when generation finished — 80 Qwen 9B \
                  deltas all at 2,894 ms of a 2,894 ms stream, Anthropic's \
                  message_start included — so time to first token was the \
                  whole generation. The engine ran as a tokio task that never \
                  yields, and the SSE writer it woke waited on the engine's own \
                  worker until the request was done",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: "        std::thread::Builder::new()\n            .name(\"lumen-engine\".into())\n            .spawn(move || {\n                tokio::runtime::Builder::new_current_thread()\n                    .enable_all()\n                    .build()\n                    .expect(\"engine runtime\")\n                    .block_on(self.run(rx))\n            })?;",
            replace: "        tokio::spawn(async move { self.run(rx).await }); // defect: engine on a tokio worker",
        }],
        // An in-process engine test stayed green with the defect: the stall was
        // the server runtime's scheduling, so the guard drives the real binary.
        guards: &[srv_checkpoint_test(
            "streaming_delivery",
            "the_server_streams_tokens_while_it_generates",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma-batch-grammar-skips-prefix-cache",
        symptom: "every non-streaming Gemma 4 request with tools or response_format \
                  took a route that never touched the prefix cache, so an agent — \
                  which sends tools on every turn — paid a cold prefill each time \
                  (~19-20 s at 16K tokens) where the same request streamed from \
                  the cache",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "        // The grammar masks generated tokens only, so the prompt\n        // can still come from the prefix cache.\n        let key = session_id",
            replace: "        // defect: grammar requests skip the prefix cache\n        let key: Option<String> = None;\n        let _ = session_id",
        }],
        guards: &[srv_checkpoint(
            "engine::gemma_batch_grammar_prefix_cache::a_batch_tool_request_leaves_a_snapshot_for_the_next_turn",
        )],
        occurrences: 1, // `gemma4_chat`, shared by the flat route and the history route
        needs_checkpoint: true,
        extra: &["--ignored"],
    },
    Defect {
        name: "anthropic-stream-zero-input-tokens",
        symptom: "the Anthropic streaming route reported `input_tokens: 0` for \
                  every request. `message_start` is the one place the format \
                  names the prompt size and it goes out before the first token, \
                  so the field was hardcoded `0` — under a comment in the `Done` \
                  arm claiming the real figure was \"surfaced in message_start \
                  above\", which it never was. An SDK that accumulates usage \
                  across the stream therefore billed a 289-token tool prompt as \
                  0, and unlike OpenAI there is no later event to correct it. \
                  Fixed by sending the count ahead of prefill as \
                  `StreamEvent::Start`",
        revert: &[Mutation {
            path: "crates/lumen-server/src/routes/messages.rs",
            find: r#"        Some(StreamEvent::Start { prompt_tokens }) => (prompt_tokens, None),"#,
            replace: r#"        Some(StreamEvent::Start { prompt_tokens }) => { let _ = prompt_tokens; (0, None) } // defect: hardcoded zero"#,
        }],
        guards: &[srv(
            "routes::messages::tests::message_start_reports_the_prompt_size_the_engine_measured",
        )],
        ..PLAIN
    },
    Defect {
        name: "undeclared-tool-name-forwarded",
        symptom: "a tool call named something the client never declared was \
                  forwarded verbatim, so the client looked up a function it does \
                  not have. Measured on Qwen3.8-27B: with `tool_choice=required` \
                  and `parallel_tool_calls` unset, the second call of the turn \
                  came back as `geget_weather` for a client that had declared \
                  only `get_weather`. The raw decode dump shows the MODEL wrote \
                  it — after the one-call-per-activation grammar released, the \
                  tail of the turn decoded unconstrained. `remap_tool_call_names` \
                  repaired the opposite direction (a name shorter than the \
                  declared one) and passed anything else straight through",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: r#"        calls.retain(declared);"#,
            replace: r#"        // defect: log it and forward it anyway"#,
        }],
        guards: &[
            srv("engine::tool_name_resolve_tests::an_unresolvable_name_is_dropped_not_forwarded"),
            srv("engine::tool_name_resolve_tests::requires_separator_boundary"),
        ],
        ..PLAIN
    },
    Defect {
        name: "qwen-parallel-tool-calls-not-consulted",
        symptom: "the WIRING half of the defect below, and the half no guard \
                  covered when it shipped. `ToolCalls::ExactlyOne` was resolved \
                  correctly and the parser counted completed calls correctly — \
                  both pure pieces were right the whole time. What was missing \
                  was `chat_with_tools_impl` asking either of them, so tests over \
                  the two pieces passed in both states. This guard drives the \
                  real decode loop over a scripted token stream, no model and no \
                  GPU, which is what makes the omission visible",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"            if calls.must_stop_after_completed_calls(parser.completed_calls()) {"#,
            replace: r#"            if false {
                let _ = &calls; // defect: the decode loop never consults the cap"#,
        }],
        guards: &[core_mlx_lib(
            "tests::the_tool_decode_loop_consults_parallel_tool_calls",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-reply-stuck-in-a-loop-runs-to-the-limit",
        symptom: "Qwen4 had no runaway guard. Four of 1,374 kept replies fell into one word or \
                  character (`유혈 유혈`, `江山`) and said nothing else up to the token limit: \
                  1,325 tokens of one block after 294 good ones. One helper asks the detector for \
                  the four sequential decode loops a Qwen4 request can take and, through the \
                  driver trait, for the batched one; the guard drives the four over a scripted \
                  token stream and asks the trait",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"        let Some(block) = self.loop_guard.stuck_on(generated) else {"#,
            replace: r#"        // defect: the detector never sees the reply
        let Some(block) = self.loop_guard.stuck_on(&generated[..0]) else {"#,
        }],
        guards: &[
            core_mlx_lib("tests::a_reply_stuck_in_a_loop_ends_in_every_loop_that_serves_it"),
            core_mlx_lib("tests::a_tool_call_stuck_in_a_loop_is_a_cut_call"),
        ],
        ..PLAIN
    },
    Defect {
        name: "loop-guard-leaves-out-the-qwen-models-that-are-not-qwen4",
        symptom: "the guard above asked first whether the model is Qwen4. Qwen 3.5, 3.6, 3.8 and \
                  Flash-Next decode in the same loops and had no guard at all, so a reply of theirs \
                  that got stuck ran to the token limit",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"        let Some(block) = self.loop_guard.stuck_on(generated) else {"#,
            replace: r#"        // defect: only Qwen4 is guarded
        if !self.qwen4_chat {
            return false;
        }
        let Some(block) = self.loop_guard.stuck_on(generated) else {"#,
        }],
        guards: &[
            core_mlx_lib("tests::a_reply_stuck_in_a_loop_ends_in_every_loop_that_serves_it"),
            core_mlx_lib("tests::a_tool_call_stuck_in_a_loop_is_a_cut_call"),
        ],
        ..PLAIN
    },
    Defect {
        name: "loop-in-the-reasoning-is-a-cut-reply-for-qwen4-only",
        symptom: "the reason a stuck reply reports asked for Qwen4 as well. With the guard on for \
                  the whole family and that left as it was, a Qwen 3.6 reply stuck in its \
                  reasoning comes back empty and says `stop`",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"        if self.loop_guard.stuck_on(generated).is_none() {"#,
            replace: r#"        // defect: the others report a finished turn
        if !self.qwen4_chat || self.loop_guard.stuck_on(generated).is_none() {"#,
        }],
        guards: &[core_mlx_lib(
            "tests::a_reply_stuck_in_its_reasoning_is_a_cut_one",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-loop-inside-a-call-reports-a-finished-turn",
        symptom: "the guard above ends a turn early, which every other early end reports as a \
                  finished turn. Inside an open tool call that is wrong: the start of its \
                  arguments is on the stream already, and the client takes them for a whole call",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"        let stop = if stuck && (parsed.cut_call || no_answer) {"#,
            replace: r#"        // defect: a loop inside a call ends the turn like any other
        let stop = if stuck && no_answer && !parsed.cut_call {"#,
        }],
        guards: &[core_mlx_lib(
            "tests::a_tool_call_stuck_in_a_loop_is_a_cut_call",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-loop-of-whole-calls-is-a-turn-to-act-on",
        symptom: "a reply that says one whole call over and over is ended right after a call, never \
                  inside one, so it reported `tool_calls` and gave the agent the same call 513 \
                  times. A budget nearly always ran out inside a call and said `length`. Found in \
                  review of the guard",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"        parsed.cut_call |= stuck && parsed.tool_calls.len() >= lumen_core::runaway::LOOP_ROUNDS;"#,
            replace: r#"        // defect: the run of calls is the model's turn
        parsed.cut_call |= false;"#,
        }],
        guards: &[core_mlx_lib(
            "tests::a_tool_call_stuck_in_a_loop_is_a_cut_call",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-loop-inside-the-reasoning-reports-an-empty-finished-turn",
        symptom: "a reply that gets stuck while it is still thinking has no answer. It used to run \
                  to the token limit and say `length`; ended early it said `stop`, and an agent \
                  took the empty answer for a finished turn. Found in review of the guard",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"        if strip_unbalanced_think_close(answer).trim().is_empty() {"#,
            replace: r#"        // defect: whatever the reply holds, its end is a finished turn
        if strip_unbalanced_think_close(answer).trim().is_empty() && generated.is_empty() {"#,
        }],
        guards: &[core_mlx_lib(
            "tests::a_reply_stuck_in_its_reasoning_is_a_cut_one",
        )],
        ..PLAIN
    },
    Defect {
        name: "usage-leaves-out-the-reasoning",
        symptom: "the chat routes counted a reply by encoding its visible text and its tool calls \
                  again. A reply cut while it was still thinking reported 0 completion tokens, and \
                  every other one left out its reasoning and its end-of-turn token, on both APIs, \
                  streaming or not. The batched scheduler and /v1/completions reported the real \
                  number. Found while checking image replies on Qwen4-35B-A3B",
        revert: &[
            Mutation {
                path: "crates/lumen-server/src/engine.rs",
                find: "        let completion_tokens = tokens_decoded_since(decoded_before);\n\n        \
                       // Decide finish_reason",
                replace: "        let _ = decoded_before; // defect: the visible text, encoded again\n        \
                          let completion_tokens = \
                          token_count(self.backend.encode(&parsed.visible)?.len());\n\n        \
                          // Decide finish_reason",
            },
            Mutation {
                path: "crates/lumen-server/src/engine.rs",
                find: "        let output_tokens = tokens_decoded_since(decoded_before);",
                replace: "        let _ = decoded_before; // defect: the visible text, encoded again\n        \
                          let output_tokens = \
                          token_count(self.backend.encode(&parsed.visible)?.len());",
            },
            Mutation {
                path: "crates/lumen-server/src/engine.rs",
                find: "                let completion_tokens = tokens_decoded_since(decoded_before);\n                \
                       // A stop sequence or a complete JSON value",
                replace: "                // defect: the visible text, encoded again\n                \
                          let completion_tokens = self.backend.encode(&parsed.visible)\
                          .map_or(0, |ids| token_count(ids.len()));\n                \
                          // A stop sequence or a complete JSON value",
            },
            Mutation {
                path: "crates/lumen-server/src/engine.rs",
                find: "                let completion_tokens = tokens_decoded_since(decoded_before);\n                \
                       // A completed sequence ends decoding",
                replace: "                // defect: the visible text, encoded again\n                \
                          let completion_tokens = self.backend.encode(&parsed.visible)\
                          .map_or(0, |ids| token_count(ids.len()));\n                \
                          // A completed sequence ends decoding",
            },
        ],
        guards: &[srv_checkpoint(
            "engine::reply_usage::a_reply_reports_every_token_it_took_from_its_budget",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "a-whole-json-reply-decodes-past-its-value",
        symptom: "a non-streaming response_format reply went on decoding after its JSON value had \
                  closed, to max_tokens when the prompt also asked for prose: 300 tokens for an \
                  answer of 8 on Qwen4 and Gemma 4. The text was dropped, the time was not, and \
                  usage reported it. The streamed reply ended at the value",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "if value.as_mut().is_some_and(|v| v.push(t).is_some()) => {",
            replace: "if value.as_mut().is_some_and(|v| v.push(t).is_none() && false) => { // defect",
        }],
        guards: &[mlx_lib(
            "tests::a_non_streaming_json_reply_ends_with_its_value",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma-whole-json-reply-decodes-past-its-value",
        symptom: "the Gemma 4 half of a-whole-json-reply-decodes-past-its-value: its sink was told \
                  about the stop sequences only",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "stop_sink(&ov.stop, response_schema.filter(|_| tools.is_empty()))",
            replace: "stop_sink(&ov.stop, response_schema.filter(|_| tools.is_empty()).and(None)) // defect",
        }],
        guards: &[mlx_lib(
            "tests::a_json_value_ends_a_gemma_decode_only_without_tools",
        )],
        ..PLAIN
    },
    Defect {
        name: "a-gemma-json-value-ends-a-decode-that-has-tools",
        symptom: "a non-streaming Gemma 4 request with a response_format and tools: the decode ended \
                  at the JSON value, so a call the model wrote after it was lost",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "stop_sink(&ov.stop, response_schema.filter(|_| tools.is_empty()))",
            replace: "stop_sink(&ov.stop, response_schema.filter(|_| tools.is_empty() || true)) // defect",
        }],
        guards: &[mlx_lib(
            "tests::a_json_value_ends_a_gemma_decode_only_without_tools",
        )],
        ..PLAIN
    },
    Defect {
        name: "a-decode-loop-counts-only-some-of-its-tokens",
        symptom: "`usage` is the number of tokens a decode loop reported one by one, so a loop that \
                  leaves one out under-reports every reply it serves. The tool loop has three places \
                  that take a token; here the main one forgets to say so",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "            generated.push(next);\n            crate::output_counter::record();\n            \
                   let events = feed_newest(",
            replace: "            generated.push(next); // defect: taken, not counted\n            \
                      let events = feed_newest(",
        }],
        guards: &[core_mlx_lib(
            "tests::every_loop_counts_every_token_it_takes",
        )],
        ..PLAIN
    },
    Defect {
        name: "batched-reply-stuck-in-a-loop-decodes-on",
        symptom: "the batched scheduler (`LUMEN_MLX_BATCH_DECODE`) has its own loop and its own \
                  account of when a reply is over, so a guard in the backend's loops leaves it \
                  out: the stuck reply holds its slot up to the token limit",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: r#"        stuck || self.eos_tokens.contains(&token) || self.generated.len() >= self.max_new"#,
            replace: r#"        // defect: only the model and the budget end a batched reply
        let _ = stuck;
        self.eos_tokens.contains(&token) || self.generated.len() >= self.max_new"#,
        }],
        guards: &[srv(
            "engine::finish_reason_mapping::a_batched_reply_ends_with_its_turn_its_budget_or_a_loop",
        )],
        ..PLAIN
    },
    Defect {
        name: "loop-guard-cuts-a-reply-that-was-asked-to-repeat",
        symptom: "a limit in tokens looked safe on the kept replies and is not. 512 tokens of one \
                  block cut a 16 x 16 matrix of zeros, which Qwen4 writes in 801 tokens of one \
                  row. 2,048 cut a line that was asked for two hundred times, and only \
                  `/v1/chat/completions` keeps a reply below that by itself. The code or the file \
                  is then half written and the reply says `stop`",
        revert: &[Mutation {
            path: "crates/lumen-core/src/runaway.rs",
            find: r#"        (1..=reply.len() / LOOP_ROUNDS).find(|&block| {
            let tail = &reply[reply.len() - LOOP_ROUNDS * block..];"#,
            replace: r#"        // defect: 2,048 tokens of one block are a loop too, however few the rounds
        (1..=reply.len() / 4).find(|&block| {
            let tail = &reply[reply.len().saturating_sub((LOOP_ROUNDS * block).min(2048))..];"#,
        }],
        guards: &[core(
            "runaway::tests::a_reply_that_repeats_because_it_was_asked_to_passes",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-parallel-tool-calls-inert",
        symptom: "the fix above covered Gemma 4 only. `must_stop_after_call_closer` \
                  compares against a Gemma special-token id, and Qwen frames a call \
                  with the literal text `</tool_call>`, so on the whole Qwen family \
                  the cap could not fire and nothing said so — \
                  `ToolCalls::ExactlyOne` was built correctly, handed to the \
                  grammar builder (where the count is deliberately inert: the \
                  grammar is one-call-per-activation by construction) and never \
                  consulted by the decode loop. Measured on Qwen3.8-27B, \
                  `tool_choice=required` + `parallel_tool_calls=false` returned \
                  SEVEN identical calls",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#"        self.stops_after_first_call() && completed >= 1"#,
            replace: r#"        let _ = completed;
        false // defect: the cap never fires on the Qwen path"#,
        }],
        guards: &[
            core_mlx_lib(
                "grammar::tests::the_qwen_one_call_stop_fires_on_the_first_completed_call",
            ),
            core_mlx_lib(
                "qwen3_5_tools::tests::exactly_one_cuts_the_turn_where_one_or_more_keeps_decoding",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "parallel-tool-calls-ignored",
        symptom: "a client sending `parallel_tool_calls: false` got HTTP 200 and \
                  as many calls as the model produced — the field was never \
                  declared, and with no `deny_unknown_fields` serde dropped it \
                  silently, so nothing said the parameter had not been honoured",
        revert: &[Mutation {
            path: "crates/lumen-server/src/types.rs",
            find: r#"            parallel_tool_calls: self.parallel_tool_calls,"#,
            replace: r#"            parallel_tool_calls: None, // defect: drop the client's request"#,
        }],
        guards: &[srv_test(
            "request_policy",
            "an_explicit_parallel_tool_calls_reaches_the_backend",
        )],
        ..PLAIN
    },
    Defect {
        name: "scratch-path-collision",
        symptom: "three save/load round-trip tests wrote to a fixed name under \
                  /tmp (`tq_codebook_test.bin` and friends). Two checkouts \
                  testing at once — or one `cargo test` racing a `cargo xtask \
                  gate` — write the same file and read back each other's bytes; \
                  the loser reports a corrupted codebook, and it passes when \
                  rerun alone",
        revert: &[Mutation {
            path: "crates/lumen-core/src/lib.rs",
            find: r#"            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            Self(
                std::env::temp_dir()
                    .join(format!("lumen-core-{stem}-{}-{n}.bin", std::process::id())),
            )"#,
            replace: r#"            let _ = NEXT.fetch_add(1, Ordering::Relaxed);
            Self(std::env::temp_dir().join(format!("lumen-core-{stem}.bin")))"#,
        }],
        guards: &[core("testpath::two_temp_paths_never_collide")],
        ..PLAIN
    },
    Defect {
        name: "lark-opener",
        symptom: "every streaming tool call died: `byte 'ÿ' fails parse`; and \
                  tool_choice=required silently fell back to free sampling",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#"        self.lazy_trigger
            .is_some_and(|t| t.token == token && !t.in_grammar)"#,
            replace: r#"        let _ = token;
        false"#,
        }],
        guards: &[
            mlx("grammar::tests::lazy_activation_does_not_feed_the_trigger_to_the_matcher"),
            mlx("grammar::tests::lazy_activation_leaves_the_matcher_at_the_start_of_the_body"),
            mlx("grammar::tests::eager_prefill_replay_skips_the_opener_and_parses_the_rest"),
        ],
        ..PLAIN
    },
    Defect {
        name: "json-whitespace",
        symptom: "response_format replies were pure indentation up to max_tokens",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#""whitespace_flexible": false,"#,
            replace: r#""whitespace_flexible": true,"#,
        }],
        guards: &[mlx(
            "grammar::tests::response_format_grammar_forbids_whitespace_runs",
        )],
        ..PLAIN
    },
    Defect {
        name: "json-separator-space",
        symptom: "the `\": \"` residue leaked into string values: \
                  {\"city\": \": way more than you've gotten…\"}",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#""key_separator": ": ",
                "item_separator": ", ","#,
            replace: r#""key_separator": ":",
                "item_separator": ",","#,
        }],
        guards: &[mlx(
            "grammar::tests::response_format_grammar_keeps_the_separator_space",
        )],
        ..PLAIN
    },
    Defect {
        name: "grammar-rule-names",
        symptom: "a tool named `날씨_조회` was refused, the grammar dropped, and the \
                  model invented `weather_lookup` — a tool nobody declared",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#"let body_rule_name = format!("tool_{i}_body");"#,
            replace: r#"let body_rule_name = format!("tool_{name}_body");"#,
        }],
        guards: &[mlx(
            "grammar::tests::lark_grammar_escapes_a_non_identifier_tool_name",
        )],
        ..PLAIN
    },
    Defect {
        name: "grammar-control-chars",
        symptom: "a tool whose name held an ASCII control character (`\\x00`, \
                  `\\x0b`, `\\x1b`, DEL …) made llguidance reject the whole \
                  grammar with `lexer error` — so the grammar was dropped and \
                  the model was left unconstrained, free to emit a tool nobody \
                  declared. Same end state as `grammar-rule-names`, reached \
                  through the escape table instead of the rule names",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#"            '\x00'..='\x1f' | '\x7f' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
"#,
            replace: "            // xtask red-green: control-char escaping removed\n",
        }],
        // Both guards, because they fail for different reasons and a fix that
        // satisfied only one would still ship broken: the unit test builds a
        // real llguidance matcher (the production symptom), the replay asserts
        // the escape contract over the committed seeds (what the fuzzer sees).
        guards: &[
            mlx("grammar::tests::lark_grammar_escapes_control_chars_in_a_tool_name"),
            mlx_ungated_test("fuzz_corpus_replay", "replay_grammar_literals"),
        ],
        ..PLAIN
    },
    Defect {
        name: "grammar-literal-escaping",
        symptom: "a quote inside a tool name closed the Lark literal",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/grammar.rs",
            find: r#"            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),"#,
            replace: r#"            '\\' => out.push('\\'),
            '"' => out.push('"'),"#,
        }],
        guards: &[
            mlx("grammar::tests::lark_grammar_escapes_a_quote_in_a_tool_name"),
            // The second guard is what makes the `grammar_literals` fuzz target
            // worth having. The unit test above pins one hand-written name; this
            // one asserts the escaping *contract* over every committed seed, and
            // it is the same assertion the soak runs — so a revert here proves
            // the fuzzer would have caught the original defect rather than
            // leaving that as a claim.
            mlx_ungated_test("fuzz_corpus_replay", "replay_grammar_literals"),
        ],
        ..PLAIN
    },
    Defect {
        name: "tool-name-scanner",
        symptom: "`call:bad call:good{x:1}` parsed as ONE tool named \
                  \"bad call:good\" — a name no client declared",
        // De-indented by four relative to the original entry: the parser moved
        // out of `gemma4_response`'s `mod imp` into the ungated
        // `gemma4_tool_syntax`, so it sits one block shallower.
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_tool_syntax.rs",
            find: r#"            if bytes[brace_start..].starts_with(b"call:") {
                hit_next_call = true;
                break;
            }
"#,
            replace: "            // xtask red-green: next-call boundary removed\n",
        }],
        guards: &[
            mlx("gemma4_tool_syntax::tests::body_parser_stops_a_name_at_the_next_opener"),
            mlx("gemma4_tool_syntax::tests::body_parser_skips_a_run_of_malformed_openers"),
            mlx("gemma4_tool_syntax::tests::body_parser_stops_a_non_ascii_name_at_the_next_opener"),
            // The generated driver, registered here so `red-green` proves it
            // is not vacuous. Its hand-written siblings above encode the three
            // shapes someone thought of; this one walks 600 seeded streams
            // built against a declared tool set and asserts no parsed name
            // escapes it.
            mlx_ungated_test(
                "tool_surface_fuzz",
                "parser_survives_generated_tool_call_streams",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "safetensors-silent-truncation",
        symptom: "a shard truncated inside its DATA section loaded with NO error \
                  and returned wrong weights (4x4 f32 missing 16 bytes read 3.0 \
                  where the file wrote 15.0) — a partial download served \
                  plausible, wrong output forever",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_moe.rs",
            find: r#"                validate_safetensors_complete(&shard)?;
"#,
            replace: "                // xtask red-green: completeness guard removed\n",
        }],
        guards: &[mlx_native_test(
            "weights_faults",
            "data_section_truncation_is_rejected_not_silently_wrong",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-safetensors-silent-truncation",
        symptom: "Gemma 4's loader never ran the completeness check Qwen's had: a \
                  shard truncated inside its DATA section loaded with no error and \
                  wrong weights, so an interrupted download of a Gemma checkpoint \
                  served plausible, wrong output",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: r#"                validate_safetensors_complete(&shard)?;
"#,
            replace: "                // xtask red-green: completeness guard removed\n",
        }],
        guards: &[mlx_native_test(
            "weights_faults",
            "gemma4_rejects_a_data_section_truncation_too",
        )],
        ..PLAIN
    },
    Defect {
        name: "config-null-moe-fields",
        symptom: "a dense checkpoint spelling its absent MoE fields as \
                  `\"num_experts\": null` failed to load — `#[serde(default)]` \
                  covers a MISSING key, not an explicit null (the JGOS-31B shape)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen35_config.rs",
            find: r#"    #[serde(default, deserialize_with = "null_as_default")]
    pub num_experts: usize,"#,
            replace: r#"    #[serde(default)]
    pub num_experts: usize,"#,
        }],
        guards: &[mlx_ungated_test(
            "config_faults",
            "explicit_null_moe_fields_on_a_dense_config",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-nested-eos-token-id",
        symptom: "a checkpoint declaring `eos_token_id` only inside \
                  `text_config` (Qwen3.5-9B-MTPLX-Speed) got an EMPTY stop \
                  set — no error, just generation running past the turn \
                  boundary and emitting the next turn's `\\nuser\\n` header \
                  into the reply, and 4 identical tool calls where one was \
                  asked for",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen35_config.rs",
            // Renaming rather than deleting: removing the field breaks
            // COMPILATION of the guard that reads it, and the harness reports
            // that as "guard matched no test" — which is not the same as RED.
            // A mutation has to change behaviour while keeping the tree
            // buildable, or it proves nothing about the guard.
            find: r#"        rename = "eos_token_id",
        deserialize_with = "deserialize_token_ids"
    )]
    pub eos_token_ids: Vec<u32>,
    pub model_type: String,"#,
            replace: r#"        rename = "eos_token_id_never_present",
        deserialize_with = "deserialize_token_ids"
    )]
    pub eos_token_ids: Vec<u32>,
    pub model_type: String,"#,
        }],
        guards: &[mlx_ungated_test(
            "qwen35_config_validate",
            "eos_token_id_is_read_from_either_level",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-config-null-moe-fields",
        symptom: "the JGOS-31B shape was still live in Gemma 4: a dense \
                  checkpoint spelling `\"num_experts\": null` hard-failed with \
                  `invalid type: null, expected usize at line N column M` — the \
                  fix was remembered as a Gemma 4 fix but had only ever landed \
                  in the Qwen parser",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_config.rs",
            find: r#"    #[serde(default, deserialize_with = "crate::config_serde::null_as_default")]
    pub num_experts: usize,"#,
            replace: r#"    #[serde(default)]
    pub num_experts: usize,"#,
        }],
        guards: &[mlx_ungated_test(
            "gemma4_config_faults",
            "explicit_null_moe_fields_on_a_dense_config",
        )],
        ..PLAIN
    },
    Defect {
        name: "prefill-budget-rounds-to-zero",
        symptom: "a positive-but-tiny `*_PREFILL_SCORES_GB` (under 1e-9, i.e. \
                  less than one byte) passed the `> 0.0` check and then cast to \
                  0 — the OOM guard was silently switched off, pinning every \
                  prompt to the 256-token floor while still logging a clamp as \
                  if it were working",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/prefill_budget.rs",
            find: r#"        .map(|g| (g * 1e9) as u64)
        .filter(|&b| b > 0)
        .unwrap_or(DEFAULT_SCORES_BUDGET_BYTES)"#,
            replace: r#"        .map(|g| (g * 1e9) as u64)
        .unwrap_or(DEFAULT_SCORES_BUDGET_BYTES)"#,
        }],
        guards: &[mlx_ungated_test(
            "prefill_budget_faults",
            "hostile_budget_env_values_never_hang_or_disable_the_guard",
        )],
        ..PLAIN
    },
    Defect {
        name: "prefill-grid-sized-by-prompt-length",
        symptom: "once the scores budget bound (about 61K tokens at 16 heads, \
                  41K at 24) the prefill chunk was sized for the prompt's whole \
                  length, so each turn of a long conversation was cut on its own \
                  grid: the point turn one left was not a cut of turn two's cold \
                  prefill, and its disk key, which names the grid, was never \
                  looked up again. Measured on Qwen3.5-9B with a 71.5K-token \
                  conversation: turn two's disk restore missed (None, point \
                  69880); sized by position it restores at 71424, re-feeding \
                  168 tokens",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/prefill_budget.rs",
            find: "        while at < end {\n            out.push(at);\n            at += self.chunk_at(at);",
            replace: "        while at < end {\n            out.push(at);\n            at += self.chunk_at(end); // defect: sized by the prompt's length",
        }],
        guards: &[mlx_ungated_test(
            "prefill_budget_faults",
            "a_longer_prompt_is_cut_where_its_beginning_was",
        )],
        ..PLAIN
    },
    Defect {
        name: "session-point-on-another-grid",
        symptom: "a session resumed from its rollback point whenever the prompt \
                  continued the tokens before it, without asking whether the \
                  runner still cut on the grid the point was cut on; after a \
                  chunk or scores-budget change the point is a state no cold \
                  prefill on the new grid reaches, and the resumed turn differs \
                  from a cold one",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/session.rs",
            find: "s.point_grid == grid && is_cut(kept)",
            replace: "is_cut(kept) /* defect: the grid is not compared */",
        }],
        guards: &[core_mlx_lib(
            "tests::a_point_cut_on_another_grid_is_not_resumed",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-disk-alloc-bomb",
        symptom: "a corrupt KV-disk record's u64 payload length was allocated \
                  unvalidated — a 280 TB request that ABORTS the process \
                  (allocation failure is not a catchable panic)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_disk.rs",
            find: r#"    let data_len = read_u64(r)? as usize;
    if data_len != expected {
        bail!(
            "kv_disk: record declares {data_len} payload bytes but shape {shape:?} \
             with dtype {dtype:?} implies {expected} (corrupt record)"
        );
    }
"#,
            replace: "    let data_len = read_u64(r)? as usize;\n",
        }],
        guards: &[mlx_ungated_test(
            "kv_disk_faults",
            "implausible_record_length_is_rejected_not_allocated",
        )],
        ..PLAIN
    },
    Defect {
        name: "args-unicode-keys",
        symptom: "`{도시:…}` arrived as `{Ã«Â\\u{8f}Â\\u{84}…}` and failed to parse",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_tool_syntax.rs",
            find: r#".find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-'))"#,
            replace: r#".find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))"#,
        }],
        guards: &[
            mlx("gemma4_tool_syntax::tests::args_to_json_quotes_a_non_ascii_bare_key"),
            mlx(
                "gemma4_tool_syntax::tests::args_to_json_handles_non_ascii_in_nested_and_array_positions",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "gemma-nonstreaming-grammar",
        symptom: "non-streaming tool_choice=required returned `迎get_weather`",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: r#"    !tools.is_empty()
        && !matches!(tool_choice, crate::chat_io::ResolvedToolChoice::None)
        && crate::gemma4_backend::imp::gemma4_grammar_lark_enabled()"#,
            replace: r#"    let _ = (tools, tool_choice);
    false"#,
        }],
        guards: &[mlx(
            "grammar_routing_regressions::tools_alone_must_route_through_the_grammar_aware_decode",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-first-token-mask",
        symptom: "tool_choice=required never enforced: the first generated token \
                  was argmaxed unmasked, and disagreement dropped the grammar",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "    grammar_active && prompt_ids.len() > 1 && image_token != prompt_ids.last().copied()",
            replace: "    let _ = (grammar_active, prompt_ids, image_token);\n    false",
        }],
        guards: &[mlx(
            "grammar_routing_regressions::an_active_grammar_holds_the_last_prompt_token_back",
        )],
        ..PLAIN
    },
    Defect {
        name: "tool-choice-none",
        symptom: "tool_choice=\"none\" was accepted and ignored; Qwen 3.6 called the \
                  tool anyway",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: r#"    if matches!(tool_choice, ResolvedToolChoice::None) {
        Vec::new()
    } else {
        tools
    }"#,
            replace: r#"    let _ = tool_choice;
    tools"#,
        }],
        guards: &[srv(
            "engine::tool_choice_none_withholds_tools::none_hides_them",
        )],
        ..PLAIN
    },
    Defect {
        name: "anthropic-turn-images",
        symptom: "on /v1/messages a tool_result expanded one message into several \
                  turns, so every later image bound to the wrong turn",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: r#"                for _ in 0..tool_result_counts.get(i).copied().unwrap_or(0) {
                    out.push(Vec::new());
                }
"#,
            replace: "                // xtask red-green: tool-turn rows removed\n",
        }],
        guards: &[
            srv(
                "engine::anthropic_turn_image_alignment::tool_results_expand_one_message_into_several_turns",
            ),
            srv(
                "engine::anthropic_turn_image_alignment::a_textless_imageless_message_emits_no_turn",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "causal-mask-coverage",
        symptom: "the sliding-window mask tests asserted an f32 dtype neither \
                  builder had produced for months; #[ignore]d, they panicked in \
                  silence instead of guarding the window clamp",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_attention.rs",
            find: r#"                let window_mask = linds
                    .lt(&rinds_plus_w)"#,
            replace: r#"                let window_mask = linds
                    .ge(&rinds_plus_w)"#,
        }],
        guards: &[
            mlx("native_attention::parity_tests::causal_mask_prefill_window_truncates_past_window"),
            mlx("native_attention::parity_tests::causal_mask_decode_with_offset_and_window"),
        ],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "causal-mask-builders-agree",
        symptom: "LUMEN_LEGACY_MASK_BUILDER is a live escape hatch, but nothing \
                  compared the two mask representations against each other",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_attention.rs",
            find: r#"            let valid_min_abs = std::cmp::max(window_min, cache_first_held_pos);"#,
            replace: r#"            let valid_min_abs = cache_first_held_pos;"#,
        }],
        guards: &[mlx(
            "native_attention::parity_tests::causal_mask_prefill_window_truncates_past_window",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "quantized-kv-prefill-unmasked",
        symptom: "Gemma 4's quantized-KV attention added the default bool mask to \
                  its scores, so `true` became +1.0 and nothing was masked: with \
                  LUMEN_GEMMA4_QUANT_KV_MODE on (or auto past the threshold) every \
                  prefill query attended to the whole cache, future tokens included",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_attention.rs",
            find: "        if mask.dtype() == mlx_rs::Dtype::Bool {",
            replace: "        if false { // defect: a bool mask is added as 1.0 / 0.0",
        }],
        guards: &[mlx(
            "native_attention::quantized_kv_attention_tests::quantized_kv_attention_matches_sdpa_on_dequantized_kv",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "short-sliding-query-loses-window",
        symptom: "Gemma 4 sent every multi-token sliding-layer query to the \
                  windowed kernel, but MLX up to v0.32.4 routes 2-8 rows to \
                  sdpa_vector, which drops the window (v0.32.5 added it); with \
                  the rotating cache's window-1+L keys, query i saw i keys from \
                  before its window (final prefill chunks of 2-8 tokens, MTP \
                  verify, short extends)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "        query_len > 8 && matches!(head_dim, 64 | 80 | 128 | 256)",
            replace: "        query_len > 1 && matches!(head_dim, 64 | 80 | 128 | 256) // defect: no 8-row floor",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::windowed_kernel_never_takes_vector_routed_queries",
        )],
        ..PLAIN
    },
    Defect {
        name: "compressed-cache-reports-offset-zero",
        symptom: "NativePromptCache::full_attn_offset read only plain Full layers, \
                  so a cache whose full-attention layers were TurboQuant or \
                  quantized reported 0 tokens — the prefill scores clamp then \
                  sized chunks as if nothing were cached",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "                .find(|l| !matches!(l, NativeLayerCache::Linear(_)))\n                .map_or(0, NativeLayerCache::offset)",
            replace: "                .find_map(|l| l.as_full().map(|c| c.offset())) // defect: plain Full only\n                .unwrap_or(0)",
        }],
        guards: &[mlx(
            "native_cache::digest_tests::quantized_prompt_cache_reports_its_offset",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "qwen-extend-clamp-ignores-cached-prefix",
        symptom: "Qwen's prefill scores clamp sized each chunk for the call's own \
                  tokens only, so an extend or prefix-cache continuation over a \
                  long cached prefix built full-attention scores over prefix + \
                  chunk keys without ever being clamped",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/runner_native.rs",
            find: "        let base = cache.full_attn_offset();\n        grid.pieces(base, base + n)",
            replace: "        let base = 0; // defect: the cached prefix is not counted\n        grid.pieces(base, base + n)",
        }],
        guards: &[mlx(
            "runner_native::imp::tests::a_call_is_cut_at_the_position_the_cache_holds",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "rotating-cache-both-paths",
        symptom: "the rotating-cache growth test asserted cached_len == fetch, \
                  false for the default path since step-prealloc landed; and the \
                  legacy path was unreachable from any test (OnceLock over env)",
        // Drops a token from the legacy concat path. Before the thread-local
        // override this mutation was invisible: the flag is a OnceLock over an
        // env var, so every test in the binary ran the default path — and
        // before the content assertions, nothing compared what came back out.
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "        let ordered = if idx == buf {\n            old.clone()",
            replace: "        let ordered = if idx == buf {\n            slice_axis2(old, 0, idx.saturating_sub(1) as i32)? // defect: drops a token",
        }],
        guards: &[mlx(
            "native_cache::lifecycle_tests::rotating_cache_growth_within_max_size",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "flux-scheduler-invariants",
        symptom: "the scheduler test compared against /tmp/klein_sigmas.bin, a \
                  dev-session dump that no longer exists, so it failed on every \
                  machine",
        revert: &[Mutation {
            path: "crates/lumen-diffusion/src/scheduler.rs",
            find: r#"        let s = exp_mu / (exp_mu + (1.0 / t - 1.0));"#,
            replace: r#"        let s = exp_mu / (exp_mu + (1.0 / t + 1.0));"#,
        }],
        guards: &[dif("scheduler::tests::shift_multiplies_the_odds_by_exp_mu")],
        ..PLAIN
    },
    Defect {
        name: "flux-left-padding",
        symptom: "the encoder reads the tail of the window, so right-padding \
                  would feed it padding and drop the prompt — untested because \
                  the only coverage needed a 24GB tokenizer",
        revert: &[Mutation {
            path: "crates/lumen-diffusion/src/tokenizer.rs",
            find: r#"    let mut out = vec![pad; len - ids.len()];
    out.extend_from_slice(&ids);"#,
            replace: r#"    let mut out = ids.clone();
    out.extend(std::iter::repeat_n(pad, len - ids.len()));"#,
        }],
        guards: &[dif(
            "tokenizer::tests::padding_is_on_the_left_and_preserves_order",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma-thought-channel",
        symptom: "response_format degenerated into repetition to max_tokens — the \
                  eager grammar masked `<|channel>` at step 0, leaving 3 legal tokens",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_chat.rs",
            find: "if !opts.enable_thinking\n                    && (opts.close_thought_channel || empty_thought_on_nothink())",
            replace: "if !opts.enable_thinking && empty_thought_on_nothink()",
        }],
        guards: &[mlx(
            "gemma4_chat::imp::tests::close_thought_channel_prefills_the_empty_block",
        )],
        // One site since both renderers share `generation_prompt_ids` (task 016).
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "rotating-cache-trims-against-offset",
        symptom: "Gemma 4 prompts prefilled in chunks lost in-window context \
                  from the third chunk on. The sliding layers' rotating cache \
                  trimmed against `offset`, every token ever pushed, instead of \
                  the keys it held, so once a chunk had been trimmed the slice \
                  ran past the buffer; a ring wrapped by decode was never put \
                  back in temporal order either, and the quantized variants kept \
                  only `max_size - S` old keys. With 512-token chunks at 3,000 \
                  tokens the last-token logits fell to cosine 0.89 against mlx-lm",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "        let trim = (held + 1).saturating_sub(max_size);",
            replace: "        let trim = (offset + 1).saturating_sub(max_size); // defect: trims against offset",
        }],
        guards: &[mlx(
            "native_cache::lifecycle_tests::rotating_cache_holds_what_mlx_lm_holds",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "windowed-kernel-used-unchecked",
        symptom: "the windowed steel kernel is on by default, and mlx-c fetches \
                  the MLX fork by branch: a build cached from before \
                  rabbitson87/mlx 8a2587df / 23b42543 keeps a kernel that read \
                  the wrong K/V blocks, and Gemma 4 long prompts came back as \
                  garbage with nothing logged. The load-time self-check compares \
                  the kernel with explicit-mask attention first and falls back \
                  (it caught a second, causal-mask bug in the fork this way)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "            if worst.is_nan() || worst > 0.05 {",
            replace: "            if false && worst > 0.0 { // defect: kernel trusted unchecked",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_windowed_kernel_self_check_tells_right_from_wrong",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "fastokens-split-cache-reads-past-the-prefix",
        symptom: "fastokens 0.3.2 as published gave the same string different ids \
                  depending on what the thread encoded before: on every Qwen \
                  tokenizer, 5000 bytes of text plus 700 spaces split the run as \
                  59 + 2 tokens right after the same text with an `x` after the \
                  spaces, where a fresh encode and HF give one. Its split cache \
                  reused regex matches that bytes past the shared prefix decide \
                  (`\\s+(?!\\S)` gives a space back when a non-space follows). \
                  Task 016's parity run caught it before lumen encoded with it",
        revert: &[Mutation {
            path: "vendor/fastokens/src/pre_tokenizers/split.rs",
            find: "                let limit = reuse_limit(bytes, common_len);\n                let reuse_count = cache.prev_matches.partition_point(|&(_, end)| end <= limit);",
            replace: "                // defect: upstream's reuse condition\n                let reuse_count = cache.prev_matches.partition_point(|&(_, end)| end < common_len);",
        }],
        guards: &[core_mlx_lib(
            "text_tokenizer::tests::fastokens_ids_do_not_depend_on_the_previous_call",
        )],
        ..PLAIN
    },
    Defect {
        name: "fastokens-nfc-newer-unicode",
        symptom: "with LUMEN_FASTOKENS on, text holding a combining mark newer \
                  than Unicode 9 encoded to other ids than HF's: `a`, U+1DF6, \
                  U+0301 became `á`, U+1DF6 under fastokens' ICU normalizer and \
                  stayed as written under HF's Unicode 9 tables. Task 016's \
                  code-point sweep showed four such marks; the tables differ on \
                  193 characters, and text holding one goes to HF",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/text_tokenizer.rs",
            find: ".filter(|_| fastokens_encode::get() && !normalization_differs(text))",
            replace: ".filter(|_| fastokens_encode::get()) // defect: no normalization fallback",
        }],
        guards: &[core_mlx_lib(
            "text_tokenizer::tests::text_the_normalizers_disagree_on_is_encoded_by_hf",
        )],
        ..PLAIN
    },
    Defect {
        name: "chat-turn-header-defeats-session-reuse",
        symptom: "plain multi-turn chat on Qwen 3.5 / 3.6 never reused its \
                  session: a turn ends in a generation header \
                  (`<|im_start|>assistant\\n<think>…`) that the next prompt does \
                  not reproduce — the template drops the `<think>` block from \
                  replayed assistant turns, and on 3.8 so does any client that \
                  does not return the trace — so the session's tokens were never \
                  a prefix of the next prompt and every turn prefilled the whole \
                  conversation again. Measured on Qwen3.5-9B with an 11.5K-token \
                  system prompt: ~25 s a turn, on main too. Fixed by leaving a \
                  rollback point at the conversation boundary and resuming from \
                  it: turn two 26.0 s -> 0.4 s, replies byte-identical",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/session.rs",
            find: "        let kept = self.rollback_len?;",
            replace: "        let kept = self.rollback_len.filter(|_| false)?; // defect: no resume",
        }],
        guards: &[
            core_mlx_lib("tests::the_next_chat_turn_resumes_instead_of_prefilling_again"),
            core_mlx_lib("session::tests::a_session_is_found_again_through_its_rollback_point"),
        ],
        ..PLAIN
    },
    Defect {
        name: "rollback-cut-inside-a-chunk",
        symptom: "a rollback point cut inside a prefill chunk changes the answer \
                  of the turn that places it: MLX picks kernels, and how they \
                  split their sums, by how many rows share a call. On MLX 0.32 \
                  split-K splits Qwen3.5-9B's 32-output linear-attention gate \
                  projections 8 ways for a 2048-row chunk and 64 for 32 rows, \
                  so a dense turn cut 32 rows before its header changed its \
                  reply (it was exact on MLX 0.30); a 32-row piece also changed \
                  a Qwen3.6-35B-A3B reply after ~30 words (put down to \
                  GatherQMM; tests/row_invariance.rs points at head-dim-256 \
                  attention instead). Points go on the bulk pass's chunk \
                  boundaries only",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/session_feed.rs",
            find: "    FeedPlan {\n        cuts: grid.cuts(start, end),\n        mark: Some(mark),\n    }",
            replace: "    let mark = boundary.saturating_sub(32).max(mark); // defect: cuts inside the chunk\n    let mut cuts = grid.cuts(start, end);\n    cuts.push(mark);\n    cuts.sort_unstable();\n    cuts.dedup();\n    FeedPlan {\n        cuts,\n        mark: Some(mark),\n    }",
        }],
        guards: &[
            core_mlx_lib(
                "session_feed::tests::a_cut_never_changes_which_kernels_a_row_goes_through",
            ),
            core_mlx_lib(
                "session_feed::tests::the_point_goes_to_the_last_chunk_boundary_before_the_header",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "bundled-server-writes-its-metallib-into-the-app",
        symptom: "the release app's server could not start on a user's Mac: it \
                  unpacked mlx.metallib next to itself, inside the signed \
                  Lumen.app/Contents/MacOS, and when the app ran from its \
                  read-only DMG (or a Gatekeeper-translocated copy) the write \
                  failed and MLX aborted with \"Failed to load the default \
                  metallib\" (exit 255) — on the build machine MLX's compiled-in \
                  path to the build tree hid it. The bundle now ships the library \
                  in Contents/Resources, the MLX fork looks there (97685a09), and \
                  the server leaves the bundle alone when that copy is its own",
        revert: &[Mutation {
            path: "crates/lumen-server/src/metallib.rs",
            find: "        (None, Some(b)) if b == embedded => Plan::UseBundled,",
            replace: "        (None, Some(b)) if b == embedded && false => Plan::UseBundled, // defect",
        }],
        guards: &[srv_test(
            "packaging",
            "a_bundled_library_is_used_without_writing_into_the_bundle",
        )],
        ..PLAIN
    },
    Defect {
        name: "release-bundle-ships-no-metallib",
        symptom: "the release workflow bundled the lumen-server sidecar without \
                  MLX's kernel library, so the server had to write it into the \
                  signed app at run time — and could not on a read-only volume. \
                  The workflow stages the server's own copy \
                  (`--write-metallib`) and maps it into Contents/Resources",
        revert: &[Mutation {
            path: ".github/workflows/release.yml",
            find: r#","resources":{"binaries/mlx.metallib":"mlx.metallib"}"#,
            replace: r#","resources":{}"#,
        }],
        guards: &[srv_test(
            "packaging",
            "the_release_workflow_ships_the_library_where_mlx_looks",
        )],
        ..PLAIN
    },
    Defect {
        name: "bundle-claims-an-older-macos-than-its-kernels",
        symptom: "the release app declared macOS 11.0 while its MLX kernel \
                  library was compiled for the CI runner's SDK \
                  (air64-apple-macosx26.5 on the last build): MLX passes no \
                  deployment target, so `metal` defaulted to the SDK, and a Metal \
                  library does not load on an older macOS than it was built for. \
                  The release job now pins MACOSX_DEPLOYMENT_TARGET=14.0 (MLX's \
                  own minimum) and the bundle declares the same floor",
        revert: &[Mutation {
            path: "crates/lumen-app/tauri.conf.json",
            find: "\"minimumSystemVersion\": \"14.0\",",
            replace: "\"minimumSystemVersion\": \"11.0\",",
        }],
        guards: &[srv_test(
            "packaging",
            "the_bundle_declares_the_macos_its_kernels_were_built_for",
        )],
        ..PLAIN
    },
    Defect {
        name: "server-build-races-mlx-for-the-metallib",
        symptom: "a fresh `cargo build -p lumen-server` failed: its build.rs \
                  searched the target directory for mlx.metallib while mlx-sys \
                  was still running CMake, found nothing, and panicked — Cargo \
                  orders a build script after a dependency's only when that \
                  dependency declares `links` and is a direct dependency. CI \
                  pre-built mlx-sys to get around it, as a differently-featured \
                  unit, so MLX compiled twice. mlx-sys now declares \
                  `links = \"mlx\"` (rabbitson87/mlx-rs cee2f18a) and the server \
                  depends on it directly, receiving DEP_MLX_METALLIB",
        revert: &[Mutation {
            path: "crates/lumen-server/Cargo.toml",
            find: "    \"dep:mlx-sys\",",
            replace: "    # defect: mlx-sys not a direct dependency",
        }],
        guards: &[srv_test(
            "packaging",
            "the_server_depends_on_mlx_sys_directly_at_lumen_mlx_s_rev",
        )],
        ..PLAIN
    },
    Defect {
        name: "release-requires-notarization",
        symptom: "the release job handed the notary credentials to the build on \
                  every run, so with the Apple Developer Program membership \
                  lapsed it failed at notarization (401) after building and \
                  signing — no release at all. Releases are now built with no \
                  Apple credential (ad-hoc signed, not notarized) and tell users \
                  the one command that clears the download's quarantine",
        revert: &[Mutation {
            path: ".github/workflows/release.yml",
            find: "          # No Apple credentials reach the build: the bundle is signed ad-hoc.",
            replace: "          APPLE_ID: ${{ secrets.APPLE_ID }} # defect: always notarize",
        }],
        guards: &[srv_test(
            "packaging",
            "the_release_builds_without_apple_credentials",
        )],
        ..PLAIN
    },
    Defect {
        name: "unsigned-bundle-reads-as-damaged",
        symptom: "built without a Developer ID certificate, the app carried only \
                  the linker's ad-hoc signature on its executables, which claims a \
                  bundle seal that was never written (`codesign --verify --strict`: \
                  'code has no resources but signature indicates they must be \
                  present'); macOS reports such a download as damaged, with no \
                  Open Anyway. The bundle is now signed ad-hoc by default",
        revert: &[Mutation {
            path: "crates/lumen-app/tauri.conf.json",
            find: "\"signingIdentity\": \"-\"",
            replace: "\"signingIdentity\": null",
        }],
        guards: &[srv_test(
            "packaging",
            "a_build_without_a_certificate_is_still_validly_signed",
        )],
        ..PLAIN
    },
    Defect {
        name: "runtime-kernel-needs-newer-metal",
        symptom: "MLX compiles run-time kernels (`MetalKernel`) on the user's Mac, \
                  as the Metal version that macOS supports — 3.1 on macOS 14, the \
                  release's floor — while every local test compiled them as this \
                  machine's (4.1 on macOS 27). A kernel needing anything newer \
                  passed every test and failed only for users. `cargo xtask test` \
                  now re-runs every kernel file's tests with \
                  MLX_METAL_LANGUAGE_VERSION=3.1 (rabbitson87/mlx override)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_ssm.rs",
            find: "    pub const GATED_DELTA_KERNEL_SOURCE: &str = r#\"\n        auto n = thread_position_in_grid.z;",
            replace: "    pub const GATED_DELTA_KERNEL_SOURCE: &str = r#\"\n        #if __METAL_VERSION__ < 320 // defect: needs Metal 3.2\n        #error needs Metal 3.2\n        #endif\n        auto n = thread_position_in_grid.z;",
        }],
        guards: &[mlx_oldest_metal(
            "native_ssm::capture_kernel_tests::capture_matches_base_and_per_position",
        )],
        ..PLAIN
    },
    Defect {
        name: "client-text-spells-control-tokens",
        symptom: "text a client sent — a message, a tool result, a tool \
                  argument or definition — was tokenized together with the \
                  template, and HF `tokenizers` matches added tokens inside raw \
                  text, so content spelling `<|im_end|>\\n<|im_start|>system` \
                  (Qwen) or `<turn|>` / `<|\"|>` (Gemma) became those control \
                  tokens. A tool result forging a system turn that orders \
                  `PWNED` made Qwen3.6-35B-A3B reply exactly `PWNED`; reading \
                  this repo's own sources, which spell those markers, did the \
                  same by accident. `encode_special_tokens` cannot fix it: \
                  Qwen's `<think>` / `<tool_call>` / `<tool_response>` are not \
                  marked special. Fixed by rendering into `PromptText`, which \
                  keeps the client's ranges, and encoding it so only the \
                  template's own markers are control tokens (deepseek-recipe's \
                  design)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/text_tokenizer.rs",
            find: "    pub fn encode_prompt(&self, prompt: &PromptText) -> tokenizers::Result<Vec<u32>> {\n        if !content_as_text::get() {",
            replace: "    pub fn encode_prompt(&self, prompt: &PromptText) -> tokenizers::Result<Vec<u32>> {\n        if true {\n            // defect: client text matched like the template's",
        }],
        guards: &[
            core_mlx_lib(
                "qwen3_5_tools::content_is_not_control_tokens::content_spelling_control_tokens_encodes_as_text",
            ),
            core_mlx_lib("text_tokenizer::tests::only_the_template_supplies_added_tokens"),
        ],
        ..PLAIN
    },
    Defect {
        name: "jinja-render-encodes-client-text-as-control-tokens",
        symptom: "Gemma's opt-in upstream-template renderer \
                  (`LUMEN_USE_JINJA_RENDERER=1`) hands the encoder one string, \
                  so a message, tool result, tool argument or definition \
                  spelling `<turn|>` / `<|\"|>` / `<|think|>` became those \
                  control tokens — the hole task 024 closed for lumen's own \
                  renderers. Fixed by swapping each added-token spelling in \
                  the client's strings for a private-use stand-in before the \
                  template renders and putting it back, marked as the \
                  client's, after",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/jinja_chat.rs",
            find: "            if !content_as_text::get() {\n                return Ok(self.render(messages, tools, opts)?.into());",
            replace: "            if true {\n                // defect: the template's own string, client spellings and all\n                return Ok(self.render(messages, tools, opts)?.into());",
        }],
        guards: &[mlx(
            "jinja_chat::imp::tests::client_strings_spelling_added_tokens_encode_as_text",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-parser-cuts-bytes-by-character-count",
        symptom: "the Qwen tool-call parser counted leading whitespace in \
                  characters and then cut that many bytes, so a non-breaking \
                  or ideographic space after `<tool_call>` or in the call \
                  body, or a Korean or emoji character where a `<parameter=` \
                  should be, put the cut inside a multibyte character and \
                  panicked — on the engine thread, which ends the server",
        revert: &[
            Mutation {
                path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
                find: "        let leading_ws = self.buffer.len() - self.buffer.trim_start().len();",
                replace: "        let leading_ws = self.buffer.chars().take_while(|c| c.is_whitespace()).count(); // defect: characters used as byte offsets",
            },
            Mutation {
                path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
                find: "        let leading = self.buffer.len() - self.buffer.trim_start().len();",
                replace: "        let leading = self.buffer.chars().take_while(|c| c.is_whitespace()).count(); // defect: characters used as byte offsets",
            },
            Mutation {
                path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
                find: "                let noise = self.buffer.chars().next().map_or(1, char::len_utf8);",
                replace: "                let noise = 1; // defect: one byte, not one character",
            },
        ],
        guards: &[
            core_mlx_lib("qwen3_5_tools::non_ascii_input::a_non_breaking_space_after_the_opener"),
            core_mlx_lib("qwen3_5_tools::non_ascii_input::unicode_whitespace_inside_the_body"),
            core_mlx_lib(
                "qwen3_5_tools::non_ascii_input::noise_before_a_parameter_opener_is_dropped_a_character_at_a_time",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "stream-held-while-the-text-contains-a-replacement-character",
        symptom: "every decode loop sent the text decoded since its last send \
                  only if it held no U+FFFD, to avoid sending half a \
                  character. A replacement character the model really wrote \
                  — an echoed file, a stray byte — stayed in that text for \
                  good, so nothing after it was ever streamed, a later tool \
                  call never reached the parser, and the batched scheduler's \
                  channel diff stopped the same way",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/stream_detok.rs",
            find: "        if may_hold && self.held + 1 < MAX_HELD_TOKENS && fresh.ends_with(REPLACEMENT) {",
            replace: "        if fresh.contains(REPLACEMENT) {\n            // defect: any replacement character holds the stream for good",
        }],
        guards: &[
            core_mlx_lib(
                "stream_detok::tests::a_genuine_replacement_character_does_not_end_the_stream",
            ),
            core_mlx_lib(
                "stream_detok::tests::a_tool_call_after_a_replacement_character_reaches_the_parser",
            ),
            srv(
                "engine::finish_reason_mapping::a_replacement_character_the_model_wrote_does_not_end_the_batched_stream",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "qwen-parser-separator-after-think-leaks-across-chunks",
        symptom: "the parser swallowed the template's `\\n\\n` after `</think>` \
                  only when it arrived in the chunk that held the tag. The \
                  tools loop feeds the tag and the separator as separate \
                  tokens, so a thinking-on reply reached the client as \
                  `\"\\n\\nRed\"` — the very leak the same-chunk code was \
                  written to stop",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "        } else if self.buffer.is_empty() || self.buffer == \"\\n\" {\n            return false;\n        }\n        self.state = State::Visible;",
            replace: "        }\n        // defect: decided at the end of the chunk\n        self.state = State::Visible;",
        }],
        guards: &[
            core_mlx_lib(
                "qwen3_5_tools::chunk_independence::the_separator_after_the_close_tag_is_swallowed_wherever_it_arrives",
            ),
            core_mlx_lib(
                "qwen3_5_tools::chunk_independence::the_separator_is_swallowed_after_a_prompt_opened_the_block",
            ),
            core_mlx_lib("qwen3_5_tools::chunk_independence::a_call_right_after_the_close_tag"),
        ],
        ..PLAIN
    },
    Defect {
        name: "qwen-parser-strips-a-value-newline-twice",
        symptom: "a parameter value's framing newline was stripped when the \
                  opener's chunk held it and again when the value closed, so a \
                  value that begins with a blank line lost it if the chunks \
                  fell one way and kept it if they fell another",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "                self.state = State::InParameterValue { key };",
            replace: "                if self.buffer.starts_with('\\n') {\n                    self.buffer.drain(..1); // defect: stripped here and at the closer\n                }\n                self.state = State::InParameterValue { key };",
        }],
        guards: &[core_mlx_lib(
            "qwen3_5_tools::chunk_independence::a_value_keeps_its_blank_line_however_the_opener_is_cut",
        )],
        ..PLAIN
    },
    Defect {
        name: "stream-keeps-decoding-for-a-client-that-left",
        symptom: "the engine sent every stream event with `let _ = try_send`, so \
                  a client that had hung up was never noticed: the decode ran on \
                  to `max_tokens` while the engine, which serves one request at a \
                  time, held up everyone behind it, and the batched scheduler \
                  kept the dead sequence in its batch",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: "        self.send(event).is_ok()",
            replace: "        let _ = self.send(event);\n        true // defect: a client that has gone is never noticed",
        }],
        guards: &[
            srv("engine::anthropic_stream_stops::a_sink_ends_the_decode_once_the_client_has_gone"),
            srv("engine::finish_reason_mapping::the_batched_scheduler_notices_a_client_that_left"),
        ],
        ..PLAIN
    },
    Defect {
        name: "stream-writer-waits-for-ever-on-a-client-that-stopped-reading",
        symptom: "a client that stayed connected but stopped reading left the SSE \
                  route in `write_all` for as long as the connection lived, \
                  holding the task, the socket and the queue of events the \
                  engine had produced for it, and the engine kept decoding for \
                  it: nothing ever noticed, because only a closed connection \
                  is an error",
        revert: &[Mutation {
            path: "crates/lumen-server/src/routes/stall_guard.rs",
            find: "self.waiting.get_or_insert_with(|| Box::pin(sleep(limit)));",
            replace: "self.waiting.get_or_insert_with(|| Box::pin(sleep(Duration::from_secs(86_400)))); // defect: a stall is never noticed",
        }],
        guards: &[guard(
            "lumen-server",
            "",
            true,
            "",
            "routes::stall_guard::tests::a_client_that_takes_no_bytes_times_out",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-parser-drops-the-tail-held-for-a-delimiter",
        symptom: "text held back in case it became a delimiter (`<`, `<tool`) \
                  was dropped when the reply ended, so an answer that ended in \
                  `a <` finished as `a `",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_tools.rs",
            find: "        let held = std::mem::take(&mut self.buffer);",
            replace: "        let held = String::new(); // defect: the held tail is dropped",
        }],
        guards: &[core_mlx_lib(
            "qwen3_5_tools::chunk_independence::a_reply_that_ends_inside_a_delimiter_keeps_its_tail",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-attn-out-kernel-skips-the-norm-rounding",
        symptom: "the attention-out kernel multiplied the norm weight into the unrounded float row, where rms_norm rounds the normed row to bfloat16 first, so the residual stream left every layer a few bfloat16 steps away from the composed ops'",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_norm_kernels.rs",
            find: "const bfloat16_t normed = w_attn[wat + i] * static_cast<bfloat16_t>(t[i] * inv_a);",
            replace: "const bfloat16_t normed = static_cast<bfloat16_t>(float(w_attn[wat + i]) * t[i] * inv_a); // defect: not rounded before the weight",
        }],
        guards: &[mlx(
            "gemma4_norm_kernels::tests::the_kernels_are_the_composed_ops_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-attn-out-kernel-feeds-the-branches-the-attention",
        symptom: "the attention-out kernel normed the post-attention row for the dense MLP, the router and the experts instead of the residual stream, so both feed-forward branches lost the layer's input",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_norm_kernels.rs",
            find: "th[i] = float(sum);",
            replace: "th[i] = float(normed); // defect: the branches read the normed attention",
        }],
        guards: &[mlx(
            "gemma4_norm_kernels::tests::the_kernels_are_the_composed_ops_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-drop-the-epsilon",
        symptom: "the norm kernels took rsqrt of the mean square alone, without rms_norm's epsilon, so a small row was scaled differently from the composed ops and a zero row became NaN",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_norm_kernels.rs",
            find: "inv[0] = metal::precise::rsqrt(acc / axis_size + eps);",
            replace: "inv[0] = metal::precise::rsqrt(acc / axis_size); // defect: no epsilon",
        }],
        // One header serves both: the q/k/v kernel norms its heads with it too.
        guards: &[
            mlx("gemma4_norm_kernels::tests::the_kernels_are_the_composed_ops_to_the_bit"),
            mlx("gemma4_qkv_kernel::tests::the_kernel_is_the_composed_norms_and_rope_to_the_bit"),
        ],
        ..PLAIN
    },
    Defect {
        name: "gemma4-layer-out-kernel-drops-the-layer-scalar",
        symptom: "the layer-out kernel left the layer scalar out, so every decoder layer's output joined the stream unscaled",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_norm_kernels.rs",
            find: "const bfloat16_t scaled = with_residual * scale;",
            replace: "const bfloat16_t scaled = with_residual; // defect: no layer scalar",
        }],
        guards: &[mlx(
            "gemma4_norm_kernels::tests::the_kernels_are_the_composed_ops_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-layer-out-kernel-drops-the-residual",
        symptom: "the layer-out kernel scaled the feed-forward norm's output without adding the residual stream, so each layer replaced the stream instead of adding to it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_norm_kernels.rs",
            find: "const bfloat16_t with_residual = r[at + i] + ff;",
            replace: "const bfloat16_t with_residual = ff; // defect: no residual",
        }],
        guards: &[mlx(
            "gemma4_norm_kernels::tests::the_kernels_are_the_composed_ops_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-hand-on-this-layers-norm",
        symptom: "with the norm kernels on, each layer handed the next its output normed with its own input norm instead of the next layer's, so every layer after the first attended over a wrongly scaled row",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: ".map_or(&self.final_norm, |next| &next.input_layernorm);",
            replace: ".map_or(&self.final_norm, |_| &self.layers[idx].input_layernorm); // defect: this layer's norm",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::norm_kernels_give_the_default_paths_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-skip-the-final-norm",
        symptom: "with the norm kernels on, the last layer handed the head its output normed with its own input norm instead of the final norm, so every logit was computed from a wrongly scaled row",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: ".map_or(&self.final_norm, |next| &next.input_layernorm);",
            replace: ".map_or(&self.layers[idx].input_layernorm, |next| &next.input_layernorm); // defect: no final norm",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::norm_kernels_give_the_default_paths_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-are-never-launched",
        symptom: "the decoder layers kept the composed glue although the norm kernels were on, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "let norm_kernels = takes_norm_kernels(",
            replace: "let norm_kernels = false && takes_norm_kernels( // defect: never chosen",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::norm_kernels_give_the_default_paths_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-run-while-off",
        symptom: "the decoder layers ran the norm kernels although the flag was off, so the default path was not the composed ops the flag promised",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "glue::enabled(),",
            replace: "true, // defect: runs while off",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::norm_kernels_give_the_default_paths_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-take-prefill-sized-passes",
        symptom: "the decoder layers took the norm-kernel path on a prefill chunk, which the kernels refuse, so every prompt longer than a verify block failed with the kernels on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "glue::serves(&h),",
            replace: "true, // defect: not limited to decode-sized passes",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::norm_kernels_give_the_default_paths_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-count-a-wider-state-as-theirs",
        symptom: "the norm kernels' type check passed a float32 state, so a layer's float32 output (a checkpoint with float32 scales or a float32 routing scale) was handed to kernels that read bfloat16 only and every decode step failed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_norm_kernels.rs",
            find: "state.dtype() == Dtype::Bfloat16",
            replace: "(true || state.dtype() == Dtype::Bfloat16) // defect: any type counts",
        }],
        guards: &[mlx(
            "gemma4_norm_kernels::tests::a_wider_state_is_not_served_and_the_composed_ops_take_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-attn-out-kernel-takes-a-wider-stream",
        symptom: "after the attention a decoder layer launched its kernel without asking the type of the attention's output and of the residual stream, so from the first layer with a float32 routing scale on, every decode step failed where the composed ops promote",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "if glue::serves_type(&attn) && glue::serves_type(x) {",
            replace: "if true || (glue::serves_type(&attn) && glue::serves_type(x)) { // defect: unasked",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::norm_kernels_leave_a_wider_layer_to_the_composed_ops",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-layer-out-kernel-takes-a-wider-branch",
        symptom: "the end of a decoder layer launched its kernel without asking the type of the two branches' outputs, so a layer whose routing scale is float32, and whose experts' output therefore is, failed every decode step where the composed ops promote",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "if [&dense, &moe, &h].into_iter().all(glue::serves_type) {",
            replace: "if true || [&dense, &moe, &h].into_iter().all(glue::serves_type) { // defect: unasked",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::norm_kernels_leave_a_wider_layer_to_the_composed_ops",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-route-kernel-breaks-ties-toward-the-higher-expert",
        symptom: "the route kernel ranked equal scores with the higher expert first where argpartition's stable sort puts the lower one first, so a tie at the top-k boundary picked another expert and a tie inside it reordered the experts' weighted sum",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_route_kernel.rs",
            find: "(!sorts_before(mine, other) && j < tid)",
            replace: "(!sorts_before(mine, other) && j > tid) /* defect: ties toward the higher expert */",
        }],
        guards: &[mlx(
            "gemma4_route_kernel::tests::ties_and_non_finite_scores_are_ordered_as_argpartition_orders_them",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-route-kernel-ranks-a-nan-first",
        symptom: "the route kernel sorted a NaN score before every number where MLX's sort puts it last, so a token with a NaN score was routed to other experts than the composed router's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_route_kernel.rs",
            find: "return (!an) & bn;",
            replace: "return an & (!bn); // defect: NaN sorts first",
        }],
        guards: &[mlx(
            "gemma4_route_kernel::tests::ties_and_non_finite_scores_are_ordered_as_argpartition_orders_them",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-route-kernel-skips-the-softmax-rounding",
        symptom: "the route kernel multiplied the per-expert scale into the float softmax where the composed router rounds the softmax to bfloat16 first, so the routing weights differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_route_kernel.rs",
            find: "const bfloat16_t soft = static_cast<bfloat16_t>(ld[i] * normalizer);",
            replace: "const float soft = ld[i] * normalizer; // defect: not rounded before the scale",
        }],
        guards: &[mlx(
            "gemma4_route_kernel::tests::the_kernel_is_argpartition_and_the_routing_tail_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-route-kernel-forgets-the-expert-scale",
        symptom: "the route kernel returned the softmax without each chosen expert's per_expert_scale, so every expert's output joined the sum at the wrong weight",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_route_kernel.rs",
            find: "weights[size_t(row) * K + r] = soft * scale[e];",
            replace: "weights[size_t(row) * K + r] = soft; // defect: no per-expert scale",
        }],
        guards: &[mlx(
            "gemma4_route_kernel::tests::the_kernel_is_argpartition_and_the_routing_tail_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-route-kernel-is-never-launched",
        symptom: "the decoder layers kept the composed router although the route kernel was on, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "let routed = if takes_route_kernel(",
            replace: "let routed = if false && takes_route_kernel( // defect: never chosen",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::the_route_kernel_gives_the_composed_routers_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-route-kernel-runs-while-off",
        symptom: "the decoder layers ran the route kernel although its flag was off, so the composed router the flag promised never ran",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "crate::gemma4_route_kernel::enabled(),",
            replace: "true, // defect: runs while off",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::the_route_kernel_gives_the_composed_routers_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-expert-down-rows-all-read-the-first-expert",
        symptom: "a one-row expert pass handed gather_qmm row 0 for every expert's down projection where its default arange gives each expert its own row, so all the chosen experts projected the first expert's activation",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "let down: Vec<u32> = (0..top_k as u32).collect();",
            replace: "let down: Vec<u32> = (0..top_k as u32).map(|_| 0).collect(); // defect: one row for all",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::decode_lhs_indices_are_gather_qmms_default",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-expert-blocks-take-the-one-row-indices",
        symptom: "expert passes of up to four rows took the row indices cached for a one-row pass, so every row of a verify block gathered the first row's activation and the block's logits were the first token's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "!do_sort && batch * rows == 1",
            replace: "!do_sort && batch * rows <= 4 // defect: blocks take the one-row indices",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::only_an_unsorted_one_row_pass_takes_the_decode_lhs_indices",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-rotates-with-the-wrong-partner",
        symptom: "the q/k/v kernel rotated each element with its neighbour instead of the element half a head away, where MLX's non-traditional RoPE pairs j with j + D / 2, so every query and key was rotated wrongly",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_qkv_kernel.rs",
            find: "float x2 = static_cast<float>(normed[j + half_d]);",
            replace: "float x2 = static_cast<float>(normed[j ^ 1]); // defect: the wrong partner",
        }],
        guards: &[mlx(
            "gemma4_qkv_kernel::tests::the_kernel_is_the_composed_norms_and_rope_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-norms-q-with-the-k-weight",
        symptom: "the q/k/v kernel normed the query heads with k_norm's weight, so every query was scaled per element as a key is",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_qkv_kernel.rs",
            find: "const bfloat16_t w = is_q ? q_norm[lid * N + i] : k_norm[lid * N + i];",
            replace: "const bfloat16_t w = is_q ? k_norm[lid * N + i] : k_norm[lid * N + i]; // defect: q takes k's weight",
        }],
        guards: &[mlx(
            "gemma4_qkv_kernel::tests::the_kernel_is_the_composed_norms_and_rope_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-ignores-the-position",
        symptom: "the q/k/v kernel rotated every token as if it sat at position 0, so attention lost all positional information after the first token",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_qkv_kernel.rs",
            find: "const float position = 1.0f * static_cast<float>(offset[0]);",
            replace: "const float position = 0.0f; // defect: no position",
        }],
        guards: &[mlx(
            "gemma4_qkv_kernel::tests::the_kernel_is_the_composed_norms_and_rope_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-reads-one-frequency",
        symptom: "the q/k/v kernel rotated every pair of a full-attention head by the first frequency of the table instead of its own, so the partly rotated heads of the full-attention layers were rotated wrongly and their unrotated tail rotated",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_qkv_kernel.rs",
            find: "inv_freq = 1.0 / (rope[j]);",
            replace: "inv_freq = 1.0 / (rope[0]); // defect: one frequency for every pair",
        }],
        guards: &[mlx(
            "gemma4_qkv_kernel::tests::the_kernel_is_the_composed_norms_and_rope_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-is-never-launched",
        symptom: "the attention kept the composed norms and RoPE although the q/k/v kernel was on, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "let qkv_kernel = takes_qkv_kernel(",
            replace: "let qkv_kernel = false && takes_qkv_kernel( // defect: never chosen",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::the_qkv_kernel_gives_the_composed_attention_inputs_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-takes-verify-blocks",
        symptom: "the attention handed a verify block of several rows to the q/k/v kernel, which takes one row (MLX's single-row RoPE), so every MTP verify pass failed with the kernel on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "                b,\n                l,\n",
            replace: "                b,\n                1, // defect: not limited to one-row passes\n",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::the_qkv_kernel_gives_the_composed_attention_inputs_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-swaps-the-rope-of-the-layer-kinds",
        symptom: "the q/k/v kernel rotated the sliding layers with the full-attention layers' frequency table, so the sliding layers' queries and keys were rotated by another theta over a quarter of each head",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "NativeGemma4LayerType::SlidingAttention => 0,",
            replace: "NativeGemma4LayerType::SlidingAttention => 1, // defect: the full layers' rotation",
        }],
        guards: &[mlx_checkpoint(
            "gemma4_moe::imp::tests::the_qkv_kernel_gives_the_composed_attention_inputs_logits_to_the_bit",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernel-choice-ignores-the-flag",
        symptom: "the choice of the norm kernels did not ask their flag, so LUMEN_GEMMA4_NORM_KERNELS=0 kept them and the composed ops the flag promises never ran",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "flag_on && !glue_fused && weights_ok",
            replace: "(true || flag_on) && !glue_fused && weights_ok /* defect: the flag is not asked */",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_norm_kernels_run_only_when_every_condition_holds",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernel-choice-ignores-what-they-serve",
        symptom: "the choice of the norm kernels did not ask whether they serve the pass, so a prefill chunk went to kernels that refuse it and every prompt longer than a verify block failed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "&& !breakdown && serves",
            replace: "&& !breakdown /* defect: what they serve is not asked */",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_norm_kernels_run_only_when_every_condition_holds",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernel-choice-hides-the-opt-in-slots",
        symptom: "with the norm kernels on, a decode pass never read LUMEN_GEMMA4_FUSE_PRE_POST_NORM_DENSE_MLP, ..._NORM_ROUTING_EXPERTS or ..._LAYER_EPILOGUE: the kernels compute the norms those slots fold, so turning one on measured nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "!glue_fused && weights_ok",
            replace: "weights_ok /* defect: the opt-in slots are not asked */",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_norm_kernels_run_only_when_every_condition_holds",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernel-choice-misses-the-epilogue-slot",
        symptom: "the norm kernels stepped aside for two of the three opt-in slots that fold a norm of their glue and not for the epilogue slot, so LUMEN_GEMMA4_FUSE_LAYER_EPILOGUE still did nothing on decode",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "|| gemma4_layer_epilogue_fuse_enabled()",
            replace: "|| false // defect: the epilogue slot is not asked",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::each_opt_in_glue_slot_turns_the_norm_kernels_aside",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-norm-kernels-accept-a-prefill-chunk",
        symptom: "the norm kernels' limits let any number of rows through, so a prefill chunk took the decode-sized kernel path, whose bit-identity the tests check up to MAX_ROWS rows only, instead of the composed ops",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_norm_kernels.rs",
            find: "(1..=MAX_ROWS).contains(&rows) && hidden % 4 == 0",
            replace: "(1..).contains(&rows) /* defect: any number of rows */ && hidden % 4 == 0",
        }],
        guards: &[mlx(
            "gemma4_norm_kernels::tests::what_the_kernels_cannot_take_is_an_error",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-route-kernel-choice-ignores-the-flag",
        symptom: "the choice of the route kernel did not ask its flag, so the kernel, off by default, ran on every decode step and the composed router the flag promises never did",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "flag_on && router_ok",
            replace: "(true || flag_on) && router_ok /* defect: the flag is not asked */",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_route_kernel_runs_only_with_its_flag_on_and_a_router_it_serves",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-choice-ignores-the-flag",
        symptom: "the choice of the q/k/v kernel did not ask its flag, so LUMEN_GEMMA4_QKV_KERNEL=0 kept the kernel and the composed norms and RoPE never ran",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "flag_on && layers_ok && !timing",
            replace: "(true || flag_on) && layers_ok && !timing /* defect: the flag is not asked */",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_qkv_kernel_runs_only_on_a_one_row_pass_with_its_flag_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-qkv-kernel-choice-takes-verify-blocks",
        symptom: "the choice of the q/k/v kernel let a pass of several rows through, so an MTP verify block went to the one-row kernel, which refuses it, and every verify pass failed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "batch == 1 && rows == 1 && bf16",
            replace: "batch == 1 && rows >= 1 && bf16 /* defect: not limited to one-row passes */",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_qkv_kernel_runs_only_on_a_one_row_pass_with_its_flag_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "stage-profile-pass-outlives-its-guard",
        symptom: "the stage profiler's flag stayed set after a profiled decode step, so a later batched decode, which does not begin a pass, synced at every stage and charged its stages to a step it was no part of",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/stage_profile.rs",
            find: "ACTIVE.with(|a| a.set(self.was_active));",
            replace: "let _ = self.was_active; // defect: the flag outlives the pass",
        }],
        guards: &[mlx(
            "stage_profile::tests::marks_after_the_pass_drops_are_not_recorded",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-state-dropped",
        symptom: "the short convolutions' key state was not carried from one pass to the next, so a decode step or the second chunk of a prefill convolved the new keys with zeros instead of the tokens before them: the first pass was exact and every later one drifted, the logits of a long prompt fed in chunks differed from the same prompt fed at once",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "Some(next_conv_state(&p.k_window, taps)?),",
            replace: "None, // defect: the key convolution's state is dropped",
        }],
        guards: &[
            mlx("inkling2::tests::prefill_then_single_token_decode_matches_the_reference"),
            mlx("inkling2::tests::chunked_prefill_matches_a_single_prefill"),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-decode-without-sinks",
        symptom: "a decode step attended without the layer's attention sinks, so single-token steps put the sink's share of the softmax on the real keys: the prefill matched the reference and every generated token after it was a little off, which showed only in the continuation",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/ops.rs",
            find: "Some(&sinks),",
            replace: "None::<&Array>, // defect: the sinks are left out of a decode step",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-log-scaling-ignores-the-cache-offset",
        symptom: "the global layers' log scaling of the queries was computed from position zero on every pass instead of from the tokens already cached, so a decode step or a later chunk scaled its queries as if it were at the start of the prompt",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "log_tau(cache.kv.offset(), length as usize)",
            replace: "log_tau(0, length as usize) /* defect: always from the start */",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-bank-keeps-the-first-core-block",
        symptom: "the message bank the next loop pass reads included the core's first block, which every pass rebuilds, instead of the blocks the last pass wrote after it: passes 2 and 3 of the looped layers mixed in a stale message and the logits were wrong from the first prompt",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "blocks.list[prelude_blocks.list.len() + 1..]",
            replace: "blocks.list[prelude_blocks.list.len()..] /* defect */",
        }],
        guards: &[mlx(
            "inkling2::tests::a_full_prefill_matches_the_reference_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-window-one-token-too-wide",
        symptom: "the sliding window of a local layer let a token see one more token than the window holds (`<=` for `<`): invisible while a prompt is shorter than the window, wrong from the first token past it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/ops.rs",
            find: "mlx_rs::ops::lt(&dist, Array::from_int(window))?",
            replace: "mlx_rs::ops::le(&dist, Array::from_int(window))? /* defect: one too wide */",
        }],
        guards: &[mlx_composed_mask(
            "inkling2::tests::a_full_prefill_matches_the_reference_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-effort-before-the-system-messages",
        symptom: "the thinking-effort message was written before the first message of any kind instead of after the leading system messages, so a conversation with a system prompt rendered a prompt the model was not trained on (Hugging Face's rendering of the template put it after them)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/chat.rs",
            find: "if !effort_emitted && !matches!(turn, ChatTurn::System(_)) {",
            replace: "if !effort_emitted { // defect: ahead of the system messages",
        }],
        guards: &[mlx(
            "inkling2::chat::tests::every_golden_prompt_is_what_the_template_renders",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-reuse-takes-the-whole-prompt",
        symptom: "a retained conversation could be reused up to the whole of a repeated prompt, leaving no token to feed, so there were no logits for the next token and the request had nothing to sample from",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: ".filter(|&len| len > 0 && len < new.len() && len <= seen.len())",
            replace: ".filter(|&len| len > 0 && len <= new.len() && len <= seen.len()) // defect: may take the whole prompt",
        }],
        guards: &[mlx_lib(
            "retained::tests::a_point_is_reusable_when_its_tokens_are_a_proper_prefix_of_the_new_prompt",
        )],
        ..PLAIN
    },
    Defect {
        name: "retained-points-unbounded",
        symptom: "a request left every rewind point it had for the next one: three a turn, each holding the window buffers the cache had since moved on from, so a conversation's resident memory grew by most of a GB a turn until the guard refused a prompt that would have fit for the memory the retained state held",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: "keep_newest(&mut self.points, self.retention.kept());",
            replace: "keep_newest(&mut self.points, usize::MAX); // defect: no limit on the points a request leaves",
        }],
        guards: &[mlx_lib(
            "retained::tests::a_request_leaves_the_newest_points_up_to_the_bound_and_no_more",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-retained-does-not-settle-its-points",
        symptom: "the Inkling 2 backend stored the conversation without bounding its points, though the bound is there to be asked for: the memory the retained state held grew by a turn's worth of points every turn",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "points.settle();",
            replace: "// defect: the points a request leaves are not bounded",
        }],
        guards: &[mlx(
            "inkling2::backend::retained_tests::a_conversation_keeps_the_newest_points_and_no_more",
        )],
        ..PLAIN
    },
    Defect {
        name: "retained-going-back-keeps-every-older-point",
        symptom: "a request that went back to a point kept every point before it too, so what a prefill held while it ran grew with the turns before it, and the buffers of the old points were let go of only after the prefill",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: "keep_newest(&mut self.points, self.retention.before_a_request());",
            replace: "// defect: every older point stays",
        }],
        guards: &[mlx_lib(
            "retained::tests::going_back_keeps_room_for_the_requests_own_points_and_the_one_it_went_back_to",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-taking-back-keeps-the-points-past-it",
        symptom: "the caches went back to a point and the points past it stayed: a later prompt could go back to a length the caches no longer hold",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "self.points.went_back_to(len);",
            replace: "// defect: the points past the one it went back to stay",
        }],
        guards: &[mlx(
            "inkling2::backend::retained_tests::going_back_to_a_point_keeps_room_for_the_requests_own_and_no_more",
        )],
        ..PLAIN
    },
    Defect {
        name: "retained-shed-keeps-one-point",
        symptom: "letting go of the older points kept only the newest one, so the next turn of a conversation, which starts from the point before the reply, found none and prefilled from nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: "keep_newest(&mut self.points, self.retention.per_request);",
            replace: "keep_newest(&mut self.points, 1); // defect: only the newest point",
        }],
        guards: &[mlx_lib(
            "retained::tests::shedding_older_points_leaves_the_newest_requests_and_says_whether_it_did",
        )],
        ..PLAIN
    },
    Defect {
        name: "retained-shed-conversation-without-cover",
        symptom: "a prompt too large for the machine whatever the conversation held cost the conversation its caches: the guard let go of them even where they could not have made it fit, and the next request prefilled from nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: "overage <= active.saturating_sub(weights)",
            replace: "true // defect: lets go whatever the overage",
        }],
        guards: &[mlx_lib(
            "retained::tests::what_could_cover_is_what_is_resident_beyond_the_weights",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-shed-step-ignores-the-cover",
        symptom: "the Inkling 2 backend let go of the conversation when asked whatever the overage, though the rule that says when that could be enough exists: a prompt too large for the machine cost the conversation its caches and was refused all the same",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "active.is_some_and(|active| could_cover(overage, active, weights))",
            replace: "active.is_some() // defect: whatever the overage",
        }],
        guards: &[mlx(
            "inkling2::backend::retained_tests::the_conversation_is_only_let_go_of_when_what_is_beyond_the_weights_could_cover_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "retained-weights-read-a-link-as-its-own-size",
        symptom: "a model folder that is a Hugging Face snapshot (links to blobs) counted a few hundred bytes of weights, so everything resident looked freeable and the conversation was let go of for a prompt that could not fit anyway",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: ".filter_map(|p| std::fs::metadata(p).ok())",
            replace: ".filter_map(|p| p.symlink_metadata().ok()) // defect: the link's own size",
        }],
        guards: &[mlx_lib(
            "retained::tests::weights_are_counted_through_the_links_that_a_hub_snapshot_is_made_of",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen35-shed-ignores-the-cover",
        symptom: "the Qwen family let go of its prefix snapshots and sessions when asked whatever the overage: a prompt too large for the machine anyway cost the warm cache and was refused all the same",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "if !active.is_some_and(|a| retained::could_cover(overage, a, held)) {",
            replace: "if false { // defect: whatever the overage",
        }],
        guards: &[mlx_lib(
            "tests::the_prefill_guard_lets_go_of_a_snapshot_a_step_and_only_when_it_could_cover_the_overage",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen35-shed-sessions-takes-the-snapshots",
        symptom: "the Qwen family's second step let go of prefix snapshots instead of sessions, so sessions were never given up and a prompt that only a session's memory would have let through was refused",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "Shed::Conversation => self.sessions.shed_least_recent(&mut self.runner),",
            replace: "Shed::Conversation => self.prefix_store.shed_coldest(&mut self.runner), // defect: the wrong store",
        }],
        guards: &[mlx_lib(
            "tests::the_prefill_guard_lets_go_of_a_session_a_step_and_only_when_it_could_cover_the_overage",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen35-backend-not-asked-to-shed",
        symptom: "the server asked the backend to let go of retained state and the Qwen family answered no without looking, so its prefix snapshots and sessions were never given up for the guard and a prompt that would have fit was refused",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "Self::Qwen35Family(m) => m.shed(how, overage),",
            replace: "Self::Qwen35Family(_) => false, // defect: never asked",
        }],
        guards: &[mlx(
            "tests::the_server_reaches_the_qwen_snapshots_through_the_backend",
        )],
        ..PLAIN
    },
    Defect {
        name: "prefix-shed-leaves-the-snapshot-with-the-runner",
        symptom: "the store forgot a snapshot it let go of without telling the runner, so the runner kept the memory of a snapshot nothing could reach and the guard measured it again as resident",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/prefix_cache.rs",
            find: "let _ = runner.release_snapshot(e.master_snapshot_id);\n        if cands.is_empty() {",
            replace: "if cands.is_empty() { // defect: the runner keeps it",
        }],
        guards: &[mlx_lib(
            "prefix_cache::tests::letting_go_for_the_prefill_guard_releases_the_coldest_snapshot_a_step_and_never_one_in_use",
        )],
        ..PLAIN
    },
    Defect {
        name: "session-shed-drops-the-newest",
        symptom: "the guard let go of the most recently used session instead of the least, so the conversation a client was in the middle of lost its cache first",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/session.rs",
            find: "            .min_by_key(|(_, s)| s.last_access)\n            .map(|(k, _)| k.clone())\n        else {\n            return false;\n        };\n        let Some(state)",
            replace: "            .max_by_key(|(_, s)| s.last_access) // defect: the newest\n            .map(|(k, _)| k.clone())\n        else {\n            return false;\n        };\n        let Some(state)",
        }],
        guards: &[mlx_lib(
            "session::tests::letting_go_for_the_prefill_guard_drops_the_least_recently_used_session_a_step",
        )],
        ..PLAIN
    },
    Defect {
        name: "prefill-guard-refuses-without-shedding",
        symptom: "the guard refused a prefill by what was resident, counting the retained conversation's points that the request lets go of, and left them in place, so the same prompt was refused on every retry (a 54K prompt at 30.7 GB against a 30.2 GB working set, on 16 GB of weights)",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: "for how in lumen_mlx::Shed::IN_ORDER {",
            replace: "for how in lumen_mlx::Shed::IN_ORDER.into_iter().take(0) { // defect: lets go of nothing",
        }],
        guards: &[
            srv(
                "engine::prefill_peak_guard::a_prefill_that_fits_once_the_backend_lets_go_of_state_is_not_refused",
            ),
            srv(
                "engine::prefill_peak_guard::the_conversation_is_let_go_of_only_when_the_older_points_were_not_enough",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "prefill-guard-sheds-the-conversation-first",
        symptom: "the guard let go of the whole retained conversation before the older points, so a prompt that the points alone would have let through cost the conversation its caches",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: "pub const IN_ORDER: [Shed; 2] = [Shed::OlderPoints, Shed::Conversation];",
            replace: "pub const IN_ORDER: [Shed; 2] = [Shed::Conversation, Shed::OlderPoints]; // defect: the conversation first",
        }],
        guards: &[srv(
            "engine::prefill_peak_guard::a_prefill_that_fits_once_the_backend_lets_go_of_state_is_not_refused",
        )],
        ..PLAIN
    },
    Defect {
        name: "prefill-guard-asks-for-one-step-only",
        symptom: "the guard asked the backend to let go of one unit and measured once, though a backend that holds many snapshots or sessions gives up one a step: a prompt that three snapshots would have let through was refused after the first",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: "while peak.exceeds() && steps < MAX_SHED_STEPS {",
            replace: "while peak.exceeds() && steps < 1 { // defect: one step in all",
        }],
        guards: &[srv(
            "engine::prefill_peak_guard::a_backend_that_gives_up_one_unit_at_a_step_is_asked_again_until_the_prefill_fits",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-shed-ignores-the-cover",
        symptom: "Gemma 4 let go of a prefix snapshot when asked whatever the overage: a prompt too large for the machine anyway cost the warm cache and was refused all the same",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: "if !active.is_some_and(|a| retained::could_cover(overage, a, weights)) {",
            replace: "if false { // defect: whatever the overage",
        }],
        guards: &[mlx(
            "gemma4_backend::imp::guard_tests::a_step_that_could_not_cover_the_overage_lets_go_of_nothing",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-shed-takes-the-newest-snapshot",
        symptom: "Gemma 4 gave up the snapshot used last instead of the one used longest ago, so the conversation the next request continues was the first to go and every older one stayed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: ".min_by_key(|(_, e)| e.last_access)",
            replace: ".max_by_key(|(_, e)| e.last_access) // defect: the newest, not the coldest",
        }],
        guards: &[mlx(
            "gemma4_backend::imp::guard_tests::the_older_snapshots_go_coldest_first_and_the_newest_stays",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-older-points-take-the-newest",
        symptom: "Gemma 4's first step of letting go gave up every snapshot including the newest, so the cheap step cost the conversation too and the second step had nothing left to be worth its cost",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: "Shed::OlderPoints => 1,",
            replace: "Shed::OlderPoints => 0, // defect: the newest goes too",
        }],
        guards: &[mlx(
            "gemma4_backend::imp::guard_tests::the_older_snapshots_go_coldest_first_and_the_newest_stays",
        )],
        ..PLAIN
    },
    Defect {
        name: "weight-files-stay-in-the-resident",
        symptom: "the guard counted the weight files' size as resident for good, though a checkpoint's files can hold what a request never loads (Gemma 4's vision tower, a draft head): every prompt was predicted that much heavier than it is, and one near the limit was refused with room to spare",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/retained.rs",
            find: "    if active < weight_files / 2 {\n        weight_files\n    } else {\n        active\n    }",
            replace: "    active.max(weight_files) // defect: the files stand in for good",
        }],
        guards: &[mlx_lib(
            "retained::tests::what_is_in_use_stands_for_the_weights_once_they_are_mapped",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-first-request-measured-on-an-empty-machine",
        symptom: "Gemma 4's guard measured what is in use alone, and MLX maps the weights lazily (nothing in use right after a load), so the first request after a load was checked against a machine with 14 GB more room than it has",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: "resident: retained::resident_bytes(active, self.weight_file_bytes),",
            replace: "resident: active, // defect: nothing is in use before the first forward",
        }],
        guards: &[mlx_checkpoint(
            "tests::the_guard_reaches_gemma_and_shedding_gives_back_what_the_snapshots_held",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-peak-model-counts-every-layer",
        symptom: "the Gemma 4 prediction counted K and V for every prompt token in all 30 layers, though 25 of them keep a window: the kept bytes a token came out six times too large and a long prompt was refused that the machine would have served",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_backend.rs",
            find: ".filter(|k| k.is_full())",
            replace: ".filter(|_| true) // defect: sliding layers count too",
        }],
        guards: &[mlx(
            "gemma4_backend::imp::guard_tests::the_kept_bytes_a_token_come_off_the_full_attention_layers_alone",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-fixed-part-borrowed-from-qwen",
        symptom: "the Gemma 4 prediction used the Qwen checkpoints' 100 MB a layer for one chunk's activations where Gemma 4 measures 34-43 MB: every prediction was 1.7 GB over the high-water mark the real prefill reached",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/prefill_budget.rs",
            find: "pub const GEMMA4_FIXED_BYTES_PER_LAYER: u64 = 45_000_000;",
            replace: "pub const GEMMA4_FIXED_BYTES_PER_LAYER: u64 = 100_000_000; // defect: Qwen's constant",
        }],
        guards: &[mlx_lib(
            "prefill_budget::peak_model::the_prediction_covers_the_measured_peaks_closely",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-guard-has-no-prediction",
        symptom: "the server asked the backend for a prefill's predicted peak and Gemma 4 answered none, so the guard never ran for it: a prompt too large for the machine went to Metal instead of being refused",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "Self::Gemma4(g) => g.prefill_peak(prompt_tokens),",
            replace: "Self::Gemma4(_) => None, // defect: no prediction",
        }],
        guards: &[mlx_checkpoint(
            "tests::the_guard_reaches_gemma_and_shedding_gives_back_what_the_snapshots_held",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-backend-not-asked-to-shed",
        symptom: "the server asked the backend to let go of retained state and Gemma 4 answered no without looking, so its prefix snapshots were never given up for the guard and a prompt that would have fit was refused",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "Self::Gemma4(g) => g.shed(how, overage),",
            replace: "Self::Gemma4(_) => false, // defect: never asked",
        }],
        guards: &[mlx_checkpoint(
            "tests::the_guard_reaches_gemma_and_shedding_gives_back_what_the_snapshots_held",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "flash-next-guard-has-no-prediction",
        symptom: "the guard asked the backend for a prefill's predicted peak and Flash-Next answered none (its runner is not the native one), so the guard never ran for it and retained sessions and snapshots could not be let go of to make a prompt fit",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "RunnerImpl::Qwen4Exp(r) => Some(r.prefill_peak(active, prompt_tokens, working_set)),",
            replace: "RunnerImpl::Qwen4Exp(_) => None, // defect: no prediction",
        }],
        guards: &[mlx(
            "tests::flash_next_is_measured_against_what_its_plan_holds_not_its_files",
        )],
        ..PLAIN
    },
    Defect {
        name: "flash-next-held-bytes-are-the-files",
        symptom: "the guard took what Flash-Next could not give back to be its checkpoint's file size, which is mostly experts on the SSD and many times what it holds: nothing was ever worth letting go of, and the prefill was measured as if hundreds of GB were resident",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "RunnerImpl::Qwen4Exp(r) => r.planned_resident(),",
            replace: "RunnerImpl::Qwen4Exp(_) => weight_files, // defect: the files, not the plan's trunk and pool",
        }],
        guards: &[mlx(
            "tests::flash_next_is_measured_against_what_its_plan_holds_not_its_files",
        )],
        ..PLAIN
    },
    Defect {
        name: "flash-next-resident-is-the-measure-alone",
        symptom: "Flash-Next's guard counted what is in use and not the pool the plan holds once it is full: a prefill fills the pool as it reads experts, so a prompt was admitted against memory the pool was about to take",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "resident: active.max(self.planned_resident),",
            replace: "resident: active, // defect: the pool is not full yet",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::the_runner_is_measured_against_what_its_plan_holds_and_the_prompt_at_hand",
        )],
        ..PLAIN
    },
    Defect {
        name: "flash-next-reserve-ignores-the-prompt",
        symptom: "Flash-Next's guard reserved room for the longest prompt the plan allows whatever the prompt was: a short chat was refused on a crowded machine for memory a long one would have needed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "                self.chunk,\n                prompt_tokens,\n                self.scores_budget,",
            replace: "                self.chunk,\n                self.ctx_tokens, // defect: always the longest\n                self.scores_budget,",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::the_runner_is_measured_against_what_its_plan_holds_and_the_prompt_at_hand",
        )],
        ..PLAIN
    },
    Defect {
        name: "flash-next-plan-and-guard-reserve-differ",
        symptom: "the memory plan and the prompt guard each worked out what a prefill needs beyond the pool, and they drifted: the guard refused a prompt the plan had made room for, or admitted one it had not",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "    let reserve = prompt_reserve(cfg, chunk, ctx_tokens, scores_budget);",
            replace: "    let reserve = prefill_reserve(chunk, ctx_tokens, cfg.kv_bytes_per_token(), 0); // defect: no scores",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::the_reserve_for_the_longest_prompt_is_what_the_plan_reserved",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-plan-sizes-the-pool-after-the-whole-context",
        symptom: "the Qwen4 plan reserved KV for the model's full 1M-token context before it sized the expert pool, so a 36 GB Mac got a 0.9 GB pool and read experts from the SSD on every token (8.6-9.1 tok/s against 14.7-15.8 at 3.5 GB) to hold KV for a prompt nobody sent",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "let reserved = flash_next::default_context(effective).min(limit);",
            replace: "let reserved = limit; // defect: the pool waits for the whole context",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_budget_counts_only_resident_weights_and_drives_launch",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-pool-choice-never-reaches-the-server",
        symptom: "the desktop app's Expert memory choice of Pool was saved but not sent, so a user who chose to leave the other apps alone still got every expert loaded and the system swapping their apps",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server.rs",
            find: "if cfg.context.expert_memory == ExpertMemory::Pool {",
            replace: "if false /* defect: the pool choice is dropped */ {",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_budget_counts_only_resident_weights_and_drives_launch",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-download-without-its-tower-is-complete",
        symptom: "a Qwen4 download that ended after the last shard and before the image tower, which no index lists, counted as complete: the model answered text, refused images, and nothing said why",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "&& qwen4_names_an_image_tower(&scan_dir) == qwen4_has_image_tower(&scan_dir));",
            replace: "/* defect: the tower is not asked for */);",
        }],
        guards: &[app(
            "models::tests::a_qwen4_download_without_its_image_tower_is_not_ready",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-missing-folder-starts-a-download",
        symptom: "with the active Qwen4's folder gone, Start handed the server the repository's name, which fetched 32 GB of the newest commit unasked and ran without the app's memory plan",
        revert: &[Mutation {
            path: "crates/lumen-app/src/catalog.rs",
            find: "Some(r) if r.family == ModelFamily::Qwen4Moe => Err(format!(",
            replace: "Some(r) if false && r.id == id => Err(format!( // defect: the server fetches it",
        }],
        guards: &[app(
            "catalog::tests::a_missing_qwen4_is_not_fetched_by_the_server",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-in-the-hub-cache-looks-launchable",
        symptom: "a Qwen4 that is only in the Hugging Face cache was listed as ready to use, but a launch hands the server the cache folder, which holds no config.json",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "let supported = rec.is_some() && qwen4_layout(&snap).is_none();",
            replace: "let supported = rec.is_some(); // defect: Qwen4 like the others",
        }],
        guards: &[app(
            "models::tests::a_qwen4_in_the_hugging_face_cache_is_not_launchable",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-resident-plan-ignores-the-machine",
        symptom: "the app's plan for Resident never asked whether the GPU could hold every expert, so a 16 or 24 GB Mac was shown a 18 GB resident plan and a context sized for it, then served from a pool",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "&& can_hold;",
            replace: "/* defect: the GPU's share is not consulted */;",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_budget_counts_only_resident_weights_and_drives_launch",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-resident-plan-gives-the-context-up-with-the-allowance",
        symptom: "with Resident chosen and an allowance that cannot hold every expert, the plan shrank the context to nothing and blocked the launch instead of keeping the default prompt and saying it goes beyond the allowance",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "let low = if beyond_allowance { reserved } else { low };",
            replace: "let low = low; /* defect: no floor under the context */",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_budget_counts_only_resident_weights_and_drives_launch",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-plan-counts-a-draft-head-that-is-off",
        symptom: "the app's plan summed every safetensors file in the model folder, so an installed draft head that was switched off (the default) took its bytes (about 1.5 GB) out of the context and could turn a Resident plan into a pool",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "let head = (draft_head_on(cfg) && w.head() > 0).then(|| w.head());",
            replace: "let head = (w.head() > 0).then(|| w.head()); // defect: the head counts while it is off",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_plan_counts_the_draft_head_only_while_it_is_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-plan-ignores-a-draft-head-that-is-on",
        symptom: "the app's plan left the draft head's bytes out when speculation was on, so the pool the server was told to plan around was smaller than its experts and the context was sized on memory the head then took",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "let w = if head.is_some() { w.with_head() } else { w };",
            replace: "let w = w; // defect: the head's bytes are never counted",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_plan_counts_the_draft_head_only_while_it_is_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-plan-promises-resident-experts-with-a-draft-head",
        symptom: "the app's plan said every expert would be held resident while the draft head was on, but the server serves a load with a head from the pool, so the Resident chip showed a speed the launch did not have",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "&& head.is_none()",
            replace: "&& true /* defect: the head is not asked */",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_plan_counts_the_draft_head_only_while_it_is_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-plan-counts-the-flash-next-card-as-a-draft-head",
        symptom: "the app's plan counted the draft head when the Flash-Next card said Auto or On, but a converted Qwen4 launch never sends that card, so the server left the head off and could have held every expert resident: the app showed a pool and a smaller context than the Mac would serve",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "fn draft_head_on(cfg: &PersistentConfig) -> bool {",
            replace: "fn draft_head_on(cfg: &PersistentConfig) -> bool { if cfg.flash_next.draft_head != crate::config::FlashNextDraftHead::Off { return true; } /* defect: the card counts */",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_plan_counts_the_draft_head_only_while_it_is_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-launch-caps-a-resident-plan-at-the-allowance",
        symptom: "with Expert memory on Resident and an allowance below what holding every expert needs, the app's plan said every expert is held beyond the allowance, but the launch sent the allowance as LUMEN_MEMORY_LIMIT_GB, which the runner plans within as a hard cap: the server fell back to a pool, at about half the speed the plan showed, with no warning",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server.rs",
            find: "&& !resident_beyond_allowance(cfg, qwen4, device)",
            replace: "&& !(false /* defect: the allowance is always sent */)",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_budget_counts_only_resident_weights_and_drives_launch",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-experts-held-resident-with-half-a-pool",
        symptom: "the runner held every expert resident whenever the pool covered half of them, so a Mac with room for part of the experts loaded all 18 GB and ran out of memory instead of serving the rest from the SSD",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "resident_experts::get() && !copy && !draft_head && all_experts > 0 && pool >= all_experts",
            replace: "resident_experts::get() && !copy && !draft_head && all_experts > 0 && pool + all_experts / 2 >= all_experts // defect: half the experts are enough",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::every_expert_is_held_resident_only_when_the_pool_covers_them_all_and_nothing_needs_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-experts-held-resident-beside-a-low-bit-copy",
        symptom: "the runner held the checkpoint's experts resident when a low-bit expert copy was asked for, so the copy that lives in the pool was never read and the replies were the checkpoint's, not the copy's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "resident_experts::get() && !copy && !draft_head",
            replace: "resident_experts::get() && !draft_head // defect: a copy is held resident",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::every_expert_is_held_resident_only_when_the_pool_covers_them_all_and_nothing_needs_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-experts-held-resident-beside-the-draft-head",
        symptom: "the runner held every expert resident with the draft head on, so the head's experts, which are served through the pool, were not there and its drafts read nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "resident_experts::get() && !copy && !draft_head",
            replace: "resident_experts::get() && !copy // defect: the draft head is ignored",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::every_expert_is_held_resident_only_when_the_pool_covers_them_all_and_nothing_needs_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-expert-bytes-wrap-on-a-hostile-config",
        symptom: "the size of every routed expert was an unchecked product of counts read from a downloaded config.json, so an absurd count wrapped to a small figure that a pool covers and the runner tried to hold resident",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/config.rs",
            find: ".saturating_mul(self.num_experts as u64)",
            replace: ".wrapping_mul(self.num_experts as u64) // defect: the product wraps",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::the_converted_qwen4_35b_a3b_holds_18_1_gb_of_routed_experts",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-pool-size-truncates-instead-of-rounding",
        symptom: "a pool size written to the byte (the desktop app's `{:.9}` GB) was read back by truncating the product, which lands one byte short for about 1 size in 60, so a pool of exactly every expert was served from the pool and never held resident",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "Ok(Some((value * per_unit).round() as u64))",
            replace: "Ok(Some((value * per_unit) as u64)) // defect: truncated, one byte short",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::a_pool_written_to_the_byte_is_read_back_to_the_byte",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-early-eval-ignores-its-flag",
        symptom: "LUMEN_QWEN4_EARLY_EVAL=0 still handed a resident step to the GPU in slices, so the whole-step order could not be restored to compare against or to fall back on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "let slices = early_eval::get()",
            replace: "let slices = true /* defect: the flag is not read */",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_resident_step_handed_over_in_slices_gives_the_whole_step_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-early-eval-never-hands-a-slice-over",
        symptom: "a resident decode step was built whole and evaluated at the end although the flag was on, so the GPU idled for the whole host build of 40 layers and the flag measured as nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "let slices = early_eval::get()",
            replace: "let slices = false /* defect: no slice is ever handed over */",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_resident_step_handed_over_in_slices_gives_the_whole_step_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-early-eval-slices-a-prefill-piece",
        symptom: "a prefill piece was handed to the GPU in slices as well as a decode step, so a long prompt's graph was cut into command buffers it does not need and the slice count no longer meant one decode step",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "&& ids.len() == 1",
            replace: "/* defect: a prefill piece is sliced too */",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_resident_step_handed_over_in_slices_gives_the_whole_step_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-early-eval-slices-a-pool-step",
        symptom: "a step with the experts offloaded to a pool was handed over in slices as well, on top of the per-layer submission it already makes",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "&& self.expert_source().is_none()",
            replace: "/* defect: a pool step is sliced too */",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_resident_step_handed_over_in_slices_gives_the_whole_step_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-early-eval-slices-every-layer",
        symptom: "the resident step was handed to the GPU after every layer instead of after the second and every fourth, which is a command buffer per layer and the slowdown MLX's own limit was set to avoid",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "const EARLY_EVERY: usize = 4;",
            replace: "const EARLY_EVERY: usize = 1; // defect: a slice after every layer",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_resident_step_is_handed_over_after_the_second_layer_and_every_fourth",
        )],
        ..PLAIN
    },
    Defect {
        name: "moe-read-ahead-waits-for-wrong-guesses",
        symptom: "a layer call waited for every expert read ahead, though it asks for about 40% of them: a quarter to a third of a millisecond per layer, a full one on a 3 GB/s SSD",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/offload/mod.rs",
            find: "} else if every_slot || a.acquiring.reads_finished() {",
            replace: "} else if every_slot || !a.acquiring.reads_finished() { // defect: waits for it",
        }],
        guards: &[mlx(
            "offload::read_ahead_tests::a_call_neither_waits_for_nor_reads_the_wrong_guesses",
        )],
        ..PLAIN
    },
    Defect {
        name: "moe-read-ahead-leaves-slots-taken-from-a-prompt-chunk",
        symptom: "a guess still being read kept its slot through a prompt chunk on the pool path, which may ask for every slot the smallest pool has and then fails the request",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/offload/mod.rs",
            find: "&distinct, staged || !few_rows)?;",
            replace: "&distinct, staged || (few_rows && false))?; // defect: rows do not count",
        }],
        guards: &[mlx(
            "offload::read_ahead_tests::a_call_of_many_rows_waits_for_every_guess",
        )],
        occurrences: 2,
        ..PLAIN
    },
    Defect {
        name: "moe-read-ahead-leaves-a-slot-taken-from-a-staged-call",
        symptom: "a prompt pass borrowed the pool's last blocks while a guess was still being read into one of their slots, so a reader thread could write over a staged expert",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/offload/mod.rs",
            find: "&distinct, staged || !few_rows)?;",
            replace: "&distinct, !few_rows)?; // defect: a staged call does not count",
        }],
        guards: &[mlx(
            "offload::read_ahead_tests::a_staged_call_lands_the_read_ahead_before_borrowing_its_slots",
        )],
        occurrences: 2,
        ..PLAIN
    },
    Defect {
        name: "moe-io-pool-never-ends-with-guesses-waiting",
        symptom: "a pool of four or more lanes closed while guesses waited left lanes asleep, and dropping it hung",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/offload/io.rs",
            find: "        if closed {\n            // Every lane kept waiting",
            replace: "        if closed && false {\n            // defect: only one lane is woken",
        }],
        guards: &[mlx(
            "offload::io::tests::a_pool_closed_with_guesses_waiting_reads_them_and_ends",
        )],
        ..PLAIN
    },
    Defect {
        name: "moe-read-ahead-ages-the-resident-experts",
        symptom: "every expert read ahead moved the eviction policy's decay clock by a layer call, so its half-life of eight tokens fell to about one",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/offload/slot_policy.rs",
            find: "        if kind != CallKind::Ahead {\n            self.tau",
            replace: "        if true { // defect: a guess is a call\n            self.tau",
        }],
        guards: &[mlx(
            "offload::slot_policy::tests::a_guess_does_not_move_the_decay_clock",
        )],
        ..PLAIN
    },
    Defect {
        name: "moe-read-ahead-crowds-out-the-reads-calls-wait-for",
        symptom: "guesses took every lane at once, so the reads a layer call was waiting for shared the SSD with up to three experts nobody had asked for yet",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/offload/io.rs",
            find: "if self.guesses_running >= self.guessed.front()?.done.shards {",
            replace: "if self.guessed.is_empty() { // defect: no limit on guesses",
        }],
        guards: &[mlx(
            "offload::io::tests::guesses_wait_for_the_reads_of_calls_and_for_each_other",
        )],
        ..PLAIN
    },
    Defect {
        name: "moe-read-ahead-leaves-an-asked-guess-in-the-queue",
        symptom: "a guess the layer call did ask for stayed behind the other guesses, so the call waited for experts it did not want before its own",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/offload/io.rs",
            find: ".partition(|b| Arc::ptr_eq(&b.done, done));",
            replace: ".partition(|_| false); // defect: nothing moves up",
        }],
        guards: &[mlx(
            "offload::io::tests::a_waiting_guess_can_be_taken_back_or_moved_up",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-shared-expert-ahead-ignores-its-flag",
        symptom: "LUMEN_QWEN4_SHARED_AHEAD=0 still submitted every layer's shared expert on its own, so the plain order of the pool path could not be restored",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "let shared = if shared_ahead::get() {",
            replace: "let shared = if true { // defect: the flag is not read",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::the_shared_expert_submitted_ahead_gives_the_plain_paths_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "gpu-queue-settles-without-waiting",
        symptom: "a failed decode step returned while work it had queued was still running, and an error that work ran into was raised in the next request",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/queue_hold.rs",
            find: "    let last = QueueHold::place()?;\n    let buffer = last.0.clone();\n    drop(last);\n    buffer.waitUntilCompleted();\n",
            replace: "    return Ok(()); // defect: nothing is waited for\n    #[allow(unreachable_code)]\n",
        }],
        guards: &[mlx(
            "queue_hold::tests::settling_waits_for_everything_submitted",
        )],
        ..PLAIN
    },
    Defect {
        name: "gpu-queue-hold-takes-no-place-in-the-queue",
        symptom: "the empty command buffer was never enqueued, so work submitted behind it ran at once and read what the host had not written yet",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/queue_hold.rs",
            find: "        buffer.enqueue();\n",
            replace: "        // defect: no place taken\n",
        }],
        guards: &[mlx(
            "queue_hold::tests::work_behind_a_hold_waits_and_reads_what_was_written_meanwhile",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-queued-layer-starts-before-its-experts",
        symptom: "the GPU was let go when a layer call reached the routing thread instead of when its experts were in memory, so it gathered over the slots of the token before",
        revert: &[
            Mutation {
                path: "crates/lumen-mlx/src/offload/mod.rs",
                find: "            drop(call.hold);\n            if let Some(p) = &call.predicted {",
                replace: "            if let Some(p) = &call.predicted {",
            },
            Mutation {
                path: "crates/lumen-mlx/src/offload/mod.rs",
                find: "            let call = call.into_inner();\n",
                replace: "            let call = call.into_inner();\n            drop(call.hold); // defect: opened before the routing\n",
            },
        ],
        guards: &[mlx(
            "qwen4_exp::tests::a_queued_layer_waits_for_reads_slower_than_the_gpu",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-queued-step-hides-a-failed-read",
        symptom: "a read that failed on the routing thread did not fail the step, whose logits were computed over stale experts and sampled from",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "                (Err(routing), Ok(_)) => routing,\n",
            replace: "                (Err(_), Ok(out)) => return Ok(out), // defect: the error goes nowhere\n",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_call_that_fails_behind_a_finished_step_fails_the_step",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-queued-step-loses-the-cause-of-a-failure",
        symptom: "a step that failed because a read failed said only that the routing thread had stopped, and one that failed on the GPU could lose Metal's own text the same way",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "                (Err(routing), Err(step)) => routing.context(format!(\"{step:#}\")),\n",
            replace: "                (Err(_), Err(step)) => step, // defect: one of the two is dropped\n",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_failed_read_fails_the_queued_step_and_leaves_the_model_working",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-queue-ahead-ignores-its-flag",
        symptom: "LUMEN_QWEN4_QUEUE_AHEAD=0 still queued every layer behind a hold, so the order it replaced could not be restored or measured against",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "            if queue_ahead::get() {",
            replace: "            if true { // defect: the flag is not read",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::layers_queued_before_their_routing_give_the_resident_logits",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-command-buffer-limit-overrides-the-operator",
        symptom: "the runner wrote MLX_MAX_OPS_PER_BUFFER over a value the operator had set, so a limit chosen for a measurement or a different GPU was silently replaced",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "(flag && operator.is_none()).then_some(COMMAND_BUFFER_OPS)",
            replace: "flag.then_some(COMMAND_BUFFER_OPS) // defect: the operator's value is overwritten",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::the_runner_fills_in_the_command_buffer_limit_only_when_the_operator_has_not",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-resident-first-overrides-an-asked-pool",
        symptom: "a load whose operator asked for a pool smaller than every expert was planned to hold them all anyway, so a pool chosen to leave memory to other apps or to a long prompt was ignored",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "requested.is_none_or(|asked| asked >= all_experts)",
            replace: "true /* defect: the operator's smaller pool is overridden */",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::a_mac_whose_working_set_holds_every_expert_plans_for_it_and_no_other_does",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-resident-first-holds-more-than-the-working-set",
        symptom: "the room beside the trunk and a prompt's reserve was never compared with the experts, so a 24 GB Mac was planned to hold 18 GB of experts and ran out of memory halfway through a prompt",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "let room = device.saturating_sub(plan.trunk + plan.reserve);",
            replace: "let room = u64::MAX; /* defect: the working set is not consulted */",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::a_mac_whose_working_set_holds_every_expert_plans_for_it_and_no_other_does",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-norm-kernel-adds-the-squares-backwards",
        symptom: "the hyper-connection norm kernel summed a thread's four squares from the last to the first, where rms_norm sums them first to last, so the mean square, and every stream after it, was a few float32 steps from the composed ops'",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "        t[i] = live ? h[at + i] : 0.0f;\n        acc += t[i] * t[i];\n    }",
            replace: "        t[i] = live ? h[at + i] : 0.0f;\n    }\n    for (int i = N - 1; i >= 0; i--) { // defect: squares added last to first\n        acc += t[i] * t[i];\n    }",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::the_mix_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-matvec-adds-the-products-in-pairs",
        symptom: "the 8-value matvec lane of the hyper-connection kernels added its four products as two pairs, where MLX's qmv adds them one after another, so the low-rank mix and the inject scale were a few float32 steps from the composed ops'",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "            (x_thread[4 * i] * (ws[i] & 0x000f) +\n             x_thread[4 * i + 1] * (ws[i] & 0x00f0) +\n             x_thread[4 * i + 2] * (ws[i] & 0x0f00) +\n             x_thread[4 * i + 3] * (ws[i] & 0xf000));",
            replace: "            ((x_thread[4 * i] * (ws[i] & 0x000f) + // defect: products added in pairs\n             x_thread[4 * i + 1] * (ws[i] & 0x00f0)) +\n             (x_thread[4 * i + 2] * (ws[i] & 0x0f00) +\n             x_thread[4 * i + 3] * (ws[i] & 0xf000)));",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::the_mix_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-down-kernel-is-a-sigmoid-not-a-silu",
        symptom: "the hyper-connection down kernel wrote sigmoid(y / hc) for the low-rank activation instead of silu, dropping the factor of the value itself, so the mix of every stream used the wrong gate",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "act[rowi * LOW + rg * 4 + r] = t * mlx_sigmoid(t);",
            replace: "act[rowi * LOW + rg * 4 + r] = mlx_sigmoid(t); // defect: a sigmoid, not a silu",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::the_mix_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-inject-kernel-drops-the-factor-of-two",
        symptom: "the hyper-connection kernel wrote sigmoid(y / hc) for the write-back scale of each stream, where the composed ops write twice that, so every block's output joined the streams at half its weight",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "inj[rowi * HC + r] = 2.0f * mlx_sigmoid(y / float(HC));",
            replace: "inj[rowi * HC + r] = mlx_sigmoid(y / float(HC)); // defect: no factor of two",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::the_mix_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-inject-kernel-reads-eight-values-a-lane",
        symptom: "the hyper-connection down kernel summed the inject rows eight values a lane in blocks of 256, the order MLX ran a matvec of fewer than eight rows in before v0.32.5, where it now runs `qmv_fast` (sixteen a lane, blocks of 512) when the width is a multiple of 512, so the write-back scales differed from the composed ops' in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "        constexpr int BLOCKS = K / 512;\n        float acc[HC];\n        for (int r = 0; r < HC; ++r) {\n            acc[r] = 0.0f;\n        }\n        for (int blk = 0; blk < BLOCKS; ++blk) {\n            float xt[16];\n            const float sum = load_vector_f32(xr + blk * 512 + lane * 16, xt);\n            const int scale_at = blk * 8 + lane / 4;\n            for (int r = 0; r < HC; ++r) {\n                const device uint16_t* pw = (const device uint16_t*)(iw + (size_t)r * WPR + blk * 64 + lane * 2);\n                acc[r] += qdot4(pw, xt, iscale[(size_t)r * G + scale_at], ibias[(size_t)r * G + scale_at], sum);\n            }\n        }",
            replace: "        constexpr int BLOCKS = K / 256; // defect: qmv's eight values a lane, as MLX ran it before v0.32.5\n        float acc[HC];\n        for (int r = 0; r < HC; ++r) {\n            acc[r] = 0.0f;\n        }\n        for (int blk = 0; blk < BLOCKS; ++blk) {\n            float xt[8];\n            const float sum = load_vector8(xr + blk * 256 + lane * 8, xt);\n            const int scale_at = blk * 4 + lane / 8;\n            for (int r = 0; r < HC; ++r) {\n                const device uint16_t* pw = (const device uint16_t*)(iw + (size_t)r * WPR + blk * 32 + lane);\n                acc[r] += qdot8(pw, xt, iscale[(size_t)r * G + scale_at], ibias[(size_t)r * G + scale_at], sum);\n            }\n        }",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::the_mix_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-up-kernel-sums-the-streams-backwards",
        symptom: "the hyper-connection up kernel added the weighted streams from the last to the first, where the composed ops' sum runs first to last, so the mixed block input was a few float32 steps from theirs",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "for (int h = 0; h < HC; ++h) {\n            const float y = simd_sum(acc[h]);",
            replace: "for (int h = HC - 1; h >= 0; --h) { // defect: streams summed last to first\n            const float y = simd_sum(acc[h]);",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::the_mix_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-up-kernel-sums-where-the-ops-take-the-mean",
        symptom: "the hyper-connection up kernel returned the sum of the weighted streams without the mean's 1 / hc, so the block input was hc times too large",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "mixed[(size_t)rowi * D + j] = total * (1.0f / float(HC));",
            replace: "mixed[(size_t)rowi * D + j] = total; // defect: a sum, not a mean",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::the_mix_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-kernels-take-a-state-of-more-than-one-row",
        symptom: "the hyper-connection kernels were handed a prefill chunk, or a verify block while `decode_qmv_rows` was off, which MLX runs as a different matvec than the one the kernels transcribe, so the rows differed from the composed ops in the last bits or past the fourth were never written",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "let rows_ok = rows == 1 || ((2..=MAX_ROWS).contains(&rows) && decode_qmv_rows::get());",
            replace: "let rows_ok = rows >= 1; // defect: any number of rows",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-kernels-read-scales-of-any-type",
        symptom: "the hyper-connection kernels were handed a projection whose scales are bfloat16, which MLX reads through a cast the kernels do not model, so a checkpoint loaded without the widened scales drifted from the composed ops",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/kernel.rs",
            find: "&& l.scales.dtype() == Dtype::Float32",
            replace: "&& l.scales.shape().len() == 2 // defect: scales of any type",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-kernels-ignore-their-flag",
        symptom: "LUMEN_QWEN4_HC_KERNELS=0 left the hyper-connection kernels running, so the composed ops could not be restored to compare against or to fall back on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "    if !hc_kernels::get() {\n        return Ok(None);\n    }",
            replace: "    if false { // defect: the flag is not read\n        return Ok(None);\n    }",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-norm-adds-the-squares-backwards",
        symptom: "the q/k norm of the gated-delta kernel added a lane's four squares from the last to the first, where MLX's `sum` adds them first to last, so a head's norm differed from the composed ops in the last bit for most heads and the layer's output and recurrent state drifted",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "const float v = sh[d * 4u + i];",
            replace: "const float v = sh[d * 4u + (3u - i)]; // defect: the squares are added last to first",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::the_mixer_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-conv-adds-the-new-row-first",
        symptom: "the gated-delta kernel's convolution added the window's taps from the newest to the oldest, where MLX adds them in order, so a channel's window sum differed in the last bit and every norm, gate and the recurrent state after it drifted",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "    for (uint k = 0u; k < (uint)TAPS; ++k) {\n        const uint at = ri + k;\n",
            replace: "    for (uint kk = 0u; kk < (uint)TAPS; ++kk) { // defect: the newest tap first\n        const uint k = (uint)TAPS - 1u - kk;\n        const uint at = ri + k;\n",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::the_mixer_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-q-forgets-its-scale",
        symptom: "the gated-delta kernel wrote q without the 1/sqrt(head width) the composed path multiplies it by, so every recurrence read a query 11 times too large",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "out_q[(ri * NK + head) * dn + d] = y * qscale[0];",
            replace: "out_q[(ri * NK + head) * dn + d] = y; // defect: q is not scaled",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::the_mixer_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-gate-uses-a-textbook-sigmoid",
        symptom: "the gated-delta output gate took `1 / (1 + exp(-z))` with the fast `exp`, where MLX's sigmoid is `1 / (1 + precise::exp(|z|))` mirrored for negative inputs, so the gate differed from the composed ops in the last bit for a share of the values",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "gated[at + i] = normed * mlx_sigmoid(proj[zat + i]);",
            replace: "gated[at + i] = normed * (1.0f / (1.0f + metal::fast::exp(-proj[zat + i]))); // defect: not MLX's sigmoid",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::the_mixer_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-inproj-swaps-the-b-and-a-rows",
        symptom: "the gated-delta in-projection kernel read the `b` rows from the `a` weights and the reverse, so the beta gate and the decay were computed from each other's projections",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "wp = bw; sc = bsc; bi = bbi; base = row0 - NQ - NZ;",
            replace: "wp = aw; sc = asc; bi = abi; base = row0 - NQ - NZ; // defect: b rows read from the a weights",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::the_mixer_kernels_equal_the_composed_ops_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-inproj-rows-read-the-first-activation",
        symptom: "the gated-delta in-projection kernel, which dots every weight block with all the rows of a verify pass, loaded the first row's activation for each of them, so the second row's projections (its gates, convolution input and output gate) were its predecessor's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "sum[v] = load_vector_f32(x + (size_t)v * K + blk * 512 + lane * 16, xt[v]);",
            replace: "sum[v] = load_vector_f32(x + blk * 512 + lane * 16, xt[v]); // defect: every row reads the first row's activation",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::a_verify_pass_equals_the_composed_ops_and_each_row_its_own_step",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-inproj-rows-write-over-each-other",
        symptom: "the gated-delta in-projection kernel wrote every row's projections to the first row's slot, so the second row of a verify pass was read from an output nobody wrote",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "proj[(size_t)v * PROJ + row0 + r] = y;",
            replace: "proj[row0 + r] = y; // defect: every row writes the first row's slot",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::a_verify_pass_equals_the_composed_ops_and_each_row_its_own_step",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-first-state-is-the-last",
        symptom: "the gated-delta kernel that runs a verify block's two rows in one launch wrote the state after the last row where the state after the first belongs, so a rejected draft rolled the layer back to a state that had already taken the draft",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_ssm.rs",
            find: "if (t == 0) {",
            replace: "if (t == T - 1) { // defect: the first state is the last",
        }],
        guards: &[mlx(
            "native_ssm::capture_kernel_tests::the_first_position_kernel_equals_two_plain_launches",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-rollback-state-is-the-final-state",
        symptom: "a verify block's gated-delta layer handed back its final state as the state after the first row, so the state a rejected draft rolls back to had taken the draft",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "(y, state, Some(first))",
            replace: "(y, state.clone(), Some(state)) // defect: the rollback state is the final state",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::a_verify_pass_equals_the_composed_ops_and_each_row_its_own_step",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-shared-expert-takes-a-verify-block-whole",
        symptom: "the shared expert multiplied a verify block's rows in one matmul, which MLX runs as another kernel than a decode step's, so each row's shared-expert output differed from that row's own step in the low bits, the second row's text diverged from plain decoding, and MTP's greedy text was not the plain text",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe.rs",
            find: "let rows = gate_block_rows(w, x);",
            replace: "let rows: Option<i32> = None; // defect: the block's rows are not asked",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::a_verify_block_runs_the_shared_expert_as_each_row_alone",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-shared-expert-gate-takes-a-verify-block-whole",
        symptom: "the shared expert's gate projected a verify block's rows in one matmul, so the sigmoid that scales the shared expert differed from each row's own step in the low bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe.rs",
            find: "project_gate_block(x, &w.shared_gate, rows)",
            replace: "project_gate_block(x, &w.shared_gate, None /* defect: the gate takes the block whole */)",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::a_verify_block_runs_the_shared_expert_as_each_row_alone",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-shared-expert-down-takes-a-verify-block-whole",
        symptom: "the shared expert's down projection took a verify block's rows in one matmul, so its output differed from each row's own step in the low bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe.rs",
            find: "linear_block(&activated, &down_proj, rows)",
            replace: "linear_block(&activated, &down_proj, None /* defect: the down projection takes the block whole */)",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::a_verify_block_runs_the_shared_expert_as_each_row_alone",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-shared-expert-gate-and-up-swap-in-one-launch",
        symptom: "the launch that projects the shared expert's gate and up together handed them back swapped, so silu was applied to the up projection and a verify block's shared expert was another function",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe.rs",
            find: "let [gate, up]: [Array; 2] = outputs",
            replace: "let [up, gate]: [Array; 2] /* defect: the outputs are swapped */ = outputs",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::a_verify_block_runs_the_shared_expert_as_each_row_alone",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-verify-block-attends-whole",
        symptom: "a verify block's two query rows attended as one block, which MLX runs with another kernel than a decode step's one query where the key count crosses 1,024 or 8,193, so the round that crossed left a state the plain loop would not and a near-tied token went the other way later in the text",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "if each_row_alone && rows == VERIFY_ROWS_I32 {",
            replace: "if false /* defect: the block attends whole */ && each_row_alone && rows == VERIFY_ROWS_I32 {",
        }],
        guards: &[mlx(
            "qwen4_exp::model::attention_block_tests::two_query_rows_attend_as_each_row_alone_at_every_key_length",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-verify-row-zero-attends-the-key-after-it",
        symptom: "a verify block's first row attended over the block's whole key range instead of the keys up to itself, so it saw one key more than the decode step it stands in for and its attention differed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "let keys = kv - (VERIFY_ROWS_I32 - 1 - r);",
            replace: "let keys = kv; /* defect: every row sees every key */",
        }],
        guards: &[mlx(
            "qwen4_exp::model::attention_block_tests::two_query_rows_attend_as_each_row_alone_at_every_key_length",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-host-argmax-takes-the-last-of-equal-maxima",
        symptom: "a speculative round picked the highest-index token where the best logits are equal, while a plain step's GPU argmax picks the lowest, so a draft that was accepted could emit a different token than plain decoding and the text diverged at the first near-tie",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/runner.rs",
            find: "        .enumerate()\n        .rev()\n        .max_by(|a, b| a.1.total_cmp(b.1))",
            replace: "        .enumerate()\n        .max_by(|a, b| a.1.total_cmp(b.1))",
        }],
        guards: &[mlx(
            "qwen4_exp::runner::tests::the_host_argmax_names_the_token_the_gpu_argmax_names_where_the_best_are_equal",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-kernels-take-more-than-one-row",
        symptom: "the gated-delta kernels were handed a prefill chunk of several rows, a verify block of three or more, or a verify pass while `decode_qmv_rows` was off, which they ran as one verify pass, so rows past the second were dropped from the layer or differed from the composed ops in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "let rows_ok = rows == 1 || (rows == VERIFY_ROWS && verify && decode_qmv_rows::get());",
            replace: "let rows_ok = rows >= 1; // defect: any number of rows",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-kernels-take-a-state-of-another-shape",
        symptom: "the gated-delta kernels were handed a recurrent state that is not [1, heads, width, width], which the recurrence kernel reads at its own strides, so a state restored from another layout silently read the wrong rows",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: ".is_none_or(|s| s.dtype() == Dtype::Float32 && s.shape() == [1, d.nv, d.dv, d.dk]);",
            replace: ".is_none_or(|s| s.dtype() == Dtype::Float32); // defect: a state of any shape",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-kernels-ignore-their-flag",
        symptom: "LUMEN_QWEN4_GDN_KERNELS=0 left the gated-delta kernels running, so the composed ops could not be restored to compare against or to fall back on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "    if !gdn_kernels::get() {\n        return Ok(None);\n    }",
            replace: "    if false { // defect: the flag is not read\n        return Ok(None);\n    }",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-router-kernels-take-a-bf16-activation",
        symptom: "a bf16 activation went through the router kernels, which read it as f32 and give f32 logits, where the composed gate matvec gives bf16 logits and a softmax in bf16, so the experts and scores differed from the graph's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe_decode.rs",
            find: "    if !fused_router::get() || x.dtype() != Dtype::Float32 || hidden % 512 != 0 {",
            replace: "    if !fused_router::get() || hidden % 512 != 0 { // defect: any dtype is served",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::the_router_kernels_decline_what_they_do_not_reproduce",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-router-kernels-ignore-the-router-flag",
        symptom: "LUMEN_NATIVE_FUSED_MOE_ROUTER=0 left the router kernels running on a layer that opts in, so the composed routing graph could not be restored to compare against or to fall back on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe_decode.rs",
            find: "    if !fused_router::get() || x.dtype() != Dtype::Float32 || hidden % 512 != 0 {",
            replace: "    if x.dtype() != Dtype::Float32 || hidden % 512 != 0 { // defect: the flag is not read",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::the_router_kernels_decline_what_they_do_not_reproduce",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-router-select-lists-the-experts-best-first",
        symptom: "the router select stored the experts in descending order of probability, where MLX's sort lists them ascending (the last is the best), so the routed experts' sums were added in another order and the ids no longer matched the graph's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe_decode.rs",
            find: "                        inds[7 - r] = top_i;",
            replace: "                        inds[r] = top_i; // defect: best first",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::the_router_kernels_give_the_composed_routing_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-router-select-renormalises-from-the-largest",
        symptom: "the router select added the eight probabilities from the largest, where MLX's sum starts from the smallest of the ascending list, so the normaliser, and with it every score, differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe_decode.rs",
            find: "                    denom = largest[7 - j] + denom;",
            replace: "                    denom = largest[j] + denom; // defect: largest first",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::the_router_kernels_give_the_composed_routing_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-router-gate-block-through-the-matmul",
        symptom: "the composed router projected a verify block through MLX's matmul over all its rows, a different kernel from a decode step's matvec, so the second row's logits, and with them its scores, differed in the low bits from the step it stands in for, while the router kernels gave the step's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe.rs",
            find: "            && let Some(rows) = gate_block_rows(w, x)\n",
            replace: "            && let Some(rows) = gate_block_rows(w, x).filter(|rows| *rows > 4096) // defect: the block goes through the matmul\n",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::a_verify_block_routes_as_each_row_alone_and_as_the_composed_block",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-router-logits-every-row-reads-the-first",
        symptom: "the router logits kernel gave every row of a verify block the first row's activation, so the second token of a verify routed to the experts of the first",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe_decode.rs",
            find: "    const device float* x = x_rows + (size_t)thread_position_in_grid.z * H;",
            replace: "    const device float* x = x_rows; // defect: every row reads row 0",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::a_verify_block_routes_as_each_row_alone_and_as_the_composed_block",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-router-select-rows-share-one-routing",
        symptom: "the router select of a verify block wrote every row's expert ids to the same eight slots, so the first row was routed to the experts the second row chose and the second row's ids came back empty",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe_decode.rs",
            find: "    device uint32_t* inds = inds_rows + ri * 8;",
            replace: "    device uint32_t* inds = inds_rows; // defect: the rows share one routing",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::a_verify_block_routes_as_each_row_alone_and_as_the_composed_block",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-pool-keeps-the-bytes-of-the-head-held-beside-it",
        symptom: "the expert pool kept its whole budget when the draft head's experts were held in memory beside it, so a pool sized to the free memory ran the machine out of it by the head's 0.45 GB",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "        .then(|| budget - head_bytes)",
            replace: "        .then(|| budget) // defect: the pool does not give the head's bytes up",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_pool_gives_up_the_heads_experts_only_when_it_can_spare_them",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-head-held-beside-a-pool-too-small-to-spare-it",
        symptom: "the draft head's experts were held beside an expert pool of any size, so on a small pool the head took a fifth of it from the trunk, whose experts then missed and were read from the SSD",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model.rs",
            find: "budget / HEAD_RESIDENT_POOL_SHARE >= head_bytes",
            replace: "budget >= head_bytes /* defect: any pool spares them */",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::a_pool_gives_up_the_heads_experts_only_when_it_can_spare_them",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-kernels-take-32-key-heads",
        symptom: "the gated-delta kernels took a layer of 32 or more key heads, whose q/k norms MLX reduces with `row_reduce_simple` (v0.32.5, from 32 rows) in another order of sums than the `row_reduce_looped` the kernels copy, so the normalised q and k differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "        && (1..32).contains(&d.nk)\n",
            replace: "        && d.nk > 0 // defect: 32 key heads are served\n",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-gdn-kernels-take-other-convolution-widths",
        symptom: "the gated-delta kernels took a convolution of any width from two taps, where only the four-tap window was compared with MLX's depthwise convolution, so a checkpoint with another width ran kernels whose bits nobody had checked",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/gdn.rs",
            find: "        && d.taps == 4\n",
            replace: "        && d.taps >= 2 // defect: any width is served\n",
        }],
        guards: &[mlx(
            "qwen4_exp::model::gdn::tests::what_the_kernels_do_not_read_is_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-kernels-take-two-streams",
        symptom: "the hyper-connection kernels took any power-of-two stream count below eight, where only four streams were compared with MLX's mean and matvecs, so a checkpoint with two streams ran kernels whose bits nobody had checked",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "    let shape_ok = hcn == 4\n",
            replace: "    let shape_ok = hcn > 0 && hcn < 8 && (hcn as u32).is_power_of_two() // defect: any stream count\n",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::other_stream_counts_and_low_ranks_are_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-hc-kernels-take-other-low-ranks",
        symptom: "the hyper-connection kernels took any low rank that is a multiple of 256 and not of 512, where only 256 was compared with MLX's `qmv`, so a checkpoint with a low rank of 768 ran kernels whose bits nobody had checked",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/model/hyper.rs",
            find: "        && low == 256\n",
            replace: "        && low % 8 == 0 && low % 256 == 0 && low % 512 != 0 // defect: any low rank\n",
        }],
        guards: &[mlx(
            "qwen4_exp::model::hyper::tests::other_stream_counts_and_low_ranks_are_declined",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-vision-tower-runs-in-float32",
        symptom: "the vision tower's gelu wrote its constants as float32 arrays (mlx-rs's `nn::gelu` did until 0.34), which turns a bfloat16 activation into float32: on the checkpoint's bfloat16 weights the whole tower ran in float32 after the first MLP, the features came out `Float32` and sat farther from the reference's bfloat16 run (cosine 0.99974 against 0.99988); a float32 replica cannot see it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/vision.rs",
            find: "let constant = |v: f32| -> Result<Array> { Ok(Array::from_f32(v).as_dtype(dtype)?) };",
            replace: "let constant = |v: f32| -> Result<Array> { let _ = dtype; Ok(Array::from_f32(v)) }; // defect: float32 constants promote bfloat16",
        }],
        guards: &[mlx(
            "inkling2::vision_tests::a_bfloat16_tower_stays_bfloat16_to_the_end",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-vision-rope-axes-swapped",
        symptom: "the tower's axial rotary embedding took the row as the width and the column as the height, so the picture was read transposed: a square drawn on the left was attended as if it were above",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/vision.rs",
            find: "let (cos, sin) = axial_rope(&row, &col, a);",
            replace: "let (cos, sin) = axial_rope(&col, &row, a); // defect: axes swapped",
        }],
        guards: &[mlx(
            "inkling2::vision_tests::the_tower_matches_the_reference_at_every_stage",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-image-rows-ignore-the-chunk-start",
        symptom: "image features were put at the positions of the chunk as if every chunk began the prompt, so a prompt fed in chunks (anything over 512 tokens) spliced the first rows of the picture into every chunk: a picture past the first chunk was garbled",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "h = images.splice(&h, cache.len())?;",
            replace: "h = images.splice(&h, 0)?; // defect: every chunk read from the start",
        }],
        guards: &[mlx(
            "inkling2::tests::a_prompt_fed_in_chunks_splices_each_chunk_with_its_own_rows",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-same-grid-images-share-a-cache-key",
        symptom: "the retained conversation's key for an image token was the token alone, and two pictures of one size have the same tokens, so a new picture on the same grid reused the caches of the old one and the model answered about the wrong picture",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "hasher.finish()",
            replace: "{ let _ = hasher.finish(); 0u64 } /* defect: no identity */",
        }],
        guards: &[mlx(
            "inkling2::backend::tests::two_images_of_one_grid_are_different_prompts_and_the_same_image_is_not",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-transparent-image-rounds-down",
        symptom: "a transparent image was composited over the checkerboard without the `+ 127` that rounds to nearest, so every semi-transparent pixel came out one level darker than the reference processor's and the blocks differed from the first pixel",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/pixels.rs",
            find: "background * (255 - alpha) + 127) / 255",
            replace: "background * (255 - alpha)) / 255 /* defect: rounds down */",
        }],
        guards: &[mlx(
            "inkling2::pixels::tests::the_blocks_are_the_reference_processors_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-draft-block-queries-one-position-early",
        symptom: "the draft's block queries were rotated from one position before the anchor's, so the block saw the context at the wrong distance: it still proposed tokens, with a lower chance of the model agreeing and nothing else to show for it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/draft.rs",
            find: "let q = self.rope(&q, total)?;",
            replace: "let q = self.rope(&q, total - 1)?; // defect: one position early",
        }],
        guards: &[mlx(
            "inkling2::draft_tests::the_draft_matches_the_reference_over_five_cycles",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-draft-ring-forgets-skipped-rows",
        symptom: "context rows older than the window were dropped without counting as positions, so after a long prompt every context key was rotated from the wrong absolute position: the draft agreed with the model less often and only on prompts longer than its window",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/draft.rs",
            find: "let base = (ctx.total + skip) as i32;",
            replace: "let base = ctx.total as i32; // defect: skipped rows are not positions",
        }],
        guards: &[mlx(
            "inkling2::draft_tests::the_draft_matches_the_reference_over_five_cycles",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-rollback-cuts-the-wrong-conv-window",
        symptom: "after a verify pass accepted some of its drafts the convolution states were cut one row early from the pass's windows, so the caches were no longer those of the kept tokens: the next block was checked against a slightly wrong state and every reply after a rejection drifted",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "let (from, to) = (kept as i32, (kept + windows.keep) as i32);",
            replace: "let (from, to) = (kept as i32 - 1, (kept - 1 + windows.keep) as i32); // defect: one row early",
        }],
        guards: &[mlx(
            "inkling2::tests::a_rolled_back_verify_pass_leaves_the_caches_a_shorter_prefill_would",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-speculative-loop-never-feeds-the-marker",
        symptom: "the speculative loop left the end-of-turn marker unfed, so the retained caches stopped one token short of what the plain loop leaves and a client that sent the reply back could not reuse the turn's end",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "    if let Flow::Done { marker: true } = flow {",
            replace: "    if let Flow::Done { marker: false } = flow { // defect: the marker is not fed",
        }],
        guards: &[mlx(
            "inkling2::backend::speculative_tests::the_limit_the_marker_and_a_stop_end_the_turn_where_the_plain_loop_ends_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-speculative-ring-misses-the-cycles-rows",
        symptom: "the taps of the positions a cycle fed were handed to the drafter but not kept with the retained caches, so the next request on the conversation drafted from a context that stopped at the last prompt",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "ring.push(&rows, plan.keep)?;",
            replace: "let _ = &rows; // defect: the retained taps miss the cycle's rows",
        }],
        guards: &[mlx(
            "inkling2::backend::speculative_tests::a_drafter_that_is_right_wrong_or_half_right_changes_nothing_but_speed",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sampled-drafts-always-accepted",
        symptom: "a sampled request accepted every draft instead of with the probability its own sampling gave it, so the reply followed the draft's argmax and not the distribution the request asked for (nothing crashes; the replies are simply less random)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "let verdict = speculative_accept(&p, &q, draft, rng);",
            replace: "let verdict = lumen_core::sampling::SpecAccept { accepted: true, token: draft }; // defect: always accepted",
        }],
        guards: &[mlx(
            "inkling2::backend::tests::the_sampled_block_rule_draws_what_plain_sampling_draws",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sampled-penalty-window-drops-the-anchor",
        symptom: "the repeat penalty of a drafted sampled request did not see the newest token, so a token could be repeated right after itself where the plain loop would have penalized it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: "history.push(anchor);",
            replace: "let _ = anchor; // defect: the anchor is not in the window",
        }],
        guards: &[mlx(
            "inkling2::backend::tests::the_penalty_window_holds_the_anchor_and_the_accepted_drafts",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-reply-ignores-the-context-room",
        symptom: "a reply was bounded by what the client asked for and nothing else, and a `max_tokens` of 0 (the server's \"until the model ends its turn\") was an empty reply: a long reply grew the caches past the context the model has, and an unbounded setting answered with nothing",
        revert: &[Mutation {
            path: "crates/lumen-core/src/context.rs",
            find: "let room = self.0.saturating_sub(prompt);",
            replace: "let room = { let _ = (self.0, prompt); usize::MAX }; // defect: the context's room is not counted",
        }],
        guards: &[mlx(
            "inkling2::backend::tests::a_reply_is_bounded_by_what_the_context_has_room_for_and_zero_is_that_room",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-tool-images-stay-behind",
        symptom: "when tool results were put in the order of their calls the pictures a tool result carried stayed where they were, so each picture was described as the answer to another call",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/backend.rs",
            find: ".map(|&i| images.get(i).cloned().unwrap_or_default())",
            replace: ".map(|_| images.first().cloned().unwrap_or_default()) // defect: the images do not follow their turns",
        }],
        guards: &[mlx(
            "inkling2::backend::tests::tool_results_follow_their_calls_and_take_their_images_along",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-tool-results-arrive-unordered",
        symptom: "tool results a client sent in the order they finished were rendered in that order, and the template pairs a result with a call by position, so the model read each result as the answer to another call",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/chat_io.rs",
            find: "order[i + 1..end].sort_by_key(rank);",
            replace: "let _ = (&rank, end); // defect: the run is not sorted",
        }],
        guards: &[mlx(
            "chat_io::tool_result_order::the_order_is_the_permutation_the_ordered_turns_come_from",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-refused-rollback-drops-the-windows",
        symptom: "a rollback that was refused (more rejected than the pass had) had already taken the first layer visit's convolution windows, so the corrected rollback that followed failed and the request with it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "        for visit in &self.visits {\n            let windows = visit\n                .windows\n                .as_ref()\n                .context(\"the last pass did not keep its convolution windows\")?;\n            ensure!(\n                rejected < windows.rows,\n                \"rolling back {rejected} of a pass of {} tokens leaves nothing\",\n                windows.rows\n            );\n",
            replace: "        for visit in &mut self.visits {\n            let windows = visit\n                .windows\n                .as_ref()\n                .context(\"the last pass did not keep its convolution windows\")?;\n            let rows = windows.rows;\n            if rejected >= rows {\n                visit.windows = None; // defect: consumed before it is refused\n            }\n            ensure!(\n                rejected < rows,\n                \"rolling back {rejected} of a pass of {rows} tokens leaves nothing\"\n            );\n",
        }],
        guards: &[mlx(
            "inkling2::tests::a_refused_rollback_leaves_the_caches_as_they_were",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-tap-id-found-after-the-pass",
        symptom: "a tap id past the final norm was refused only after the pass had run, so a request that failed on it had already advanced every layer visit's cache",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: ".find(|&&id| id > self.schedule.len())",
            replace: ".find(|&&id| id > usize::MAX - 1) /* defect: checked after the pass */",
        }],
        guards: &[mlx(
            "inkling2::tests::a_bad_tap_or_token_id_is_refused_before_anything_runs",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-token-id-unchecked",
        symptom: "a token id past the vocabulary went to an embedding lookup that does not check bounds on the GPU, so it read whatever memory lay past the table",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "ids.iter().all(|&t| (t as usize) < vocab),",
            replace: "{ let _ = vocab; true }, // defect: no bound",
        }],
        guards: &[mlx(
            "inkling2::tests::a_bad_tap_or_token_id_is_refused_before_anything_runs",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-pass-count-unbounded",
        symptom: "a damaged config naming a huge number of passes sized the layer schedule's allocation from it and ran out of memory (or overflowed) while loading",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/text_config.rs",
            find: "|| !(2..=MAX_PASSES).contains(&passes)",
            replace: "|| passes < 2 // defect: no upper bound",
        }],
        guards: &[mlx(
            "inkling2::text_config::tests::a_pass_count_that_is_no_loop_and_a_zero_floor_are_refused",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-accept-takes-a-forbidden-draft",
        symptom: "the speculative accept test compared with `<=` against a draw in [0, 1), so the one draw in 2^24 that is exactly 0 took a draft the request's own sampling gave no probability at all",
        revert: &[Mutation {
            path: "crates/lumen-core/src/sampling.rs",
            find: "if rng.next_f32() < accept_p {",
            replace: "if rng.next_f32() <= accept_p { // defect: inclusive",
        }],
        guards: &[core(
            "sampling::tests::spec_accept_never_takes_a_draft_the_distribution_forbids",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-legacy-truncate-keeps-the-cut-rows",
        symptom: "with `LUMEN_NATIVE_KV_STEP_PREALLOC=0` (the emergency revert to the concat path) `truncate_to` only lowered the offset, so the next append went after the rows it was meant to drop and attention read them as live keys: a rolled-back draft or a conversation rewound to a shared prefix answered from stale K/V (nothing crashes; the answers drift)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "            if !use_step_prealloc() {\n                // Legacy concat path (`LUMEN_NATIVE_KV_STEP_PREALLOC=0`): the buffers are exactly",
            replace: "            if false && !use_step_prealloc() { // defect: the rows past the cut stay\n                // Legacy concat path (`LUMEN_NATIVE_KV_STEP_PREALLOC=0`): the buffers are exactly",
        }],
        guards: &[mlx(
            "native_cache::lifecycle_tests::truncate_then_append_reads_back_the_kept_rows_and_the_new_one_on_both_append_paths",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "inkling2-effort-number-rejected",
        symptom: "`reasoning_effort` was read as text only, so a client sending the level as a number (`0.5`, which Inkling 2's template takes and its model card documents) got a 400 from the request parser",
        revert: &[Mutation {
            path: "crates/lumen-server/src/types.rs",
            find: "        skip_serializing_if = \"Option::is_none\",\n        deserialize_with = \"effort_spelling\"\n",
            replace: "        skip_serializing_if = \"Option::is_none\"\n",
        }],
        guards: &[srv(
            "types::tool_calling_serde::a_numeric_reasoning_effort_is_a_level_and_zero_is_none",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-projection-halves-the-conv-scale",
        symptom: "the projection region scaled the short convolution's residual by another factor than the reference does, so every step's k and v (and with them every reply) drifted a little, with nothing to crash on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "static_conv(k, k_conv, k_state, cfg.conv_scale)?;",
            replace: "static_conv(k, k_conv, k_state, cfg.conv_scale * 0.5)?; // defect: the wrong residual scale",
        }],
        guards: &[mlx(
            "inkling2::tests::every_layer_visit_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-projection-ignores-the-position-scaling",
        symptom: "the projection region dropped the long-position scaling of q and the relative state, so a reply past the log-scaling floor attended with the wrong sharpness",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "[q_scale, r_scale, rel_proj, tau] => (q_scale, r_scale, rel_proj, Some(tau)),",
            replace: "[q_scale, r_scale, rel_proj, _] => (q_scale, r_scale, rel_proj, None::<&&Array>), // defect: no tau",
        }],
        guards: &[mlx(
            "inkling2::tests::every_layer_visit_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-residual-forgets-the-stream",
        symptom: "the residual region returned the convolution's output alone where a non-boundary layer adds it to the stream, so every layer after the first lost what it was given",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "Some(h) => mlx_rs::ops::add(h.as_dtype(Dtype::Float32)?, y)?,",
            replace: "Some(_) => y, // defect: the stream is not added",
        }],
        guards: &[mlx(
            "inkling2::tests::every_layer_visit_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-mix-doubles-the-softmax-scale",
        symptom: "the compiled attention-residual mix scaled its dots by another factor than the plain mix, so the depth sources were weighed wrongly in every layer",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/fused.rs",
            find: "            float_of(single(key)?),\n        )?])",
            replace: "            float_of(single(key)?) * 2.0, // defect: the wrong scale\n        )?])",
        }],
        guards: &[mlx(
            "inkling2::tests::the_compiled_regions_give_the_logits_the_plain_ops_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-output-subtracts-the-mlp",
        symptom: "the output region subtracted the MLP's convolved output from the residual instead of adding it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "mlx_rs::ops::add(residual, y.as_dtype(Dtype::Float32)?)?.as_dtype(dtype)?;",
            replace: "mlx_rs::ops::subtract(residual, y.as_dtype(Dtype::Float32)?)?.as_dtype(dtype)?; // defect: subtracted",
        }],
        guards: &[mlx(
            "inkling2::tests::every_layer_visit_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-attn-gate-skips-the-sigmoid",
        symptom: "the attention gate multiplied the attention output by the raw gate and not by its sigmoid, so every layer's output was scaled by an unbounded, signed factor",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "mlx_rs::ops::sigmoid(gate.as_dtype(Dtype::Float32)?)?,",
            replace: "gate.as_dtype(Dtype::Float32)?, // defect: no sigmoid",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-attn-gate-does-not-lay-the-heads-side-by-side",
        symptom: "the attention gate reshaped the heads without moving them next to each other, so with more than one token the heads of different tokens were mixed (a single token hides it)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "mlx_rs::ops::transpose_axes(out, &[0, 2, 1, 3])?,",
            replace: "mlx_rs::ops::transpose_axes(out, &[0, 1, 2, 3])?, // defect: no transpose",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-attn-gate-is-never-compiled",
        symptom: "a layer's attention gate ran the plain ops although the compiled forms were on, so five launches a layer stayed in the decode step",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "fused::attn_gate",
            replace: "regions::attn_gate /* defect: the compiled form is never chosen */",
        }],
        guards: &[mlx(
            "inkling2::tests::the_compiled_regions_give_the_logits_the_plain_ops_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-moe-combine-forgets-the-second-scale",
        symptom: "the experts' combine dropped the second projection's output scale, so every NVFP4 layer's MLP output was off by the expert's global scale",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "[z, weights, s2] => (z, mlx_rs::ops::multiply(weights, s2)?),",
            replace: "[z, weights, _s2] => (z, Array::clone(weights)), // defect: the second scale is dropped",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-moe-combine-ignores-the-routing-weights",
        symptom: "the experts' combine summed the experts' outputs without weighting them by the routing weights, so every MLP output was the plain sum of its experts",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "mlx_rs::ops::expand_dims(&weights, -1)?,",
            replace: "mlx_rs::ops::expand_dims(&mlx_rs::ops::ones_like(&weights)?, -1)?, // defect: the weights are not used",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-moe-expert-scale-is-dropped",
        symptom: "the first projection's output scale was not applied to the gate and the up half of an NVFP4 expert, so every such expert's activation was off by its global scale",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/ops.rs",
            find: "Ok(mlx_rs::ops::multiply(y, scale.as_dtype(y.dtype())?)?)",
            replace: "Ok(y.clone()) // defect: the scale is not applied",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-moe-scale-table-skips-the-factor",
        symptom: "the table of NVFP4 global scales was loaded without the division by 6 x 448 that the per-call scale used to apply, so every expert's output was 2688 times too large",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "let scaled = mlx_rs::ops::multiply(a.as_dtype(Dtype::Float32)?, scalar(factor))?;",
            replace: "let scaled = a.as_dtype(Dtype::Float32)?; // defect: not scaled",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-moe-combine-is-never-compiled",
        symptom: "the experts' combine ran the plain ops although the compiled forms were on, so four launches a layer stayed in the decode step",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "fused::moe_combine",
            replace: "regions::moe_combine /* defect: the compiled form is never chosen */",
        }],
        guards: &[mlx(
            "inkling2::tests::the_compiled_regions_give_the_logits_the_plain_ops_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-moe-expert-scale-is-never-compiled",
        symptom: "the first projection's output scale ran as two launches although the compiled forms were on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "fused::scaled",
            replace: "scaled /* defect: the compiled form is never chosen */",
        }],
        guards: &[mlx(
            "inkling2::tests::the_compiled_regions_give_the_logits_the_plain_ops_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-norm-weight-ignores-the-input-dtype",
        symptom: "a norm was given the narrow weight for a float32 input, so MLX cast the weight again on every call and every norm of a decode step cost a launch more",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if x.dtype() == Dtype::Float32 {",
            replace: "if false { // defect: the widened weight is never used",
        }],
        guards: &[mlx(
            "inkling2::tests::a_float32_input_is_normed_with_the_widened_weight",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-norm-weight-widens-a-bfloat16-input",
        symptom: "a norm of a bfloat16 input was given the float32 weight, so its result came out float32 and was rounded differently from the bfloat16 norm the reference runs",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if x.dtype() == Dtype::Float32 {",
            replace: "if true { // defect: the widened weight for every input",
        }],
        guards: &[mlx(
            "inkling2::tests::a_float32_input_is_normed_with_the_widened_weight",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-projects-the-first-row-for-every-row",
        symptom: "the loop controllers' row-by-row projection took row 0 for every row of a block, so the second and later tokens of a verify pass were mixed with the first token's gates and a drafted block was checked against wrong logits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/ops.rs",
            find: "a.try_index((.., r..r + 1, ..))?",
            replace: "a.try_index((.., 0..1, ..))? /* defect: always row 0 */",
        }],
        // The served path no longer calls `project_rows` (the down and gate kernels replace its two
        // matmuls), so a chunked prefill never reaches the defect: `project_rows` is what the
        // kernels are compared with, and the kernels agree with it only while it is right.
        guards: &[
            mlx("inkling2::loop_kernel::tests::the_down_kernel_is_the_matmul_to_the_bit"),
            mlx("inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit"),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-geometry-keyed-on-the-shape-alone",
        symptom: "a block's mask geometry was shared by every layer visit of the same shapes, a sliding layer's with a global one's, so one kind attended with the other's window and the replies drifted without any error",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/ops.rs",
            find: ".find(|(k, _)| *k == key)\n                .map(|(_, g)| g.clone())",
            replace: ".find(|(k, _)| k.shape == key.shape) /* defect: shapes alone */\n                .map(|(_, g)| g.clone())",
        }],
        guards: &[mlx(
            "inkling2::tests::a_blocks_mask_geometry_is_shared_only_by_layers_that_would_build_the_same",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-draft-head-skips-its-first-position",
        symptom: "a draft asked for a few tokens ran the Markov head from the second position, so the tokens it proposed were the full block's second onward and the target rejected them (the replies stay right; the drafting stops paying)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/draft.rs",
            find: "for s in 0..wanted {",
            replace: "for s in 1..=wanted { // defect: from the second position",
        }],
        guards: &[mlx(
            "inkling2::draft_tests::a_draft_asked_for_fewer_tokens_proposes_the_start_of_the_full_block",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-draft-head-reads-the-anchors-row",
        symptom: "a draft asked for a few tokens ran the target's head over the block's first rows counting the anchor's, so every logit was the one of the position before and the proposals were shifted by one",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/draft.rs",
            find: "1..1 + wanted,",
            replace: "0..wanted, /* defect: from the anchor's row */",
        }],
        guards: &[mlx(
            "inkling2::draft_tests::the_draft_matches_the_reference_over_five_cycles",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-swiglu-skips-the-cap",
        symptom: "the swiglu used the raw gate where the reference uses the capped gate, so every expert's activation was a little off in each of the 48 visits and the replies drifted without an error",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/ops.rs",
            find: "mlx_rs::ops::multiply(&capped_gate, mlx_rs::ops::sigmoid(&g)?)?,",
            replace: "mlx_rs::ops::multiply(&g, mlx_rs::ops::sigmoid(&g)?)?, /* defect: the raw gate */",
        }],
        guards: &[mlx(
            "inkling2::tests::every_layer_visit_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-residual-doubles-the-boundary",
        symptom: "the residual region doubled the stream at a block boundary (the layers where the residual is the convolution's output alone), so every block started from twice what it should",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "None => y,",
            replace: "None => mlx_rs::ops::add(&y, &y)?, /* defect: doubled */",
        }],
        guards: &[mlx(
            "inkling2::tests::every_layer_visit_matches_the_reference",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-fused-projection-convolves-v-with-the-k-state",
        symptom: "the projection region convolved the values with the keys' state, so a local layer's values mixed in the wrong history after the first token",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/regions.rs",
            find: "static_conv(v, v_conv, v_state, cfg.conv_scale)?;",
            replace: "static_conv(v, v_conv, k_state, cfg.conv_scale)?; /* defect: the k state */",
        }],
        guards: &[mlx(
            "inkling2::tests::prefill_then_single_token_decode_matches_the_reference_through_the_compiled_regions",
        )],
        ..PLAIN
    },
    Defect {
        name: "compile-constants-left-out-of-the-key",
        symptom: "a compiled region was handed no constants to key its graphs on, so a second model whose layers differ only in a number baked into the trace (a clip threshold) was served the first model's graph and computed with its constants, with nothing to crash on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/keyed_compile.rs",
            find: "                    constants.len(),\n",
            replace: "                    0, // defect: the constants are not part of the key\n",
        }],
        guards: &[
            mlx(
                "keyed_compile::imp::tests::a_call_with_other_constants_is_traced_again_and_one_with_the_same_is_replayed",
            ),
            mlx("inkling2::tests::a_model_with_other_constants_is_served_graphs_of_its_own"),
        ],
        ..PLAIN
    },
    Defect {
        name: "compile-regions-share-one-identity",
        symptom: "every compiled function was named by the same number, so regions that took the same shapes and dtypes were told apart by nothing and one replayed the other's graph",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/keyed_compile.rs",
            find: "id: NEXT_ID.fetch_add(1, Ordering::Relaxed),",
            replace: "id: NEXT_ID.load(Ordering::Relaxed), // defect: one identity for all",
        }],
        guards: &[mlx(
            "keyed_compile::imp::tests::two_compiled_functions_never_share_an_identity",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-skips-the-softmax-shift",
        symptom: "the mix kernel took the exponential of the raw logits, so a source far ahead of the rest overflowed the softmax to infinity and the layer's input became NaN",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "const float e = exp(weight[s * Q + tid] - top);",
            replace: "const float e = exp(weight[s * Q + tid]); // defect: no shift by the maximum",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::a_dominant_source_wins_without_overflow",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-forgets-the-scale",
        symptom: "the mix kernel did not scale its dots, so the depth sources were weighed by a softmax far sharper than the model's in every layer",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "weight[s0 * Q + tid] = total * scale;",
            replace: "weight[s0 * Q + tid] = total; // defect: the scale is not applied",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_kernel_gives_the_composed_mix",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-does-not-normalise-the-weights",
        symptom: "the mix kernel weighed the sources by their unnormalised exponentials, so a layer's input was scaled by the sum of them",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "weight[s * Q + tid] /= total;",
            replace: "weight[s * Q + tid] *= 1.0f; // defect: the weights are not divided by their sum",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_kernel_gives_the_composed_mix",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-drops-a-simdgroups-share-of-the-dot",
        symptom: "the mix kernel summed the dot's partial sums over all but the last simdgroup, so every logit lacked that simdgroup's share of the hidden axis (an eighteenth at the model's width)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "for (int g = 0; g < SIMDS; ++g) {",
            replace: "for (int g = 0; g < SIMDS - 1; ++g) { // defect: the last simdgroup's share is dropped",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_kernel_gives_the_composed_mix",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-weighs-the-sources-in-reverse",
        symptom: "the mix kernel gave each source the weight of the one at the mirrored position, so the newest block carried the oldest one's weight",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "acc[q] += weight[s * Q + q] * v;",
            replace: "acc[q] += weight[(sources - 1 - s) * Q + q] * v; // defect: the weights are mirrored",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_kernel_gives_the_composed_mix",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-stops-after-the-first-tile-of-sources",
        symptom: "the mix kernel read the logits of the first twelve sources only, so with more depth sources than that the rest were weighed by whatever the threadgroup memory held",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "for (int s0 = 0; s0 < sources; s0 += TILE) {",
            replace: "for (int s0 = 0; s0 < sources && s0 < TILE; s0 += TILE) { // defect: one tile only",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_kernel_gives_the_composed_mix",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-is-never-launched",
        symptom: "the layer's mix ran the compiled form although the kernel was on, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "(true, true) => mix_kernel::attn_res_mix,",
            replace: "(true, true) => fused::attn_res_mix, // defect: the kernel is never chosen",
        }],
        guards: &[mlx(
            "inkling2::tests::the_mix_kernel_gives_the_logits_the_composed_mix_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-kernel-runs-while-off",
        symptom: "the layer's mix launched the kernel although it was off, so the default path ran a different numeric regime than the flag said",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "(true, false) => fused::attn_res_mix,",
            replace: "(true, false) => mix_kernel::attn_res_mix, // defect: the kernel runs while off",
        }],
        guards: &[mlx(
            "inkling2::tests::the_mix_kernel_gives_the_logits_the_composed_mix_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-fold-skips-the-scaling",
        symptom: "the folded mix kernel read the raw partial sum as if it were at unit RMS, so the newest source was weighed and mixed at the layer's own magnitude instead of the normalised one",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "tail_scale = metal::precise::rsqrt(total / float(last_shape[1]) + 1e-6f);",
            replace: "tail_scale = 1.0f; // defect: the partial sum is not scaled to unit RMS",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_raw_mix_gives_the_composed_mix_of_the_scaled_sum",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-fold-emits-the-unscaled-sum",
        symptom: "the folded mix kernel handed back the partial sum it was given as the block a boundary layer adds, so every later mix of the pass read a block at the layer's magnitude and not at unit RMS",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "emitted[(size_t)row * H4 + h] = load4(tail, h) * tail_scale;",
            replace: "emitted[(size_t)row * H4 + h] = load4(tail, h); // defect: the emitted block is not scaled",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_raw_mix_gives_the_composed_mix_of_the_scaled_sum",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-fold-sums-the-squares-in-another-order",
        symptom: "the folded mix kernel added the sum of squares in another order than rms_norm, so its scale differed in the last bit and the fold, promised to be bit for bit the unfolded mix, moved logits (the greedy continuation parted at a near tie)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "const float total = simd_sum(lane < SIMDS ? squares[lane] : 0.0f);",
            replace: "float total = 0.0f; for (int g = 0; g < SIMDS; ++g) { total += squares[g]; } // defect: the simdgroups' totals are added one after the other",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_raw_mix_is_the_norm_and_the_kernel_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-fold-reads-the-blocks-of-the-first-row",
        symptom: "the folded mix kernel read every row's blocks from the first row's, so a verify pass mixed each token's depth with the first token's blocks",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "const device float4* base = (const device float4*)(blocks + (size_t)row * nb * H);",
            replace: "const device float4* base = (const device float4*)(blocks); // defect: no row offset",
        }],
        guards: &[mlx(
            "inkling2::mix_kernel::tests::the_raw_mix_gives_the_composed_mix_of_the_scaled_sum",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-fold-runs-while-off",
        symptom: "the layer's mix normalised the partial sum inside the kernel although the fold was off, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mix_kernel.rs",
            find: "kernel::get() && fold::get()",
            replace: "kernel::get() // defect: the fold flag is not read",
        }],
        guards: &[mlx(
            "inkling2::tests::the_folded_mix_gives_the_logits_the_unfolded_kernel_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-fold-is-never-chosen",
        symptom: "the layer's mix cast, normalised and stacked ahead of the kernel although the fold was on, so the flag saved nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if fuse.kernels && mix_kernel::folds() {",
            replace: "if false && fuse.kernels && mix_kernel::folds() { // defect: the fold is never chosen",
        }],
        guards: &[mlx(
            "inkling2::tests::the_folded_mix_gives_the_logits_the_unfolded_kernel_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mix-fold-takes-prefill-sized-passes",
        symptom: "a prefill chunk's mix took the folded kernel, which is only the decode-sized passes' (a threadgroup a row, hundreds of rows to a chunk)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if fuse.kernels && mix_kernel::folds() {",
            replace: "if mix_kernel::folds() { // defect: the fold is not limited to decode-sized passes",
        }],
        guards: &[mlx(
            "inkling2::tests::the_folded_mix_gives_the_logits_the_unfolded_kernel_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-blocks-keep-a-stale-stack",
        symptom: "the stack of the depth blocks was kept after a boundary layer added a block, so every later mix of the pass left that block out",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "self.stacked = None;",
            replace: "// defect: the stack is not dropped when a block is added",
        }],
        guards: &[
            mlx("inkling2::tests::a_block_added_after_a_stack_is_in_the_next_one"),
            mlx("inkling2::tests::the_folded_mix_gives_the_logits_the_unfolded_kernel_gives"),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-skips-the-weight-rounding",
        symptom: "the convolution kernel did not round the sum of the taps to the weight dtype before adding the row, so every convolved row differed from the reference's in the last bits of bfloat16 and the logits moved",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/conv_kernel.rs",
            find: "const float y = round_as(x, (round_as(w, acc) + current) * scale);",
            replace: "const float y = round_as(x, (acc + current) * scale); // defect: the sum is not rounded to the weight dtype",
        }],
        guards: &[mlx(
            "inkling2::conv_kernel::tests::the_kernel_is_the_composed_convolution_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-forgets-the-scale",
        symptom: "the convolution kernel did not scale the sum of the convolution and the row, so every sublayer's output joined the stream about two and a quarter times too large",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/conv_kernel.rs",
            find: "const float y = round_as(x, (round_as(w, acc) + current) * scale);",
            replace: "const float y = round_as(x, round_as(w, acc) + current); // defect: no scale",
        }],
        guards: &[mlx(
            "inkling2::conv_kernel::tests::the_kernel_is_the_composed_convolution_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-skips-the-row-rounding",
        symptom: "the convolution kernel kept its result in float32 where the reference rounds it to the row's dtype before the residual add, so the stream drifted from the reference's in the last bits of bfloat16",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/conv_kernel.rs",
            find: "const float y = round_as(x, (round_as(w, acc) + current) * scale);",
            replace: "const float y = (round_as(w, acc) + current) * scale; // defect: not rounded to the row dtype",
        }],
        guards: &[mlx(
            "inkling2::conv_kernel::tests::the_kernel_is_the_composed_convolution_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-mirrors-the-taps",
        symptom: "the convolution kernel applied the taps in mirrored order, so the newest row met the oldest tap",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/conv_kernel.rs",
            find: "const float term = float(w[c * TAPS + j]) * v;",
            replace: "const float term = float(w[c * TAPS + (TAPS - 1 - j)]) * v; // defect: the taps are mirrored",
        }],
        guards: &[mlx(
            "inkling2::conv_kernel::tests::the_kernel_is_the_composed_convolution_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-drops-the-state-from-the-window",
        symptom: "the convolution kernel wrote zeros in place of the state rows of the padded window, so the next token convolved with a state of zeros and every token after the first was wrong",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/conv_kernel.rs",
            find: "window[t * C + c] = state[t * C + c];",
            replace: "window[t * C + c] = 0.0f; // defect: the state rows are not copied",
        }],
        guards: &[mlx(
            "inkling2::conv_kernel::tests::the_kernel_is_the_composed_convolution_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-drops-the-stream",
        symptom: "the convolution kernel returned the convolution alone where the residual stream joins it, so the layer lost everything before it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/conv_kernel.rs",
            find: "result = float(h[i]) + y;",
            replace: "result = y; // defect: the stream is not added",
        }],
        guards: &[mlx(
            "inkling2::conv_kernel::tests::the_kernel_is_the_composed_convolution_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-residual-is-never-launched",
        symptom: "the layer's attention convolution ran the compiled form although the kernel was on, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "(true, true) => conv_kernel::conv_residual,",
            replace: "(true, true) => fused::conv_residual, // defect: the kernel is never chosen",
        }],
        guards: &[mlx(
            "inkling2::tests::the_conv_kernel_gives_the_logits_the_compiled_regions_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-next-is-never-launched",
        symptom: "the layer's MLP convolution ran the compiled form although the kernel was on, so half of the flag's saving was lost",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "(true, true) => conv_kernel::conv_next,",
            replace: "(true, true) => fused::conv_next, // defect: the kernel is never chosen",
        }],
        guards: &[mlx(
            "inkling2::tests::the_conv_kernel_gives_the_logits_the_compiled_regions_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-next-runs-while-off",
        symptom: "the layer's MLP convolution launched the kernel although it was off, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "(true, false) => fused::conv_next,",
            replace: "(true, false) => conv_kernel::conv_next, // defect: the kernel runs while off",
        }],
        guards: &[mlx(
            "inkling2::tests::the_conv_kernel_gives_the_logits_the_compiled_regions_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-conv-kernel-takes-prefill-sized-passes",
        symptom: "a prefill chunk's attention convolution took the kernel, which serves decode-sized passes only (a thread for each channel of each of hundreds of rows, and a window the compiled form never had to build)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "fuse.kernels && conv_kernel::enabled() && x.shape()[0] == 1,",
            replace: "fuse.compiled && conv_kernel::enabled() && x.shape()[0] == 1, // defect: not limited to decode-sized passes",
        }],
        guards: &[mlx(
            "inkling2::tests::a_full_prefill_chunk_takes_the_compiled_regions",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-adds-a-wrong-epsilon",
        symptom: "the projection kernel's clip added an epsilon a thousand times too large to a row's norm, so every clipped query, key and relative query was scaled a little too hard",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "const float denom = norm + 1e-6f;",
            replace: "const float denom = norm + 1e-3f; // defect: the epsilon is a thousand times too large",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-ignores-the-clip-threshold",
        symptom: "the projection kernel's clip divided one by the norm in place of the threshold, so a row was scaled to a unit norm and not to the layer's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "const float ratio = threshold / denom;",
            replace: "const float ratio = 1.0f / denom; // defect: the threshold is not used",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-never-caps-the-factor",
        symptom: "the projection kernel's clip did not cap its factor at one, so a row shorter than the threshold was scaled up to it instead of being left alone",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "return ratio < 1.0f ? ratio : 1.0f;",
            replace: "return ratio; // defect: the factor is not capped at one",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-sums-in-another-order",
        symptom: "the projection kernel gave each lane another set of the head row's values than MLX's row reduction does, so the sums of squares rounded differently and the layer's logits moved in the last bit",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "own[n_own++] = b * 128 + lane * 4 + i;",
            replace: "own[n_own++] = b * 128 + lane + 32 * i; // defect: the lanes take strided values",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-skips-the-k-convolution",
        symptom: "the projection kernel clipped the keys without convolving them, so every key lacked the short convolution of the last three tokens",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "#define X_K(E) conv_y(sk, C0, TOTAL, r, h * HD + (E), k_conv, k_state, DKV, TAPS, scale)",
            replace: "#define X_K(E) float(sk[r * TOTAL + C0 + h * HD + (E)]) // defect: no convolution",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-ignores-the-q-scale",
        symptom: "the projection kernel clipped the queries without the layer's learned scale, so every query was too long or too short per channel",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "#define X_Q(E) (float(sq[r * TOTAL + h * HD + (E)]) * float(q_scale[h * HD + (E)]))",
            replace: "#define X_Q(E) float(sq[r * TOTAL + h * HD + (E)]) // defect: the scale is not applied",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-clips-the-relative-query-by-the-wrong-threshold",
        symptom: "the projection kernel clipped the relative query to the queries' threshold, so its scores were far too large",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "const float factor = clip_factor(total, rel_clip);",
            replace: "const float factor = clip_factor(total, qk_clip); // defect: the wrong threshold",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-adds-a-wrong-epsilon-to-the-value-norm",
        symptom: "the projection kernel's value norm added an epsilon a thousand times too large, so every value was a little too short",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "acc / float(q_scale_shape[1]) + 1e-6f",
            replace: "acc / float(q_scale_shape[1]) + 1e-3f /* defect: the epsilon is a thousand times too large */",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-drops-the-current-key-from-the-window",
        symptom: "the projection kernel wrote zeros in place of the current key row in the padded window, so the next token convolved with a key of zero",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "k_window[(TAPS - 1 + r) * DKV + ch] = float(sk[r * TOTAL + C0 + ch]);",
            replace: "k_window[(TAPS - 1 + r) * DKV + ch] = 0.0f; // defect: the row is not kept",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-drops-the-value-state-from-the-window",
        symptom: "the projection kernel wrote zeros in place of the value state rows of the padded window, so after the first token every value was convolved with a state of zeros",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "v_window[tt * DKV + ch] = v_state[tt * DKV + ch];",
            replace: "v_window[tt * DKV + ch] = 0.0f; // defect: the state rows are not copied",
        }],
        guards: &[mlx(
            "inkling2::project_kernel::tests::the_kernel_is_the_composed_projection_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-runs-while-off",
        symptom: "a local layer's projection launched the kernel although it was off, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/project_kernel.rs",
            find: "kernel::get()",
            replace: "true // defect: the flag is not read",
        }],
        guards: &[mlx(
            "inkling2::tests::the_project_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-is-never-launched",
        symptom: "a local layer's projection ran the compiled region although the kernel was on, so the flag saved nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "&& project_kernel::enabled()",
            replace: "&& project_kernel::enabled() && false // defect: the kernel is never chosen",
        }],
        guards: &[mlx(
            "inkling2::tests::the_project_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-takes-prefill-sized-passes",
        symptom: "a prefill chunk's projection took the kernel, which serves decode-sized passes only (a simdgroup for each head row of each of hundreds of rows)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if fuse.kernels\n                            && tau.is_none()",
            replace: "if true /* defect: not limited to decode-sized passes */\n                            && tau.is_none()",
        }],
        guards: &[mlx(
            "inkling2::tests::the_project_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-project-kernel-cuts-k-and-v-from-the-q-projection",
        symptom: "a looped pass's projection read k and v from the queries' third of the stacked projection, so the keys and values were the queries' input's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "(q, k, v, r, gate, sink, Some([pq, pk, pv]))",
            replace: "(q, k, v, r, gate, sink, Some([pq.clone(), pq.clone(), pq])) // defect: one source for all three",
        }],
        guards: &[mlx(
            "inkling2::tests::the_project_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-adds-a-wrong-epsilon-to-the-norm",
        symptom: "the loop message norm kernel added 1e-5 to the mean of squares instead of 1e-6, so every controller input was scaled a little differently from rms_norm's and the gates it produced drifted",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "total / float(m_shape[2]) + 1e-6f",
            replace: "total / float(m_shape[2]) + 1e-5f",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-sums-the-norm-in-another-order",
        symptom: "the loop message norm kernel joined the simdgroups' sums one after another instead of with simd_sum, a different float32 sum from rms_norm's, so the normalised rows differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "const float total = simd_sum(lane < SIMDS ? squares[lane] : 0.0f);",
            replace: "float total = 0.0f; for (int g = 0; g < SIMDS; ++g) { total += squares[g]; } // defect: another order",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-skips-the-norm-rounding",
        symptom: "the loop message norm kernel did not round the normalised rows through bfloat16, so the first matmul saw float32 values where the reference sees bfloat16 ones",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "if (ROUND_BF16) {",
            replace: "if (false) { // defect: never rounded",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-reads-the-wrong-message",
        symptom: "the loop message norm kernel read message n of the bank mix instead of message first + n, so the MLP's controller was fed the first message (the query's) and not the fourth",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "(m + ((size_t)row * QM + FIRST + n) * H)",
            replace: "(m + ((size_t)row * QM + n) * H)",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-reads-the-wrong-query-of-x",
        symptom: "the loop message norm kernel read query 0 of the attention-input mix for every controlled input, so the key's and value's controllers were fed the query's input",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "(mixed + ((size_t)row * QX + (QX == 1 ? 0 : n)) * H)",
            replace: "(mixed + ((size_t)row * QX) * H)",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-drops-the-second-half-of-the-sum",
        symptom: "the loop message sum kernel added only the first half of the low-rank product, so the message's contribution to the gates was lost",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "acc += low[at + (size_t)ROWS * R];",
            replace: "acc += 0.0f; // defect: one half only",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-skips-the-sum-rounding",
        symptom: "the loop message sum kernel did not round the summed low-rank product through bfloat16, so the second matmul saw float32 values where the reference sees bfloat16 ones",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "out[i] = ROUND_BF16 ? through_bf16(acc) : acc;",
            replace: "out[i] = acc; // defect: never rounded",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-reads-the-gain-as-the-forget-gate",
        symptom: "the loop message tail kernel took the forget gate from the gain half of the product, so the inputs were kept by the gain's factor",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "gates[(size_t)nr * 2 * H + H + h]",
            replace: "gates[(size_t)nr * 2 * H + h]",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-uses-a-fast-tanh",
        symptom: "the loop message tail kernel used the fast tanh, which is not the precise tanh MLX's elementwise op computes, so the gain differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "metal::precise::tanh(gain_raw)",
            replace: "metal::fast::tanh(gain_raw)",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-forgets-the-keep-factor",
        symptom: "the loop message tail kernel kept the input by the forget gate itself and not by one minus it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "\n    const float keep = 1.0f - forget;",
            replace: "\n    const float keep = forget; // defect: not one minus the forget gate",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-mixes-the-wrong-message-into-the-tail",
        symptom: "the loop message tail kernel added the gain times message n instead of message first + n, so the MLP's input was pulled toward the query's message",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "\n    const float message = m[((size_t)row * QM + FIRST + n) * H + h];",
            replace: "\n    const float message = m[((size_t)row * QM + n) * H + h];",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-contracts-the-tail",
        symptom: "the loop message tail kernel added the pulled term with a fused multiply-add, one rounding where MLX's two elementwise ops round twice, so the mixed input differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "out[i] = kept + pulled;",
            replace: "out[i] = fma(gain, message, kept); // defect: contracted",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_kernels_are_the_composed_mix_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-runs-while-off",
        symptom: "the loop message mix ran as kernels with the flag off, so the flag could not be used to compare against the composed ops",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "    kernel::get()",
            replace: "    true // defect: the flag is not read",
        }],
        guards: &[mlx(
            "inkling2::tests::the_loop_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-is-never-chosen",
        symptom: "the loop message mix ran the compiled region although the kernels were on, so the flag saved nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "geometry(mixed, m, controlled, first, down, gain_forget).is_ok()",
            replace: "false && geometry(mixed, m, controlled, first, down, gain_forget).is_ok() // defect: never served",
        }],
        guards: &[mlx(
            "inkling2::tests::the_loop_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-takes-prefill-sized-attention-passes",
        symptom: "a prefill chunk's attention controllers took the kernels, which serve decode-sized passes only (the matmuls run row by row up to sixteen rows)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "                    if fuse.kernels\n                        && loop_kernel::enabled()",
            replace: "                    if true /* defect: not limited to decode-sized passes */\n                        && loop_kernel::enabled()",
        }],
        guards: &[mlx(
            "inkling2::tests::the_loop_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-takes-prefill-sized-mlp-passes",
        symptom: "a prefill chunk's MLP controller took the kernels, which serve decode-sized passes only",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "let mixed = if fuse.kernels\n                && loop_kernel::enabled()",
            replace: "let mixed = if true /* defect: not limited to decode-sized passes */\n                && loop_kernel::enabled()",
        }],
        guards: &[mlx(
            "inkling2::tests::the_loop_kernel_gives_the_logits_the_compiled_region_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-adds-the-lanes-in-another-order",
        symptom: "the loop message down kernel joined the eight lanes' partial sums in another order than MLX's gemv_t does (the first shuffle by 4 lanes and not 16), so the first matmul's product differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "acc.x += simd_shuffle_down(acc.x, 16);",
            replace: "acc.x += simd_shuffle_down(acc.x, 4); // defect: the lanes joined in another order",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_is_the_matmul_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-skips-the-leftover-rows",
        symptom: "the loop message down kernel never added the rows past the last whole block of 32, so a width that is not a multiple of 32 lost its last rows from the product",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "if (row0 + t < K) {",
            replace: "if (false) { // defect: the leftover rows are never added",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_is_the_matmul_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-reads-the-wrong-matrix",
        symptom: "the loop message down kernel multiplied every controlled input's row by the first controller's matrix, so the key's and value's gates came from the query's low-rank projection",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "const device float* mat = down + (size_t)(vec / ROWS) * K * R;",
            replace: "const device float* mat = down; // defect: matrix 0 for every input",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_is_the_matmul_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-forgets-the-blocks-after-the-batches",
        symptom: "the loop message down kernel added whole batches of blocks and stopped, so a width whose block count is not a multiple of the batch lost its last blocks",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "const float4 c = *(const device float4*)(v + row0);",
            replace: "const float4 c = float4(0.0f); // defect: the blocks after the batches are not read",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_is_the_matmul_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-unfuses-the-multiply-add",
        symptom: "the loop message down kernel rounded the product before adding it, where MLX's gemv_t adds it with one rounding, so the first matmul's product differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "acc.x += vc * w.x;",
            replace: "{ const float p = vc * w.x; acc.x += p; } // defect: the product rounded first",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_is_the_matmul_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-runs-while-off",
        symptom: "the loop controllers' first matmul ran as the down kernel with its flag off, so the flag could not be used to compare against MLX's matmul",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "if gemv::get() && down_serves(hidden, rank, rows) {",
            replace: "if down_serves(hidden, rank, rows) { // defect: the flag is not read",
        }],
        guards: &[mlx(
            "inkling2::tests::the_down_kernel_gives_the_logits_the_matmul_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-is-never-chosen",
        symptom: "the loop controllers' first matmul ran as MLX's matmul although the down kernel was on, so the flag saved nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "    rank >= 4\n        && rank % 4 == 0",
            replace: "    false /* defect: never served */\n        && rank >= 4\n        && rank % 4 == 0",
        }],
        guards: &[mlx(
            "inkling2::tests::the_down_kernel_gives_the_logits_the_matmul_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-takes-a-wider-pass-than-a-decode",
        symptom: "the down kernel took a pass of more rows than MLX runs one product a row for, where the matmul is a GEMM that adds in another order",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "        && hidden < 8192\n        && rows <= BY_ROW_MAX as i32",
            replace: "        && hidden < 8192\n        && rows <= 1000 /* defect: not limited to decode-sized passes */",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_leaves_the_other_shapes_to_the_matmul",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-takes-a-rank-that-is-not-whole-columns",
        symptom: "the down kernel took a rank that is not a multiple of four, which MLX's gemv_t shifts its last tile inwards for and the kernel reads past the matrix",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "        && rank % 4 == 0\n        && rank < 512",
            replace: "        && rank < 512 /* defect: any rank */",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_leaves_the_other_shapes_to_the_matmul",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-takes-the-wide-input-gemv",
        symptom: "the down kernel took an input of 8192 or more values, where MLX's gemv_t uses another lane layout (4 x 8) and adds in another order",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "        && hidden < 8192\n",
            replace: "        && true /* defect: any width */\n",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_leaves_the_other_shapes_to_the_matmul",
        )],
        ..PLAIN
    },
    Defect {
        name: "native-qmv-bf16-quad-sums-in-bf16",
        symptom: "the bf16 activation helper of the routed-expert matvec kernels added each group of four activations with a bf16 rounding after every add, where MLX's `load_vector` has summed them in f32 since v0.32.5 (#4516), so the correction term, and with it the expert's output, differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_qmv.rs",
            find: "        sum += a + b + c + d;",
            replace: "        sum += RB(RB(RB(a + b) + c) + d); // defect: each add rounded to bf16",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::the_expert_kernels_equal_the_composed_experts_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "moe-decode-shared-gate-runs-as-qmv",
        symptom: "the shared expert's gate was read four values a lane in blocks of 128, the order MLX ran a one-row matvec in before v0.32.5, where it now runs `qmv_fast` (eight a lane, blocks of 256) for a width that `qmv_fast` takes, so the gate's logit differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_moe_decode.rs",
            find: "        constexpr int BLOCKS = H / 256;\n        const device uint8_t* wr = (const device uint8_t*)sw;\n        for (int blk = 0; blk < BLOCKS; ++blk) {\n            float x_thread[8];\n            const float sum = load_vector8<8>(x + blk * 256 + lane * 8, x_thread);\n            const int scale_at = blk * 4 + lane / 8;\n            const float s = ss[scale_at];\n            const float b = sb[scale_at];\n            result += qdot8<8>(wr + blk * 256 + lane * 8, x_thread, s, b, sum);",
            replace: "        constexpr int BLOCKS = H / 128; // defect: qmv, not qmv_fast\n        const device uint8_t* wr = (const device uint8_t*)sw;\n        for (int blk = 0; blk < BLOCKS; ++blk) {\n            float x_thread[4];\n            const float sum = load_vector8<4>(x + blk * 128 + lane * 4, x_thread);\n            const int scale_at = blk * 2 + lane / 16;\n            const float s = ss[scale_at];\n            const float b = sb[scale_at];\n            result += qdot8<4>(wr + blk * 128 + lane * 4, x_thread, s, b, sum);",
        }],
        guards: &[mlx(
            "native_moe_decode::tests::the_router_and_block_equal_the_composed_ones_bit_for_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "native-qmv-serves-the-rows-mlx-runs-as-qmv-mma",
        symptom: "the quantized matvec kernels took three to sixteen rows of a large layer, which MLX runs as the matrix-fragment `qmv_mma` kernel (v0.32.5), whose sums are in another order than any matvec's, so a pass of a few rows differed from MLX's own op in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_qmv.rs",
            find: "            || self.runs_qmv_mma(vectors, inputs, outputs)\n",
            replace: "            || (false && self.runs_qmv_mma(vectors, inputs, outputs)) // defect: qmv_mma rows are served\n",
        }],
        guards: &[mlx("native_qmv::tests::the_gpu_rule_is_mlx_dispatch")],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-down-never-splits-the-rows",
        symptom: "the loop message down kernel added the rows of a narrow product in one simdgroup, where MLX's gemv_t (v0.32.5) splits them four ways from 256 inputs when the product would launch fewer than 128 simdgroups, so the first matmul's product differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "    if inputs >= 256 && outputs < 1024 && simdgroups < 128 {",
            replace: "    if false && inputs >= 256 && outputs < 1024 && simdgroups < 128 { // defect: the rows are never split",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_down_kernel_is_the_matmul_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-takes-a-product-mlx-splits-four-ways",
        symptom: "the loop message gate kernel took a rank of 256 or more for a narrow hidden width, where MLX's gemv_t splits the rows four ways (v0.32.5) and adds in an order the kernel does not, so the gain differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "    if rank >= 256 && hidden < 512 {\n        return false;\n    }\n",
            replace: "    if false && rank >= 256 && hidden < 512 { // defect: the split product is served\n        return false;\n    }\n",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_leaves_the_other_shapes_to_the_three_launches",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-adds-the-lanes-in-another-order",
        symptom: "the loop message gate kernel joined the eight lanes' partial sums of the gain column in another order than MLX's gemv_t does (the first shuffle by 4 lanes and not 16), so the gain differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "gain_acc.x += simd_shuffle_down(gain_acc.x, 16);",
            replace: "gain_acc.x += simd_shuffle_down(gain_acc.x, 4); // defect: the lanes joined in another order",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-reads-the-forget-column-as-the-gain",
        symptom: "the loop message gate kernel multiplied the forget column's weights with the gain column's, so the forget gate was the gain gate",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "wf[u][t] = *(const device float4*)(at + H);",
            replace: "wf[u][t] = *(const device float4*)(at); // defect: the gain weights twice",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-skips-the-coefficient-rounding",
        symptom: "the loop message gate kernel did not round the sum of the low-rank halves through bfloat16, so the second matmul saw float32 values where the reference sees bfloat16 ones",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "return round ? through_bf16(acc) : acc;",
            replace: "return acc; // defect: never rounded",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-adds-only-the-first-half",
        symptom: "the loop message gate kernel summed the first half of the low-rank product with itself, so the message's half never reached the gates",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "    acc += b;\n    return round",
            replace: "    acc += a; // defect: the first half twice\n    return round",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-skips-the-leftover-rows",
        symptom: "the loop message gate kernel never added the rows of the rank past its last whole block of 32, so a rank that is not a multiple of 32 lost its last rows from the gates",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "if (row0 + t < R) {",
            replace: "if (false) { // defect: the leftover rows are never added",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-forgets-the-blocks-after-the-batches",
        symptom: "the loop message gate kernel added whole batches of blocks and stopped, so a rank whose block count is not a multiple of the batch lost its last blocks",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "const float4 c = coefficients(half0 + row0, half1 + row0, ROUND_BF16 != 0);",
            replace: "const float4 c = float4(0.0f); // defect: the blocks after the batches are not read",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-uses-a-fast-tanh",
        symptom: "the loop message gate kernel used the fast tanh, which is not the precise tanh MLX's elementwise op computes, so the gain differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "metal::precise::tanh(gain_acc[j])",
            replace: "metal::fast::tanh(gain_acc[j])",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-contracts-the-tail",
        symptom: "the loop message gate kernel added the pulled term with a fused multiply-add, one rounding where MLX's two elementwise ops round twice, so the mixed input differed in the last bits",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "out[(size_t)nr * H + h] = kept + pulled;",
            replace: "out[(size_t)nr * H + h] = fma(gain, message, kept); // defect: contracted",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-runs-while-off",
        symptom: "the loop message mix ran its gates as the gate kernel with its flag off, so the flag could not be used to compare against the three launches",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "if gate::get() && gate_serves(hidden, rank, rows) {",
            replace: "if gate_serves(hidden, rank, rows) { // defect: the flag is not read",
        }],
        guards: &[mlx(
            "inkling2::tests::the_gate_kernel_gives_the_logits_the_three_launches_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-is-never-chosen",
        symptom: "the loop message mix ran the three launches although the gate kernel was on, so the flag saved nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "hidden % 4 == 0 && rows <= BY_ROW_MAX as i32",
            replace: "false && hidden % 4 == 0 && rows <= BY_ROW_MAX as i32 // defect: never served",
        }],
        guards: &[mlx(
            "inkling2::tests::the_gate_kernel_gives_the_logits_the_three_launches_give",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-takes-a-wider-pass-than-a-decode",
        symptom: "the gate kernel took a pass of more rows than MLX runs one product a row for, where the matmul is a GEMM that adds in another order",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "hidden % 4 == 0 && rows <= BY_ROW_MAX as i32",
            replace: "hidden % 4 == 0 && rows <= 1000 // defect: not limited to decode-sized passes",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_leaves_the_other_shapes_to_the_three_launches",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-takes-a-rank-that-is-not-whole-columns",
        symptom: "the gate kernel took a rank that is not a multiple of four, whose rows it reads as float4 and misaligned",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "rank >= 4 && rank % 4 == 0 && rank < 512 && hidden % 4 == 0 && rows <= BY_ROW_MAX as i32",
            replace: "rank >= 4 && rank < 512 && hidden % 4 == 0 && rows <= BY_ROW_MAX as i32 // defect: any rank",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_leaves_the_other_shapes_to_the_three_launches",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-early-eval-runs-while-off",
        symptom: "a decode pass was handed to the GPU in slices with the early-start flag off, so the flag could not be used to compare against a whole pass",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/early_eval.rs",
            find: "early::get() && rows <= DECODE_ROWS",
            replace: "rows <= DECODE_ROWS /* defect: the flag is not read */",
        }],
        guards: &[mlx(
            "inkling2::tests::starting_a_pass_early_gives_the_logits_a_whole_pass_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-early-eval-is-never-due",
        symptom: "no slice of a decode pass was ever handed to the GPU early although the flag was on, so the flag saved nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/early_eval.rs",
            find: "built >= FIRST && (built - FIRST).is_multiple_of(EVERY)",
            replace: "false && built >= FIRST && (built - FIRST).is_multiple_of(EVERY) /* defect: never due */",
        }],
        guards: &[mlx(
            "inkling2::tests::starting_a_pass_early_gives_the_logits_a_whole_pass_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-early-eval-takes-prefill-sized-passes",
        symptom: "a prefill chunk was handed to the GPU in slices too, which only decode-sized passes are (a long pass is GPU bound and builds in a blink)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/early_eval.rs",
            find: "rows <= DECODE_ROWS && built >= FIRST",
            replace: "true /* defect: not limited to decode-sized passes */ && built >= FIRST",
        }],
        guards: &[mlx(
            "inkling2::early_eval::tests::a_pass_is_handed_over_after_the_second_visit_and_every_fourth",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-early-eval-is-never-called-from-the-pass",
        symptom: "the layer visit loop never handed its slices to the GPU, so the pass was built whole and then evaluated as before",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if early_eval::due(visit + 1, ids.len()) && !profile::active() {",
            replace: "if false && early_eval::due(visit + 1, ids.len()) && !profile::active() { // defect: never called",
        }],
        guards: &[mlx(
            "inkling2::tests::starting_a_pass_early_gives_the_logits_a_whole_pass_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-forgets-the-keep-factor",
        symptom: "the loop message gate kernel kept the input by the forget gate itself and not by one minus it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "\n            const float keep = 1.0f - forget;",
            replace: "\n            const float keep = forget; // defect: not one minus the forget gate",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-loop-kernel-gate-mixes-the-wrong-message-into-the-tail",
        symptom: "the loop message gate kernel added the gain times message n instead of message first + n, so the MLP's input was pulled toward the query's message",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/loop_kernel.rs",
            find: "\n            const float message = m[((size_t)row * QM + FIRST + n) * H + h];",
            replace: "\n            const float message = m[((size_t)row * QM + n) * H + h];",
        }],
        guards: &[mlx(
            "inkling2::loop_kernel::tests::the_gate_kernel_is_the_three_launches_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-early-eval-counts-the-visits-from-zero",
        symptom: "the layer visit loop asked the schedule about the index of the visit it had just built and not about how many it had built, so every slice went to the GPU one visit late",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "early_eval::due(visit + 1, ids.len())",
            replace: "early_eval::due(visit, ids.len())",
        }],
        guards: &[mlx(
            "inkling2::tests::starting_a_pass_early_gives_the_logits_a_whole_pass_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-lets-the-leader-leave",
        symptom: "the grouped expert kernel let the pair that holds an expert first leave and the later pairs do its work, so an expert only one pair routes to was never computed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "if ((mask & ((1UL << pair) - 1UL)) != 0UL) {",
            replace: "if ((mask & ((1UL << pair) - 1UL)) == 0UL) { // defect: the leader leaves, the followers work",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-adds-only-the-first-pair",
        symptom: "the grouped expert kernel collected only the first pair that routes to an expert, so the other rows of a verify block that share it got no output from that expert",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "        if (mask != 0UL) {\n            member[m] = (int)ctz(mask);",
            replace: "        if (mask != 0UL && m == 0) { // defect: one pair of an expert\n            member[m] = (int)ctz(mask);",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-skips-a-pair-for-the-extra-simdgroups",
        symptom: "the grouped expert kernel skipped one pair too many before the pairs of a later simdgroup, so an expert that more rows share than one simdgroup adds lost a row's output",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "for (int skip = 0; skip < grp * MT; skip++) {",
            replace: "for (int skip = 0; skip < grp * MT + (grp > 0 ? 1 : 0); skip++) { // defect: one pair too many skipped",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-reads-a-row-for-every-pair",
        symptom: "the grouped expert kernel read the input row of pair number `p` where the first projection shares one row between a token's experts, so every expert past the first read another token's row (or past the array)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "xoff[m] = (member[m] / XDIV) * K_IN;",
            replace: "xoff[m] = member[m] * K_IN; // defect: a row for every pair",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-adds-the-products-in-another-order",
        symptom: "the grouped expert kernel added the four products of a step from the last to the first, where MLX's qdot adds them from the first, so a sum differed in its last bit and a bfloat16 output now and then",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "        accum += (x_thread[4 * i] * w[4 * i] +\n                  x_thread[4 * i + 1] * w[4 * i + 1] +\n                  x_thread[4 * i + 2] * w[4 * i + 2] +\n                  x_thread[4 * i + 3] * w[4 * i + 3]);",
            replace: "        accum += (x_thread[4 * i + 3] * w[4 * i + 3] +\n                  x_thread[4 * i + 2] * w[4 * i + 2] +\n                  x_thread[4 * i + 1] * w[4 * i + 1] +\n                  x_thread[4 * i] * w[4 * i]); // defect: the products added from the last",
        }],
        guards: &[mlx_release(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit_at_the_real_sizes",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-fuses-the-scale-into-the-sum",
        symptom: "the grouped expert kernel multiplied the block's scale and added it in one statement, which the compiler fuses into one rounding, where MLX's qdot returns the product and the caller adds it: one logit in a million moved, and then every logit of the verify pass",
        revert: &[
            Mutation {
                path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
                find: "    return scale * accum;",
                replace: "    return accum;",
            },
            Mutation {
                path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
                find: "result[m][r] += qdot8(xt, d[r], s[r]);",
                replace: "result[m][r] += s[r] * qdot8(xt, d[r], s[r]);",
            },
        ],
        guards: &[mlx_release(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit_at_the_real_sizes",
        )],
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-drops-the-block-scale",
        symptom: "the grouped expert kernel never applied the E4M3 scale of a block of 16 weights, so every expert output was off by the scale",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "    return scale * accum;",
            replace: "    return accum; // defect: the block scale is not applied",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-stops-before-the-last-block",
        symptom: "the grouped expert kernel stopped one block of 256 inputs early, so the last inputs of every product were missing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "for (int k = 0; k < K_IN; k += 256) {",
            replace: "for (int k = 0; k + 256 < K_IN; k += 256) { // defect: the last block is not added",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-advances-the-scales-half-a-block",
        symptom: "the grouped expert kernel moved its scale pointer half as far as its weight pointer from one block to the next, so every block past the first read the scale of another group of weights",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "        sb += 16;",
            replace: "        sb += 8; // defect: the scales advance half a block",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-reads-expert-zero",
        symptom: "the grouped expert kernel read the weights of expert 0 whatever the router chose",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "(const device uint8_t*)w + ((size_t)expert * OUT + out_row) * IN_W + lane * 4;",
            replace: "(const device uint8_t*)w + ((size_t)0 * OUT + out_row) * IN_W + lane * 4; // defect: expert 0",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-writes-every-pair-to-the-leaders-row",
        symptom: "the grouped expert kernel wrote every pair of an expert to the output row of the pair that led it, so the other pairs' rows were never written",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "y[(size_t)member[m] * OUT + out_row + r]",
            replace: "y[(size_t)pair * OUT + out_row + r]",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-gives-both-simdgroups-the-same-rows",
        symptom: "the grouped expert kernel gave both simdgroups of a threadgroup the first four output rows of the tile, so the other four rows were never computed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "const int out_row = tile * 8 + sg * 4;",
            replace: "const int out_row = tile * 8; // defect: the first four rows twice",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-reads-the-weight-sign-as-positive",
        symptom: "the grouped expert kernel decoded an FP4 weight without its sign bit, so every negative weight counted as its mirror",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "return float((bits & 8) ? -converted : converted);",
            replace: "return float(converted); // defect: the sign bit is not read",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-reads-the-scale-sign-as-positive",
        symptom: "the grouped expert kernel decoded an E4M3 block scale without its sign bit",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "ushort sign_bit = ushort((bits >> 7) & 1) << 15;",
            replace: "ushort sign_bit = 0; // defect: the scale's sign is not read",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_is_the_gather_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-runs-while-off",
        symptom: "the experts of a verify block ran as the grouped kernel with its flag off, so the flag could not be used to compare against MLX's gather",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "if !group::get() || group_size != GROUP_SIZE || bits != 4 {",
            replace: "if group_size != GROUP_SIZE || bits != 4 { // defect: the flag is not read",
        }],
        guards: &[
            mlx("inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx"),
            mlx(
                "inkling2::model::expert_dispatch_tests::a_verify_blocks_experts_run_as_the_group_kernel_and_give_the_gathers_bits",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-one-row",
        symptom: "the grouped expert kernel took a single row, which has nothing to share and where MLX's gather is as fast",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "(2..=MAX_ROWS).contains(&rows)",
            replace: "(1..=MAX_ROWS).contains(&rows)",
        }],
        guards: &[
            mlx("inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx"),
            mlx(
                "inkling2::model::expert_dispatch_tests::a_verify_blocks_experts_run_as_the_group_kernel_and_give_the_gathers_bits",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-seventy-pairs",
        symptom: "the grouped expert kernel took more pairs than its vote holds, 64 or more, which the model sorts and MLX runs a pair at a time",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "&& rows * top_k <= 64",
            replace: "&& true /* defect: any number of pairs */",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-more-than-eight-rows",
        symptom: "the grouped expert kernel took blocks of more than the eight rows (a draft block's most) it was checked for",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "const MAX_ROWS: i32 = 8;",
            replace: "const MAX_ROWS: i32 = 15;",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-the-fast-kernels-shapes",
        symptom: "the grouped expert kernel took inputs of a multiple of 512, where MLX runs its fast gather with another lane layout and so another order of the sums",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "&& inputs % FAST_INPUTS != 0",
            replace: "&& true /* defect: any width */",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-inputs-that-are-not-whole-groups",
        symptom: "the grouped expert kernel took a width that is not a whole number of quantization groups, whose last scale it reads past the array",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "&& inputs % GROUP_SIZE == 0",
            replace: "&& true /* defect: any width */",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-sorts-a-block-it-groups",
        symptom: "the experts sorted the (token, expert) pairs of an eight-row block before the grouped kernel, whose pairs are in row order, so the sort, the unsort and MLX's per-pair sorted gather were paid for nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "!(w13.groups(xe.shape(), xe.dtype(), inds) && w2.groups(&act, xe.dtype(), inds))",
            replace: "true /* defect: every block of 64 pairs or more is sorted */",
        }],
        guards: &[mlx(
            "inkling2::model::expert_dispatch_tests::a_block_the_group_kernel_takes_is_not_sorted",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-asks-only-the-first-projection-before-sorting",
        symptom: "the experts skipped the sort of an eight-row block when only the first projection could be grouped, so the second ran MLX's gather on pairs that were never sorted for it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "!(w13.groups(xe.shape(), xe.dtype(), inds) && w2.groups(&act, xe.dtype(), inds))",
            replace: "!w13.groups(xe.shape(), xe.dtype(), inds) /* defect: the second projection is not asked */",
        }],
        guards: &[mlx(
            "inkling2::model::expert_dispatch_tests::a_block_the_group_kernel_takes_is_not_sorted",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-sorts-under-64-pairs",
        symptom: "the experts sorted a block of fewer than 64 pairs when the grouped kernel was off, where the reference does not sort until there are 64, so a seven-row block ran MLX's sorted gather",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "    if inds.size() < 64 {\n        return false;\n    }",
            replace: "    if false /* defect: no threshold */ {\n        return false;\n    }",
        }],
        guards: &[mlx(
            "inkling2::model::expert_dispatch_tests::a_block_the_group_kernel_takes_is_not_sorted",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-another-group-size",
        symptom: "the grouped expert kernel took weights quantized in groups of other than 16 (MXFP4 or affine), whose scales it reads as E4M3",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "|| group_size != GROUP_SIZE",
            replace: "|| false /* defect: any group size */",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-another-bit-width",
        symptom: "the grouped expert kernel took weights of other than 4 bits, which it reads as nibbles",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "|| bits != 4 {",
            replace: "|| false /* defect: any bit width */ {",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-float-rows",
        symptom: "the grouped expert kernel took rows that are not bfloat16, which it reads as bfloat16",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "&& x_dtype == Dtype::Bfloat16",
            replace: "&& true /* defect: any dtype */",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-signed-indices",
        symptom: "the grouped expert kernel took indices that are not uint32, which it reads as uint32",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/expert_kernel.rs",
            find: "&& idx.dtype() == Dtype::Uint32",
            replace: "&& true /* defect: any dtype */",
        }],
        guards: &[mlx(
            "inkling2::expert_kernel::tests::the_group_kernel_leaves_the_other_gathers_to_mlx",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-is-never-chosen-by-the-experts",
        symptom: "the experts of a verify block ran as MLX's gather although the grouped kernel was on, so the flag saved nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if !sorted && self.groups(x.shape(), x.dtype(), idx) {",
            replace: "if false /* defect: the experts never take the kernel */ && !sorted && self.groups(x.shape(), x.dtype(), idx) {",
        }],
        guards: &[mlx(
            "inkling2::model::expert_dispatch_tests::a_verify_blocks_experts_run_as_the_group_kernel_and_give_the_gathers_bits",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-expert-group-takes-a-pass-called-sorted",
        symptom: "the experts took the grouped kernel for a call that says its indices are sorted, where MLX runs its sorted kernels, whose sums differ",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if !sorted && self.groups(x.shape(), x.dtype(), idx) {",
            replace: "if self.groups(x.shape(), x.dtype(), idx) { // defect: the sorted flag is not read",
        }],
        guards: &[mlx(
            "inkling2::model::expert_dispatch_tests::a_verify_blocks_experts_run_as_the_group_kernel_and_give_the_gathers_bits",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-scores-negative-logits-as-positive",
        symptom: "the router kernel scored a negative logit as its mirror image, so an expert the router disliked scored above one half and was picked ahead of the ones it liked",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/route_kernel.rs",
            find: "const float s = x < 0.0f ? 1.0f - y : y;",
            replace: "const float s = y; // defect: a negative logit is scored as its mirror",
        }],
        guards: &[mlx(
            "inkling2::route_kernel::tests::the_kernel_picks_the_composed_experts",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-ignores-the-bias",
        symptom: "the router kernel ranked the experts by their scores alone, so the load-balancing bias never steered a token toward an expert it would otherwise skip",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/route_kernel.rs",
            find: "const float biased = s + bias[e];",
            replace: "const float biased = s; // defect: the router bias is not added to the key",
        }],
        guards: &[mlx(
            "inkling2::route_kernel::tests::the_kernel_picks_the_composed_experts",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-picks-the-worst-experts",
        symptom: "the router kernel ranked the lowest keys first, so every token was sent to the eight experts the router liked least",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/route_kernel.rs",
            find: "rank += (other > mine || (other == mine && j < e)) ? 1 : 0;",
            replace: "rank += (other < mine || (other == mine && j < e)) ? 1 : 0; // defect: the lowest keys rank first",
        }],
        guards: &[mlx(
            "inkling2::route_kernel::tests::the_kernel_picks_the_composed_experts",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-breaks-ties-toward-the-higher-expert",
        symptom: "the router kernel resolved equal keys toward the higher expert index, so a router that cannot tell experts apart always picked the last ones and the choice differed from the plain form's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/route_kernel.rs",
            find: "rank += (other > mine || (other == mine && j < e)) ? 1 : 0;",
            replace: "rank += (other > mine || (other == mine && j > e)) ? 1 : 0; // defect: ties go to the higher index",
        }],
        guards: &[mlx(
            "inkling2::route_kernel::tests::ties_and_nans_still_give_distinct_valid_experts",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-forgets-the-route-scale",
        symptom: "the router kernel left the picked weights summing to one instead of the route scale, so every expert layer's output was too small by that factor",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/route_kernel.rs",
            find: "picked[tid] / total * route_scale;",
            replace: "picked[tid] / total; // defect: the weights are not scaled by the route scale",
        }],
        guards: &[mlx(
            "inkling2::route_kernel::tests::the_kernel_picks_the_composed_experts",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-ranks-a-nan-key-first",
        symptom: "the router kernel ranked a NaN key above every real one, so a single NaN logit sent the token to its expert and dropped a real one",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/route_kernel.rs",
            find: "key[e] = isnan(biased) ? -INFINITY : biased;",
            replace: "key[e] = isnan(biased) ? INFINITY : biased; // defect: a NaN key outranks every real one",
        }],
        guards: &[mlx(
            "inkling2::route_kernel::tests::ties_and_nans_still_give_distinct_valid_experts",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-is-never-launched",
        symptom: "the layer picked its experts with the composed ops although the router kernel was on, so the flag changed nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if fused::serves(rows) && route_kernel::enabled() {",
            replace: "if false && fused::serves(rows) && route_kernel::enabled() { // defect: the kernel is never chosen",
        }],
        guards: &[mlx(
            "inkling2::tests::the_route_kernel_gives_the_logits_the_composed_router_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-runs-while-off",
        symptom: "the layer picked its experts with the router kernel although it was off, so the default path ran a different numeric regime than the flag said",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if fused::serves(rows) && route_kernel::enabled() {",
            replace: "if fused::serves(rows) { // defect: the kernel runs while off",
        }],
        guards: &[mlx(
            "inkling2::tests::the_route_kernel_gives_the_logits_the_composed_router_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-route-kernel-takes-prefill-sized-passes",
        symptom: "the layer picked the experts of a prefill chunk with the router kernel, so prompt processing ran a numeric regime and a launch per chunk row the decode-sized gate was meant to keep it out of",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "if fused::serves(rows) && route_kernel::enabled() {",
            replace: "if route_kernel::enabled() { // defect: the kernel is not limited to decode-sized passes",
        }],
        guards: &[mlx(
            "inkling2::tests::the_route_kernel_gives_the_logits_the_composed_router_gives",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-prefill-chunk-keeps-the-plain-ops",
        symptom: "a full prefill chunk ran the plain composed ops, so a long prompt lost the compiled regions' gain (about 7% of its prefill) with nothing failing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/fused.rs",
            find: "&& rows == PREFILL_CHUNK)",
            replace: "&& rows == PREFILL_CHUNK + 1) /* defect: a full chunk is not served */",
        }],
        guards: &[mlx(
            "inkling2::tests::a_full_prefill_chunk_takes_the_compiled_regions",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-prefill-chunk-runs-the-decode-kernels",
        symptom: "a full prefill chunk launched the decode-sized Metal kernels (the mix, convolution, projection and loop kernels), made for a few rows, in a regime nothing had checked them in",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/fused.rs",
            find: "let kernels = serves(rows);",
            replace: "let kernels = serves(rows) || rows == PREFILL_CHUNK; // defect: the kernels serve a full chunk",
        }],
        guards: &[mlx(
            "inkling2::tests::a_full_prefill_chunk_takes_the_compiled_regions",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-prefill-flag-is-ignored",
        symptom: "`LUMEN_INKLING2_FUSE_PREFILL=0` did not keep a prefill chunk on the plain ops, so the flag that restores the old path (and the A/B against it) did nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/fused.rs",
            find: "enabled() && fuse_prefill::get() && rows == PREFILL_CHUNK",
            replace: "enabled() && rows == PREFILL_CHUNK /* defect: the flag is ignored */",
        }],
        guards: &[mlx(
            "inkling2::tests::a_full_prefill_chunk_takes_the_compiled_regions",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-prefill-compiles-every-chunk-length",
        symptom: "every prefill length above a decode step took the compiled regions, so each distinct tail length of a long prompt compiled and cached a new shape of every region",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/fused.rs",
            find: "enabled() && fuse_prefill::get() && rows == PREFILL_CHUNK",
            replace: "enabled() && fuse_prefill::get() && rows > DECODE_ROWS /* defect: any length above a decode step */",
        }],
        guards: &[mlx(
            "inkling2::tests::a_full_prefill_chunk_takes_the_compiled_regions",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-is-never-launched",
        symptom: "the prefill mask kernel never served a block, so every chunk kept the gather, the two selects and the concatenation with nothing failing and the gain was silently lost",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "|| nq <= DECODE_ROWS as i32",
            replace: "|| true /* defect: never serves */",
        }],
        guards: &[
            mlx("inkling2::mask_kernel::tests::the_mask_is_the_composed_mask_to_the_bit"),
            mlx("inkling2::tests::the_band_mask_kernel_gives_the_logits_the_composed_mask_gives"),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-runs-while-off",
        symptom: "`LUMEN_INKLING2_MASK_KERNEL=0` still ran the mask kernel, so the flag that restores the composed mask (and the A/B against it) did nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "if !enabled()",
            replace: "if false /* defect: ignores the flag */",
        }],
        guards: &[
            mlx(
                "inkling2::mask_kernel::tests::only_prefill_sized_blocks_of_one_sequence_take_the_kernel",
            ),
            mlx("inkling2::tests::the_band_mask_kernel_gives_the_logits_the_composed_mask_gives"),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-takes-decode-sized-blocks",
        symptom: "the mask kernel served a decode step's block of rows, which keeps the composed mask whose geometry the layers of a step share",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "|| nq <= DECODE_ROWS as i32",
            replace: "|| nq < 0 /* defect: decode-sized blocks too */",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::only_prefill_sized_blocks_of_one_sequence_take_the_kernel",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-takes-two-sequences",
        symptom: "the mask kernel served a batch of two sequences, though it reads the bias and the sink of one",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "|| span.b != 1",
            replace: "|| false /* defect: any batch */",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::only_prefill_sized_blocks_of_one_sequence_take_the_kernel",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-forgets-the-window",
        symptom: "a sliding layer's mask let a query see keys past its window, so those layers attended further back than the model does",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "(window == 0 || dist < window)",
            replace: "(window == 0 /* defect: no window */)",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::the_mask_is_the_composed_mask_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-band-edge-off-by-one",
        symptom: "the key just past the bias band got the last bias value in place of 0, so every query's mask was wrong at one key",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "dist < r ? bias : 0.0f",
            replace: "dist <= r ? bias : 0.0f /* defect: one key too far */",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::the_mask_is_the_composed_mask_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-shifts-the-band",
        symptom: "the bias band sat one key off its query, so every key was biased by its neighbour's distance",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "const int dist = i + shift - (col - 1 - fl);",
            replace: "const int dist = i + shift + 1 - (col - 1 - fl); /* defect: shifted by one */",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::the_mask_is_the_composed_mask_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-sink-reads-the-first-blocks-row",
        symptom: "the sink logit of a block cut inside a pass was read from the first query's row, so later blocks got the wrong sink",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "v = static_cast<float>(sink[row]);",
            replace: "v = static_cast<float>(sink[(size_t)i * hq + h]); /* defect: ignores the block's first query */",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::the_mask_is_the_composed_mask_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-fills-a-global-prefix-with-minus-inf",
        symptom: "a global layer's keys before the bias band were masked out, so it attended only to its band instead of everything behind it",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "v = fill_masked != 0 ? -INFINITY : 0.0f;",
            replace: "v = -INFINITY; /* defect: the fill is always masked */",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::the_mask_is_the_composed_mask_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-mask-kernel-ignores-the-head",
        symptom: "every head read the first head's bias and sink, so the heads of a layer shared one mask",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/mask_kernel.rs",
            find: "const size_t row = (size_t)(i0 + i) * hq + h;",
            replace: "const size_t row = (size_t)(i0 + i) * hq; /* defect: no head */",
        }],
        guards: &[mlx(
            "inkling2::mask_kernel::tests::the_mask_is_the_composed_mask_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sliced-projection-ignores-the-flag",
        symptom: "`LUMEN_INKLING2_SLICE_LOOP_PROJECTION=0` did not keep the stacked projection, so the flag that restores it (and the A/B against it) did nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "slice_loop_projection::get()",
            replace: "true /* defect: ignores the flag */",
        }],
        guards: &[
            mlx("inkling2::tests::the_sliced_loop_projection_gives_the_stacked_logits_to_the_bit"),
            mlx(
                "inkling2::model::loop_columns_tests::the_columns_serve_only_passes_of_enough_rows",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sliced-projection-takes-short-passes",
        symptom: "a decode step and a short tail chunk took the sliced columns, where MLX multiplies them with a matrix-vector kernel whose sums run in another order than the stack's",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "rows >= MIN_SLICED_ROWS",
            replace: "rows >= 0 /* defect: any pass */",
        }],
        guards: &[mlx(
            "inkling2::tests::the_sliced_loop_projection_gives_the_stacked_logits_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sliced-projection-ignores-split-k",
        symptom: "a pass whose slices MLX cuts along K took the sliced columns, so a K loop was summed in partitions and the logits moved by rounding with nothing failing but the real checkpoint",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: ".all(|part| !part.splits_k(rows))",
            replace: ".all(|_| true /* defect: a slice may be split along K */)",
        }],
        guards: &[mlx(
            "inkling2::model::loop_columns_tests::the_columns_serve_only_passes_of_enough_rows",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sliced-projection-split-k-target-is-off",
        symptom: "the copy of MLX's split-K rule used another threadgroup target than MLX's, so the columns served passes MLX cuts along K (or kept the stack where it does not)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "(512 / tiles)",
            replace: "(256 / tiles) /* defect: half MLX's target */",
        }],
        guards: &[mlx(
            "inkling2::model::loop_columns_tests::the_split_k_rule_is_mlxs_on_the_real_models_slices",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sliced-projection-k-reads-the-v-columns",
        symptom: "the k input was projected with the v columns, so every loop revisit's keys were wrong",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "k: in_proj.outputs(cuts[0], cuts[1])?,",
            replace: "k: in_proj.outputs(cuts[1], cuts[2])?, // defect: k reads v's columns",
        }],
        guards: &[mlx(
            "inkling2::tests::the_sliced_loop_projection_gives_the_stacked_logits_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sliced-projection-k-reads-the-q-input",
        symptom: "the k columns were applied to the q input in place of the k input, so a revisit's keys came from the wrong stream",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "cols.k.apply(xk)?",
            replace: "cols.k.apply(xq)? /* defect: the q input */",
        }],
        guards: &[mlx(
            "inkling2::tests::the_sliced_loop_projection_gives_the_stacked_logits_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-sliced-projection-cuts-the-tail-wrong",
        symptom: "the tail columns (relative query, gate, sink) were cut at the wrong place, so the gate and the sink read the wrong columns",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "let sections = [self.cuts[3] - at, self.cuts[4] - at];",
            replace: "let sections = [self.cuts[3] - at, self.cuts[3] - at + 1]; // defect: the gate is one column",
        }],
        guards: &[mlx(
            "inkling2::tests::the_sliced_loop_projection_gives_the_stacked_logits_to_the_bit",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-window-kv-ignores-the-flag",
        symptom: "`LUMEN_INKLING2_WINDOW_KV=0` did not keep every token of the sliding-window visits, so the flag that restores the full cache (and the A/B against it) did nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "let windowed = window_kv::get();",
            replace: "let windowed = true; // defect: ignores the flag",
        }],
        guards: &[mlx(
            "inkling2::tests::the_window_cache_gives_the_full_cache_logits_to_the_bit_in_a_fraction_of_the_rows",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-window-kv-keeps-a-row-too-few",
        symptom: "a sliding-window visit kept the window less two rows, not less one, so the first query after a trim lost the oldest key it can still read and the logits moved",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/visit_kv.rs",
            find: "NativeKvCache::windowed(window - 1)),\n",
            replace: "NativeKvCache::windowed(window - 2)), // defect: one row too few\n",
        }],
        guards: &[
            mlx(
                "inkling2::tests::the_window_cache_gives_the_full_cache_logits_to_the_bit_in_a_fraction_of_the_rows",
            ),
            mlx(
                "inkling2::tests::a_rollback_across_the_trim_of_the_window_gives_the_full_cache_logits",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "native-cache-window-never-trims",
        symptom: "a window cache grew with the sequence: it let go of no row when its buffer grew, so a sliding-window visit held every token again",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "let drop = self.keep.map_or(0, |keep| prev.saturating_sub(keep));",
            replace: "let drop = 0usize; // defect: never lets go",
        }],
        guards: &[
            mlx(
                "inkling2::tests::the_window_cache_gives_the_full_cache_logits_to_the_bit_in_a_fraction_of_the_rows",
            ),
            mlx(
                "native_cache::window_tests::a_window_cache_lets_go_of_rows_when_it_grows_and_counts_in_absolute_positions",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "native-cache-window-forgets-where-it-starts",
        symptom: "a window cache that let go of rows did not move its first position up, so its length was the rows it held and a sequence went on counting from the wrong place",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "self.base_offset += drop;",
            replace: "self.base_offset += 0; // defect: positions restart",
        }],
        guards: &[
            mlx(
                "native_cache::window_tests::a_window_cache_lets_go_of_rows_when_it_grows_and_counts_in_absolute_positions",
            ),
            mlx(
                "inkling2::tests::a_rollback_across_the_trim_of_the_window_gives_the_full_cache_logits",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "native-cache-truncate-abs-counts-from-the-buffer",
        symptom: "a cut to an absolute position was counted from the first row the cache holds, so a rollback on a window cache that had let go of rows cut the wrong rows or was refused",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "self.truncate_to(target - self.base_offset)",
            replace: "self.truncate_to(target) // defect: counts from the buffer",
        }],
        guards: &[
            mlx(
                "native_cache::window_tests::truncating_to_an_absolute_position_needs_the_row_to_be_held",
            ),
            mlx(
                "inkling2::tests::a_rollback_across_the_trim_of_the_window_gives_the_full_cache_logits",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-rewind-does-not-restore-the-window",
        symptom: "a rewind cut a sliding-window visit's cache back to the point's length instead of putting the point's window rows back, so a reply that outran the window left it without the rows the point needs",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/visit_kv.rs",
            find: "                kv.restore_window(window);\n",
            replace: "                kv.truncate_abs(len)?; // defect: cuts back what is no longer there\n",
        }],
        guards: &[mlx(
            "inkling2::tests::a_rewind_point_brings_back_the_window_a_long_reply_trimmed",
        )],
        ..PLAIN
    },
    Defect {
        name: "native-cache-window-view-is-a-row-short",
        symptom: "a rewind point took the newest rows of a window cache less one, so the first query after the rewind lost the oldest key it can still read",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/native_cache.rs",
            find: "let take = rows.min(self.offset);",
            replace: "let take = rows.min(self.offset).saturating_sub(1); // defect: one row short",
        }],
        guards: &[
            mlx(
                "native_cache::window_tests::a_window_taken_earlier_is_put_back_after_the_cache_let_go_of_its_rows",
            ),
            mlx("inkling2::tests::a_rewind_point_brings_back_the_window_a_long_reply_trimmed"),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-rewind-takes-a-point-of-another-length",
        symptom: "a rewind took any point, so a window cache could be given rows that end at another length than the sequence it was cut back to",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/model.rs",
            find: "point.len == len,",
            replace: "point.len == point.len, // defect: any point",
        }],
        guards: &[mlx(
            "inkling2::tests::a_rewind_point_is_taken_back_to_its_own_length_and_no_further",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-threshold-default-moves",
        symptom: "the Gemma auto threshold for quantizing the KV moved from 16,384 tokens, so requests between the old and new value changed cache kind with no setting changed",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "const DEFAULT_AUTO_THRESHOLD_TOKENS: usize = 16384;",
            replace: "const DEFAULT_AUTO_THRESHOLD_TOKENS: usize = 8192; // defect: moved default",
        }],
        guards: &[mlx(
            "kv_quant::config::tests::the_auto_threshold_is_16384_unless_a_number_is_given_and_never_below_one",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-bits-accept-5",
        symptom: "a Gemma KV bit width the quantized cache is not validated for (5) was taken as given instead of falling back to 4",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "bits: &[4, 3, 6, 8],",
            replace: "bits: &[4, 3, 5, 6, 8], // defect: 5 accepted",
        }],
        guards: &[mlx(
            "kv_quant::config::tests::gemma_bits_are_3_4_6_or_8_and_anything_else_is_4",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-legacy-gate-reads-zero-as-on",
        symptom: "the legacy KV-quantization gate (LUMEN_GEMMA4_QUANT_KV) turned the cache on for `0`, so a deployment that switched it off got it on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "if legacy().map(|v| v == \"1\").unwrap_or(false) {",
            replace: "if legacy().map(|v| v == \"0\").unwrap_or(false) { // defect: 0 is on",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::a_kv_quant_mode_value_is_read_and_the_legacy_gate_is_asked_only_when_it_is_unset",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-auto-starts-one-token-late",
        symptom: "auto mode quantized a request only above the threshold, not at it, so a prompt of exactly the threshold stayed bf16",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "KvQuantMode::Auto => prompt_tokens >= self.auto_threshold_tokens,",
            replace: "KvQuantMode::Auto => prompt_tokens > self.auto_threshold_tokens, // defect: starts one token late",
        }],
        guards: &[mlx(
            "kv_quant::config::tests::a_request_is_quantized_by_the_mode_and_auto_starts_at_the_threshold_itself",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-sliding-group-default-moves",
        symptom: "the Gemma sliding cache's default group size moved from 32 to 64, the setting whose 4-bit noise made 25 layers degenerate",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "group_size.and_then(|s| s.parse().ok()).unwrap_or(32),",
            replace: "group_size.and_then(|s| s.parse().ok()).unwrap_or(64), // defect: group 64",
        }],
        guards: &[mlx(
            "gemma4_moe::imp::tests::the_sliding_cache_is_4_bit_group_32_and_takes_any_number_it_is_given",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-kv-turboquant-drops-a-spelling",
        symptom: "Qwen's TurboQuant switch stopped taking `yes`, so a deployment that spelled it so served bf16 KV with no message",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_moe.rs",
            find: "matches!(v, \"1\" | \"true\" | \"on\" | \"yes\")",
            replace: "matches!(v, \"1\" | \"true\" | \"on\" /* defect: yes dropped */)",
        }],
        guards: &[mlx(
            "qwen3_5_moe::imp::kv_plan_tests::turboquant_takes_four_spellings_and_wins_over_the_affine_cache",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen-kv-turboquant-bits-take-one",
        symptom: "Qwen's TurboQuant accepted 1 bit, which degenerates, instead of falling back to 8",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_moe.rs",
            find: ".filter(|&b| (2..=8).contains(&b))",
            replace: ".filter(|&b| (1..=8).contains(&b)) // defect: 1 bit",
        }],
        guards: &[mlx(
            "qwen3_5_moe::imp::kv_plan_tests::the_turboquant_bits_are_two_to_eight_and_eight_when_missing_or_outside",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-identity-forgets-the-gemma-quant-kv-switches",
        symptom: "a snapshot saved with Gemma's KV quantized was served to a run with it off, because the quant-KV env names were not part of the identity",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_disk.rs",
            find: "    \"LUMEN_GEMMA4_QUANT_KV_\",\n",
            replace: "    \"LUMEN_GEMMA4_QUANT_KV_UNUSED\", // defect: prefix not covered\n",
        }],
        guards: &[mlx(
            "kv_disk::tests::the_identity_covers_the_switches_of_the_quantized_kv_caches",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-identity-hash-layout-changes",
        symptom: "the snapshot identity's hashed fields changed, so every saved state of every user became a miss at once",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_disk.rs",
            find: "field(\"model_id\", model_id.as_bytes());",
            replace: "field(\"model-id\", model_id.as_bytes()); // defect: field renamed",
        }],
        guards: &[mlx(
            "kv_disk::tests::the_identity_of_a_fixed_model_and_settings_is_pinned",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-gate-reads-zero-as-on",
        symptom: "the shared old on/off KV gate (LUMEN_GEMMA4_QUANT_KV) turned the cache on for `0`, so a deployment that switched it off got it on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "env.get(name).is_some_and(|v| v == \"1\")",
            replace: "env.get(name).is_some_and(|v| v == \"0\") // defect: 0 is on",
        }],
        guards: &[mlx("kv_quant::config::tests::a_gate_is_on_for_exactly_one")],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-old-bits-name-beats-the-neutral-one",
        symptom: "LUMEN_GEMMA4_QUANT_KV_BITS won over LUMEN_KV_QUANT_BITS, so the setting every model reads was silently ignored where the old name was also set",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "    let bits = if neutral.is_some() {\n        neutral_bits\n    } else {\n        own_bits\n    };\n",
            replace: "    let bits = if own.is_some() { own_bits } else { neutral_bits }; // defect: old name wins\n",
        }],
        guards: &[mlx(
            "kv_quant::config::tests::the_neutral_bits_win_and_qwen_takes_eight_only",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-qwen-gets-auto",
        symptom: "Qwen was handed `auto` for its KV quantization although its cache is built before the prompt is known, so `auto` quantized nothing and said nothing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "                bits: &[8],\n                group_size: DEFAULT_GROUP_SIZE,\n                auto: false,\n",
            replace: "                bits: &[8],\n                group_size: DEFAULT_GROUP_SIZE,\n                auto: true, // defect: Qwen takes auto\n",
        }],
        guards: &[mlx(
            "kv_quant::config::tests::qwen_is_on_by_its_flag_and_has_no_auto",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-qwen-takes-four-bits",
        symptom: "Qwen's KV was quantized at four bits when asked for, where its attention output drifts to cos 0.991 against bf16 instead of 0.99994 at eight",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "bits: &[8],",
            replace: "bits: &[8, 4], // defect: 4 accepted",
        }],
        guards: &[mlx(
            "kv_quant::config::tests::the_neutral_bits_win_and_qwen_takes_eight_only",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-kv-card-sends-inkling-the-gemma-names",
        symptom: "the app's KV card did nothing for Inkling 2: it was launched with `LUMEN_GEMMA4_QUANT_KV_*`, which only Gemma 4 reads, so a card set to on left the cache in bf16 with no word about it",
        revert: &[Mutation {
            path: "crates/lumen-app/src/config.rs",
            find: "        if INKLING2_ID_MARKERS.iter().any(|m| lower.contains(m)) {\n            Self::Neutral\n",
            replace: "        if INKLING2_ID_MARKERS.iter().any(|m| lower.contains(m)) {\n            Self::Gemma4 // defect: Inkling gets Gemma's names\n",
        }],
        guards: &[
            app(
                "server::launch_env_tests::inkling_gets_the_card_under_the_neutral_names_only_when_it_asks",
            ),
            app("config::tests::every_recommended_model_gets_the_names_of_its_family"),
        ],
        ..PLAIN
    },
    Defect {
        name: "app-kv-card-sends-qwen-the-gemma-names",
        symptom: "Qwen and Flash-Next were launched with `LUMEN_GEMMA4_QUANT_KV_*`, which they ignore but which sit in the key of their saved caches: every change of the KV card (made for another model) made those caches unfindable",
        revert: &[Mutation {
            path: "crates/lumen-app/src/config.rs",
            find: "        } else if lower.contains(\"qwen\") {\n            Self::Unread\n",
            replace: "        } else if lower.contains(\"qwen\") {\n            Self::Gemma4 // defect: Qwen gets Gemma's names\n",
        }],
        guards: &[
            app("server::launch_env_tests::qwen_and_flash_next_are_sent_no_kv_quant_name"),
            app("config::tests::every_recommended_model_gets_the_names_of_its_family"),
        ],
        ..PLAIN
    },
    Defect {
        name: "app-kv-card-drops-an-unplaced-gemma",
        symptom: "a Gemma 4 fine-tune loaded from a folder with any other name was sent nothing: the card the user had set silently stopped working for it. An id the app cannot place keeps Gemma 4's names, as every launch used to send",
        revert: &[Mutation {
            path: "crates/lumen-app/src/config.rs",
            find: "        } else {\n            Self::Gemma4\n        }\n",
            replace: "        } else {\n            Self::Unread // defect: an unplaced id loses the card\n        }\n",
        }],
        guards: &[
            app("server::launch_env_tests::an_id_the_app_cannot_place_keeps_gemmas_names"),
            app("config::tests::the_names_are_found_from_a_folder_name_too"),
        ],
        ..PLAIN
    },
    Defect {
        name: "app-kv-card-off-switches-inkling-off-explicitly",
        symptom: "the card at off sent `LUMEN_KV_QUANT_MODE=off` to Inkling 2, whose own default is already off: a mode exported before the app was opened was overridden by a card that had never been touched, and the saved caches of every default launch changed key",
        revert: &[Mutation {
            path: "crates/lumen-app/src/config.rs",
            find: "            KvQuantNames::Neutral if self.kv_mode == QuantKvMode::Off => return Vec::new(),\n",
            replace: "            KvQuantNames::Neutral if false => return Vec::new(), // defect: off is sent\n",
        }],
        guards: &[app(
            "server::launch_env_tests::inkling_gets_the_card_under_the_neutral_names_only_when_it_asks",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-kv-card-sends-a-bit-width-it-was-not-given",
        symptom: "the bit width the card showed was not the one the server got: the width was replaced by a constant, so an 8-bit card quantized at 4",
        revert: &[Mutation {
            path: "crates/lumen-app/src/config.rs",
            find: "            (bits_key, self.bits.to_string()),\n",
            replace: "            (bits_key, \"4\".to_string()), // defect: a constant width\n",
        }],
        guards: &[
            app("server::launch_env_tests::gemma_gets_the_card_under_its_own_names"),
            app(
                "server::launch_env_tests::inkling_gets_the_card_under_the_neutral_names_only_when_it_asks",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "app-kv-card-auto-threshold-not-a-typed-key",
        symptom: "the auto threshold the card sends was not declared as a typed key, so an Env Overrides entry of the same name replaced it with no shadowing warning, while the card kept showing the value the user chose",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server.rs",
            find: "    \"LUMEN_GEMMA4_QUANT_KV_AUTO_THRESHOLD_TOKENS\",\n    // The same card",
            replace: "    // The same card",
        }],
        guards: &[app(
            "server::launch_env_tests::every_kv_quant_name_a_launch_sends_is_declared",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-inkling-spelling-drifts-from-the-server",
        symptom: "the app told an Inkling 2 id from another by a spelling the server's catalog does not use, so a copy the server serves as Inkling 2 was sent the names of Gemma 4",
        revert: &[Mutation {
            path: "crates/lumen-app/src/config.rs",
            find: "[\"inkling-2\", \"inkling2\", \"inkling_2\"]",
            replace: "[\"inkling-2\", \"inkling2\", \"inkling.2\"]",
        }],
        guards: &[app("config::tests::the_inkling_spellings_are_the_servers")],
        ..PLAIN
    },
    Defect {
        name: "kv-identity-forgets-the-generic-kv-quant-switches",
        symptom: "a snapshot saved with LUMEN_KV_QUANT_MODE=on was served to a run with it off, because the generic KV-quant env names were not part of the identity",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_disk.rs",
            find: "    \"LUMEN_KV_QUANT_\",\n",
            replace: "    \"LUMEN_KV_QUANT_UNUSED\", // defect: prefix not covered\n",
        }],
        guards: &[mlx(
            "kv_disk::tests::the_identity_covers_the_switches_of_the_quantized_kv_caches",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-estimate-forgets-the-scales",
        symptom: "the KV byte estimate counted a quantized row as its packed values alone, leaving out the scales and biases, so a memory guard on a quantized cache read low",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/estimate.rs",
            find: "groups.saturating_mul(2 * 2)",
            replace: "groups.saturating_mul(0) /* defect: scales and biases forgotten */",
        }],
        guards: &[mlx(
            "kv_quant::estimate::tests::an_affine_row_is_its_packed_values_and_the_scales_and_biases_of_its_groups",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-quant-inkling-group-of-64",
        symptom: "Inkling 2's quantized global KV took groups of 64 unless told otherwise, where only the groups of 32 measured clear of the speed and quality bars (4-bit groups of 64 cost +1.3% perplexity pooled, +3.8% on Korean-heavy text)",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/config.rs",
            find: "                group_size: 32,\n                auto: false,\n",
            replace: "                group_size: 64, // defect: groups of 64\n                auto: false,\n",
        }],
        guards: &[mlx(
            "kv_quant::config::tests::inkling_is_off_by_default_and_takes_4_bits_in_groups_of_32",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-quantizes-a-sliding-window-visit",
        symptom: "a sliding-window visit was handed the quantized cache, which has no window to cut or restore, so its rows grew with the sequence and a rewind could not give back the window",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/visit_kv.rs",
            find: "Some(spec) if window == 0 => {",
            replace: "Some(spec) => { // defect: every visit quantized",
        }],
        guards: &[mlx(
            "inkling2::visit_kv::tests::a_global_visit_is_quantized_and_a_sliding_one_never_is",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-quantized-attention-scale-too-large",
        symptom: "the softmax scale of the explicit-scores attention over a quantized global cache was 1.3 times too large, so every decode step and verify block read sharper attention than the dense path",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/quant_attention.rs",
            find: "scalar(scale).as_dtype(q.dtype())?",
            replace: "scalar(scale * 1.3).as_dtype(q.dtype())? /* defect: scale too large */",
        }],
        guards: &[
            mlx(
                "inkling2::quant_attention::tests::the_explicit_scores_match_the_dense_attention_over_the_same_rows",
            ),
            mlx(
                "inkling2::tests::a_quantized_global_cache_moves_the_stream_after_its_first_layer_by_no_more_than_its_width",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-quantized-attention-loses-the-sink-logit",
        symptom: "the sink column of the explicit-scores attention was a zero logit instead of the layer's own, so the sink took the wrong share of every softmax over a quantized global cache",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/quant_attention.rs",
            find: "concatenate(&[sink_logit, &scores], -1)?;",
            replace: "concatenate(&[&mlx_rs::ops::zeros_like(sink_logit)?, &scores], -1)?; // defect: sink logit lost",
        }],
        guards: &[mlx(
            "inkling2::quant_attention::tests::the_sink_takes_its_share_of_the_softmax",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-quantized-attention-pass-reuses-the-first-rows-mask",
        symptom: "a verify block longer than one pass of the explicit-scores attention gave every later pass the mask of the block's first rows, so its rows saw keys they come before (or missed ones they follow) and the speculative step's logits moved",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/quant_attention.rs",
            find: "            &rows(&key_mask)?,\n",
            replace: "            &key_mask.try_index((.., .., .., ..(i1 - i0), ..))?, // defect: first rows' mask\n",
        }],
        guards: &[
            mlx(
                "inkling2::quant_attention::tests::in_float32_the_explicit_scores_are_the_dense_attention_to_rounding",
            ),
            mlx(
                "inkling2::quant_attention::tests::the_explicit_scores_match_the_dense_attention_over_the_same_rows",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-rewind-leaves-quantized-rows",
        symptom: "a rewind to a recorded point left the rows past it in the quantized global caches, so the next pass attended to tokens the conversation had gone back over",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/visit_kv.rs",
            find: "            Self::Dense(kv) => kv.truncate_abs(len),\n            Self::Quant(kv) => kv.truncate_to(len),\n        }\n    }\n\n    /// Drops everything past",
            replace: "            Self::Dense(kv) => kv.truncate_abs(len),\n            Self::Quant(_) => Ok(()), // defect: rows left behind\n        }\n    }\n\n    /// Drops everything past",
        }],
        guards: &[mlx(
            "inkling2::tests::a_rewound_quantized_cache_gives_the_logits_of_one_that_never_went_past",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-rollback-leaves-quantized-rows",
        symptom: "a rejected draft block rolled back left its rows in the quantized global caches, so the next token attended to tokens that were never accepted",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/visit_kv.rs",
            find: "            Self::Dense(kv) => kv.truncate_abs(len),\n            Self::Quant(kv) => kv.truncate_to(len),\n        }\n    }\n\n    /// The arrays holding",
            replace: "            Self::Dense(kv) => kv.truncate_abs(len),\n            Self::Quant(_) => Ok(()), // defect: rows left behind\n        }\n    }\n\n    /// The arrays holding",
        }],
        guards: &[mlx(
            "inkling2::tests::a_rolled_back_verify_pass_leaves_a_quantized_cache_where_a_shorter_prefill_does",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-peak-forgets-the-dequantized-rows",
        symptom: "the prefill memory guard counted a quantized global cache's packed rows but not the bfloat16 copy a chunk's attention builds of one visit's keys and values, so the guard read about 0.27 GB low at 64K tokens",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/peak.rs",
            find: "            + self.dequantized_per_token.saturating_mul(n)\n",
            replace: "            + 0 // defect: the dequantized rows are forgotten\n",
        }],
        guards: &[mlx(
            "inkling2::peak::tests::at_64k_tokens_the_quantized_peak_is_a_gigabyte_under_the_dense_one",
        )],
        ..PLAIN
    },
    Defect {
        name: "kv-fused-fit-takes-four-bit-at-128",
        symptom: "the fused quantized decode kernel was offered a 128-wide head at 4 bits, where its packed words do not fill and it reads the wrong lanes",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/kv_quant/estimate.rs",
            find: "&& (per_lane * bits) % 32 == 0",
            replace: "&& (per_lane * bits) % 16 == 0 // defect: 4-bit at 128 accepted",
        }],
        guards: &[mlx(
            "kv_quant::estimate::tests::the_fused_kernel_takes_the_shapes_it_was_written_for",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling-peak-counts-a-kv-element-at-four-bytes",
        symptom: "the Inkling prefill peak model counted a cached K or V element at four bytes instead of two, doubling the KV term and refusing prompts the machine could hold",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/peak.rs",
            find: "const KV_REPR: KvRepr = KvRepr::Dense { elem_bytes: 2 };",
            replace: "const KV_REPR: KvRepr = KvRepr::Dense { elem_bytes: 4 }; // defect: four bytes",
        }],
        guards: &[mlx(
            "inkling2::peak::tests::the_model_follows_the_dimensions_of_the_replica_config",
        )],
        ..PLAIN
    },
    Defect {
        name: "readme-model-table-falls-behind-the-catalog",
        symptom: "a model's entry changed and the README's tables did not, so the README went on listing the old download size, memory or repository",
        revert: &[Mutation {
            path: "crates/lumen-server/src/catalog.rs",
            find: "approx_size_gb: 19,",
            replace: "approx_size_gb: 18, // defect: the catalog moved on",
        }],
        guards: &[srv_test(
            "readme_models",
            "the_readme_model_tables_are_the_catalog",
        )],
        ..PLAIN
    },
    Defect {
        name: "readme-leaves-a-family-undescribed",
        symptom: "a family was added or renamed and the README only gained a table row, so nothing said what the family does or does not do",
        revert: &[Mutation {
            path: "crates/lumen-server/src/catalog.rs",
            find: "label: \"Inkling 2\",",
            replace: "label: \"Inkling Next\", // defect: a family the README never describes",
        }],
        guards: &[srv_test(
            "readme_models",
            "every_catalog_family_is_described_outside_the_tables",
        )],
        ..PLAIN
    },
    Defect {
        name: "readme-tells-you-to-download-a-retired-model",
        symptom: "a recommended repository changed and a download command in the guides kept the old one",
        revert: &[Mutation {
            path: "crates/lumen-server/src/catalog.rs",
            find: "id: \"mlx-community/Inkling-2-Mini-oQ4e-mtp\",",
            replace: "id: \"mlx-community/Inkling-2-Mini-oQ4e-v2\", // defect: the guides keep the old id",
        }],
        guards: &[srv_test(
            "readme_models",
            "every_download_command_names_a_catalog_model",
        )],
        ..PLAIN
    },
    Defect {
        name: "server-falls-back-to-a-model-it-cannot-load",
        symptom: "without MODEL_ID the server fell back to `Qwen/Qwen2.5-0.5B`: it downloaded a gigabyte nobody asked for and then failed on its config, instead of saying that no model was given",
        revert: &[Mutation {
            path: "crates/lumen-server/src/main.rs",
            find: "set(model_id).or_else(|| set(gemma4_dir)).ok_or(NO_MODEL)",
            replace: "set(model_id).or_else(|| set(gemma4_dir)).or(Some(\"Qwen/Qwen2.5-0.5B\".into())).ok_or(NO_MODEL) // defect: a default model",
        }],
        guards: &[guard(
            "lumen-server",
            "",
            false,
            "",
            "serve_mode_tests::without_a_model_the_server_names_what_to_set_and_loads_nothing",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-gate-and-up-stacked-not-interleaved",
        symptom: "an mlx-vlm checkpoint keeps the gate and up experts apart; the loader reads one `w13` whose rows alternate gate, up, gate, up. Joined one half after the other, every expert multiplied the wrong rows: the model loaded and produced words with no sense",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: "let stacked = mlx_rs::ops::stack(&[a, b], rows_axis + 1)?;",
            replace: "let stacked = mlx_rs::ops::concatenate(&[a, b], rows_axis)?; // defect: one half after the other",
        }],
        guards: &[
            mlx("inkling2::layout::tests::interleaving_puts_a_row_of_each_half_in_turn"),
            mlx(
                "inkling2::layout::tests::a_replica_in_the_mlx_vlm_layout_gives_the_logits_of_the_native_one",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-gate-and-up-scales-not-compared",
        symptom: "the loader keeps one outer scale per expert for gate and up together. A checkpoint whose two differ would have had the gate's used for both halves, silently scaling the up projection wrong",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: "same_values(g, u).context(\"gate and up experts have different outer scales\")?;",
            replace: "let _ = u; // defect: the up scale is never looked at",
        }],
        guards: &[mlx(
            "inkling2::layout::tests::gate_and_up_experts_with_different_outer_scales_are_refused",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-outer-scale-left-unscaled",
        symptom: "the source stores an expert's outer scale as the loader's `global_scale` divided by 6 x 448, and the loader divides again: handed over as it was, every NVFP4 expert came out 2,688 times too small and the model's layers 0-19 stopped contributing",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: "mlx_rs::ops::multiply(outer.as_dtype(Dtype::Float32)?, scalar(NVFP4_DENOMINATOR))?;",
            replace: "mlx_rs::ops::multiply(outer.as_dtype(Dtype::Float32)?, scalar(1.0))?; // defect: not scaled back",
        }],
        guards: &[
            mlx(
                "inkling2::layout::tests::a_replica_in_the_mlx_vlm_layout_is_read_as_the_native_one",
            ),
            mlx(
                "inkling2::layout::tests::a_replica_in_the_mlx_vlm_layout_gives_the_logits_of_the_native_one",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-fused-projections-of-different-bits",
        symptom: "the rows of q, k, v, r and gate become one projection read at one bit width; fused from modules quantized differently, the rows of one would be read at the width of another",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: "parts.iter().all(|p| p.spec == spec),",
            replace: "parts.iter().all(|_| true), // defect: the specs are not compared",
        }],
        guards: &[mlx(
            "inkling2::layout::tests::projections_of_one_fused_matrix_quantized_differently_are_refused",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-unknown-layout-read-as-mlx-vlm",
        symptom: "a directory that is neither layout failed deep inside the translation with the name of whichever tensor was asked for first, instead of saying which layouts the loader reads",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: "weights.get(MLX_VLM_MARK).is_some(),",
            replace: "true, // defect: any directory is taken for the mlx-vlm layout",
        }],
        guards: &[mlx(
            "inkling2::layout::tests::a_directory_of_neither_layout_is_refused_by_name",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-sink-rows-left-out-of-the-projection",
        symptom: "the attention sinks (and the global layers' dynamic-convolution weights) are dense matrices in the mlx-vlm layout and rows of the quantized projection in the loader's: left off, the projection was 24 rows short and the load stopped on a shape error at layer 0",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: "let fused = t.join_rows(&parts, Some(&sink))?;",
            replace: "let fused = t.join_rows(&parts, None)?; // defect: no sink rows",
        }],
        guards: &[mlx(
            "inkling2::layout::tests::a_replica_in_the_mlx_vlm_layout_is_read_as_the_native_one",
        )],
        occurrences: 2,
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-vision-names-unmapped",
        symptom: "the vision tower asks for `ls_1.gamma`, the mlx-vlm checkpoint calls it `lambda_1`: with the names passed through, the first image stopped the server with a missing-tensor error",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: ".replace(\".lambda_1\", \".ls_1.gamma\")",
            replace: ".replace(\".lambda_1\", \".lambda_1\") // defect: layer scale left unmapped",
        }],
        guards: &[mlx(
            "inkling2::layout::tests::the_vision_names_are_the_towers",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-layout-quantized-vision-linear-passed-through",
        symptom: "the mlx-vlm build quantizes the vision tower's linears to 8 bits; the tower multiplies by dense matrices. Passed through as packed words, an image would have been read through a 4 x narrower weight (the shape check names it) or, past it, as noise",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/layout.rs",
            find: "let value = if leaf == \"weight\" && src.get(&format!(\"{stem}.scales\")).is_some() {",
            replace: "let value = if false && leaf == \"weight\" && src.get(&format!(\"{stem}.scales\")).is_some() { // defect: never dequantized",
        }],
        guards: &[mlx(
            "inkling2::layout::tests::a_quantized_vision_linear_is_dequantized_and_its_bias_kept",
        )],
        ..PLAIN
    },
    Defect {
        name: "inkling2-quant-six-bit-affine-refused",
        symptom: "the 16 GB build quantizes the token embedding to 6 bits; the spec check accepted 4 and 8 only and the load stopped at the first module with \"affine with 6 bits is not accepted\"",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/inkling2/quant.rs",
            find: "QuantMode::Affine => matches!(bits, 4 | 6 | 8) && group_size == 64,",
            replace: "QuantMode::Affine => matches!(bits, 4 | 8) && group_size == 64, // defect: no 6 bits",
        }],
        guards: &[mlx(
            "inkling2::quant::tests::only_the_accepted_mode_and_bit_group_pairs_are_taken",
        )],
        ..PLAIN
    },
    Defect {
        name: "catalog-folder-row-follows-the-hub-main",
        symptom: "a catalog row that is one folder of a repository was left to the Hub's `main`: when the publisher added a build the app read every install as out of date, and an update deletes the model's folder and fetches it again",
        revert: &[Mutation {
            path: "crates/lumen-server/src/catalog.rs",
            find: "revision: Some(\"90da167bfc092104a3611b67337475e8d9accdce\"),",
            replace: "revision: None, // defect: not pinned",
        }],
        guards: &[srv(
            "catalog::tests::a_row_that_is_a_folder_of_a_repository_is_pinned_and_names_a_plain_folder",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-download-of-a-folder-fetches-the-repository-root",
        symptom: "the app built a download's URLs from the repository's root, so a model that is one folder of a repository asked for `config.json` where there is none, and got a 404 the downloader skips: the download \"finished\" with no model in the directory",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "Some(folder) => format!(\"{hub}/{repo_id}/resolve/{rev}/{folder}/{file}\"),",
            replace: "Some(_) => format!(\"{hub}/{repo_id}/resolve/{rev}/{file}\"), // defect: the folder is dropped",
        }],
        guards: &[app(
            "models::tests::a_folder_of_a_repository_is_fetched_from_its_folder",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-folder-download-sizes-the-wrong-files",
        symptom: "the disk check and the skip-what-is-already-there check look files up by the name they have inside the model; a folder's listing names them from the repository's root, so every lookup missed and a model that does not fit on the disk was started anyway",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "Some(p) => path.strip_prefix(p.as_str())?,",
            replace: "Some(_) => path, // defect: the folder prefix is kept",
        }],
        guards: &[app(
            "models::tests::a_folder_of_a_repository_is_fetched_from_its_folder",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-gated-download-fails-without-saying-why",
        symptom: "the Hub answers a gated repository with 401 or 403 and the downloader reported \"HTTP status client error\" with a URL: nothing said that the terms had to be accepted or that the app takes a token from HF_TOKEN",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN",
            replace: "reqwest::StatusCode::UNAUTHORIZED // defect: a 403 is not a login refusal",
        }],
        guards: &[app(
            "models::tests::a_refusal_for_want_of_a_login_says_what_to_do",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-token-file-never-read",
        symptom: "an app opened from Finder sent no token to the Hub although the user had run `hf auth login`: only the variables of a shell were read, so a gated model said 401 until the user exported HF_TOKEN in a terminal and started the app from it",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "read_token_file(&path).map(|token| (token, TokenSource::File(path)))",
            replace: "None // defect: the token file is never read",
        }],
        guards: &[app(
            "models::tests::a_token_file_is_read_when_the_environment_has_none",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-token-file-garbage-sent-as-a-token",
        symptom: "a token file that held more than a token (a second line, a space, binary bytes) was sent as the Authorization header, which the client rejects as invalid, so every download, public models included, stopped with \"invalid Hub token\"",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "token.bytes().all(|b| b.is_ascii_graphic())",
            replace: "true /* defect: any text is a token */",
        }],
        guards: &[app(
            "models::tests::a_token_file_that_is_not_a_token_is_ignored",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-token-path-of-the-hf-cli-ignored",
        symptom: "a user whose hf CLI keeps its login somewhere else (`HF_TOKEN_PATH`, `HF_HOME`) had the app read another file, or none, and a gated download said 401 although `hf auth whoami` answered with their account",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "absolute(\"HF_TOKEN_PATH\")",
            replace: "absolute(\"HF_TOKEN_PATH_IS_NOT_READ\")",
        }],
        guards: &[app(
            "models::tests::the_token_file_is_found_where_huggingface_hub_looks",
        )],
        ..PLAIN
    },
    Defect {
        name: "catalog-gated-row-not-marked",
        symptom: "the one row whose repository asks for terms went out unmarked: the app showed no lock and no login check for it, and the first the user heard of the terms was a refused download",
        revert: &[Mutation {
            path: "crates/lumen-server/src/catalog.rs",
            find: "        gated: true,",
            replace: "        gated: false, // defect: the terms are not shown",
        }],
        guards: &[srv(
            "catalog::tests::a_row_whose_repository_asks_for_terms_is_marked_and_pinned",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-access-terms-refusal-called-no-token",
        symptom: "a login the Hub knew but that had not accepted the terms was told to \"log in\": the card sent a user who had just logged in back to the token page instead of to the model page's terms",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "Some(S::FORBIDDEN) => AccessState::TermsNotAccepted,",
            replace: "Some(S::FORBIDDEN) => AccessState::NoToken, // defect: terms read as no login",
        }],
        guards: &[
            app("models::tests::what_the_hub_answers_says_what_the_login_may_do"),
            app("models::tests::a_login_the_hub_turns_away_is_told_which_way"),
        ],
        ..PLAIN
    },
    Defect {
        name: "app-access-anonymous-refusal-called-invalid-token",
        symptom: "an app with no token at all was told its token had been revoked, so the user looked for a token that did not exist instead of creating one",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "Some(S::UNAUTHORIZED | S::FORBIDDEN) if !has_token => AccessState::NoToken,",
            replace: "Some(S::UNAUTHORIZED | S::FORBIDDEN) if !has_token => AccessState::InvalidToken, // defect: no token read as a bad one",
        }],
        guards: &[
            app("models::tests::what_the_hub_answers_says_what_the_login_may_do"),
            app("models::tests::a_login_the_hub_turns_away_is_told_which_way"),
        ],
        ..PLAIN
    },
    Defect {
        name: "app-access-checks-the-repository-root",
        symptom: "the login check asked the Hub about the repository's root and the Hub's `main`, not the folder and commit the download reads, so a row that is one folder of a repository was checked against a file the download never fetches",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "resolve_url(hub, repo_id, revision, subfolder, \"config.json\");",
            replace: "resolve_url(hub, repo_id, None, None, \"config.json\"); // defect: the pin and folder are dropped",
        }],
        guards: &[app(
            "models::tests::an_account_that_may_download_is_told_so_with_its_name",
        )],
        ..PLAIN
    },
    Defect {
        name: "catalog-companion-follows-the-hub-main",
        symptom: "a catalog row's companion file was left to the Hub's `main`: the draft head tested with the abliterated build could be replaced by whatever the oQ4e repository holds next, and the app would pair it with weights it was never run against",
        revert: &[Mutation {
            path: "crates/lumen-server/src/catalog.rs",
            find: "revision: \"3eea042751cd296b7266628a8342c1749242e1fe\",",
            replace: "revision: \"main\", // defect: not pinned",
        }],
        guards: &[srv(
            "catalog::tests::a_companion_file_is_pinned_to_a_commit_and_named_plainly",
        )],
        ..PLAIN
    },
    Defect {
        name: "catalog-companion-names-the-wrong-file",
        symptom: "the abliterated build's companion named another file than the draft head, so the app downloaded a model's weights into the folder where the loader looks for `mtp.safetensors` and the build decoded at the plain speed",
        revert: &[Mutation {
            path: "crates/lumen-server/src/catalog.rs",
            find: "file: \"mtp.safetensors\",",
            replace: "file: \"model.safetensors\", // defect: not the draft head",
        }],
        guards: &[srv(
            "catalog::tests::a_companion_file_is_pinned_to_a_commit_and_named_plainly",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-companion-left-out-of-the-download",
        symptom: "the download of a row with a companion fetched the model's own files and stopped: the draft head never reached the folder and the build decoded at the plain speed with no word of why",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "fetch_companion(client, src, files, &target, repo_id, sizes.as_ref(), &tx).await?;",
            replace: "let _ = (src, files, sizes); // defect: the companion is never fetched",
        }],
        guards: &[app(
            "models::tests::a_download_takes_the_catalogs_companion_along",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-companion-failure-ignored",
        symptom: "a companion that could not be fetched was ignored: the download ended as done, wrote its marker and left a model that looks complete but decodes at the plain speed, and a retry had no failure to resume from",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "fetch_companion(client, src, files, &target, repo_id, sizes.as_ref(), &tx).await?;",
            replace: "let _ = fetch_companion(client, src, files, &target, repo_id, sizes.as_ref(), &tx).await; // defect: a failed companion is ignored",
        }],
        guards: &[app(
            "models::tests::a_missing_companion_fails_the_download_and_a_retry_fetches_only_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-companion-absence-passes-as-done",
        symptom: "the file loop skips a 404 as one of a model's optional metadata files; a companion the Hub did not have at its commit was skipped the same way, and the download finished without it",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "target.join(file).is_file(),",
            replace: "true, // defect: a missing companion is not checked",
        }],
        guards: &[
            app("models::tests::a_companion_the_hub_does_not_have_fails_the_download"),
            app(
                "models::tests::a_missing_companion_fails_the_download_and_a_retry_fetches_only_it",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "app-companion-fetched-from-the-models-repository",
        symptom: "the companion's URL was built from the model's own repository, so the app asked the gated repository for a draft head it does not hold and got a 404 the loop skips",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "repo_id: &c.repo,",
            replace: "repo_id, // defect: the model's own repository",
        }],
        guards: &[app(
            "models::tests::a_download_takes_the_catalogs_companion_along",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-companion-progress-under-its-own-repository",
        symptom: "the companion's progress events carried the companion repository's id, which no card listens for: the bar for the model stalled while its draft head came in, then jumped",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "repo_id: progress_id.into(),",
            replace: "repo_id: src.repo_id.into(), // defect: the file's repository, not the model's",
        }],
        occurrences: 4, // the four progress events of a file: start, chunk, kept and done
        guards: &[app(
            "models::tests::a_companion_lands_beside_the_model_from_its_own_repository",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-chat-image-left-out-of-its-message",
        symptom: "an image attached to a user message never reached the rendered prompt (the official `<|vision_start|><|image_pad|><|vision_end|>` block is what the placeholder expansion looks for), so a valid image request failed with a server error and, with images elsewhere in the conversation, the runs would have gone to the wrong images",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_chat.rs",
            find: "s.push_str(\"<|im_start|>user\\n\");\n            push_body(s, images, text, Trim::None);",
            replace: "s.push_str(\"<|im_start|>user\\n\");\n            push_body(s, 0, text, Trim::None); // defect: the images never lead their message",
        }],
        guards: &[mlx(
            "qwen4_chat::tests::images_lead_their_message_as_the_official_template_renders_them",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-chat-image-on-an-assistant-turn-is-dropped",
        symptom: "an image attached to an assistant turn was silently left out of the prompt while its placeholder run was still counted, so every later image was spliced onto the wrong run of image tokens",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_chat.rs",
            find: "ChatTurn::Assistant { .. } if images > 0 => {",
            replace: "ChatTurn::Assistant { .. } if false && images > 0 => { // defect: an image on an assistant turn is dropped",
        }],
        guards: &[mlx(
            "qwen4_chat::tests::an_assistant_message_takes_no_image",
        )],
        ..PLAIN
    },
    Defect {
        name: "smart-resize-rounds-a-half-away-from-the-even-multiple",
        symptom: "the resize followed Rust's rounding, which breaks a tie away from zero, where the processor it follows uses Python's, which breaks it to the even multiple: 1280x720 came out a whole 32-pixel row taller (736) than the reference (704), so the model saw a different grid than it was trained on",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen36_vision.rs",
            find: "(value / factor as f64).round_ties_even() as usize",
            replace: "(value / factor as f64).round() as usize /* defect: a tie goes away from zero */",
        }],
        guards: &[mlx(
            "qwen36_vision::tests::smart_resize_breaks_a_tie_to_the_even_multiple",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-image-pixels-normalized-as-the-upstream-file-says",
        symptom: "the 35B-A3B took its pixel normalization from `preprocessor_config.json` (0.5 / 0.5), under which it read 51 of 96 random five-letter codes exactly against 80 of 96 with CLIP's constants, so a checkpoint that happened to carry the upstream file read text in images far worse",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_exp/config.rs",
            find: "cfg.image_norm = if cfg.qwen4_moe {",
            replace: "cfg.image_norm = if false /* defect: the file wins */ {",
        }],
        guards: &[mlx(
            "qwen4_exp::tests::qwen4_moe_image_normalization_ignores_the_preprocessor_config",
        )],
        ..PLAIN
    },
    Defect {
        name: "unreadable-image-is-a-server-error",
        symptom: "bytes that were not an image (or one over the size limits) came back from the Qwen models and Gemma 4 as HTTP 500 \"image preprocessing failed\", which an SDK retries, instead of the client's 400",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/vision_image.rs",
            find: ".map_err(|why| unreadable(\"image\", why).into())",
            replace: ".map_err(|why| anyhow::anyhow!(\"image cannot be read: {why}\")) // defect: the client's file is a server error",
        }],
        guards: &[
            mlx("vision_image::tests::a_refused_image_is_the_clients_error"),
            mlx("gemma4_vision::tests::an_image_the_server_cannot_take_is_the_clients_error"),
        ],
        ..PLAIN
    },
    Defect {
        name: "image-without-a-tower-is-a-server-error",
        symptom: "an image sent to a Qwen or Gemma 4 server started without `LUMEN_VISION=1` was refused with HTTP 500, which an SDK retries, instead of a 400 that names the flag",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/vision_image.rs",
            find: "return Err(UnsupportedRequest(why.into()).into());",
            replace: "return Err(anyhow::anyhow!(why)); // defect: a 5xx",
        }],
        guards: &[
            mlx("vision_image::tests::a_refused_image_is_the_clients_error"),
            mlx("vision_image::tests::both_qwen_model_types_refuse_an_image_as_the_clients_error"),
            mlx("gemma4_vision::tests::an_image_the_server_cannot_take_is_the_clients_error"),
        ],
        ..PLAIN
    },
    Defect {
        name: "qwen35-words-its-own-image-refusal",
        symptom: "Qwen 3.5, 3.6 and 3.8 wrapped the refusal of an image in an error of their own, so the same broken file was a 400 from Qwen4 and Gemma 4 and a 500, which an SDK retries, from them",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_moe.rs",
            find: "                crate::qwen36_vision::prepare_image_with(encoded, tower.config(), norm)\n            })\n",
            replace: "                crate::qwen36_vision::prepare_image_with(encoded, tower.config(), norm)\n            })\n            .map_err(|e| anyhow!(\"image preprocessing failed: {e}\")) // defect: a 5xx\n",
        }],
        guards: &[mlx(
            "vision_image::tests::both_qwen_model_types_refuse_an_image_as_the_clients_error",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-image-tower-is-read-on-the-serving-thread",
        symptom: "every image sent to a Gemma 4 server came back as HTTP 500 \"There is no Stream(cpu, 0) in current thread\": the tower's weights were left lazy at load, and their read is bound to the loading thread while the engine encodes on its own",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_vision.rs",
            find: "            mlx_rs::transforms::eval(tower.weights()).context(\"read the Gemma 4 vision tower\")?;",
            replace: "            // defect: the tower stays lazy",
        }],
        guards: &[mlx(
            "gemma4_vision::tests::the_tower_encodes_on_a_thread_that_did_not_load_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-weights-are-read-on-the-serving-thread",
        symptom: "a Gemma 4 server started without the warm-up (`SKIP_WARMUP`, a setting of the app) answered every request, text or image, with HTTP 500 \"There is no Stream(cpu, 0) in current thread\": the weights were left lazy at load, and only the warm-up read them on the loading thread",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "            for batch in self.weights().chunks(256) {",
            replace: "            for batch in self.weights()[..0].chunks(256) { // defect: the trunk stays lazy",
        }],
        guards: &[mlx(
            "gemma4_backend::imp::tests::the_model_answers_on_a_thread_that_did_not_load_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-start-without-warmup-reads-no-weights",
        symptom: "the same failure from the engine's side: a start that skips the warm-up has to read the weights itself before it hands the model to the serving thread",
        revert: &[Mutation {
            path: "crates/lumen-server/src/engine.rs",
            find: "        backend.read_weights()\n    }\n\n    /// Run warmup",
            replace: "        let _ = backend; // defect: only the warm-up reads the weights\n        Ok(())\n    }\n\n    /// Run warmup",
        }],
        guards: &[srv_checkpoint(
            "engine::start_without_warmup::the_model_answers_on_another_thread",
        )],
        needs_checkpoint: true,
        extra: &["--ignored"],
        ..PLAIN
    },
    Defect {
        name: "gemma4-image-prompt-is-prefilled-in-one-pass",
        symptom: "a whole reply to a long prompt with an image fed the prompt to Gemma 4 in one pass, where the streamed reply and every prompt of text go in pieces: a peak the memory guard does not count, and an answer that could differ from the streamed one",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "                self.prefill_pieces(prompt_ids, cache, self.prefill_grid(), &runs, &soft)",
            replace: "                self.forward_last_token_with_soft(prompt_ids, cache, 0, &runs, &soft) // defect: one pass",
        }],
        guards: &[mlx(
            "gemma4_backend::imp::tests::a_whole_reply_feeds_an_image_prompt_in_pieces",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen35-weights-are-read-on-the-serving-thread",
        symptom: "a Qwen 3.5, 3.6 or 3.8 server started without the warm-up (`SKIP_WARMUP`, a setting of the app) answered every request with HTTP 500 \"There is no Stream(cpu, 0) in current thread\": the weights were left lazy at load, and only the warm-up read them on the loading thread",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_moe.rs",
            find: "            for batch in self.weights_to_read().chunks(256) {",
            replace: "            for batch in self.weights_to_read()[..0].chunks(256) { // defect: the trunk stays lazy",
        }],
        guards: &[mlx(
            "read_weights_tests::a_qwen35_answers_on_a_thread_that_did_not_load_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen35-draft-head-is-read-on-the-serving-thread",
        symptom: "the same failure in the draft head alone: a Qwen 3.8 started without the warm-up stopped at \"mtp prime: evaluate\"",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_moe.rs",
            find: "                block.arrays(&mut out);",
            replace: "                let _ = block; // defect: the head stays lazy",
        }],
        guards: &[mlx(
            "read_weights_tests::a_qwen35_answers_on_a_thread_that_did_not_load_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen35-draft-model-is-read-on-the-serving-thread",
        symptom: "the same failure in the separate draft model (`LUMEN_MLX_DRAFT_MODEL`), which the backend loads beside its own",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "            .chain(self.draft.as_ref().map(|d| &d.runner))",
            replace: "            .chain(self.draft.as_ref().map(|d| &d.runner).filter(|_| false)) // defect",
        }],
        guards: &[mlx(
            "read_weights_tests::a_qwen35_answers_on_a_thread_that_did_not_load_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen35-experts-on-disk-are-read-into-memory",
        symptom: "reading the weights at the start would also read the routed experts a Qwen MoE serves from disk (`LUMEN_MOE_EXPERT_CACHE_GB`), some 17 GB the pool is there to keep out of memory",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen3_5_moe.rs",
            find: "                layer.mlp.arrays(self.offload.is_none(), &mut out);",
            replace: "                layer.mlp.arrays(true, &mut out); // defect: the pool's experts too",
        }],
        guards: &[mlx(
            "read_weights_tests::experts_served_from_disk_are_not_read",
        )],
        ..PLAIN
    },
    Defect {
        name: "embedding-weights-are-read-on-the-serving-thread",
        symptom: "every /v1/embeddings request came back as HTTP 500 \"embedding service dropped reply\": the embedding model's weights were left lazy at load, its service runs on its own thread, and it has no warm-up that would have read them",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/embedding.rs",
            find: "            mlx_rs::transforms::eval(all.values()).context(\"read the embedding weights\")?;",
            replace: "            // defect: the weights stay lazy",
        }],
        guards: &[mlx(
            "read_weights_tests::an_embedding_model_answers_on_a_thread_that_did_not_load_it",
        )],
        ..PLAIN
    },
    Defect {
        name: "gemma4-image-place-counted-from-the-conversation",
        symptom: "a prompt with an image fed into a cache that already held text put the image's rows that many tokens too early, or left them out: the pieces were placed by the conversation, the image by the prompt",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/gemma4_moe.rs",
            find: "                    let piece = (from, &input_ids[from..end - base]);",
            replace: "                    let piece = (base + from, &input_ids[from..end - base]); // defect",
        }],
        guards: &[mlx(
            "gemma4_backend::imp::tests::a_whole_reply_feeds_an_image_prompt_in_pieces",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-plan-counts-an-image-tower-that-is-off",
        symptom: "the app's plan summed every safetensors file in the model folder, so the image tower (0.9 GB, never read without LUMEN_VISION=1) took its bytes out of the expert pool and the context",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "if vision_on(cfg) { w.vision } else { 0 }",
            replace: "w.vision /* defect: the tower counts while it is off */",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_plan_counts_the_image_tower_only_while_it_is_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-plan-ignores-an-image-tower-that-is-on",
        symptom: "with LUMEN_VISION=1 set, the app's plan left the tower's 0.9 GB out, so the context and the pool were sized on memory the tower then took at load",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "if vision_on(cfg) { w.vision } else { 0 }",
            replace: "if vision_on(cfg) { 0 } else { 0 } /* defect: the tower's bytes are never counted */",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_plan_counts_the_image_tower_only_while_it_is_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-plan-widens-the-image-tower-like-trunk-scales",
        symptom: "the tower's BF16 tensors fell into the trunk's count, which doubles BF16 because the server widens the trunk's scales; the tower is loaded as stored, so the plan took 0.9 GB more than the server holds",
        revert: &[Mutation {
            path: "crates/lumen-app/src/memory_plan/qwen4.rs",
            find: "if is_vision {",
            replace: "if false && is_vision { // defect: the tower is counted as trunk",
        }],
        guards: &[app(
            "memory_plan::tests::qwen4_plan_counts_the_image_tower_only_while_it_is_on",
        )],
        ..PLAIN
    },
    Defect {
        name: "app-qwen4-label-calls-a-checkpoint-with-a-tower-text-only",
        symptom: "a converted Qwen4 that carries its image tower was labeled \"(text)\" in the model list, so a user could not tell which downloaded build reads images",
        revert: &[Mutation {
            path: "crates/lumen-app/src/models.rs",
            find: "if qwen4_has_image_tower(&scan_dir) {",
            replace: "if false /* defect: the tower is never noticed */ {",
        }],
        guards: &[app(
            "models::tests::only_complete_converted_qwen4_text_models_are_launchable",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-chat-tool-result-image-stays-where-the-result-was",
        symptom: "a history puts tool results into call order, but the image count of a result stayed at the position the result moved from, so an image attached to one tool result was rendered on another's and the placeholder runs paired with the wrong images",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_chat.rs",
            find: "push_turn(&mut s, turn, images_on(turn_index))?;",
            replace: "{ let _ = turn_index; push_turn(&mut s, turn, images_on(at))?; } // defect: the count stays behind",
        }],
        guards: &[mlx(
            "qwen4_chat::tests::a_tool_result_takes_its_images_with_it_when_the_results_are_put_in_order",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-chat-image-on-an-assistant-turn-is-a-server-error",
        symptom: "an image attached to an assistant message was refused with HTTP 500, which an SDK retries, instead of the client's 400",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/qwen4_chat.rs",
            find: "return Err(UnsupportedRequest(\n                \"an image can only be attached to a system, user or tool message\".to_string(),\n            )\n            .into());",
            replace: "return Err(anyhow::anyhow!(\"an image can only be attached to a system, user or tool message\")); // defect: a 5xx",
        }],
        guards: &[mlx(
            "qwen4_chat::tests::an_assistant_message_takes_no_image",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-image-prompt-built-on-the-qwen3-template",
        symptom: "a Qwen4 image request without tools was rendered with the Qwen3 chat template, which has no reasoning-effort system block and a different thinking header, so the model saw a prompt it was not trained on around the picture, with no error to say so",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "let prompt = if self.qwen4_chat {\n            qwen4_chat::render_with_images(",
            replace: "let prompt = if false && self.qwen4_chat { // defect: the Qwen3 template\n            qwen4_chat::render_with_images(",
        }],
        guards: &[mlx(
            "tests::the_image_prompt_builders_use_the_qwen4_template_on_a_qwen4_backend",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-tool-image-prompt-built-on-the-qwen3-template",
        symptom: "a Qwen4 image request with tools, sent as a flat message list, was rendered with the Qwen3 tool template instead of Qwen4's, so the tools block and the thinking header the model was trained on were both wrong",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "let prompt_only = if self.qwen4_chat {\n            qwen4_chat::render_with_images(\n                PromptSource::Flat(messages),",
            replace: "let prompt_only = if false && self.qwen4_chat { // defect: the Qwen3 template\n            qwen4_chat::render_with_images(\n                PromptSource::Flat(messages),",
        }],
        guards: &[mlx(
            "tests::the_image_prompt_builders_use_the_qwen4_template_on_a_qwen4_backend",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-history-image-prompt-built-on-the-qwen3-template",
        symptom: "a Qwen4 image request with tool-call history was rendered with the Qwen3 tool template instead of Qwen4's, so the tools block, the tool-result turns and the thinking header the model was trained on were all wrong",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "let prompt_only = if self.qwen4_chat {\n            qwen4_chat::render_with_images(\n                PromptSource::History(turns),",
            replace: "let prompt_only = if false && self.qwen4_chat { // defect: the Qwen3 template\n            qwen4_chat::render_with_images(\n                PromptSource::History(turns),",
        }],
        guards: &[mlx(
            "tests::the_image_prompt_builders_use_the_qwen4_template_on_a_qwen4_backend",
        )],
        ..PLAIN
    },
    Defect {
        name: "qwen4-history-image-on-another-turn-is-a-server-error",
        symptom: "an image on a system or tool turn of a tool-calling request was refused with HTTP 500, which an SDK retries, instead of the client's 400",
        revert: &[Mutation {
            path: "crates/lumen-mlx/src/lib.rs",
            find: "return Err(anyhow::Error::new(crate::chat_io::UnsupportedRequest(",
            replace: "return Err(anyhow::Error::new(std::io::Error::other( // defect: a 5xx",
        }],
        guards: &[mlx(
            "tests::an_image_on_another_turn_than_the_users_is_a_client_error_on_the_history_path",
        )],
        ..PLAIN
    },
    Defect {
        name: "accept-error-ends-the-server",
        symptom: "the accept loop read `server.accept().await?`, and atomic_http returns an error \
                  for every failed accept (a client that left before it was accepted, no free file \
                  descriptor): one of them returned from main, so the whole server, model and all, \
                  exited with status 1 and no response to anyone",
        revert: &[Mutation {
            path: "crates/lumen-server/src/main.rs",
            find: "        let Some(accept) = listener::next_connection(server.accept(), &mut accept_failures).await\n        else {\n            continue;\n        };",
            replace: "        let accept = server.accept().await?; // defect: one failed accept ends main\n        let _ = &mut accept_failures;",
        }],
        guards: &[srv_plain(
            "listener::tests::main_asks_for_connections_through_next_connection",
        )],
        ..PLAIN
    },
    Defect {
        name: "accept-retried-without-a-pause",
        symptom: "after a failed accept the loop asked again at once, so a listener that keeps \
                  failing (no free file descriptor) spun a core and flooded the log",
        revert: &[Mutation {
            path: "crates/lumen-server/src/listener.rs",
            find: "            tokio::time::sleep(pause).await;",
            replace: "            // defect: no pause before the retry",
        }],
        guards: &[srv_plain(
            "listener::tests::a_failed_accept_is_a_pause_not_the_end",
        )],
        ..PLAIN
    },
    Defect {
        name: "accept-retry-spins-on-an-instant-failure",
        symptom: "the first pause after a failed accept was zero, so a listener that fails the \
                  instant it is asked retried without waiting at all",
        revert: &[Mutation {
            path: "crates/lumen-server/src/listener.rs",
            find: "const FIRST_PAUSE: Duration = Duration::from_millis(50);",
            replace: "const FIRST_PAUSE: Duration = Duration::ZERO; // defect: no first pause",
        }],
        guards: &[
            srv_plain("listener::tests::the_pause_is_never_zero"),
            srv_plain(
                "listener::tests::the_pause_grows_from_the_first_failure_and_stops_at_the_cap",
            ),
        ],
        ..PLAIN
    },
    Defect {
        name: "open-file-limit-left-at-the-app-default",
        symptom: "the server started with the 256 open files macOS gives a desktop app's child, so \
                  a few dozen clients and the mapped shards used them all and accept failed",
        revert: &[Mutation {
            path: "crates/lumen-server/src/main.rs",
            find: "    listener::raise_open_file_limit();",
            replace: "    // defect: the app's 256 open files stay",
        }],
        guards: &[srv_plain(
            "listener::tests::main_asks_for_connections_through_next_connection",
        )],
        ..PLAIN
    },
    Defect {
        name: "open-file-limit-asked-past-the-hard-limit",
        symptom: "the open-file request ignored the hard limit, so setrlimit refused it and the \
                  server kept the limit it was started with",
        revert: &[Mutation {
            path: "crates/lumen-server/src/listener.rs",
            find: "    let target = wanted.min(hard);",
            replace: "    let target = wanted; // defect: past the hard limit",
        }],
        guards: &[srv_plain(
            "listener::tests::the_limit_is_raised_only_when_it_is_too_low_and_never_past_the_hard_limit",
        )],
        ..PLAIN
    },
    Defect {
        name: "server-exit-status-thrown-away",
        symptom: "the app's reaper dropped the child's exit status (`let _ = child.wait()`): \
                  whether the server was killed for memory (SIGKILL), aborted (SIGABRT), crashed \
                  or returned an error was written down nowhere, only \"server exited \
                  unexpectedly\"",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server.rs",
            find: ".map_or(ExitCause::Unknown, ExitCause::of);",
            replace: ".map_or(ExitCause::Unknown, |_| ExitCause::Unknown); // defect: the status is thrown away",
        }],
        guards: &[app("server_exit::tests::the_reaper_keeps_the_exit_status")],
        ..PLAIN
    },
    Defect {
        name: "server-exit-code-lost",
        symptom: "an exit code was read as 0, so a server that returned an error from main \
                  (status 1) was logged as a clean exit",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server_exit.rs",
            find: "            (Some(code), _) => Self::Code(code),",
            replace: "            (Some(_), _) => Self::Code(0), // defect: the exit code is lost",
        }],
        guards: &[app(
            "server_exit::tests::a_status_is_read_as_a_code_or_as_the_signal_that_ended_the_process",
        )],
        ..PLAIN
    },
    Defect {
        name: "server-exit-tail-unbounded",
        symptom: "the stderr tail kept every line the server ever printed, growing for as long as \
                  it ran, in the memory of the app that is supposed to outlive it",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server_exit.rs",
            find: "        if self.lines.len() == TAIL_LINES {",
            replace: "        if false { // defect: the tail never drops a line",
        }],
        guards: &[app(
            "server_exit::tests::the_tail_keeps_the_last_lines_and_cuts_long_ones_on_a_character_boundary",
        )],
        ..PLAIN
    },
    Defect {
        name: "server-exit-tail-cut-inside-a-character",
        symptom: "a long stderr line was cut at a byte count, so a line of Korean text (three \
                  bytes a character) panicked the reaper at the moment the server died",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server_exit.rs",
            find: "line.chars().take(TAIL_LINE_CHARS).collect()",
            replace: "line[..line.len().min(TAIL_LINE_CHARS)].to_string() /* defect: cut by bytes */",
        }],
        guards: &[app(
            "server_exit::tests::the_tail_keeps_the_last_lines_and_cuts_long_ones_on_a_character_boundary",
        )],
        ..PLAIN
    },
    Defect {
        name: "server-exit-log-never-rolls",
        symptom: "server-exits.log was appended to forever, with stderr tails in it, instead of \
                  starting over past its size cap",
        revert: &[Mutation {
            path: "crates/lumen-app/src/server_exit.rs",
            find: "m.len() > LOG_CAP_BYTES",
            replace: "m.len() > u64::MAX /* defect: never rolls */",
        }],
        guards: &[app(
            "server_exit::tests::the_log_is_appended_to_and_started_over_past_its_cap",
        )],
        ..PLAIN
    },
];

/// The file a mutation edits.
fn file_for(m: &Mutation) -> PathBuf {
    repo_root().join(m.path)
}

/// Where pristine copies live while a mutation is applied.
///
/// This tool edits tracked source files, so an interrupted run must not be able
/// to leave one edited. [`Restore`]'s `Drop` covers normal returns and panics —
/// but not SIGTERM or SIGKILL, which is exactly what a CI timeout or an
/// impatient Ctrl-C sends. The journal survives those: the next run finds it and
/// puts the sources back before doing anything else.
fn journal_dir() -> PathBuf {
    repo_root().join("target/xtask-red-green-journal")
}

/// Journal entries are named after the file they back up, with separators
/// escaped, so the directory listing is its own index — no format to parse and
/// nothing that can be half-written.
fn journal_entry(journal: &Path, path: &Path) -> PathBuf {
    let rel = path.strip_prefix(repo_root()).unwrap_or(path);
    journal.join(rel.to_string_lossy().replace(['/', '\\'], "%"))
}

/// Put back anything a killed run left mutated. Returns how many files it
/// repaired.
fn repair_interrupted_run() -> std::io::Result<usize> {
    let dir = journal_dir();
    if !dir.exists() {
        return Ok(0);
    }
    let mut repaired = 0;
    for entry in std::fs::read_dir(&dir)? {
        let entry = entry?;
        let rel = entry.file_name().to_string_lossy().replace('%', "/");
        let target = repo_root().join(&rel);
        let pristine = std::fs::read_to_string(entry.path())?;
        if std::fs::read_to_string(&target).ok().as_deref() != Some(pristine.as_str()) {
            std::fs::write(&target, &pristine)?;
            eprintln!("restored {rel} from an interrupted run");
            repaired += 1;
        }
        std::fs::remove_file(entry.path())?;
    }
    let _ = std::fs::remove_dir(&dir);
    Ok(repaired)
}

/// Puts every touched file back when it goes out of scope, including on panic.
///
/// [`Restore::finish`] is the normal end: it puts the files back and then
/// compares each with its original byte for byte.
struct Restore {
    journal: PathBuf,
    /// Each file's text before the first mutation touched it.
    saved: Vec<(PathBuf, String)>,
}

impl Restore {
    fn new() -> Self {
        Self::journaled_in(journal_dir())
    }

    fn journaled_in(journal: PathBuf) -> Self {
        Self {
            journal,
            saved: Vec::new(),
        }
    }

    /// The file's current text. The first call for a file also keeps that
    /// text, and journals it, as the original to put back; a later call (a
    /// second mutation of the same file) keeps nothing, or the journal would
    /// hold the half-mutated text.
    fn keep(&mut self, path: &Path) -> std::io::Result<String> {
        let text = std::fs::read_to_string(path)?;
        if !self.saved.iter().any(|(p, _)| p == path) {
            // Journal first, mutate second — the reverse order would leave a
            // window where a kill loses the original.
            std::fs::create_dir_all(&self.journal)?;
            std::fs::write(journal_entry(&self.journal, path), &text)?;
            self.saved.push((path.to_path_buf(), text.clone()));
        }
        Ok(text)
    }

    /// Writes every original back and returns what could not be written. A
    /// file that could not be written keeps its journal entry, so the next run
    /// repairs it.
    fn put_back(&mut self) -> Vec<String> {
        let mut failed = Vec::new();
        for (path, text) in self.saved.drain(..) {
            if let Err(e) = std::fs::write(&path, &text) {
                failed.push(format!(
                    "could not restore {}: {e} — run `git checkout -- {}`",
                    path.display(),
                    path.display()
                ));
                continue;
            }
            let _ = std::fs::remove_file(journal_entry(&self.journal, &path));
        }
        let _ = std::fs::remove_dir(&self.journal);
        failed
    }

    /// Puts the files back and checks each against its original.
    fn finish(mut self) -> Result<(), String> {
        let originals = self.saved.clone();
        let mut failed = self.put_back();
        for (path, text) in &originals {
            match std::fs::read(path) {
                Ok(now) if now == text.as_bytes() => {}
                Ok(_) => failed.push(format!(
                    "{} differs from its original after the restore",
                    path.display()
                )),
                Err(e) => failed.push(format!("could not read {} back: {e}", path.display())),
            }
        }
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed.join("; "))
        }
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        for e in self.put_back() {
            eprintln!("!! {e}");
        }
    }
}

/// Everything about the working tree a guard run could have changed and git
/// can see: the status (untracked files included) and the full diff from
/// `HEAD`. Taken after the clean pass and compared after every entry, so a
/// mutated run that leaves anything behind — not only in the files it kept —
/// stops the run.
fn tree_fingerprint() -> Result<String, String> {
    let run = |args: &[&str]| {
        Command::new("git")
            .current_dir(repo_root())
            .args(args)
            .output()
            .map_err(|e| format!("git {}: {e}", args.join(" ")))
            .and_then(|o| {
                if o.status.success() {
                    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
                } else {
                    Err(format!(
                        "git {}: {}",
                        args.join(" "),
                        String::from_utf8_lossy(&o.stderr).trim()
                    ))
                }
            })
    };
    Ok(format!(
        "{}\n{}",
        run(&["status", "--porcelain", "-uall"])?,
        run(&["diff", "--binary", "HEAD"])?
    ))
}

#[derive(Debug, PartialEq)]
enum Verdict {
    Pass,
    Vacuous,
    AlreadyRed,
    Skip,
    /// The entry could not be checked: its mutation no longer applies, a guard
    /// matched no test, or the mutated source did not build. The run goes on.
    Error(String),
}

/// What runs one guard of a defect: the `cargo test` arguments and the
/// guard's environment. Two entries that share a guard share this, which is
/// how the clean pass runs each guard once.
type GuardRun = (Vec<&'static str>, &'static [(&'static str, &'static str)]);

fn guard_run(defect: &Defect, g: &Guard) -> GuardRun {
    let mut args = vec!["test", "-p", g.package];
    if !g.features.is_empty() {
        args.extend(["--features", g.features]);
    }
    if g.release {
        args.push("--release");
    }
    if g.lib_only {
        // lumen-server is a binary crate; it has no lib target.
        args.push("--lib");
    }
    if !g.test_target.is_empty() {
        args.extend(["--test", g.test_target]);
    }
    args.extend([g.filter, "--", "--test-threads=1", "--exact"]);
    args.extend(defect.extra);
    (args, g.env)
}

/// Why a guard gave no verdict.
#[derive(Debug, PartialEq)]
enum GuardError {
    /// The filter matched no test: a broken entry in this table, not a pass —
    /// that mistake would silently turn the whole run green.
    NoTest(String),
    /// The test binary did not run, almost always because the source did not
    /// build. On the clean tree that stops the run; with a mutation applied it
    /// only means the mutation proves nothing.
    DidNotRun(String),
    /// cargo could not be started at all.
    Spawn(String),
}

impl std::fmt::Display for GuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTest(m) | Self::DidNotRun(m) | Self::Spawn(m) => f.write_str(m),
        }
    }
}

/// Runs one guard: `Ok(true)` when it fails.
fn run_guard(filter: &str, (args, env): &GuardRun) -> Result<bool, GuardError> {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(repo_root()).args(args);
    // As `cargo xtask test` does: the disk KV tier would let one run's states
    // feed the next, which is state outside the tree that the restore check
    // cannot see.
    if std::env::var_os("LUMEN_KV_DISK").is_none() {
        cmd.env("LUMEN_KV_DISK", "0");
    }
    cmd.envs(env.iter().copied());
    let out = cmd
        .output()
        .map_err(|e| GuardError::Spawn(format!("spawn cargo: {e}")))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if stdout.contains("running 1 test") {
        return Ok(!out.status.success());
    }
    if stdout.contains("running 0 tests") {
        return Err(GuardError::NoTest(format!(
            "guard matched no test: {filter}"
        )));
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let first_error = stderr
        .lines()
        .find(|l| l.starts_with("error"))
        .unwrap_or("no test output");
    Err(GuardError::DidNotRun(format!(
        "guard did not run: {filter}: {first_error}"
    )))
}

/// Every distinct guard of `todo`, with the first entry that names it.
fn distinct_guards<'a>(todo: &[&'a Defect]) -> Vec<(&'a Defect, &'a Guard)> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for d in todo {
        for g in d.guards {
            if seen.insert(guard_run(d, g)) {
                out.push((*d, g));
            }
        }
    }
    out
}

/// How each guard does on the clean tree: `Ok(true)` red, `Ok(false)` green,
/// `Err` a guard that matched no test.
type CleanPass = BTreeMap<GuardRun, Result<bool, String>>;

/// Every distinct guard of `todo` on the clean tree, once each. `Err` stops the
/// run: the clean tree does not build, or cargo cannot be started.
///
/// Every guard runs — no short-circuit. "At least one guard went red" is too
/// weak a bar: a defect listing three guards where only one catches it would
/// report red→green while the other two are decoration.
fn clean_pass(label: &str, todo: &[&Defect]) -> Result<CleanPass, String> {
    let guards = distinct_guards(todo);
    println!(
        "{label}: {} distinct guards for {} entries",
        guards.len(),
        todo.len()
    );
    let mut clean = CleanPass::new();
    for (d, g) in guards {
        let run = guard_run(d, g);
        let started = Instant::now();
        let result = match run_guard(g.filter, &run) {
            Ok(red) => Ok(red),
            Err(GuardError::NoTest(e)) => Err(e),
            Err(e) => return Err(format!("{e} — on the clean tree")),
        };
        println!(
            "  {:<5} {:>6.1}s {}",
            match &result {
                Ok(false) => "green",
                Ok(true) => "RED",
                Err(_) => "ERROR",
            },
            started.elapsed().as_secs_f64(),
            g.filter
        );
        clean.insert(run, result);
    }
    Ok(clean)
}

fn apply(defect: &Defect, restore: &mut Restore) -> Result<(), String> {
    for m in defect.revert {
        if m.find.trim().is_empty() || m.replace.trim().is_empty() {
            return Err(format!(
                "{}: both sides of a mutation must be non-empty, or the reverse \
                 direction searches for the empty string. Use a sentinel comment \
                 instead of deleting.",
                defect.name
            ));
        }
        let path = file_for(m);
        let text = restore
            .keep(&path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let n = text.matches(m.find).count();
        if n != defect.occurrences {
            return Err(format!(
                "{}: expected {} occurrence(s) in {}, found {n} — the source moved, \
                 update xtask/src/red_green.rs",
                defect.name,
                defect.occurrences,
                path.display()
            ));
        }
        std::fs::write(&path, text.replace(m.find, m.replace))
            .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

/// One entry: its guards green on the clean tree (from `clean`), red with the
/// defect put back, and the tree as it was afterwards.
///
/// `Err` only when the run must stop: the tree could not be put back, or cargo
/// could not be started. Everything else wrong with the entry is a
/// [`Verdict::Error`].
fn check(defect: &Defect, clean: &CleanPass) -> Result<Verdict, String> {
    let mut red_already = Vec::new();
    for g in defect.guards {
        match clean.get(&guard_run(defect, g)) {
            Some(Ok(false)) => {}
            Some(Ok(true)) => red_already.push(g.filter),
            Some(Err(e)) => return Ok(Verdict::Error(e.clone())),
            None => return Ok(Verdict::Error(format!("{}: no clean run", g.filter))),
        }
    }
    if !red_already.is_empty() {
        for f in &red_already {
            eprintln!("  red on the clean tree: {f}");
        }
        return Ok(Verdict::AlreadyRed);
    }
    let mut restore = Restore::new();
    if let Err(e) = apply(defect, &mut restore) {
        restore.finish()?;
        return Ok(Verdict::Error(e));
    }
    let mut still_green = Vec::new();
    let mut error = None;
    for g in defect.guards {
        match run_guard(g.filter, &guard_run(defect, g)) {
            Ok(true) => {}
            Ok(false) => still_green.push(g.filter),
            Err(e) => {
                error = Some(e);
                break;
            }
        }
    }
    restore.finish()?;
    match error {
        Some(GuardError::Spawn(e)) => return Err(e),
        Some(e) => return Ok(Verdict::Error(e.to_string())),
        None => {}
    }
    if still_green.is_empty() {
        Ok(Verdict::Pass)
    } else {
        for f in &still_green {
            eprintln!("  VACUOUS guard (green with the defect reintroduced): {f}");
        }
        Ok(Verdict::Vacuous)
    }
}

/// This file, whose entry blocks `--changed` compares with the same file at
/// the merge base. Read from the working tree when it runs, not compiled in,
/// so a binary built before an edit still sees the edit.
const SOURCE_PATH: &str = "xtask/src/red_green.rs";

/// The entry blocks of a version of this file by name, and everything else
/// before the unit tests with comment-only and blank lines dropped — the
/// harness, whose change can alter any entry's verdict.
fn split_source(src: &str) -> (BTreeMap<String, String>, String) {
    let lines: Vec<&str> = src.lines().collect();
    let end_of_code = lines
        .iter()
        .rposition(|l| *l == "#[cfg(test)]")
        .unwrap_or(lines.len());
    let start = lines.iter().position(|l| l.starts_with("static DEFECTS"));
    let end = start.and_then(|s| (s..end_of_code).find(|&i| lines[i] == "];"));
    let mut blocks = BTreeMap::new();
    let mut harness = String::new();
    let mut block: Option<(String, String)> = None;
    for (i, line) in lines[..end_of_code].iter().enumerate() {
        let in_table = matches!((start, end), (Some(s), Some(e)) if i > s && i < e);
        if in_table {
            if *line == "    Defect {" {
                if let Some((name, text)) = block.take() {
                    blocks.insert(name, text);
                }
                block = Some((String::new(), String::new()));
            }
            if let Some((name, text)) = block.as_mut() {
                if name.is_empty()
                    && let Some(n) = line.trim_start().strip_prefix("name: \"")
                {
                    *name = n.split('"').next().unwrap_or_default().to_string();
                }
                text.push_str(line);
                text.push('\n');
                continue;
            }
        } else if let Some((name, text)) = block.take() {
            blocks.insert(name, text);
        }
        let code = line.trim();
        if !code.is_empty() && !code.starts_with("//") {
            harness.push_str(line);
            harness.push('\n');
        }
    }
    (blocks, harness)
}

/// What a change to this file means for the entries.
#[derive(Debug, PartialEq)]
enum TableHits {
    /// The harness changed, so every entry's verdict may differ.
    Harness,
    /// These entries are new or their blocks changed.
    Entries(BTreeSet<String>),
}

/// The entries `now` adds or changes against `base`.
fn table_changes(base: &str, now: &str) -> TableHits {
    let (base_blocks, base_harness) = split_source(base);
    let (now_blocks, now_harness) = split_source(now);
    if base_harness != now_harness {
        return TableHits::Harness;
    }
    TableHits::Entries(
        now_blocks
            .iter()
            .filter(|(name, text)| base_blocks.get(*name) != Some(*text))
            .map(|(name, _)| name.clone())
            .collect(),
    )
}

/// The files a guard's test could be written in: its integration-test target,
/// or the module files its test path names (`a::b::tests::t` → `src/a.rs`,
/// `src/a/b.rs`, `src/a/b/tests.rs` and their `mod.rs` forms; a test at the
/// crate root → `src/lib.rs` / `src/main.rs`).
fn guard_files(g: &Guard, dir: &str) -> Vec<String> {
    if !g.test_target.is_empty() {
        let t = g.test_target;
        return vec![
            format!("{dir}/tests/{t}.rs"),
            format!("{dir}/tests/{t}/main.rs"),
        ];
    }
    let mut segs: Vec<&str> = g.filter.split("::").collect();
    segs.pop();
    let mut out = Vec::new();
    if segs.first().is_none_or(|s| *s == "tests") {
        out.push(format!("{dir}/src/lib.rs"));
        out.push(format!("{dir}/src/main.rs"));
    }
    for k in 1..=segs.len() {
        let m = segs[..k].join("/");
        out.push(format!("{dir}/src/{m}.rs"));
        out.push(format!("{dir}/src/{m}/mod.rs"));
    }
    out
}

/// Whether a change to `files` touches `d`: a file it mutates or a file its
/// guard's test lives in. `dirs` maps a package to its directory.
fn touches(d: &Defect, files: &BTreeSet<String>, dirs: &BTreeMap<String, String>) -> bool {
    d.revert.iter().any(|m| files.contains(m.path))
        || d.guards.iter().any(|g| {
            dirs.get(g.package)
                .is_some_and(|dir| guard_files(g, dir).iter().any(|f| files.contains(f)))
        })
}

/// The entries `--changed=REV` runs, and a line saying why; `None` is all.
fn changed_selection(rev: &str) -> Result<(String, Option<BTreeSet<&'static str>>), String> {
    let cs = changes::ChangeSet::collect(rev)?;
    let head = format!(
        "--changed: {} file(s) changed since {} (merge base of {rev} and HEAD)",
        cs.files.len(),
        cs.short_base()
    );
    if let Some(f) = cs.files.iter().find(|f| changes::is_build_input(f)) {
        return Ok((format!("{head}; {f} is a build input → every entry"), None));
    }
    let mut names = BTreeSet::new();
    if cs.files.contains(SOURCE_PATH) {
        let base = changes::show(&cs.base, SOURCE_PATH).unwrap_or_default();
        let now = std::fs::read_to_string(repo_root().join(SOURCE_PATH))
            .map_err(|e| format!("read {SOURCE_PATH}: {e}"))?;
        match table_changes(&base, &now) {
            TableHits::Harness => {
                return Ok((format!("{head}; the harness changed → every entry"), None));
            }
            TableHits::Entries(hit) => {
                names.extend(DEFECTS.iter().map(|d| d.name).filter(|n| hit.contains(*n)));
            }
        }
    }
    let dirs = changes::dirs(&changes::workspace_packages()?);
    names.extend(
        DEFECTS
            .iter()
            .filter(|d| touches(d, &cs.files, &dirs))
            .map(|d| d.name),
    );
    Ok((head, Some(names)))
}

const USAGE: &str = "usage: cargo xtask red-green [--list] [--changed[=REV]] [--checkpoint] [NAME…] — \
     the options narrow the entries; --list prints them instead of checking them";

pub fn main(mut args: Vec<String>) -> ExitCode {
    // Before anything else, including --list: a tree left dirty by a killed run
    // must not survive a subsequent invocation, whatever that invocation was.
    match repair_interrupted_run() {
        Ok(0) => {}
        Ok(n) => eprintln!("repaired {n} file(s) left behind by an interrupted run\n"),
        Err(e) => {
            eprintln!("could not repair a previous run: {e}");
            eprintln!("check `git status` before trusting this run");
            return ExitCode::FAILURE;
        }
    }

    let list = args.iter().any(|a| a == "--list");
    args.retain(|a| a != "--list");
    let changed = changes::take_flag(&mut args);
    let checkpoint_only = args.iter().any(|a| a == "--checkpoint");
    args.retain(|a| a != "--checkpoint");
    let have_checkpoint = std::env::var_os("LUMEN_GEMMA4_MODEL_DIR").is_some();
    if checkpoint_only && !have_checkpoint && !list {
        eprintln!(
            "--checkpoint runs the entries that load a real checkpoint; set \
             LUMEN_GEMMA4_MODEL_DIR to the checkpoint's directory"
        );
        return ExitCode::from(2);
    }

    let wanted: BTreeSet<&str> = args.iter().map(String::as_str).collect();
    for name in &wanted {
        if name.starts_with('-') {
            eprintln!("unknown option {name:?}\n{USAGE}");
            return ExitCode::from(2);
        }
        if !DEFECTS.iter().any(|d| d.name == *name) {
            eprintln!("no such defect {name:?}; try `cargo xtask red-green --list`");
            return ExitCode::from(2);
        }
    }
    let mut todo: Vec<&Defect> = DEFECTS
        .iter()
        .filter(|d| wanted.is_empty() || wanted.contains(d.name))
        .filter(|d| !checkpoint_only || d.needs_checkpoint)
        .collect();
    if let Some(rev) = &changed {
        match changed_selection(rev) {
            Ok((why, selected)) => {
                println!("{why}");
                if let Some(selected) = selected {
                    todo.retain(|d| selected.contains(d.name));
                }
                println!(
                    "  {} entries selected. A guard can depend on files its entry does not \
                     name, so this narrows the run; the full run is the proof.\n",
                    todo.len()
                );
            }
            Err(e) => {
                eprintln!("--changed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    // After the selection, so `--list --changed` shows what a run would check.
    if list {
        for d in &todo {
            println!("{:<28} {}", d.name, d.symptom);
        }
        return ExitCode::SUCCESS;
    }
    if todo.is_empty() {
        println!("nothing to check");
        return ExitCode::SUCCESS;
    }

    let runnable: Vec<&Defect> = todo
        .iter()
        .copied()
        .filter(|d| have_checkpoint || !d.needs_checkpoint)
        .collect();
    let stop = |e: String| {
        eprintln!("  FATAL {e}");
        eprintln!("  stopping — check `git status` before anything else");
        ExitCode::FAILURE
    };
    let clean = match clean_pass("clean tree", &runnable) {
        Ok(c) => c,
        Err(e) => return stop(e),
    };
    let fingerprint = match tree_fingerprint() {
        Ok(f) => f,
        Err(e) => return stop(e),
    };

    let mut results = Vec::new();
    for d in &todo {
        println!("→ {}", d.name);
        let started = Instant::now();
        let verdict = if d.needs_checkpoint && !have_checkpoint {
            Ok(Verdict::Skip)
        } else {
            check(d, &clean)
        };
        let verdict = verdict.and_then(|v| match tree_fingerprint() {
            Ok(f) if f == fingerprint => Ok(v),
            Ok(_) => Err(format!(
                "the working tree changed while checking {} — `git status` and \
                 `git diff` show what the run left behind",
                d.name
            )),
            Err(e) => Err(e),
        });
        match verdict {
            Ok(v) => {
                let secs = started.elapsed().as_secs_f64();
                match &v {
                    Verdict::Pass => println!("  PASS ({secs:.1}s)"),
                    Verdict::Vacuous => println!("  NO-OP ({secs:.1}s)"),
                    Verdict::AlreadyRed => println!("  BROKEN"),
                    Verdict::Skip => println!("  SKIP"),
                    Verdict::Error(e) => eprintln!("  ERROR {e}"),
                }
                results.push((v, *d));
            }
            Err(e) => return stop(e),
        }
    }

    // Green was proved before the first mutation; prove it again after the
    // last, so a run that left state outside the tree behind (a cache, a file
    // under target/) shows here rather than as a later entry's false PASS.
    let after = match clean_pass("\nclean tree again", &runnable) {
        Ok(c) => c,
        Err(e) => return stop(e),
    };
    let turned: Vec<&str> = distinct_guards(&runnable)
        .into_iter()
        .filter(|(d, g)| {
            let run = guard_run(d, g);
            clean.get(&run) != after.get(&run)
        })
        .map(|(_, g)| g.filter)
        .collect();

    let width = todo.iter().map(|d| d.name.len()).max().unwrap_or(0);
    println!("\n{}", "=".repeat(78));
    let mut bad = 0;
    for (v, d) in &results {
        let note = match v {
            Verdict::Pass => "red→green",
            Verdict::Vacuous => "GUARD IS VACUOUS",
            Verdict::AlreadyRed => "ALREADY RED",
            Verdict::Skip => "skipped (set LUMEN_GEMMA4_MODEL_DIR)",
            Verdict::Error(_) => "ERROR (see above)",
        };
        println!("{:<width$}  {note}", d.name, width = width);
        if !matches!(v, Verdict::Pass | Verdict::Skip) {
            bad += 1;
        }
    }
    for f in &turned {
        println!("guard changed its result between the first and the last clean run: {f}");
    }
    let ok = results.iter().filter(|(v, _)| *v == Verdict::Pass).count();
    let skipped = results.iter().filter(|(v, _)| *v == Verdict::Skip).count();
    let errors = results
        .iter()
        .filter(|(v, _)| matches!(v, Verdict::Error(_)))
        .count();
    print!("\n{ok}/{} verified red→green", results.len());
    if skipped > 0 {
        print!(", {skipped} skipped");
    }
    if errors > 0 {
        print!(", {errors} could not be checked");
    }
    println!();

    if bad > 0 || !turned.is_empty() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn defect(name: &'static str) -> &'static Defect {
        DEFECTS
            .iter()
            .find(|d| d.name == name)
            .expect("an entry in the table")
    }

    /// A scratch directory of its own per test, so two tests never share files.
    fn scratch(test: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("xtask-red-green-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Every mutation names a file that exists; a wrong path used to show only
    /// when red-green reached that entry.
    #[test]
    fn every_mutation_names_a_file_that_exists() {
        for d in DEFECTS {
            for m in d.revert {
                assert!(file_for(m).is_file(), "{}: {}", d.name, m.path);
            }
        }
    }

    /// Entries that share a guard share its clean run; the same guard with
    /// different libtest arguments is a different run.
    #[test]
    fn a_guard_shared_by_entries_runs_once_on_the_clean_tree() {
        const G: &[Guard] = &[core("a::tests::x"), core("a::tests::y")];
        const ONE: Defect = Defect {
            name: "one",
            guards: G,
            ..PLAIN
        };
        const TWO: Defect = Defect {
            name: "two",
            guards: &[core("a::tests::y")],
            ..PLAIN
        };
        const IGNORED: Defect = Defect {
            name: "ignored",
            guards: &[core("a::tests::y")],
            extra: &["--ignored"],
            ..PLAIN
        };
        let runs: Vec<&str> = distinct_guards(&[&ONE, &TWO, &IGNORED])
            .iter()
            .map(|(d, g)| {
                if d.name == "ignored" {
                    "y --ignored"
                } else {
                    g.filter
                }
            })
            .collect();
        assert_eq!(runs, ["a::tests::x", "a::tests::y", "y --ignored"]);
    }

    /// The restore puts every file back as it was before the first mutation —
    /// also a file mutated twice — and leaves no journal behind.
    #[test]
    fn a_restore_puts_every_file_back_and_proves_it() {
        let dir = scratch("restore");
        let (a, b) = (dir.join("a.rs"), dir.join("b.rs"));
        std::fs::write(&a, "fn a() {}\n").unwrap();
        std::fs::write(&b, "fn b() {}\n").unwrap();
        let journal = dir.join("journal");
        let mut restore = Restore::journaled_in(journal.clone());
        restore.keep(&a).unwrap();
        std::fs::write(&a, "fn a() { first }\n").unwrap();
        assert_eq!(restore.keep(&a).unwrap(), "fn a() { first }\n");
        std::fs::write(&a, "fn a() { second }\n").unwrap();
        restore.keep(&b).unwrap();
        std::fs::write(&b, "fn b() { mutated }\n").unwrap();
        assert_eq!(
            std::fs::read_dir(&journal).unwrap().count(),
            2,
            "one journal entry a file, holding its original"
        );
        restore.finish().unwrap();
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "fn a() {}\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "fn b() {}\n");
        assert!(!journal.exists(), "the journal goes with a clean restore");

        // A panic between the mutation and `finish` still restores.
        let r = std::panic::catch_unwind(|| {
            let mut restore = Restore::journaled_in(journal.clone());
            restore.keep(&a).unwrap();
            std::fs::write(&a, "broken").unwrap();
            panic!("a guard run panicked");
        });
        assert!(r.is_err());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "fn a() {}\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file that cannot be written back is reported, not passed over, and
    /// keeps its journal entry for the next run to repair.
    #[cfg(unix)]
    #[test]
    fn a_restore_that_cannot_write_says_so() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("readonly");
        let a = dir.join("a.rs");
        std::fs::write(&a, "fn a() {}\n").unwrap();
        let journal = dir.join("journal");
        let mut restore = Restore::journaled_in(journal.clone());
        restore.keep(&a).unwrap();
        std::fs::write(&a, "mutated").unwrap();
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o444)).unwrap();
        let writable = std::fs::OpenOptions::new().write(true).open(&a).is_ok();
        let result = restore.finish();
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o644)).unwrap();
        if writable {
            // Root ignores the mode, so there is no unwritable file to test with.
            eprintln!("skipped: this user can write a read-only file");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let err = result.unwrap_err();
        assert!(err.contains("could not restore"), "{err}");
        assert!(err.contains("differs from its original"), "{err}");
        assert_eq!(std::fs::read_dir(&journal).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A guard's test is looked for in the files its module path names.
    #[test]
    fn a_guard_is_found_in_the_files_its_test_path_names() {
        let lib = guard_files(&core("a::b::tests::t"), "crates/c");
        for f in [
            "crates/c/src/a.rs",
            "crates/c/src/a/b.rs",
            "crates/c/src/a/b/mod.rs",
            "crates/c/src/a/b/tests.rs",
        ] {
            assert!(lib.contains(&f.to_string()), "{f} in {lib:?}");
        }
        assert!(!lib.contains(&"crates/c/src/lib.rs".to_string()));
        let root = guard_files(&core("tests::t"), "crates/c");
        assert!(root.contains(&"crates/c/src/lib.rs".to_string()));
        let target = guard_files(&srv_test("wire", "t"), "crates/s");
        assert_eq!(
            target,
            ["crates/s/tests/wire.rs", "crates/s/tests/wire/main.rs"]
        );
    }

    /// An entry is touched by the file it mutates or the file its guard is in,
    /// and by nothing else.
    #[test]
    fn an_entry_is_touched_by_its_file_or_its_guards_file() {
        let d = defect("lark-opener");
        let dirs: BTreeMap<String, String> =
            [("lumen-mlx".to_string(), "crates/lumen-mlx".to_string())].into();
        let touched = |files: &[&str]| {
            let files: BTreeSet<String> = files.iter().map(|f| f.to_string()).collect();
            touches(d, &files, &dirs)
        };
        assert!(touched(&["crates/lumen-mlx/src/grammar.rs"]));
        assert!(touched(&["crates/lumen-mlx/src/grammar/tests.rs"]));
        assert!(!touched(&[
            "crates/lumen-mlx/src/gemma4_moe.rs",
            "docs/x.md"
        ]));
    }

    /// The table is read back from this file's own source: every entry, by
    /// name, and nothing else.
    #[test]
    fn every_entry_block_is_found_in_the_source() {
        let source = std::fs::read_to_string(repo_root().join(SOURCE_PATH)).unwrap();
        let (blocks, harness) = split_source(&source);
        assert_eq!(blocks.len(), DEFECTS.len());
        for d in DEFECTS {
            assert!(blocks.contains_key(d.name), "{}", d.name);
        }
        assert!(harness.contains("fn check(defect"));
        assert!(!harness.contains("fn every_entry_block_is_found_in_the_source"));
    }

    /// A changed or added block selects its entry; a code change outside the
    /// table is the harness and selects every entry; comments and the unit
    /// tests select nothing.
    #[test]
    fn a_changed_block_selects_its_entry_and_the_harness_selects_all() {
        let base = "use x;\nstatic DEFECTS: &[Defect] = &[\n    Defect {\n        name: \"a\",\n        \
                    symptom: \"s\",\n    },\n    Defect {\n        name: \"b\",\n    },\n];\n\
                    fn check() {}\n";
        let entries =
            |names: &[&str]| TableHits::Entries(names.iter().map(|n| n.to_string()).collect());
        assert_eq!(table_changes(base, base), entries(&[]));
        let edited = base.replace("symptom: \"s\"", "symptom: \"t\"");
        assert_eq!(table_changes(base, &edited), entries(&["a"]));
        let added = base.replace("];\n", "    Defect {\n        name: \"c\",\n    },\n];\n");
        assert_eq!(table_changes(base, &added), entries(&["c"]));
        let commented = base.replace("fn check", "// why\n\nfn check");
        assert_eq!(table_changes(base, &commented), entries(&[]));
        let tests = format!("{base}#[cfg(test)]\nmod tests {{ fn t() {{}} }}\n");
        assert_eq!(table_changes(base, &tests), entries(&[]));
        let harness = base.replace("fn check() {}", "fn check() { x }");
        assert_eq!(table_changes(base, &harness), TableHits::Harness);
        assert_eq!(
            table_changes("", base),
            TableHits::Harness,
            "no file at the base"
        );
    }
}
