//! Non-feature-gated chat I/O data types.
//!
//! Lives outside `gemma4_response` / `gemma4_tools` (both `#[cfg(feature =
//! "mlx-native")]`) so the lumen-server engine can use these structs as the
//! universal `Backend::chat` return / argument shape regardless of which
//! features the binary was compiled with.
//!
//! The pure-data structs have no Metal / MLX dependency — only the
//! tokenizer-driven *parsers* and *renderers* that produce / consume them
//! sit behind feature gates.

use serde_json::Value as JsonValue;

/// One parsed function call extracted from a backend's output (e.g. Gemma 4
/// `<|tool_call>call:NAME{...}<tool_call|>` block).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    /// Canonicalized JSON arguments. HTTP layer re-encodes this to the
    /// wire format each spec demands:
    /// - OpenAI: `function.arguments` is a JSON-encoded **string**
    /// - Anthropic: `input` is the raw JSON **object**
    pub arguments: JsonValue,
}

/// Structured chat output — visible reply text, optional reasoning block,
/// and any tool calls the model emitted. Backends without tool-call demux
/// (legacy Candle, Qwen 3.5 family at Phase 1.3) return empty `tool_calls`.
#[derive(Debug, Clone, Default)]
pub struct ParsedResponse {
    pub visible: String,
    pub reasoning: String,
    pub tool_calls: Vec<ParsedToolCall>,
    /// Why decoding stopped. The parsers that build a response cannot know, so
    /// they leave the default; the decode loop that fed them sets it through
    /// [`Self::stopped`].
    pub stop: StopCause,
    /// A tool call was still open when decoding stopped: it is not in
    /// `tool_calls`, though its start may already be on the stream. Set too for
    /// a run of the same call that a runaway guard ended.
    pub cut_call: bool,
}

impl ParsedResponse {
    /// `self` with its [`StopCause`] filled in. For the decode loops: a loop
    /// learns why it stopped only after the parser has built the response.
    pub fn stopped(self, stop: StopCause) -> Self {
        Self { stop, ..self }
    }

    /// Whether the turn reports its tool calls as its finish (`tool_calls` /
    /// `tool_use`). Not when the budget cut a call short: the calls before it
    /// are not the whole turn, and the cut one's partial arguments may
    /// already be on the stream, so the client is told the turn was cut
    /// (`length` / `max_tokens`). A budget that ran out after the last call
    /// closed still reports the calls.
    pub fn reports_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty() && !(self.cut_call && self.stop == StopCause::MaxTokens)
    }
}

/// Why a decode loop stopped producing tokens.
///
/// The HTTP layer needs this to tell a finished answer (OpenAI
/// `finish_reason: "stop"`, Anthropic `stop_reason: "end_turn"`) from one the
/// token budget cut off (`"length"` / `"max_tokens"`). Agent clients use the
/// second to ask for the rest of an answer; without it a truncated reply looks
/// complete.
///
/// It records only what the decode loop knows. A tool call, a client stop
/// sequence and a `response_format` trim are all decided above the backend and
/// take precedence there.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StopCause {
    /// The model ended its turn: it produced an end-of-turn token, or the loop
    /// ended the turn on its behalf before the budget ran out (one completed
    /// call under `parallel_tool_calls: false`, a runaway or thinking-budget
    /// guard). This is the default, so a path that does not report a cause
    /// answers exactly as every response did before the field existed.
    #[default]
    EndOfTurn,
    /// The loop used its whole `max_new_tokens` budget and the model never
    /// ended its turn. Reasoning tokens count against the same budget, so a cut
    /// inside the thinking block is this too. So is a Qwen4 reply that a runaway
    /// guard ends before its answer began, inside a tool call or inside a
    /// `response_format` value: the client must not take any of these for a
    /// whole one.
    MaxTokens,
}

impl StopCause {
    /// Why a loop that produced `generated` under a budget of `max_new_tokens`
    /// stopped. `ends_turn` is the model's end-of-turn (EOS) token set: the
    /// tokens the loop stops on.
    ///
    /// Every decode loop goes through this one rule. It reads the tokens
    /// rather than which `break` fired, so a loop with several exits cannot
    /// report them inconsistently. Any end-of-turn token counts, not only the
    /// last one: the n-gram speculative loop commits a verified pair before
    /// checking either half, so an EOS can sit one token from the end. A model
    /// that ends its turn on the last token the budget allowed has finished, so
    /// that case is `EndOfTurn` and not a cut.
    pub fn after_decode(generated: &[u32], max_new_tokens: usize, ends_turn: &[u32]) -> Self {
        if generated.iter().any(|t| ends_turn.contains(t)) {
            Self::EndOfTurn
        } else if generated.len() >= max_new_tokens {
            Self::MaxTokens
        } else {
            Self::EndOfTurn
        }
    }
}

/// A request a backend cannot serve because of what it asks for (a field the backend does not
/// implement, an input it does not read), as opposed to a failure while serving it. It is the
/// client's to fix, so the HTTP layer answers 400 and an SDK does not retry it as a 5xx.
#[derive(Debug)]
pub struct UnsupportedRequest(pub String);

impl std::fmt::Display for UnsupportedRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UnsupportedRequest {}

/// One tool surface the model is allowed to invoke. Used by chat-template
/// renderers (e.g. Gemma 4 `format_function_declaration` → tokenized
/// `<|tool>declaration:NAME{...}<tool|>` blocks). Intentionally independent
/// of `lumen-server`'s OpenAI / Anthropic `Tool` enums so this crate stays
/// API-agnostic.
#[derive(Debug, Clone)]
pub struct ToolDef<'a> {
    pub name: &'a str,
    pub description: Option<&'a str>,
    /// JSON Schema describing the function arguments. Backend-specific
    /// renderers walk this Value to produce the wire format.
    pub parameters: Option<&'a JsonValue>,
    /// Optional response schema — Gemma 4's template supports a
    /// `response:{...}` block when present. Rare in practice (the OpenAI
    /// / Anthropic specs don't expose this directly).
    pub response: Option<&'a JsonValue>,
}

/// Structured chat turn used by the tool-aware backend path. Carries the
/// extra fields (`tool_calls`, `tool_call_id`) that the legacy `(role,
/// content)` shape can't represent. The chat-template renderer groups a
/// `Assistant{ tool_calls }` followed by N `Tool{ tool_call_id, ... }`
/// turns into a single model turn per the canonical Gemma 4 layout.
#[derive(Debug, Clone)]
pub enum ChatTurn<'a> {
    System(&'a str),
    User(&'a str),
    Assistant {
        /// Visible text. May be empty when `tool_calls` is non-empty.
        text: &'a str,
        /// Tool calls the assistant emitted on this turn (in order).
        tool_calls: &'a [AssistantToolCall<'a>],
    },
    /// Tool execution result coming back from the client. Always follows
    /// (in input order) the Assistant turn that issued the matching
    /// `tool_call_id`.
    Tool {
        /// Matches `AssistantToolCall::id` from the prior assistant turn.
        tool_call_id: &'a str,
        /// Optional function name — clients may or may not send it.
        /// Renderers that need the name resolve via `tool_call_id` lookup
        /// against the preceding assistant's `tool_calls`.
        name: Option<&'a str>,
        /// Raw tool output. The renderer is responsible for any
        /// model-specific wrapping (Gemma 4 puts this inside
        /// `<|tool_response>response:NAME{value:<|"|>...<|"|>}<tool_response|>`).
        content: &'a str,
    },
}

/// One historical tool call attached to an `Assistant` turn — used when
/// the client is replaying a prior turn whose assistant message issued
/// tool calls. Mirrors `ParsedToolCall` but borrows its fields rather than
/// owning them (the surrounding request keeps them alive).
#[derive(Debug, Clone)]
pub struct AssistantToolCall<'a> {
    pub id: &'a str,
    pub name: &'a str,
    /// Parsed JSON arguments. The OpenAI wire format ships these as a
    /// JSON-encoded string; engine.rs deserializes before constructing
    /// the borrow.
    pub arguments: &'a JsonValue,
}

/// `turns` with each run of tool results in the order of the calls they
/// answer.
///
/// The renderers pair a result with a call by position: Qwen's template never
/// reads `tool_call_id`, and Gemma's puts the next result after each call. A
/// client that runs parallel calls may send their results in the order they
/// finished, and then the model read each result as the answer to another
/// call. The run of `Tool` turns right after an `Assistant` turn is sorted by
/// that turn's call ids; a result whose id names none of them keeps its place
/// among the others after the rest. Only `Tool` turns move, and only within
/// their run, so anything indexed by the other turns (their images) still
/// lines up; what is indexed by a `Tool` turn moves with it, by
/// [`tool_result_order`]. Borrowed when nothing moves.
pub fn tool_results_in_call_order<'t, 'a>(
    turns: &'t [ChatTurn<'a>],
) -> std::borrow::Cow<'t, [ChatTurn<'a>]> {
    match tool_result_order(turns) {
        None => std::borrow::Cow::Borrowed(turns),
        Some(order) => std::borrow::Cow::Owned(order.iter().map(|&i| turns[i].clone()).collect()),
    }
}

/// [`tool_results_in_call_order`] as a permutation: position `p` of the ordered turns holds
/// `turns[order[p]]`. `None` when nothing moves. For what is indexed by turn alongside them (a
/// `Tool` turn's images), which has to move with its turn.
pub fn tool_result_order(turns: &[ChatTurn<'_>]) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..turns.len()).collect();
    for (i, turn) in turns.iter().enumerate() {
        let ChatTurn::Assistant { tool_calls, .. } = turn else {
            continue;
        };
        let end = i
            + 1
            + turns[i + 1..]
                .iter()
                .take_while(|t| matches!(t, ChatTurn::Tool { .. }))
                .count();
        let rank = |j: &usize| match &turns[*j] {
            ChatTurn::Tool { tool_call_id, .. } => tool_calls
                .iter()
                .position(|c| c.id == *tool_call_id)
                .unwrap_or(usize::MAX),
            _ => usize::MAX,
        };
        order[i + 1..end].sort_by_key(rank);
    }
    order
        .iter()
        .enumerate()
        .any(|(at, &from)| at != from)
        .then_some(order)
}

/// What a chat request renders its prompt from: the flat `(role, content)`
/// pairs, or the structured turns a tool-history request needs.
///
/// Lets one route carry either shape to the point where they genuinely differ
/// — the renderer, the prefix-cache key, the cached head — instead of keeping a
/// twin of the whole route per shape. It never converts one into the other:
/// the two render differently and key the cache differently, so a flat request
/// is not a one-turn history.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PromptSource<'m, 't> {
    Flat(&'m [(String, String)]),
    History(&'m [ChatTurn<'t>]),
}

/// Phase 1.6c: streaming events emitted from the backend's decode loop
/// up to the engine. Replaces the old `Fn(&str)` text-only callback so
/// backends can also signal "I just parsed the name of a tool call"
/// before the full tool-call body is produced, shaving 200-400ms off
/// the time-to-first-tool-call-chunk for clients (Claude Code, Cursor,
/// Aider, etc.) that render a "🔧 calling <name>..." indicator.
///
/// The id is NOT emitted by the backend — the HTTP layer assigns
/// wire ids (`call_…` / `toolu_…`) when relaying to SSE.
#[derive(Debug, Clone)]
pub enum BackendStreamEvent<'a> {
    /// Visible-text delta (the assistant's natural-language reply).
    Text(&'a str),
    /// Reasoning-channel delta (Gemma 4 `<|channel>thought\n…<channel|>`
    /// block content, etc.). Emitted separately from `Text` so the HTTP
    /// layer can wrap with `<think>…</think>` (Ayla-style text tag) AND
    /// populate the OpenAI `delta.reasoning` field — keeping the two
    /// channels disambiguated for downstream clients.
    Reasoning(&'a str),
    /// Backend's parser has identified the start of a tool call —
    /// it's seen `call:NAME{` and accumulated `NAME`. Args body is
    /// not yet known.
    ToolCallStart { name: &'a str },
    /// A piece of the open call's `arguments` JSON, in order. Only a backend
    /// that streams arguments sends these (Qwen); the pieces of one call add
    /// up to the arguments the finished response carries.
    ToolCallArgs { fragment: &'a str },
    /// The open call is complete. Sent after its last [`Self::ToolCallArgs`].
    ToolCallEnd,
}

/// Phase 1.6: normalized tool-choice intent passed from the HTTP layer
/// to the backend renderer. OpenAI's `ToolChoice` and Anthropic's
/// `AnthropicToolChoice` both map onto this — `Auto` is the default
/// (model decides), `None` strips tool definitions from the prompt
/// entirely, `Required` and `Tool(name)` prefill `<|tool_call>` (and
/// optionally `call:NAME{`) at the end of the generation prompt so
/// the model MUST start generating a tool call.
#[derive(Debug, Clone, Copy, Default)]
pub enum ResolvedToolChoice<'a> {
    #[default]
    Auto,
    None,
    Required,
    Tool(&'a str),
}

/// Reasoning-effort level, as Qwen 3.8's chat template understands it.
///
/// 3.8 added a block that prepends an instruction sentence to the system
/// prompt when thinking is on. The model was tuned with that sentence present,
/// so omitting it prompts a 3.8 checkpoint the way a 3.6 one expects. Only
/// three levels exist upstream, and an unrecognized one makes the template
/// `raise_exception`.
///
/// `Medium` deliberately carries no text — that is the upstream template's own
/// behaviour (it sets the instruction string only for `xhigh` and `low`), not
/// an omission here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Xhigh,
    Medium,
    Low,
    /// A level on a checkpoint's own numeric scale, in ten-thousandths (Inkling 2 prints
    /// `Thinking effort level: 0.9`, so 9000). Qwen never receives it: only a backend whose
    /// template takes a number puts it into [`SamplingOverrides::reasoning_effort`] or the token
    /// counters' `effort`.
    Level(u16),
}

impl Default for ReasoningEffort {
    /// The template's own default (`reasoning_effort|default('xhigh')`).
    fn default() -> Self {
        Self::Xhigh
    }
}

impl ReasoningEffort {
    /// Map an OpenAI-style `reasoning_effort` string onto Qwen's vocabulary.
    ///
    /// The two scales do not agree: OpenAI ships `minimal|low|medium|high`,
    /// Qwen expects `low|medium|xhigh`. `"high"` is therefore both the most
    /// likely input and one the upstream template would refuse, so it maps to
    /// `Xhigh` (each is the top of its own scale).
    ///
    /// Returns `None` for the values that mean "do not think at all"
    /// (`minimal`, `none`, `off`, `disabled`, empty) — those already turn
    /// thinking off one layer up in `enable_thinking_with_backend_default`, and
    /// the template emits no instruction when thinking is off.
    ///
    /// An unrecognized value falls back to the default rather than erroring: a
    /// server should not fail a request over a spelling it does not know, and
    /// the alternative is propagating the template's `raise_exception`.
    pub fn from_request(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "minimal" | "none" | "off" | "disabled" | "" => None,
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" | "xhigh" => Some(Self::Xhigh),
            _ => Some(Self::default()),
        }
    }

    /// The instruction sentence to prepend to the system block, verbatim from
    /// Qwen 3.8's `chat_template.jinja` so the model sees the exact phrasing it
    /// was trained on. `None` for `Medium`, which upstream leaves empty.
    pub fn instructions(self) -> Option<&'static str> {
        match self {
            Self::Xhigh => Some(
                "Reasoning effort is set to xhigh. Please think carefully through the task, \
                 validate key assumptions, consider plausible alternatives, and prioritize \
                 correctness, consistency, and clarity in the final answer.",
            ),
            Self::Low => Some(
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving \
                 directly to the conclusion without unnecessary elaboration.",
            ),
            Self::Medium | Self::Level(_) => None,
        }
    }

    /// Short, stable tag for cache keys. MUST distinguish every level that can
    /// change the rendered prompt — see `auto_prefix_key`, where a shared key
    /// across levels would serve an `xhigh` prefix to a `low` request.
    pub fn cache_tag(self) -> &'static str {
        match self {
            Self::Xhigh => "xh",
            Self::Medium => "md",
            Self::Low => "lo",
            Self::Level(_) => "lv",
        }
    }
}

/// Heuristic: does this user-role message look like a client-injected
/// meta-instruction wrapper (e.g. "If you have fully completed the task,
/// call the task_complete tool now. Otherwise return your final answer.")?
///
/// Why: such wrappers consistently push chat-template-strict models (Gemma 4)
/// off-distribution — user-role meta-instructions are uncommon in training,
/// referencing tool names in user prose is uncommon, and per-turn
/// accumulation compounds the drift. Empirical failure mode: repetition loops
/// + max_tokens runaway (decoder never emits EOS).
///
/// To avoid false positives on legitimate user prose, the heuristic requires
/// BOTH a meta-instruction *opener* AND a tool/completion *signal*. Generic
/// conditionals ("if you have time, please...") do not match because they
/// lack the tool/completion signal.
pub fn is_client_meta_wrapper(content: &str) -> bool {
    let t = content.trim();
    if t.len() < 30 || t.len() > 500 {
        return false;
    }
    let lower = t.to_lowercase();
    let opener = lower.starts_with("if you have")
        || lower.starts_with("if the task")
        || lower.starts_with("once you have")
        || lower.starts_with("when the task");
    let signal = lower.contains("task_complete")
        || lower.contains("fully completed")
        || lower.contains("final answer")
        || (lower.contains("call the") && lower.contains("tool"));
    opener && signal
}

/// Strip client-injected meta-instruction user wrappers from a built
/// `Vec<ChatTurn>`, in place. Default ON; disable with
/// `LUMEN_STRIP_CLIENT_META_WRAPPERS=0`. Logs each strip to stderr.
///
/// Only User turns are inspected; Tool/Assistant/System turns are never
/// touched. Wrapper user turns are removed entirely — their intent
/// (forcing structured outputs) is better expressed via the request-level
/// `tool_choice="required"` (OpenAI) or `tool_choice={type:"any"}`
/// (Anthropic) parameters, both first-class.
pub fn strip_client_meta_wrappers(turns: &mut Vec<ChatTurn<'_>>) {
    let _ = strip_client_meta_wrappers_indexed(turns);
}

/// [`strip_client_meta_wrappers`] that also reports, for each surviving turn,
/// its index in the input.
///
/// The turn counterpart of [`strip_client_meta_wrappers_flat_indexed`], and it
/// exists for the same reason: a caller carrying a per-turn side table — image
/// attachments — has to filter it with the *same* predicate, or entry `i` ends
/// up describing a different turn than it did before the strip.
pub fn strip_client_meta_wrappers_indexed(turns: &mut Vec<ChatTurn<'_>>) -> Vec<usize> {
    if std::env::var("LUMEN_STRIP_CLIENT_META_WRAPPERS")
        .map(|s| s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        .unwrap_or(false)
    {
        return (0..turns.len()).collect();
    }
    let before = turns.len();
    let mut kept: Vec<usize> = Vec::with_capacity(before);
    let mut idx = 0usize;
    turns.retain(|t| {
        let i = idx;
        idx += 1;
        match t {
            ChatTurn::User(s) if is_client_meta_wrapper(s) => {
                let preview: String = s.trim().chars().take(80).collect();
                eprintln!(
                    "[chat-io] stripped client meta-wrapper user turn (len={}): {preview:?}...",
                    s.len()
                );
                false
            }
            _ => {
                kept.push(i);
                true
            }
        }
    });
    if turns.len() < before {
        eprintln!(
            "[chat-io] stripped {} client meta-wrapper(s); use tool_choice=\"required\" \
             to force structured outputs instead",
            before - turns.len()
        );
    }
    kept
}

/// Heuristic classification of the chat request into "agent" vs "chat"
/// mode, used by the server to log the inferred operating mode and (in
/// downstream callers) tune sampling guards.
///
/// **Agent mode signals** (any one is enough — non-trivial agentic loops
/// always carry at least one):
///   - A tool named `task_complete` is offered (Ayla/Moltis convention)
///   - System prompt contains an "Agentic Loop" / "Task Completion" /
///     "Thinking Discipline" section header
///   - More than one tool is offered AND the system prompt mentions
///     `task_complete` by name
///
/// Anything else is treated as **chat mode** (plain conversation, simple
/// tool use, no agentic discipline rules). The returned label is purely
/// observational — current callers log it; a future change may use it to
/// auto-tune `min_tokens_before_eos` to protect chat-mode responses from
/// the EOS-sampling outlier failure mode without disrupting agent-mode
/// fast tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferredMode {
    Chat,
    Agent,
}

impl InferredMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            InferredMode::Chat => "chat",
            InferredMode::Agent => "agent",
        }
    }
}

pub fn classify_request_mode<S1, S2>(messages: &[(S1, S2)], tool_names: &[&str]) -> InferredMode
where
    S1: AsRef<str>,
    S2: AsRef<str>,
{
    // Strongest signal: explicit `task_complete` tool.
    if tool_names.contains(&"task_complete") {
        return InferredMode::Agent;
    }

    // Look at the first system message for agentic markers.
    let system_text = messages
        .iter()
        .find(|(r, _)| {
            let r = r.as_ref();
            r.eq_ignore_ascii_case("system")
        })
        .map(|(_, c)| c.as_ref());

    if let Some(sys) = system_text {
        // Header / section markers used by all popular agent frameworks.
        const AGENTIC_MARKERS: &[&str] = &[
            "Agentic Loop",
            "Task Completion",
            "Thinking Discipline",
            "Tool Usage Discipline",
            "Scope Discipline",
        ];
        if AGENTIC_MARKERS.iter().any(|m| sys.contains(m)) {
            return InferredMode::Agent;
        }
        // `task_complete` namedrop + multiple tools = agentic.
        if tool_names.len() > 1 && sys.contains("task_complete") {
            return InferredMode::Agent;
        }
    }

    InferredMode::Chat
}

/// Plain-path variant of [`strip_client_meta_wrappers`] operating on
/// `Vec<(String, String)>` (role, content) — used by the non-structured
/// chat path where `messages` never gets converted to `ChatTurn`. Same
/// semantics and env override (`LUMEN_STRIP_CLIENT_META_WRAPPERS=0`)
/// as the structured variant.
pub fn strip_client_meta_wrappers_flat(messages: &mut Vec<(String, String)>) {
    let _ = strip_client_meta_wrappers_flat_indexed(messages);
}

/// [`strip_client_meta_wrappers_flat`] that also reports, for each surviving
/// message, its index in the input.
///
/// Callers that carry a per-message side table — image attachments, in
/// particular — must filter it with the *same* predicate, or entry `i` ends up
/// describing a different turn than it did before the strip. Returning the
/// surviving indices keeps that predicate in one place instead of inviting a
/// second, drifting copy at the call site.
pub fn strip_client_meta_wrappers_flat_indexed(messages: &mut Vec<(String, String)>) -> Vec<usize> {
    if std::env::var("LUMEN_STRIP_CLIENT_META_WRAPPERS")
        .map(|s| s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        .unwrap_or(false)
    {
        return (0..messages.len()).collect();
    }
    let before = messages.len();
    let mut kept: Vec<usize> = Vec::with_capacity(before);
    let mut idx = 0usize;
    messages.retain(|(role, content)| {
        let i = idx;
        idx += 1;
        let is_user = matches!(role.as_str(), "user" | "User" | "USER");
        if is_user && is_client_meta_wrapper(content) {
            let preview: String = content.trim().chars().take(80).collect();
            eprintln!(
                "[chat-io] stripped client meta-wrapper user turn (len={}): {preview:?}...",
                content.len()
            );
            false
        } else {
            kept.push(i);
            true
        }
    });
    if messages.len() < before {
        eprintln!(
            "[chat-io] stripped {} client meta-wrapper(s); use tool_choice=\"required\" \
             to force structured outputs instead",
            before - messages.len()
        );
    }
    kept
}

// ─────────────────────────────────────────────────────────────────────────────
// Reasoning-trace round-trip
// ─────────────────────────────────────────────────────────────────────────────

/// Opening tag of the reasoning envelope.
pub const REASONING_OPEN: &str = "<think>";
/// Closing tag of the reasoning envelope.
pub const REASONING_CLOSE: &str = "</think>";

/// Wrap a reasoning trace and the visible reply into the single string an
/// assistant turn's `content` carries through the renderers.
///
/// This is deliberately the *same* envelope `LUMEN_REASONING_IN_CONTENT=1`
/// already emits on the response side, so a client that echoes our `content`
/// back verbatim and a client that returns the trace in a dedicated
/// `reasoning_content` field converge on one representation before anything
/// downstream has to care which it was.
///
/// The alternative — a third field on `ChatTurn::Assistant` and on the flat
/// `(role, content)` pair — would have to be threaded through 55 flat and 16
/// structured call sites to change the same rendered bytes. The envelope
/// reaches both paths, both APIs, the prefix-cache key and the token count at
/// once, because all of them already agree that the turn's text is its content.
pub fn join_reasoning_envelope(reasoning: &str, visible: &str) -> String {
    let reasoning = reasoning.trim();
    format!("{REASONING_OPEN}\n{reasoning}\n{REASONING_CLOSE}\n\n{visible}")
}

/// Split an assistant turn's text back into `(reasoning, visible)`.
///
/// Returns `("", content)` unchanged when there is no envelope — which is what
/// makes every existing caller byte-identical, since a turn without a trace
/// renders exactly as it did before.
///
/// Only a *leading* envelope counts. A `<think>` further into the reply is the
/// model talking about the tag, not a trace, and rewriting it would corrupt the
/// turn.
pub fn split_reasoning_envelope(content: &str) -> (&str, &str) {
    let Some(rest) = content.strip_prefix(REASONING_OPEN) else {
        return ("", content);
    };
    let Some(end) = rest.find(REASONING_CLOSE) else {
        // An unterminated `<think>` is a truncated turn, not an envelope.
        return ("", content);
    };
    let reasoning = rest[..end].trim();
    let visible = rest[end + REASONING_CLOSE.len()..].trim_start();
    (reasoning, visible)
}

/// Push an assistant turn's `content` verbatim: the tags of its reasoning
/// envelope as template text, the rest as the client's.
///
/// For a checkpoint whose template replays the turn unchanged. The model wrote
/// those two tags as control tokens, so a replay that kept them as text would
/// no longer be a prefix of the turn's own KV. The envelope is recognised
/// exactly as [`split_reasoning_envelope`] recognises it.
pub fn push_reasoning_envelope_verbatim(out: &mut crate::prompt_text::PromptText, content: &str) {
    if let Some(rest) = content.strip_prefix(REASONING_OPEN)
        && let Some(end) = rest.find(REASONING_CLOSE)
    {
        out.push_str(REASONING_OPEN);
        out.push_content(&rest[..end]);
        out.push_str(REASONING_CLOSE);
        out.push_content(&rest[end + REASONING_CLOSE.len()..]);
    } else {
        out.push_content(content);
    }
}

/// Whether `content` already carries a reasoning envelope. Used to keep a
/// client that sends *both* the envelope and the dedicated field from getting
/// two nested blocks.
pub fn has_reasoning_envelope(content: &str) -> bool {
    !split_reasoning_envelope(content).0.is_empty()
}

#[cfg(test)]
mod stop_cause_tests {
    use super::StopCause;

    const EOS: &[u32] = &[2, 7];

    #[test]
    fn a_turn_that_ends_inside_the_budget_is_finished() {
        assert_eq!(
            StopCause::after_decode(&[5, 6, 2], 8, EOS),
            StopCause::EndOfTurn
        );
    }

    #[test]
    fn a_full_budget_without_an_end_token_is_a_cut() {
        assert_eq!(
            StopCause::after_decode(&[5, 6, 5, 6], 4, EOS),
            StopCause::MaxTokens
        );
    }

    #[test]
    fn ending_the_turn_on_the_last_allowed_token_is_not_a_cut() {
        // The edge the task statement names: EOS exactly at the
        // max_tokens-th token is a finished answer.
        assert_eq!(
            StopCause::after_decode(&[5, 6, 5, 7], 4, EOS),
            StopCause::EndOfTurn
        );
    }

    #[test]
    fn an_end_token_before_the_last_position_still_ends_the_turn() {
        // The n-gram speculative loop commits a pair and then checks both
        // halves, so an EOS can be followed by one more token.
        assert_eq!(
            StopCause::after_decode(&[5, 2, 6], 3, EOS),
            StopCause::EndOfTurn
        );
    }

    #[test]
    fn a_loop_that_stopped_early_for_another_reason_is_not_a_cut() {
        // `parallel_tool_calls: false` closing the turn after one call, or a
        // runaway guard: no EOS, but the budget was not what stopped it.
        assert_eq!(
            StopCause::after_decode(&[5, 6], 8, EOS),
            StopCause::EndOfTurn
        );
    }

    #[test]
    fn a_loop_that_overshoots_its_budget_is_a_cut() {
        // Speculative loops commit several tokens per step and may land past
        // the budget before they check it.
        assert_eq!(
            StopCause::after_decode(&[5, 6, 5, 6, 5], 4, EOS),
            StopCause::MaxTokens
        );
    }

    #[test]
    fn a_response_with_no_cause_reports_the_old_answer() {
        assert_eq!(StopCause::default(), StopCause::EndOfTurn);
        assert_eq!(super::ParsedResponse::default().stop, StopCause::EndOfTurn);
    }
}

#[cfg(test)]
mod reasoning_envelope_tests {
    use super::*;

    #[test]
    fn a_turn_without_a_trace_is_returned_untouched() {
        // The property every existing call site depends on: no envelope, no
        // change. This is what makes the split safe to apply unconditionally.
        for s in [
            "",
            "hello",
            "a <think> mid-sentence",
            "<think> unterminated",
        ] {
            assert_eq!(split_reasoning_envelope(s), ("", s), "input {s:?}");
        }
    }

    #[test]
    fn the_split_recovers_exactly_what_the_join_wrote() {
        let joined = join_reasoning_envelope("  let me think  ", "the answer");
        assert_eq!(joined, "<think>\nlet me think\n</think>\n\nthe answer");
        assert_eq!(
            split_reasoning_envelope(&joined),
            ("let me think", "the answer")
        );
    }

    #[test]
    fn an_empty_trace_round_trips_as_the_empty_block() {
        // `<think>\n\n</think>\n\n` is what a `thinking:false` generation
        // prompt ends with, so this case has to stay byte-exact or the
        // non-thinking replay stops matching the KV it is trying to extend.
        let joined = join_reasoning_envelope("", "hi");
        assert_eq!(joined, "<think>\n\n</think>\n\nhi");
        assert_eq!(split_reasoning_envelope(&joined), ("", "hi"));
    }

    #[test]
    fn a_multi_line_trace_survives_the_round_trip() {
        let trace = "step one\nstep two\n\nstep three";
        let joined = join_reasoning_envelope(trace, "done");
        assert_eq!(split_reasoning_envelope(&joined), (trace, "done"));
    }
}

#[cfg(test)]
mod meta_wrapper_tests {
    use super::*;

    #[test]
    fn detects_moltis_wrapper() {
        let s = "If you have fully completed the task, call the task_complete tool now. \
                 Otherwise return your final answer.";
        assert!(is_client_meta_wrapper(s));
    }

    #[test]
    fn does_not_match_legit_user_prose() {
        assert!(!is_client_meta_wrapper(
            "If you have time, please review my PR"
        ));
        assert!(!is_client_meta_wrapper(
            "Once you have finished, let me know"
        ));
        assert!(!is_client_meta_wrapper("How do I call the API?"));
        assert!(!is_client_meta_wrapper("What is 2+2?"));
        // Too short to be a wrapper (under 30 chars).
        assert!(!is_client_meta_wrapper("If you have fully completed"));
    }

    #[test]
    fn strips_only_user_wrappers() {
        let mut turns = vec![
            ChatTurn::System("be helpful"),
            ChatTurn::User("What's the weather?"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &[],
            },
            ChatTurn::Tool {
                tool_call_id: "c1",
                name: Some("get_weather"),
                content: "sunny",
            },
            ChatTurn::User(
                "If you have fully completed the task, call the task_complete tool now. \
                 Otherwise return your final answer.",
            ),
        ];
        strip_client_meta_wrappers(&mut turns);
        assert_eq!(turns.len(), 4);
        // Real user turn preserved
        assert!(matches!(turns[1], ChatTurn::User(s) if s == "What's the weather?"));
    }

    const WRAPPER: &str = "If you have fully completed the task, call the task_complete \
                           tool now. Otherwise return your final answer.";

    fn flat(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(r, c)| (r.to_string(), c.to_string()))
            .collect()
    }

    /// The surviving indices are what lets a caller filter a parallel
    /// side-table (image attachments) in lockstep with the messages.
    #[test]
    fn indexed_strip_reports_surviving_positions() {
        let mut msgs = flat(&[
            ("system", "be helpful"),
            ("user", WRAPPER),
            ("user", "what is in this image?"),
        ]);
        let kept = strip_client_meta_wrappers_flat_indexed(&mut msgs);
        assert_eq!(kept, vec![0, 2]);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1].1, "what is in this image?");
    }

    #[test]
    fn indexed_strip_is_identity_when_nothing_matches() {
        let mut msgs = flat(&[("system", "be helpful"), ("user", "hello")]);
        assert_eq!(
            strip_client_meta_wrappers_flat_indexed(&mut msgs),
            vec![0, 1]
        );
        assert_eq!(msgs.len(), 2);
    }
}

#[cfg(test)]
mod reasoning_effort_mapping_tests {
    use super::ReasoningEffort;

    #[test]
    fn openai_high_maps_onto_qwens_xhigh() {
        // The scales disagree: OpenAI ships minimal|low|medium|high, Qwen wants
        // low|medium|xhigh. "high" is the likeliest input AND one the upstream
        // template would `raise_exception` on, so it must land on the top of
        // Qwen's scale rather than pass through.
        assert_eq!(
            ReasoningEffort::from_request("high"),
            Some(ReasoningEffort::Xhigh)
        );
        assert_eq!(
            ReasoningEffort::from_request("xhigh"),
            Some(ReasoningEffort::Xhigh)
        );
    }

    #[test]
    fn the_thinking_disabling_values_carry_no_effort() {
        for v in ["minimal", "none", "off", "disabled", "", "  "] {
            assert_eq!(
                ReasoningEffort::from_request(v),
                None,
                "{v:?} should carry no effort"
            );
        }
    }

    #[test]
    fn an_unknown_value_falls_back_instead_of_failing_the_request() {
        // The upstream template raises on an unrecognized effort. A server
        // should not turn a spelling it does not know into a 500.
        assert_eq!(
            ReasoningEffort::from_request("turbo"),
            Some(ReasoningEffort::Xhigh)
        );
        assert_eq!(ReasoningEffort::default(), ReasoningEffort::Xhigh);
    }

    #[test]
    fn case_and_padding_are_tolerated() {
        assert_eq!(
            ReasoningEffort::from_request("  LOW "),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            ReasoningEffort::from_request("Medium"),
            Some(ReasoningEffort::Medium)
        );
    }

    #[test]
    fn only_medium_has_no_sentence_and_every_level_keys_apart() {
        assert!(ReasoningEffort::Medium.instructions().is_none());
        assert!(ReasoningEffort::Xhigh.instructions().is_some());
        assert!(ReasoningEffort::Low.instructions().is_some());
        let tags = [
            ReasoningEffort::Xhigh.cache_tag(),
            ReasoningEffort::Medium.cache_tag(),
            ReasoningEffort::Low.cache_tag(),
        ];
        let uniq: std::collections::HashSet<_> = tags.iter().collect();
        assert_eq!(uniq.len(), 3, "cache tags must distinguish every level");
    }
}

#[cfg(test)]
mod tool_result_order {
    use super::{AssistantToolCall, ChatTurn, tool_results_in_call_order};
    use std::borrow::Cow;

    fn call<'a>(id: &'a str, args: &'a serde_json::Value) -> AssistantToolCall<'a> {
        AssistantToolCall {
            id,
            name: "f",
            arguments: args,
        }
    }

    fn result(id: &str) -> ChatTurn<'_> {
        ChatTurn::Tool {
            tool_call_id: id,
            name: None,
            content: id,
        }
    }

    /// The contents of the `Tool` turns, in order.
    fn results(turns: &[ChatTurn<'_>]) -> Vec<String> {
        turns
            .iter()
            .filter_map(|t| match t {
                ChatTurn::Tool { content, .. } => Some(content.to_string()),
                _ => None,
            })
            .collect()
    }

    /// The permutation is what the ordered turns are built from, so what is indexed by turn can
    /// follow: position `p` holds `turns[order[p]]`, and nothing moves outside a run of results.
    #[test]
    fn the_order_is_the_permutation_the_ordered_turns_come_from() {
        let args = serde_json::json!({});
        let calls = [call("a", &args), call("b", &args), call("c", &args)];
        let turns = [
            ChatTurn::User("q"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &calls,
            },
            result("c"),
            result("a"),
            result("b"),
            ChatTurn::User("next"),
        ];
        let order = super::tool_result_order(&turns).expect("results out of order");
        assert_eq!(order, [0, 1, 3, 4, 2, 5]);
        let ordered = tool_results_in_call_order(&turns);
        for (at, &from) in order.iter().enumerate() {
            assert_eq!(format!("{:?}", ordered[at]), format!("{:?}", turns[from]));
        }
        assert_eq!(
            super::tool_result_order(&turns[..4]),
            Some(vec![0, 1, 3, 2])
        );
        assert_eq!(super::tool_result_order(&turns[..3]), None);
    }

    #[test]
    fn results_sent_as_they_finished_follow_their_calls() {
        let args = serde_json::json!({});
        let calls = [call("a", &args), call("b", &args), call("c", &args)];
        let later = [call("d", &args)];
        let turns = [
            ChatTurn::User("q"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &calls,
            },
            result("x"),
            result("c"),
            result("a"),
            result("b"),
            ChatTurn::User("next"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &later,
            },
            result("d"),
        ];
        let ordered = tool_results_in_call_order(&turns);
        assert_eq!(results(&ordered), ["a", "b", "c", "x", "d"]);
        assert!(
            matches!(ordered[6], ChatTurn::User("next")),
            "other turns stay put"
        );
    }

    #[test]
    fn nothing_to_move_is_borrowed() {
        let args = serde_json::json!({});
        let calls = [call("a", &args), call("b", &args)];
        let in_order = [
            ChatTurn::Assistant {
                text: "",
                tool_calls: &calls,
            },
            result("a"),
            result("b"),
        ];
        assert!(matches!(
            tool_results_in_call_order(&in_order),
            Cow::Borrowed(_)
        ));
        // Ids a client left out, and results after no assistant turn, give
        // nothing to sort by: they keep the order they came in.
        let unnamed = [call("", &args), call("", &args)];
        let turns = [
            result("z"),
            result("y"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &unnamed,
            },
            ChatTurn::Tool {
                tool_call_id: "",
                name: None,
                content: "2",
            },
            ChatTurn::Tool {
                tool_call_id: "",
                name: None,
                content: "1",
            },
        ];
        let kept = tool_results_in_call_order(&turns);
        assert!(matches!(kept, Cow::Borrowed(_)));
        assert_eq!(results(&kept), ["z", "y", "2", "1"]);
    }
}

#[cfg(test)]
mod reports_tool_calls {
    use super::{ParsedResponse, ParsedToolCall, StopCause};

    fn response(calls: usize, cut_call: bool, stop: StopCause) -> ParsedResponse {
        ParsedResponse {
            tool_calls: (0..calls)
                .map(|_| ParsedToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({}),
                })
                .collect(),
            cut_call,
            stop,
            ..Default::default()
        }
    }

    /// Only a cut by the budget takes the calls' finish away: a call the model
    /// left open and then ended its turn on is dropped, the closed ones stand.
    #[test]
    fn a_cut_call_takes_the_finish_only_when_the_budget_cut_it() {
        use StopCause::{EndOfTurn, MaxTokens};
        for (calls, cut, stop, reports) in [
            (1, false, EndOfTurn, true),
            (1, false, MaxTokens, true),
            (1, true, MaxTokens, false),
            (1, true, EndOfTurn, true),
            (0, true, MaxTokens, false),
            (0, false, EndOfTurn, false),
        ] {
            assert_eq!(
                response(calls, cut, stop).reports_tool_calls(),
                reports,
                "{calls} calls, cut={cut}, {stop:?}"
            );
        }
    }
}
