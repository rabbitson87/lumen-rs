use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::load_stats::ServerLoadStats;
use crate::types::*;
use anyhow::Result;
use lumen_core::context::ContextWindow;
use lumen_core::stop::first_json_value_end;
use lumen_mlx::SamplingOverrides;
use lumen_mlx::chat_io::{
    AssistantToolCall, BackendStreamEvent, ChatTurn, ParsedResponse, ParsedToolCall,
    ResolvedToolChoice, StopCause, ToolDef,
};
use lumen_mlx::stream_detok::StreamDetok;

/// Prints the tokenizer work one request did when it goes out of scope, so a
/// guard rejection or an early `?` return is still reported.
///
/// Nothing else times tokenization: the prefill timers start after the prompt
/// is built, so a request that encoded its system+tools head three times read
/// exactly like one that encoded it once.
///
/// It reads deltas of the backend's cumulative [`lumen_mlx::TokenizeStats`].
/// Every request it wraps is served to completion before the next one starts —
/// the sequential loop, and the batched loop's inline fallback, which pauses
/// the batch — so the delta is that request's own work.
struct TokenizeSpan {
    req: &'static str,
    stats: Option<Arc<lumen_mlx::TokenizeStats>>,
    start: lumen_mlx::TokenizeSnapshot,
}

impl TokenizeSpan {
    fn begin(backend: &ModelBackend, req: &'static str) -> Self {
        let stats = backend.tokenize_stats();
        let start = stats.as_ref().map(|s| s.snapshot()).unwrap_or_default();
        Self { req, stats, start }
    }
}

impl Drop for TokenizeSpan {
    fn drop(&mut self) {
        let Some(stats) = &self.stats else { return };
        let d = stats.snapshot().since(&self.start);
        if d.encode_calls == 0 && d.decode_calls == 0 {
            return;
        }
        eprintln!(
            "[tokenize] req={} encodes={} enc_tokens={} encode_ms={:.1} decodes={} decode_ms={:.1}",
            self.req,
            d.encode_calls,
            d.encode_tokens,
            d.encode_ns as f64 / 1e6,
            d.decode_calls,
            d.decode_ns as f64 / 1e6,
        );
    }
}

/// Model backend — supports multiple architectures.
/// The engine's model backend.
///
/// A single variant since the Candle backends were removed (task 006). It is
/// kept as an enum rather than collapsed into the inner type because this is
/// the seam a second backend would plug into, and because collapsing it would
/// churn every call site for no behavior change.
enum ModelBackend {
    /// Unified mlx-native backend — covers Qwen 2.5 / 3.5 / 3.6 dense + MoE
    /// AND Gemma 4 26B-A4B. Family-specific dispatch happens inside
    /// `MlxBackend`; the engine sees one variant.
    Mlx(lumen_mlx::MlxBackend),
}

impl ModelBackend {
    /// Returns true when the backend should default `enable_thinking=true`
    /// for OpenAI-compat clients that don't send a thinking signal.
    ///
    /// Default is `false`. Previously hardcoded `true` for Gemma 4
    /// destabilized both imatrix-AWQ builds (channel-open over-amplified →
    /// infinite reasoning) and mlx-community uniform 4bit (channel weights
    /// too weak → degenerate system-prompt cycling). The opt-in env
    /// `LUMEN_BACKEND_THINKING_DEFAULT={on,1,true}` re-enables the default
    /// for operators running newer hybrid variants (e.g. v0.6.0
    /// `embed8-last13attn8`) whose channel weights are strong enough to
    /// tolerate it — and where the tool_call rank improves significantly
    /// when sampled from the thought-channel-open position rather than the
    /// empty-channel-close one. Clients can still override per-request via
    /// `chat_template_kwargs.enable_thinking`, `reasoning_effort`, or
    /// `thinking: true`.
    fn is_reasoning_first_family(&self) -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            std::env::var("LUMEN_BACKEND_THINKING_DEFAULT")
                .map(|s| {
                    matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "1" | "on" | "true" | "yes"
                    )
                })
                .unwrap_or(false)
        })
    }

    fn tokenize_stats(&self) -> Option<Arc<lumen_mlx::TokenizeStats>> {
        match self {
            Self::Mlx(m) => m.tokenize_stats(),
        }
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Mlx(m) => m.encode(text),
        }
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        match self {
            Self::Mlx(m) => m.decode(tokens),
        }
    }

    /// Tokenize the chat-templated prompt for accurate `prompt_tokens`. Falls
    /// back to a `len/4` heuristic only if the backend errors during encode.
    ///
    /// Takes the whole `SamplingOverrides` rather than a pre-extracted effort
    /// **so that it cannot be handed a different one than the renderer uses**.
    /// It was, and the earlier version of this comment named the hazard exactly
    /// ("`effort` must match what the real request will render with") while all
    /// six call sites passed the raw `ov.reasoning_effort`. On a checkpoint that
    /// does not declare `reasoning_effort` the renderer correctly drops it and
    /// the counter did not: measured on Qwen3.5-9B, a `thinking: true` request
    /// prefilled 12 tokens and reported 54. Wrong usage, and the same figure
    /// feeds the context guard, so a request near the limit could be rejected
    /// for tokens it never had.
    ///
    /// Now there is one source: `resolved_effort`, the same call the decode
    /// paths make.
    ///
    /// The tool trio is here for the same reason. This used to render with no
    /// tools at all, so every tool-bearing request reported the messages and
    /// omitted the schema block that dominates the prompt — 39 tokens against a
    /// 279-token prefill on Qwen3.8-27B. Take the same `tools` / `tool_choice` /
    /// schema-presence the `chat*` call on this path is about to take, and the
    /// count is the prefill.
    ///
    /// A request that carries tool history (prior `tool_calls`, `role:"tool"`)
    /// decodes from `ChatTurn`s and is counted by
    /// [`Self::count_history_prompt_tokens`] instead. Counting its flattened
    /// `(role, content)` pairs here was documented as a turn-framing gap of
    /// "tens of tokens"; it was the whole tool history, because the flat
    /// renderers drop tool turns and calls.
    fn count_chat_prompt_tokens(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        ov: &lumen_mlx::SamplingOverrides,
        tools: &[ToolDef<'_>],
        tool_choice: &ResolvedToolChoice<'_>,
        structured: bool,
    ) -> u32 {
        let res: Result<Vec<u32>> = match self {
            Self::Mlx(m) => m.build_chat_input_prefilled(
                messages,
                thinking,
                tools,
                tool_choice,
                structured,
                m.resolved_effort(ov),
            ),
        };
        match res {
            Ok(ids) => token_count(ids.len()),
            Err(_) => {
                let chars: usize = messages.iter().map(|(_, c)| c.len()).sum();
                token_count(chars / 4).max(1)
            }
        }
    }

    /// [`Self::count_chat_prompt_tokens`] for a request carrying tool history,
    /// rendered from the same `turns` the request decodes from — prior calls
    /// and their results included.
    ///
    /// This used to count the flattened `(role, content)` pairs, and every
    /// flat renderer drops exactly the part that makes such a request big:
    /// Qwen's skips `role:"tool"` turns and `tool_calls` blocks, the Anthropic
    /// flattening drops `tool_use`/`tool_result`, and Gemma's rejects role
    /// `tool`, leaving the chars/4 fallback. Measured on Qwen3.5-9B, a
    /// 34.8K-token prefill was reported as 32.7K: the tool result missing from
    /// the client's bill and from the context guard alike.
    fn count_history_prompt_tokens(
        &self,
        turns: &[ChatTurn<'_>],
        thinking: bool,
        ov: &lumen_mlx::SamplingOverrides,
        tools: &[ToolDef<'_>],
        tool_choice: &ResolvedToolChoice<'_>,
        structured: bool,
    ) -> u32 {
        let res: Result<Vec<u32>> = match self {
            Self::Mlx(m) => m.build_chat_input_prefilled_from_history(
                turns,
                thinking,
                tools,
                tool_choice,
                structured,
                m.resolved_effort(ov),
            ),
        };
        match res {
            Ok(ids) => token_count(ids.len()),
            Err(_) => {
                let chars: usize = turns.iter().map(turn_text_len).sum();
                token_count(chars / 4).max(1)
            }
        }
    }

    /// Extra prompt tokens contributed by inline images.
    ///
    /// `count_chat_prompt_tokens` renders text only, so an image request's real
    /// prompt is hundreds of tokens longer than it reports — enough to matter
    /// both for the context guard and for the usage figures we hand back.
    /// Header-only, so this stays cheap even for a request we then reject.
    fn image_prompt_tokens(&self, images: &[Vec<Vec<u8>>]) -> u32 {
        match self {
            Self::Mlx(m) => token_count(m.image_prompt_tokens(images)),
        }
    }

    /// Hard model context ceiling (tokens), when the backend exposes one.
    /// Used by the prompt-size guard as an absolute reject limit: a prompt
    /// over this can't fit the KV and OOM-aborts MLX, so it must be rejected
    /// regardless of `LUMEN_MAX_PROMPT_TOKENS`.
    fn max_context(&self) -> Option<u32> {
        match self {
            Self::Mlx(m) => m.max_context().map(token_count),
        }
    }

    /// A prefill of `prompt_tokens` against the GPU's working set, where the backend can
    /// predict it.
    fn prefill_peak(&self, prompt_tokens: u32) -> Option<lumen_mlx::PrefillPeak> {
        match self {
            Self::Mlx(m) => m.prefill_peak(prompt_tokens as usize),
        }
    }

    /// Lets go of retained state, for [`Self::prefill_peak`] to be measured again; whether
    /// anything was let go.
    fn shed_retained(&mut self, how: lumen_mlx::Shed, overage: u64) -> bool {
        match self {
            Self::Mlx(m) => m.shed_retained(how, overage),
        }
    }

    /// End-of-turn tokens, for deciding why a [`Self::generate`] call stopped.
    fn eos_tokens(&self) -> &[u32] {
        match self {
            Self::Mlx(m) => m.eos_tokens(),
        }
    }

    fn generate(
        &mut self,
        input_ids: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &SamplingOverrides,
        session_id: Option<&str>,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Mlx(m) => m.generate(
                input_ids,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                session_id,
            ),
        }
    }

    /// Drop a per-session prompt cache. Returns true if the session existed.
    /// Only the MLX backend tracks sessions today; other backends report
    /// "not found" silently.
    fn drop_session(&mut self, session_id: &str) -> bool {
        match self {
            Self::Mlx(m) => m.drop_session(session_id),
        }
    }

    /// Drop an A1 prefix-cache entry by its auto-generated key. Returns true
    /// if the entry existed. MLX-only feature.
    fn drop_prefix_cache(&mut self, key: &str) -> bool {
        match self {
            Self::Mlx(m) => m.drop_prefix_cache(key),
        }
    }

    /// Clear all A1 prefix-cache entries. Returns the number released.
    fn clear_prefix_cache(&mut self) -> usize {
        match self {
            Self::Mlx(m) => m.clear_prefix_cache(),
        }
    }

    fn chat(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[ToolDef<'_>],
        tool_choice: &ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Result<ParsedResponse> {
        match self {
            Self::Mlx(m) => m.chat(
                messages,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
            ),
        }
    }

    /// [`Self::chat`] with inline images (`images[i]` belongs to `messages[i]`).
    /// Empty `images` is [`Self::chat`] itself. An attached image requires a
    /// vision-capable model (Gemma 4, Qwen 3.6 or Qwen4, with `LUMEN_VISION=1`); the
    /// backend rejects the request rather than silently answering without it.
    #[allow(clippy::too_many_arguments)]
    fn chat_with_images(
        &mut self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[ToolDef<'_>],
        tool_choice: &ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Result<ParsedResponse> {
        match self {
            Self::Mlx(m) => m.chat_with_images(
                messages,
                images,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
            ),
        }
    }

    /// Structured-history dispatch — used when the request contains
    /// `assistant.tool_calls` or `role:"tool"` entries — with images attached
    /// to `User` turns. Empty `images` is the text-only history path; only a
    /// vision-capable MLX backend (Gemma 4, Qwen 3.6 or Qwen4) can consume them.
    #[allow(clippy::too_many_arguments)]
    fn chat_from_history_with_images(
        &mut self,
        turns: &[ChatTurn<'_>],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[ToolDef<'_>],
        tool_choice: &ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Result<ParsedResponse> {
        match self {
            Self::Mlx(m) => m.chat_from_history_with_images(
                turns,
                images,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
            ),
        }
    }

    /// Streaming [`Self::chat_from_history_with_images`].
    #[allow(clippy::too_many_arguments)]
    fn chat_streaming_from_history_with_images<F>(
        &mut self,
        turns: &[ChatTurn<'_>],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[ToolDef<'_>],
        tool_choice: &ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
        on_event: F,
    ) -> Result<ParsedResponse>
    where
        F: FnMut(BackendStreamEvent<'_>) -> Result<()>,
    {
        match self {
            Self::Mlx(m) => m.chat_streaming_from_history_with_images(
                turns,
                images,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                on_event,
            ),
        }
    }

    /// Streaming [`Self::chat_with_images`]. Empty `images` is the text-only
    /// path; a backend that cannot see images rejects the request rather than
    /// streaming an answer that never saw the image.
    #[allow(clippy::too_many_arguments)]
    fn chat_streaming_with_images<F>(
        &mut self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[ToolDef<'_>],
        tool_choice: &ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
        on_event: F,
    ) -> Result<ParsedResponse>
    where
        F: FnMut(BackendStreamEvent<'_>) -> Result<()>,
    {
        match self {
            Self::Mlx(m) => m.chat_streaming_with_images(
                messages,
                images,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                on_event,
            ),
        }
    }
}

/// Inference engine wrapping a model backend and tokenizer.
pub struct InferenceEngine {
    backend: ModelBackend,
    model_id: String,
    /// Shared process-lifetime serving counters for `GET /v1/loads`. Cloned
    /// into `EngineHandle` at startup so the route reads the same atomics the
    /// engine bumps at each chat completion.
    load_stats: Arc<ServerLoadStats>,
}

impl InferenceEngine {
    /// Load a model, auto-detecting architecture from `model_id`.
    ///
    /// `MlxBackend::load` does the detection internally — Qwen 2.5 / 3.5 / 3.6
    /// dense and MoE, Gemma 4, and whatever is added next — so the engine only
    /// ever sees one backend variant.
    pub fn load(model_id: &str) -> Result<Self> {
        eprintln!("Loading MLX backend: {model_id}");
        let backend = lumen_mlx::MlxBackend::load(model_id)?;
        eprintln!("[mlx] family={:?}", backend.kind());
        let cfg_summary = backend.runtime_config_summary();
        if !cfg_summary.is_empty() {
            eprintln!("[mlx-config] {cfg_summary}");
        }
        Ok(Self {
            backend: ModelBackend::Mlx(backend),
            model_id: model_id.to_string(),
            load_stats: ServerLoadStats::new_arc(model_id),
        })
    }

    /// Clone the shared lifetime-stats accumulator. Used at startup to hand
    /// the same `Arc` to `EngineHandle` so `GET /v1/loads` reads the counters
    /// the engine bumps.
    pub fn load_stats(&self) -> Arc<ServerLoadStats> {
        Arc::clone(&self.load_stats)
    }

    /// Runs the engine on a thread of its own; requests reach it through the
    /// returned handle.
    ///
    /// A request runs start to finish without an `.await`: prefill and every
    /// decode step block the thread. As a tokio task that stalled every stream.
    /// The engine's first `try_send` woke the SSE writer onto the engine's own
    /// worker (its LIFO slot, which other workers do not steal from), so the
    /// writer ran only after the request finished and the client got every
    /// token in one burst at the end — measured on Qwen 9B, all 80 deltas at
    /// 2,894 ms of a 2,894 ms stream. Woken from a thread outside the runtime,
    /// writers go through the shared queue and write while the engine works.
    pub fn start(self) -> std::io::Result<EngineHandle> {
        let load_stats = self.load_stats();
        let output = Arc::clone(&load_stats.output);
        let (tx, rx) = mpsc::channel(32);
        // The engine owns the loaded model's arrays and runs on this one thread from here on.
        let engine = lumen_mlx::Handoff::new(self);
        std::thread::Builder::new()
            .name("lumen-engine".into())
            .spawn(move || {
                let engine = engine.into_inner();
                lumen_mlx::with_output_counter(output, || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("engine runtime")
                        .block_on(engine.run(rx))
                })
            })?;
        Ok(EngineHandle::new(tx, load_stats))
    }

    /// Get the model ready for the thread that serves it: the warmup passes, unless `SKIP_WARMUP`
    /// is set, then the weights no pass has read. On the thread that loaded the model, once MLX's
    /// memory limits are set.
    pub fn warmup(&mut self) -> Result<()> {
        if std::env::var("SKIP_WARMUP").is_ok() {
            eprintln!("Skipping warmup (SKIP_WARMUP set)");
        } else {
            self.warmup_passes()?;
        }
        // Not before the passes: they read the weights while the shaders compile, and a 35B Qwen
        // is ready 1.5 s sooner for it.
        let ModelBackend::Mlx(backend) = &self.backend;
        backend.read_weights()
    }

    /// Run warmup forward passes to compile all Metal shaders and stabilize GPU power state.
    fn warmup_passes(&mut self) -> Result<()> {
        eprintln!("Warming up GPU...");
        let t = std::time::Instant::now();

        // Single short pass — just compiles Metal shaders + stabilizes GPU
        let messages = vec![("user".to_string(), "Hi".to_string())];
        let _ = self.backend.chat(
            &messages,
            3,
            0.0,
            1.0,
            &SamplingOverrides::default(),
            false,
            None,
            &[],
            &ResolvedToolChoice::Auto,
            None,
        )?;
        eprintln!(
            "  pass 1 done ({:.0}ms)",
            t.elapsed().as_secs_f64() * 1000.0
        );

        // One more decode step to ensure pipeline is warm
        let messages = vec![("user".to_string(), "Hi".to_string())];
        let _ = self.backend.chat(
            &messages,
            2,
            0.0,
            1.0,
            &SamplingOverrides::default(),
            false,
            None,
            &[],
            &ResolvedToolChoice::Auto,
            None,
        )?;

        eprintln!(
            "  warmup complete in {:.0}ms",
            t.elapsed().as_secs_f64() * 1000.0
        );
        Ok(())
    }

    /// Handle a chat completion request.
    pub fn chat_completion(
        &mut self,
        req: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        let _tokenize = TokenizeSpan::begin(&self.backend, "chat");
        ensure_image_count(
            req.messages.iter().map(|m| m.images.len()).sum::<usize>(),
            "chat request",
        )?;
        // Detect turn-2+ shape: any message carries tool_calls (assistant
        // replay) or role=="tool" (tool result). When present we route
        // through the structured `chat_from_history` path which can stitch
        // these into the canonical Gemma 4 model turn. Otherwise the
        // simple flat `(role, content)` path is fastest and avoids any
        // chat-template behavior change for non-tool flows.
        let needs_structured = needs_structured_history(&req.messages);

        let prompt_bytes: usize = req.messages.iter().map(|m| m.content.len()).sum();
        let tools_owned = openai_tools_to_defs(req.tools.as_deref());
        eprintln!(
            "[chat] msgs={} prompt_bytes={} max_tokens={} thinking={} stream={} tools={} structured={}",
            req.messages.len(),
            prompt_bytes,
            req.max_tokens,
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family()),
            req.stream,
            tools_owned.len(),
            needs_structured,
        );

        // Build the prompt-token-count input regardless of path. For the
        // plain path this is the same `(role, content)` vector the
        // backend receives; for the structured path it's a flattened
        // view used only for billing token estimates (the actual prompt
        // tokenization happens inside Gemma4Backend with the rich layout).
        let mut messages: Vec<(String, String)> = req
            .messages
            .iter()
            .map(|m| (m.role.clone(), m.content.clone()))
            .collect();
        // `kept[i]` is the index in `req.messages` that survived as
        // `messages[i]`. Any per-message side table has to be re-indexed
        // through it — the strip *removes* turns, so a naive `req.messages`
        // walk would bind image `i` to the wrong message (or to none).
        let kept = lumen_mlx::chat_io::strip_client_meta_wrappers_flat_indexed(&mut messages);
        let images = images_aligned_to_kept(&req.messages, &kept);

        // Owning storage for `ChatTurn` borrows when routing structured. Built
        // before the guard: a tool-history request is counted from the turns
        // it decodes from, not from the flattened pairs above.
        let arg_values: Vec<serde_json::Value> = if needs_structured {
            openai_tool_call_args(&req.messages)
        } else {
            Vec::new()
        };
        let assistant_tc_buf: Vec<Vec<AssistantToolCall<'_>>> = if needs_structured {
            openai_tool_calls(&req.messages, &arg_values)
        } else {
            Vec::new()
        };
        let history: Option<Vec<ChatTurn<'_>>> =
            needs_structured.then(|| openai_history_turns(&req.messages, &assistant_tc_buf));

        let tool_choice =
            resolve_openai_tool_choice(req.tool_choice.as_ref(), !tools_owned.is_empty());
        let tools_owned = tools_visible_to_model(tools_owned, &tool_choice);
        // Resolve enable_thinking once — the backend hint covers the
        // common case where OpenAI-compat clients send placeholder model
        // ids ("gpt-3.5-turbo") that hide the actual loaded family.
        let thinking_on =
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
        let ov = req.sampling_overrides();
        // Prompt-size reject cap — guard the MLX prefill from OOM-crashing on
        // oversized prompts. The streaming path already had this guard; the
        // non-streaming path did NOT, so a large prompt reached prefill and
        // aborted the whole process via an uncaught Metal OOM. Reject early
        // with a clean error instead. (count_chat_prompt_tokens is a cheap
        // tokenize, no forward; the same count is reused for usage below.)
        // Images add their soft-token runs on top of the rendered text; count
        // them here too or an image request slips past the guard by hundreds of
        // tokens per image.
        let image_tokens = images
            .as_deref()
            .map(|i| self.backend.image_prompt_tokens(i))
            .unwrap_or(0);
        let structured_output = req.response_json_schema().is_some();
        let prompt_tokens_guard = match &history {
            Some(turns) => self.backend.count_history_prompt_tokens(
                turns,
                thinking_on,
                &ov,
                &tools_owned,
                &tool_choice,
                structured_output,
            ),
            None => self.backend.count_chat_prompt_tokens(
                &messages,
                thinking_on,
                &ov,
                &tools_owned,
                &tool_choice,
                structured_output,
            ),
        }
        .saturating_add(image_tokens);
        let max_new = guard_prompt_fits(&mut self.backend, prompt_tokens_guard, req.max_tokens)?;
        // Wall-clock around the full generation for the `/v1/loads` last
        // tok/s gauge. Backend `GenerateStats` carries a finer decode-only
        // rate, but it is not threaded back here; this end-to-end rate is the
        // honest, cheap-to-measure figure for observability.
        let gen_started = Instant::now();
        let decoded_before = lumen_mlx::decoded_tokens();
        let mut parsed = if let Some(turns) = history.as_deref() {
            // `turns` is 1:1 with `req.messages` and the turn strip applies the
            // same predicate as the flat one, so the surviving turns line up
            // with `images` — which is already indexed by the survivors.
            self.backend.chat_from_history_with_images(
                turns,
                images.as_deref().unwrap_or_default(),
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                thinking_on,
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                req.response_json_schema().as_ref(),
            )?
        } else {
            self.backend.chat_with_images(
                &messages,
                images.as_deref().unwrap_or_default(),
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                thinking_on,
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                req.response_json_schema().as_ref(),
            )?
        };

        // The guard's count, image runs included. Counting again would render
        // and encode the whole prompt a second time for the same number: the
        // count reads only the request and load-time config, and nothing
        // between here and the guard changes either.
        let prompt_tokens = prompt_tokens_guard;
        // Bug A: resolve abbreviated tool names by unique suffix match.
        remap_tool_call_names(&mut parsed.tool_calls, &tools_owned);
        // Stop sequences: truncate the visible text at the earliest match. No-op
        // when no stops were requested. A match makes finish_reason "stop"
        // even if the model ran on to max_tokens (see `FinishReason::resolve`).
        let mut trimmed = trim_at_stop(&mut parsed.visible, &ov.stop).is_some();
        // response_format: llguidance's `from_json_schema` grammar shapes the
        // JSON correctly but never reports is_stopped/is_accepting at the
        // closing brace (confirmed: both stay false through completion), so
        // it doesn't force EOS and the model free-runs trailing prose after
        // the `}`. Deterministically truncate the non-streaming answer to the
        // first complete balanced JSON value so response_format yields clean
        // JSON. No-op (keeps full text) if no complete value is present.
        // Most decodes end there by the same rule, so little is left to cut.
        if req.response_json_schema().is_some()
            && let Some(end) = first_json_value_end(&parsed.visible)
        {
            parsed.visible.truncate(end);
            trimmed = true;
        }
        let completion_tokens = tokens_decoded_since(decoded_before);

        // Decide finish_reason + message shape from whether the model
        // emitted any tool_calls. OpenAI spec: when tool_calls present,
        // content may be null; finish_reason="tool_calls".
        let has_tool_calls = !parsed.tool_calls.is_empty();
        // Strip Gemma 4 chat-template role label (`thought\n` / `thought `) from
        // the start of the reasoning channel — it's a template artifact, not
        // user-visible reasoning content. Matches vLLM's reasoning parser.
        let reasoning_trimmed = {
            let r = parsed.reasoning.trim();
            r.strip_prefix("thought\n")
                .or_else(|| r.strip_prefix("thought "))
                .unwrap_or(r)
                .trim()
                .to_string()
        };
        let has_reasoning = !reasoning_trimmed.is_empty();
        let (content, tool_calls) = if has_tool_calls {
            let visible = parsed.visible.trim();
            let content = if visible.is_empty() {
                None
            } else {
                Some(visible.to_string())
            };
            (
                content,
                Some(parsed_to_openai_tool_calls(&parsed.tool_calls)),
            )
        } else {
            (Some(parsed.visible.clone()), None)
        };
        // Reasoning placement. Default mirrors Ollama's OpenAI-compat layer
        // (`ollama/openai/openai.go`): thinking goes ONLY into the `reasoning`
        // field and `content` carries the visible answer alone — no
        // `<think>…</think>` envelope. This keeps Lumen byte-compatible with
        // Ollama so clients (Ayla) render identically against either backend.
        // Set `LUMEN_REASONING_IN_CONTENT=1` to restore the legacy dual
        // emission (also prepend a `<think>…</think>` envelope to content for
        // text-tag-only clients).
        let content = if has_reasoning && reasoning_in_content() {
            let envelope = format!("<think>\n{reasoning_trimmed}\n</think>\n\n");
            Some(match content {
                Some(c) if !c.is_empty() => format!("{envelope}{c}"),
                _ => envelope,
            })
        } else {
            content
        };
        let reasoning = if has_reasoning {
            Some(reasoning_trimmed)
        } else {
            None
        };
        let finish_reason =
            FinishReason::resolve(parsed.stop, parsed.reports_tool_calls(), trimmed).openai_str();

        self.load_stats
            .record_elapsed(prompt_tokens, completion_tokens, gen_started);

        Ok(ChatCompletionResponse {
            id: format!("chatcmpl-{}", gen_id()),
            object: "chat.completion".into(),
            created: unix_timestamp(),
            model: req.model.clone(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessageResponse {
                    role: "assistant".into(),
                    content,
                    tool_calls,
                    reasoning,
                },
                finish_reason: finish_reason.into(),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        })
    }

    /// Handle a completion request.
    pub fn completion(&mut self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let _tokenize = TokenizeSpan::begin(&self.backend, "completion");
        let input_ids = self.backend.encode(&req.prompt)?;
        let prompt_tokens = token_count(input_ids.len());
        // The same pre-prefill reject every chat surface makes. This one never
        // had it, so a raw prompt of any size went straight to prefill.
        let max_new = guard_prompt_fits(&mut self.backend, prompt_tokens, req.max_tokens)?;

        let ov = req.sampling_overrides();
        let gen_started = Instant::now();
        let output_ids = self.backend.generate(
            &input_ids,
            max_new,
            req.temperature,
            req.top_p,
            &ov,
            req.session_id.as_deref(),
        )?;
        let completion_tokens = output_ids.len() as u32;
        let mut text = self.backend.decode(&output_ids)?;
        // Stop sequences: truncate the decoded text at the earliest match.
        // No-op when no stops were requested.
        let trimmed = trim_at_stop(&mut text, &ov.stop).is_some();
        // This path returns token ids, so the cause is read off them with the
        // same rule the chat loops use.
        let stop = StopCause::after_decode(&output_ids, max_new, self.backend.eos_tokens());
        let finish_reason = FinishReason::resolve(stop, false, trimmed).openai_str();

        self.load_stats
            .record_elapsed(prompt_tokens, completion_tokens, gen_started);
        Ok(CompletionResponse {
            id: format!("cmpl-{}", gen_id()),
            object: "text_completion".into(),
            created: unix_timestamp(),
            model: req.model.clone(),
            choices: vec![CompletionChoice {
                index: 0,
                text,
                finish_reason: finish_reason.into(),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        })
    }

    /// Handle an Anthropic Messages API request.
    pub fn anthropic_messages(&mut self, req: &AnthropicRequest) -> Result<AnthropicResponse> {
        let _tokenize = TokenizeSpan::begin(&self.backend, "messages");
        let tools_owned = anthropic_tools_to_defs(req.tools.as_deref());
        let needs_structured = anthropic_needs_structured_history(&req.messages);
        let ov = req.sampling_overrides();
        let tool_choice =
            resolve_anthropic_tool_choice(req.tool_choice.as_ref(), !tools_owned.is_empty());
        let tools_owned = tools_visible_to_model(tools_owned, &tool_choice);

        let system_text = anthropic_system_text(req);

        ensure_image_count(
            req.messages
                .iter()
                .map(anthropic_image_blocks)
                .sum::<usize>(),
            "messages request",
        )?;

        // Flat `(role, content)` view — used as the plain-path input AND
        // by `count_chat_prompt_tokens` regardless of which dispatch path
        // we take below. For the structured path it's a token-budget
        // approximation only; the actual prompt may include more tokens
        // (tool definitions + tool_response wrapping).
        let mut messages = anthropic_flat_messages(req, system_text.as_deref());
        // Images travel beside the flattened text, so they have to survive the
        // same strip — see `images_aligned_to_kept` on the OpenAI path.
        let all_images = anthropic_images_flat(&req.messages, system_text.is_some())?;
        let kept = lumen_mlx::chat_io::strip_client_meta_wrappers_flat_indexed(&mut messages);
        let images: Option<Vec<Vec<Vec<u8>>>> = if kept.iter().any(|&i| !all_images[i].is_empty()) {
            Some(kept.iter().map(|&i| all_images[i].clone()).collect())
        } else {
            None
        };

        // Prompt-size reject cap (Anthropic /v1/messages) — same OOM guard as
        // the OpenAI path: reject oversized prompts before prefill rather than
        // letting them reach the backend and crash the server via an uncaught
        // Metal OOM. Counted in each branch from what that branch decodes — a
        // tool-history request from its turns, which only exist once the
        // branch has built them — plus the placeholder runs its images expand
        // into, which the rendered text does not carry. The figure admitted is
        // the figure reported. (The Messages API has no `response_format`.)
        let image_tokens = images
            .as_deref()
            .map(|i| self.backend.image_prompt_tokens(i))
            .unwrap_or(0);
        let anthropic_thinking =
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
        let prompt_tokens: u32;

        let gen_started = Instant::now();
        let decoded_before = lumen_mlx::decoded_tokens();
        let mut parsed = if needs_structured {
            // Per-message expansion: one assistant message with text + N
            // tool_use blocks becomes one ChatTurn::Assistant; one user message
            // with tool_result blocks expands to N ChatTurn::Tool entries plus
            // any remaining text as a ChatTurn::User (`AnthropicHistory`).
            let history = AnthropicHistory::new(&req.messages);
            // Message-indexed view of the already-decoded images (the flat
            // vector carries a leading slot for the synthesized system entry).
            let msg_images: &[Vec<Vec<u8>>] = &all_images[usize::from(system_text.is_some())..];
            let mut turns =
                history.turns(&req.messages, system_text.as_deref(), msg_images, |role| {
                    Err(anyhow::anyhow!(
                        "anthropic_messages: unsupported role {role:?}"
                    ))
                })?;
            let turn_images = history.turn_images(
                &req.messages,
                system_text.is_some(),
                msg_images,
                turns.len(),
            )?;
            let kept = lumen_mlx::chat_io::strip_client_meta_wrappers_indexed(&mut turns);
            let turn_images: Vec<Vec<Vec<u8>>> =
                kept.iter().map(|&i| turn_images[i].clone()).collect();
            prompt_tokens = self
                .backend
                .count_history_prompt_tokens(
                    &turns,
                    anthropic_thinking,
                    &ov,
                    &tools_owned,
                    &tool_choice,
                    false,
                )
                .saturating_add(image_tokens);
            let max_new = guard_prompt_fits(&mut self.backend, prompt_tokens, req.max_tokens)?;
            self.backend.chat_from_history_with_images(
                &turns,
                &turn_images,
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family()),
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                // Anthropic /v1/messages has no `response_format`.
                None,
            )?
        } else {
            prompt_tokens = self
                .backend
                .count_chat_prompt_tokens(
                    &messages,
                    anthropic_thinking,
                    &ov,
                    &tools_owned,
                    &tool_choice,
                    false,
                )
                .saturating_add(image_tokens);
            let max_new = guard_prompt_fits(&mut self.backend, prompt_tokens, req.max_tokens)?;
            // With no image attached this is the plain text path over the
            // flat messages built above.
            self.backend.chat_with_images(
                &messages,
                images.as_deref().unwrap_or_default(),
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family()),
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                None,
            )?
        };

        // Bug A: resolve abbreviated tool names by unique suffix match.
        remap_tool_call_names(&mut parsed.tool_calls, &tools_owned);
        // Stop sequences: truncate the visible text at the earliest match and
        // record which sequence fired (Anthropic reports it in `stop_sequence`
        // with stop_reason="stop_sequence"). No-op when no stops were requested.
        let matched_stop = trim_at_stop(&mut parsed.visible, &ov.stop);
        let output_tokens = tokens_decoded_since(decoded_before);

        let content = anthropic_content_blocks(
            &parsed.reasoning,
            &parsed.visible,
            &parsed.tool_calls,
            req.enable_thinking(),
            || format!("toolu_{}", gen_id()),
        );
        // A matched stop sequence (only meaningful without tool calls) maps to
        // Anthropic's stop_reason="stop_sequence" + the matched string; a turn
        // the budget cut maps to "max_tokens".
        let finish = FinishReason::resolve(
            parsed.stop,
            parsed.reports_tool_calls(),
            matched_stop.is_some(),
        );
        let (stop_reason, stop_seq_hit) = anthropic_stop(finish, matched_stop);

        self.load_stats
            .record_elapsed(prompt_tokens, output_tokens, gen_started);
        Ok(AnthropicResponse {
            id: format!("msg_{}", gen_id()),
            r#type: "message".into(),
            role: "assistant".into(),
            model: req.model.clone(),
            content,
            stop_reason: stop_reason.into(),
            stop_sequence: stop_seq_hit,
            usage: AnthropicUsage {
                input_tokens: prompt_tokens,
                output_tokens,
            },
        })
    }

    /// Handle a streaming chat completion — sends tokens via channel as they're generated.
    fn chat_completion_streaming(&mut self, req: &ChatCompletionRequest, token_tx: &StreamTx) {
        let _tokenize = TokenizeSpan::begin(&self.backend, "chat-stream");
        let image_total = req.messages.iter().map(|m| m.images.len()).sum::<usize>();
        if let Err(e) = ensure_image_count(image_total, "chat-stream request") {
            let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
            return;
        }
        let ov = req.sampling_overrides();
        let mut messages: Vec<(String, String)> = req
            .messages
            .iter()
            .map(|m| (m.role.clone(), m.content.clone()))
            .collect();
        // See `chat_completion`: the strip removes turns, so per-message image
        // attachments have to be re-indexed through the surviving positions.
        let kept = lumen_mlx::chat_io::strip_client_meta_wrappers_flat_indexed(&mut messages);
        let images = images_aligned_to_kept(&req.messages, &kept);

        let tool_names: Vec<&str> = req
            .tools
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(|t| match t {
                crate::types::Tool::Function { function } => function.name.as_str(),
            })
            .collect();
        let inferred_mode = lumen_mlx::chat_io::classify_request_mode(&messages, &tool_names);
        eprintln!(
            "[chat-io] inferred_mode={} (tools={}, system_len={})",
            inferred_mode.as_str(),
            tool_names.len(),
            messages
                .iter()
                .find(|(r, _)| r.eq_ignore_ascii_case("system"))
                .map(|(_, c)| c.len())
                .unwrap_or(0)
        );

        // Resolved here rather than just before the decode call because the
        // token count below has to render the same tool block the model will be
        // given; counting first and resolving after is how the schema block went
        // unreported. Pure functions of `req`, so hoisting them is inert.
        let tools_owned = openai_tools_to_defs(req.tools.as_deref());
        let tool_choice =
            resolve_openai_tool_choice(req.tool_choice.as_ref(), !tools_owned.is_empty());
        let tools_owned = tools_visible_to_model(tools_owned, &tool_choice);
        // OpenAI `response_format` → JSON-schema constrained decoding
        // (Gemma 4 only). `None` when absent / `text` → exact existing path.
        let response_schema = req.response_json_schema();

        // A tool-history request decodes from structured turns, so it is
        // counted from them: owning storage first, built ahead of the count.
        let needs_structured = needs_structured_history(&req.messages);
        let arg_values: Vec<serde_json::Value> = if needs_structured {
            openai_tool_call_args(&req.messages)
        } else {
            Vec::new()
        };
        let assistant_tc_buf: Vec<Vec<AssistantToolCall<'_>>> = if needs_structured {
            openai_tool_calls(&req.messages, &arg_values)
        } else {
            Vec::new()
        };
        let history: Option<Vec<ChatTurn<'_>>> =
            needs_structured.then(|| openai_history_turns(&req.messages, &assistant_tc_buf));

        // Includes the image soft-token runs; this figure feeds both the
        // context guard below and the `usage` block at the end of the stream.
        let thinking_on =
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
        let prompt_tokens = match &history {
            Some(turns) => self.backend.count_history_prompt_tokens(
                turns,
                thinking_on,
                &ov,
                &tools_owned,
                &tool_choice,
                response_schema.is_some(),
            ),
            None => self.backend.count_chat_prompt_tokens(
                &messages,
                thinking_on,
                &ov,
                &tools_owned,
                &tool_choice,
                response_schema.is_some(),
            ),
        }
        .saturating_add(
            images
                .as_deref()
                .map(|i| self.backend.image_prompt_tokens(i))
                .unwrap_or(0),
        );
        let prompt_bytes: usize = messages.iter().map(|(_, c)| c.len()).sum();
        eprintln!(
            "[chat-stream] msgs={} prompt_bytes={} prompt_tokens={} max_tokens={} thinking={} structured={}",
            messages.len(),
            prompt_bytes,
            prompt_tokens,
            req.max_tokens,
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family()),
            needs_structured,
        );

        let Some(max_new) = self.admit_stream(prompt_tokens, req.max_tokens, token_tx) else {
            return;
        };

        // Phase 1.5: when prior assistant tool_calls or role:"tool" are
        // in the request, dispatch through chat_streaming_from_history
        // so the structured renderer handles them. Mirrors the
        // chat_completion non-stream path. Owning buffers
        // (`arg_values`, `assistant_tc_buf`) keep ChatTurn borrows
        // stable until the call returns.
        // The turn's tool calls on the stream: streamed as they are parsed
        // when the backend sends their arguments, otherwise after decode.
        let tool_stream = std::cell::RefCell::new(ToolCallStream::new(&tools_owned, "call_"));
        // Stop-sequence filtering shared by both stream closures. The matcher
        // holds back text that might be the prefix of a stop string, emits only
        // safe-to-stream text, and trims at a full match. `stopped_by_seq`
        // distinguishes the early decode-loop break below from a real error.
        let stop_matcher =
            std::cell::RefCell::new(lumen_core::stop::StopMatcher::new(ov.stop.clone()));
        let stopped_by_seq = std::cell::Cell::new(false);
        // response_format streaming: when a JSON schema constrains the output,
        // end the stream at the first complete JSON value (llguidance shapes
        // the value but doesn't force EOS at its close, so the model would
        // otherwise free-run trailing prose). `None` for non-response_format
        // requests, leaving the normal stop-matcher path untouched.
        let json_stop = response_schema
            .as_ref()
            .map(|_| std::cell::RefCell::new(JsonValueStop::default()));
        // Wall-clock around the streaming generation for the `/v1/loads`
        // last tok/s gauge (recorded at the `Done` terminal below).
        let gen_started = Instant::now();
        let decoded_before = lumen_mlx::decoded_tokens();
        let result = if let Some(turns) = history.as_deref() {
            // See the non-streaming path: post-strip turns line up with
            // `images`, which is already indexed by the survivors.
            let on_event = |ev: BackendStreamEvent<'_>| -> Result<()> {
                match ev {
                    BackendStreamEvent::Text(t) => {
                        if let Some(js) = json_stop.as_ref() {
                            // response_format: stream up to the first
                            // complete JSON value, then end the decode loop
                            // (reuses the stopped_by_seq early-break path).
                            let (emit, stopped) = js.borrow_mut().push(t);
                            if !emit.is_empty() {
                                deliver_or_gone(token_tx, StreamEvent::Delta(emit))?;
                            }
                            if stopped {
                                stopped_by_seq.set(true);
                                return Err(anyhow::anyhow!(STOP_SEQUENCE_BREAK));
                            }
                        } else {
                            // The `stopped_by_seq` flag distinguishes the early
                            // break from a real error in the match below.
                            let r = stream_text_through_stops(
                                &mut stop_matcher.borrow_mut(),
                                t,
                                token_tx,
                            );
                            if r.is_err() {
                                stopped_by_seq.set(true);
                            }
                            return r;
                        }
                    }
                    BackendStreamEvent::Reasoning(t) => {
                        deliver_or_gone(token_tx, StreamEvent::ReasoningDelta(t.to_string()))?;
                    }
                    BackendStreamEvent::ToolCallStart { name } => {
                        tool_stream.borrow_mut().announce(name, token_tx)?;
                    }
                    BackendStreamEvent::ToolCallArgs { fragment } => {
                        tool_stream.borrow_mut().args(fragment, token_tx)?;
                    }
                    BackendStreamEvent::ToolCallEnd => {
                        tool_stream.borrow_mut().end(token_tx)?;
                    }
                }
                Ok(())
            };
            let thinking =
                req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
            self.backend.chat_streaming_from_history_with_images(
                turns,
                images.as_deref().unwrap_or_default(),
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                thinking,
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                response_schema.as_ref(),
                on_event,
            )
        } else {
            let on_event = |ev: BackendStreamEvent<'_>| -> Result<()> {
                match ev {
                    BackendStreamEvent::Text(t) => {
                        if let Some(js) = json_stop.as_ref() {
                            // response_format: stream up to the first
                            // complete JSON value, then end the decode loop
                            // (reuses the stopped_by_seq early-break path).
                            let (emit, stopped) = js.borrow_mut().push(t);
                            if !emit.is_empty() {
                                deliver_or_gone(token_tx, StreamEvent::Delta(emit))?;
                            }
                            if stopped {
                                stopped_by_seq.set(true);
                                return Err(anyhow::anyhow!(STOP_SEQUENCE_BREAK));
                            }
                        } else {
                            // The `stopped_by_seq` flag distinguishes the early
                            // break from a real error in the match below.
                            let r = stream_text_through_stops(
                                &mut stop_matcher.borrow_mut(),
                                t,
                                token_tx,
                            );
                            if r.is_err() {
                                stopped_by_seq.set(true);
                            }
                            return r;
                        }
                    }
                    BackendStreamEvent::Reasoning(t) => {
                        deliver_or_gone(token_tx, StreamEvent::ReasoningDelta(t.to_string()))?;
                    }
                    BackendStreamEvent::ToolCallStart { name } => {
                        tool_stream.borrow_mut().announce(name, token_tx)?;
                    }
                    BackendStreamEvent::ToolCallArgs { fragment } => {
                        tool_stream.borrow_mut().args(fragment, token_tx)?;
                    }
                    BackendStreamEvent::ToolCallEnd => {
                        tool_stream.borrow_mut().end(token_tx)?;
                    }
                }
                Ok(())
            };
            let thinking =
                req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
            self.backend.chat_streaming_with_images(
                &messages,
                images.as_deref().unwrap_or_default(),
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                thinking,
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                response_schema.as_ref(),
                on_event,
            )
        };

        match result {
            Ok(mut parsed) => {
                // Release any partial tail the stop matcher was holding back
                // (a fragment that could have been the prefix of a stop string
                // but never completed) so it still streams to the client.
                let tail = stop_matcher.borrow_mut().flush();
                if !tail.is_empty() {
                    let _ = token_tx.deliver(StreamEvent::Delta(tail));
                }
                // Bug A: resolve abbreviated tool names (e.g. the model dropped
                // an MCP namespace) by unique suffix match before emitting.
                remap_tool_call_names(&mut parsed.tool_calls, &tools_owned);
                // Every call not already on the stream goes out now, one at a
                // time as a start / arguments / stop trio, so the SSE layer
                // can synthesize OpenAI `delta.tool_calls` chunks.
                tool_stream
                    .into_inner()
                    .finish(&parsed.tool_calls, token_tx);
                let completion_tokens = tokens_decoded_since(decoded_before);
                // A stop sequence or a complete JSON value ends here too: the
                // decode loops end on the sink's error and finish the turn. The
                // reason is the stop even if that token also spent the budget.
                let finish_reason = FinishReason::resolve(
                    parsed.stop,
                    parsed.reports_tool_calls(),
                    stopped_by_seq.get(),
                );
                if token_tx.deliver(StreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason,
                    stop_sequence: stop_matcher.borrow().matched().map(str::to_owned),
                }) {
                    self.load_stats
                        .record_elapsed(prompt_tokens, completion_tokens, gen_started);
                }
            }
            Err(e) if client_gone(&e) => {
                eprintln!("[chat-stream] client disconnected — stopped decoding");
            }
            Err(_) if stopped_by_seq.get() => {
                // The decode failed after a stop sequence ended the reply. The
                // visible text up to the stop was already streamed (already
                // trimmed by the matcher), so the client has its whole answer:
                // finish it with a `Done` rather than an error. Any held tail
                // beyond the stop is intentionally dropped — do NOT flush here.
                let completion_tokens = tokens_decoded_since(decoded_before);
                if token_tx.deliver(StreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason: FinishReason::Stop,
                    // OpenAI has no field for it; `None` for a JSON-value stop.
                    stop_sequence: stop_matcher.borrow().matched().map(str::to_owned),
                }) {
                    self.load_stats
                        .record_elapsed(prompt_tokens, completion_tokens, gen_started);
                }
            }
            Err(e) => {
                eprintln!("[chat-stream] ERR: {e:#}");
                let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
            }
        }
    }

    /// Admit a stream before sending Start so refusals can still be HTTP errors.
    fn admit_stream(
        &mut self,
        prompt_tokens: u32,
        requested: usize,
        token_tx: &StreamTx,
    ) -> Option<usize> {
        match guard_prompt_fits(&mut self.backend, prompt_tokens, requested) {
            Ok(limit) => {
                let _ = token_tx.deliver(StreamEvent::Start { prompt_tokens });
                Some(limit)
            }
            Err(e) => {
                let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
                None
            }
        }
    }

    /// Handle a streaming Anthropic messages request.
    fn anthropic_messages_streaming(&mut self, req: &AnthropicRequest, token_tx: &StreamTx) {
        let _tokenize = TokenizeSpan::begin(&self.backend, "messages-stream");
        let image_total = req
            .messages
            .iter()
            .map(anthropic_image_blocks)
            .sum::<usize>();
        if let Err(e) = ensure_image_count(image_total, "messages-stream request") {
            let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
            return;
        }
        let needs_structured = anthropic_needs_structured_history(&req.messages);
        let ov = req.sampling_overrides();

        let system_text = anthropic_system_text(req);
        let mut messages = anthropic_flat_messages(req, system_text.as_deref());
        // Images ride beside the flattened text and must survive the same
        // strip — see `images_aligned_to_kept` on the OpenAI path.
        let all_images = match anthropic_images_flat(&req.messages, system_text.is_some()) {
            Ok(v) => v,
            Err(e) => {
                let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
                return;
            }
        };
        let kept = lumen_mlx::chat_io::strip_client_meta_wrappers_flat_indexed(&mut messages);
        let images: Option<Vec<Vec<Vec<u8>>>> = if kept.iter().any(|&i| !all_images[i].is_empty()) {
            Some(kept.iter().map(|&i| all_images[i].clone()).collect())
        } else {
            None
        };

        // Hoisted above the count for the same reason as the OpenAI stream: the
        // count has to render the tool block the model is about to be shown.
        let tools_owned = anthropic_tools_to_defs(req.tools.as_deref());
        let tool_choice =
            resolve_anthropic_tool_choice(req.tool_choice.as_ref(), !tools_owned.is_empty());
        let tools_owned = tools_visible_to_model(tools_owned, &tool_choice);

        // Counted in each branch from what that branch decodes — a tool-history
        // request from its turns, which only exist once the branch has built
        // them — then guarded and announced (`admit_stream`).
        let image_tokens = images
            .as_deref()
            .map(|i| self.backend.image_prompt_tokens(i))
            .unwrap_or(0);
        let anthropic_thinking =
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
        let prompt_tokens: u32;

        // Phase 1.5: structured-history dispatch for Anthropic streaming, the
        // turns `anthropic_messages` builds (`AnthropicHistory`), except that a
        // message of another role is left out rather than refused.
        //
        // The turn's tool calls on the stream, as on the OpenAI route.
        let mut tool_stream = ToolCallStream::new(&tools_owned, "toolu_");
        // `stop_sequences`, applied as the OpenAI stream applies `stop`: text
        // that could still grow into a sequence is held back, so one split
        // across two pieces is caught and never reaches the client.
        let mut stops = lumen_core::stop::StopMatcher::new(ov.stop.clone());
        let gen_started = Instant::now();
        let decoded_before = lumen_mlx::decoded_tokens();
        let result = if needs_structured {
            let history = AnthropicHistory::new(&req.messages);
            // Message-indexed view of the already-decoded images (the flat
            // vector carries a leading slot for the synthesized system entry).
            let msg_images: &[Vec<Vec<u8>>] = &all_images[usize::from(system_text.is_some())..];
            let built = history
                .turns(
                    &req.messages,
                    system_text.as_deref(),
                    msg_images,
                    |_| Ok(()),
                )
                .and_then(|turns| {
                    let images = history.turn_images(
                        &req.messages,
                        system_text.is_some(),
                        msg_images,
                        turns.len(),
                    )?;
                    Ok((turns, images))
                });
            let (mut turns, turn_images) = match built {
                Ok(v) => v,
                Err(e) => {
                    let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
                    return;
                }
            };
            let kept = lumen_mlx::chat_io::strip_client_meta_wrappers_indexed(&mut turns);
            let turn_images: Vec<Vec<Vec<u8>>> =
                kept.iter().map(|&i| turn_images[i].clone()).collect();
            prompt_tokens = self
                .backend
                .count_history_prompt_tokens(
                    &turns,
                    anthropic_thinking,
                    &ov,
                    &tools_owned,
                    &tool_choice,
                    false,
                )
                .saturating_add(image_tokens);
            let Some(max_new) = self.admit_stream(prompt_tokens, req.max_tokens, token_tx) else {
                return;
            };
            let on_event = anthropic_stream_sink(token_tx, &mut stops, &mut tool_stream);
            self.backend.chat_streaming_from_history_with_images(
                &turns,
                &turn_images,
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family()),
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                // Anthropic Messages API has no `response_format` field.
                None,
                on_event,
            )
        } else {
            prompt_tokens = self
                .backend
                .count_chat_prompt_tokens(
                    &messages,
                    anthropic_thinking,
                    &ov,
                    &tools_owned,
                    &tool_choice,
                    false,
                )
                .saturating_add(image_tokens);
            let Some(max_new) = self.admit_stream(prompt_tokens, req.max_tokens, token_tx) else {
                return;
            };
            let on_event = anthropic_stream_sink(token_tx, &mut stops, &mut tool_stream);
            let thinking =
                req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
            self.backend.chat_streaming_with_images(
                &messages,
                images.as_deref().unwrap_or_default(),
                max_new,
                req.temperature,
                req.top_p,
                &ov,
                thinking,
                req.session_id.as_deref(),
                &tools_owned,
                &tool_choice,
                // Anthropic Messages API has no `response_format` field.
                None,
                on_event,
            )
        };

        match result {
            Ok(mut parsed) => {
                // No sequence completed: release the tail held back in case it
                // did, ahead of the tool blocks, as the OpenAI stream does.
                let tail = stops.flush();
                if !tail.is_empty() {
                    let _ = token_tx.deliver(StreamEvent::Delta(tail));
                }
                // Bug A: resolve abbreviated tool names (e.g. the model dropped
                // an MCP namespace) by unique suffix match before emitting.
                remap_tool_call_names(&mut parsed.tool_calls, &tools_owned);
                tool_stream.finish(&parsed.tool_calls, token_tx);
                let completion_tokens = tokens_decoded_since(decoded_before);
                // A completed sequence ends decoding through the arm below when
                // the backend stops on the sink's error. Qwen's plain loop does
                // not, and lands here with the matcher having swallowed the rest;
                // the stream still ended at the sequence.
                let matched = stops.matched().map(str::to_owned);
                let finish_reason = FinishReason::resolve(
                    parsed.stop,
                    parsed.reports_tool_calls(),
                    matched.is_some(),
                );
                if token_tx.deliver(StreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason,
                    stop_sequence: matched,
                }) {
                    self.load_stats
                        .record_elapsed(prompt_tokens, completion_tokens, gen_started);
                }
            }
            Err(e) if client_gone(&e) => {
                eprintln!("[anthropic-stream] client disconnected — stopped decoding");
            }
            Err(_) if stops.matched().is_some() => {
                // The decode failed after a stop sequence ended the reply; the
                // text before it is already out and the rest is dropped.
                let completion_tokens = tokens_decoded_since(decoded_before);
                if token_tx.deliver(StreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason: FinishReason::Stop,
                    stop_sequence: stops.matched().map(str::to_owned),
                }) {
                    self.load_stats
                        .record_elapsed(prompt_tokens, completion_tokens, gen_started);
                }
            }
            Err(e) => {
                let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
            }
        }
    }

    /// Drop a per-session prompt cache. Returns true if the session existed.
    pub fn drop_session(&mut self, session_id: &str) -> bool {
        self.backend.drop_session(session_id)
    }

    /// Drop an A1 prefix-cache entry by its auto-generated key. Returns true
    /// if the entry existed.
    pub fn drop_prefix_cache(&mut self, key: &str) -> bool {
        self.backend.drop_prefix_cache(key)
    }

    /// Clear all A1 prefix-cache entries. Returns the number released.
    pub fn clear_prefix_cache(&mut self) -> usize {
        self.backend.clear_prefix_cache()
    }

    /// List available models.
    pub fn list_models(&self) -> ModelListResponse {
        ModelListResponse {
            object: "list".into(),
            data: vec![ModelObject {
                id: self.model_id.clone(),
                object: "model".into(),
                created: unix_timestamp(),
                owned_by: "turboquant".into(),
            }],
        }
    }
}

/// Assemble an Anthropic `content[]` array, in the order the Messages API
/// defines: `thinking` first, then `text`, then one `tool_use` per call.
///
/// `emit_thinking` is the *request's* flag, not the backend's. On this API the
/// two are the same thing — `AnthropicRequest::enable_thinking_with_backend_default`
/// ignores the backend default on purpose — but naming the parameter after the
/// request keeps it obvious that a client which never asked for extended
/// thinking must not start receiving a block type it does not expect.
fn anthropic_content_blocks(
    reasoning: &str,
    visible: &str,
    tool_calls: &[lumen_mlx::chat_io::ParsedToolCall],
    emit_thinking: bool,
    mut new_tool_id: impl FnMut() -> String,
) -> Vec<AnthropicResponseBlock> {
    let mut content: Vec<AnthropicResponseBlock> = Vec::new();
    let reasoning = reasoning.trim();
    if emit_thinking && !reasoning.is_empty() {
        content.push(AnthropicResponseBlock::thinking(reasoning));
    }
    let visible = visible.trim();
    if !visible.is_empty() {
        content.push(AnthropicResponseBlock::Text {
            text: visible.to_string(),
        });
    }
    for call in tool_calls {
        content.push(AnthropicResponseBlock::ToolUse {
            id: new_tool_id(),
            name: call.name.clone(),
            input: call.arguments.clone(),
        });
    }
    // No text and no tool calls: fall back to an empty text block so the
    // response still conforms (`content[]` cannot be empty). Keyed on that
    // rather than on `content.is_empty()`, because a turn that spent its whole
    // budget thinking now leaves a thinking block behind and a client reading
    // `content[0].text` should still find one.
    if !content
        .iter()
        .any(|b| !matches!(b, AnthropicResponseBlock::Thinking { .. }))
    {
        content.push(AnthropicResponseBlock::Text {
            text: String::new(),
        });
    }
    content
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Whether reasoning/thinking should also be mirrored into `content` wrapped
/// in a `<think>…</think>` envelope (legacy dual emission). Default `false`,
/// matching Ollama's OpenAI-compat layer (thinking lives only in the
/// `reasoning` field; `content` is the visible answer alone). Opt back in with
/// `LUMEN_REASONING_IN_CONTENT=1` for text-tag-only clients.
pub(crate) fn reasoning_in_content() -> bool {
    std::env::var("LUMEN_REASONING_IN_CONTENT")
        .map(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

/// What a reply reports as its completion tokens: every token this thread decoded since
/// `before`, a [`lumen_mlx::decoded_tokens`] reading taken ahead of the decode. The reasoning, the
/// tool-call markup and the end-of-turn token count too, as `max_tokens` counts them, so a reply
/// cut by its budget reports the budget.
fn tokens_decoded_since(before: u64) -> u32 {
    token_count((lumen_mlx::decoded_tokens() - before) as usize)
}

/// Resolve the prompt-token REJECT cap shared by the streaming and
/// non-streaming chat paths. Guards the MLX prefill from OOM-crashing on
/// oversized prompts: a prompt of ~20k (Gemma-4-26B) to ~32k (Qwen3.6-35B)
/// Explicit operator prompt-length cap (`LUMEN_MAX_PROMPT_TOKENS`).
///
/// `LUMEN_PREFILL_CHUNK` is intentionally NOT consulted here: chunked prefill
/// bounds activation memory per step, and the desktop CONTEXT card's Prefill
/// field must not silently cap prompts below `LUMEN_MAX_CTX`. When unset (or
/// `0`), the prompt ceiling is controlled by the backend's `max_context()`
/// (which already reflects `LUMEN_MAX_CTX`) plus the live memory guard
/// (`prefill_peak` / `refuse_prefill_past_working_set`). Only backends that
/// report no `max_context()` fall back to the 16K safety default.
fn resolve_explicit_prompt_cap() -> Option<u32> {
    std::env::var("LUMEN_MAX_PROMPT_TOKENS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&n| n > 0)
}

fn token_count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Reserve at least one token for decoding, independently of the prompt-only cap.
/// Pure helper for [`effective_prompt_cap_for`]: combines an optional explicit
/// `LUMEN_MAX_PROMPT_TOKENS` cap with the backend's `max_context()`.
///
/// Returns `(effective_limit, operator_cap_opt)`.
fn compute_effective_prompt_cap(
    explicit_cap: Option<u32>,
    max_ctx: Option<u32>,
) -> (u32, Option<u32>) {
    match (explicit_cap, max_ctx.map(|n| n.saturating_sub(1))) {
        (Some(cap), Some(mc)) => (cap.min(mc), Some(cap)),
        (Some(cap), None) => (cap, Some(cap)),
        (None, Some(mc)) => (mc, None),
        (None, None) => (16_384, Some(16_384)),
    }
}

/// Effective prompt-token reject limit: the backend's `max_context()`
/// (incorporating `LUMEN_MAX_CTX`), further lowered only if the operator
/// explicitly set `LUMEN_MAX_PROMPT_TOKENS`. Backends without a declared
/// `max_context()` fall back to 16,384 tokens.
/// Returns `(effective_limit, operator_cap_opt, max_ctx_opt)` for
/// messaging/logging.
fn effective_prompt_cap_for(backend: &ModelBackend) -> (u32, Option<u32>, Option<u32>) {
    let explicit_cap = resolve_explicit_prompt_cap();
    let max_ctx = backend.max_context();
    let (effective, operator_cap) = compute_effective_prompt_cap(explicit_cap, max_ctx);
    (effective, operator_cap, max_ctx)
}

/// Pre-flight prompt-size guard shared by every chat entry (OpenAI + Anthropic,
/// streaming + non-streaming). Rejects an oversized prompt BEFORE prefill so it
/// never reaches Metal (an over-ctx prefill OOM-aborts the process — a C++
/// exception Rust cannot catch, so rejection is the only defense). On reject it
/// emits a single parseable `[mlx-guard] PROMPT_REJECTED ...` stderr line that
/// the desktop app watches for to pop the "prompt too large" modal, and returns
/// an `Err` whose message explains the cause + the fix.
fn guard_prompt_fits(
    backend: &mut ModelBackend,
    prompt_tokens: u32,
    requested: usize,
) -> Result<usize> {
    let (effective, operator_cap, max_ctx) = effective_prompt_cap_for(backend);
    if prompt_tokens > effective {
        // The count guard would refuse without ever asking the memory side.
        // Ask it anyway: the hint tells the operator what the machine can
        // actually hold, not just that the cap was hit.
        let memory_max = memory_max_tokens(backend, prompt_tokens);
        refuse_oversized_prompt(prompt_tokens, effective, operator_cap, max_ctx, memory_max)?;
    }
    let limit = match max_ctx {
        Some(ctx) => {
            let room =
                ContextWindow::new(ctx as usize).reply_limit(prompt_tokens as usize, requested);
            if room == 0 {
                return Err(anyhow::anyhow!("model context has no space for a reply"));
            }
            room
        }
        None => requested,
    };
    let Some(peak) = backend.prefill_peak(prompt_tokens) else {
        return Ok(limit);
    };
    let peak = measured_after_shedding(peak, |how, overage| {
        backend
            .shed_retained(how, overage)
            .then(|| backend.prefill_peak(prompt_tokens))
            .flatten()
    });
    refuse_prefill_past_working_set(prompt_tokens, peak)?;
    Ok(limit)
}

/// Most steps one prompt may let go of before it is refused: a backend holds a handful of
/// snapshots or sessions, and a backend that said yes without letting go of anything must not
/// hold the engine in this loop.
const MAX_SHED_STEPS: usize = 64;

/// What is resident counts state this prefill may not have: rewind points, prefix snapshots,
/// sessions, and the retained conversation's caches when the prompt shares nothing with them,
/// which the request lets go of before it feeds a token. The prompt is not known here, so a
/// prefill that does not fit is measured again after the backend lets go of what it can, one
/// unit at a time and cheapest first ([`lumen_mlx::Sheddable`]; `shed` does a step and returns
/// the new measure, `None` when it had nothing more to let go of), and refused only if it still
/// does not fit. A refusal that left the state in place would refuse the same prompt on every
/// retry.
///
/// This is not a pure check: a prompt that would have been refused may cost the next request
/// the state that was let go of. It is the price of a prompt that fits, and a prompt that could
/// not fit even without any of it is not let near it (the backends step only when letting go of
/// everything beyond the weights could cover the overage).
fn measured_after_shedding(
    mut peak: lumen_mlx::PrefillPeak,
    mut shed: impl FnMut(lumen_mlx::Shed, u64) -> Option<lumen_mlx::PrefillPeak>,
) -> lumen_mlx::PrefillPeak {
    let gb = |b: u64| b as f64 / 1e9;
    let mut steps = 0;
    for how in lumen_mlx::Shed::IN_ORDER {
        while peak.exceeds() && steps < MAX_SHED_STEPS {
            let Some(after) = shed(how, peak.overage()) else {
                break;
            };
            steps += 1;
            eprintln!(
                "[mlx-guard] SHED_RETAINED how={how:?} resident_gb={:.1}->{:.1} \
                 transient_gb={:.1} working_set_gb={:.1}",
                gb(peak.resident),
                gb(after.resident),
                gb(after.transient),
                gb(after.working_set)
            );
            peak = after;
        }
    }
    peak
}

/// A count says nothing about the machine: a prompt under the cap can still need more memory
/// than the GPU keeps resident (a 27B on a 36 GB Mac peaks at ~26 GB for 32K tokens), and
/// pushing one through once rebooted the machine. Refused here, before prefill, when the
/// predicted peak ([`lumen_mlx::PrefillPeak`]) is past the device's working set. Same
/// `PROMPT_REJECTED` line as the count guard, with the memory figures.
fn refuse_prefill_past_working_set(prompt_tokens: u32, peak: lumen_mlx::PrefillPeak) -> Result<()> {
    if !peak.exceeds() {
        return Ok(());
    }
    let gb = |b: u64| b as f64 / 1e9;
    eprintln!(
        "[mlx-guard] PROMPT_REJECTED prompt_tokens={prompt_tokens} reason=memory \
         predicted_peak_gb={:.1} resident_gb={:.1} working_set_gb={:.1}",
        gb(peak.resident + peak.transient),
        gb(peak.resident),
        gb(peak.working_set)
    );
    Err(PromptTooLarge(format!(
        "prompt too large for this machine: prefilling {prompt_tokens} tokens needs about \
         {:.1} GB at its peak ({:.1} GB in use plus {:.1} GB for the prefill), more than \
         the {:.1} GB the GPU keeps resident. Trim the prompt or the conversation, or use a \
         smaller model.",
        gb(peak.resident + peak.transient),
        gb(peak.resident),
        gb(peak.transient),
        gb(peak.working_set)
    ))
    .into())
}

/// The largest prompt the machine can hold right now, from the prefill-peak
/// prediction: the largest `n` in `[0, prompt_tokens]` whose predicted peak
/// (resident + transient) stays under the working set. `None` when the backend
/// has no prediction to make.
fn memory_max_tokens(backend: &ModelBackend, prompt_tokens: u32) -> Option<u32> {
    let at_prompt = backend.prefill_peak(prompt_tokens)?;
    if !at_prompt.exceeds() {
        // Memory fits the prompt: only the cap is binding. At least this many
        // tokens are safe (more may fit; we do not invent a number).
        return Some(prompt_tokens);
    }
    let at_zero = backend.prefill_peak(0)?;
    if at_zero.exceeds() {
        // Resident + fixed cost alone exceeds the working set: nothing fits.
        return Some(0);
    }
    // Binary search the largest fitting `n` (transient grows with `n`).
    let mut lo = 0u32; // fits (the zero-token case above)
    let mut hi = prompt_tokens; // known not to fit
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let fits = backend.prefill_peak(mid).is_some_and(|p| !p.exceeds());
        if fits {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo - 1)
}

/// The decision [`guard_prompt_fits`] makes once the limits are known.
fn refuse_oversized_prompt(
    prompt_tokens: u32,
    effective: u32,
    operator_cap: Option<u32>,
    max_ctx: Option<u32>,
    memory_max: Option<u32>,
) -> Result<()> {
    if prompt_tokens <= effective {
        return Ok(());
    }
    let max_ctx_field = max_ctx
        .map(|m| m.to_string())
        .unwrap_or_else(|| "none".to_string());
    let prompt_cap_field = operator_cap
        .map(|c| c.to_string())
        .unwrap_or_else(|| "none".to_string());
    // Space-delimited key=val so the app's log watcher can parse it without a
    // structured side-channel (the app tails server stderr).
    eprintln!(
        "[mlx-guard] PROMPT_REJECTED prompt_tokens={prompt_tokens} effective_cap={effective} \
         max_ctx={max_ctx_field} prompt_cap={prompt_cap_field}"
    );
    // Flash-Next can derive its entire window from the prompt cap. Name
    // both settings when they match or share the same usable input limit.
    let hint = match (max_ctx, operator_cap) {
        (Some(mc), Some(cap)) if mc == cap || mc.saturating_sub(1) == cap => format!(
            " The {mc}-token model context (LUMEN_MAX_CTX) reserves one token for a reply, \
             leaving {effective} input tokens. The server prompt cap (LUMEN_MAX_PROMPT_TOKENS) \
             is {cap}. Trim the prompt or raise the limits only if memory allows."
        ),
        (Some(mc), cap) if cap.is_none_or(|n| mc < n) => format!(
            " The {mc}-token model context (LUMEN_MAX_CTX) reserves one token for a reply, \
             leaving {effective} input tokens. Trim the prompt or raise LUMEN_MAX_CTX \
             only if memory allows."
        ),
        _ => format!(
            " Server prompt cap is {effective} tokens (LUMEN_MAX_PROMPT_TOKENS). \
             Trim the prompt, or raise the cap only if there is enough RAM for the \
             longer prefill."
        ),
    };
    let memory_hint = match memory_max {
        None => String::new(),
        Some(0) => " The machine has no headroom left for any further prefill: free memory \
                    (or restart the server) before raising the cap."
            .to_string(),
        Some(n) => format!(
            " The machine can hold about {n} tokens right now (resident + prefill vs the \
             working set): raise the cap to at most {n}."
        ),
    };
    Err(PromptTooLarge(format!(
        "prompt too large: {prompt_tokens} tokens > limit {effective}.{hint}{memory_hint}"
    ))
    .into())
}

#[cfg(test)]
mod prefill_peak_guard {
    use super::{
        MAX_SHED_STEPS, PromptTooLarge, measured_after_shedding, refuse_prefill_past_working_set,
    };
    use lumen_mlx::{PrefillPeak, Shed};

    const GB: u64 = 1_000_000_000;

    #[test]
    fn a_prefill_past_the_working_set_is_a_400_and_one_inside_passes() {
        let inside = PrefillPeak {
            resident: 15 * GB,
            transient: 11 * GB,
            working_set: 30 * GB,
        };
        assert!(refuse_prefill_past_working_set(32_768, inside).is_ok());
        let past = PrefillPeak {
            resident: 15 * GB,
            transient: 16 * GB,
            working_set: 30 * GB,
        };
        let err = refuse_prefill_past_working_set(90_000, past).expect_err("must refuse");
        assert!(
            err.downcast_ref::<PromptTooLarge>().is_some(),
            "a 400, not a 500: {err:#}"
        );
        let msg = format!("{err:#}");
        assert!(msg.contains("31.0 GB") && msg.contains("30.0 GB"), "{msg}");
    }

    fn peak(resident_gb: u64) -> PrefillPeak {
        PrefillPeak {
            resident: resident_gb * GB,
            transient: 4 * GB,
            working_set: 30 * GB,
        }
    }

    /// RED before the shedding: a conversation's retained state counted against a prefill that
    /// lets go of it, so a prompt that fit was refused, and refused again on every retry because
    /// the refusal left the state where it was.
    #[test]
    fn a_prefill_that_fits_once_the_backend_lets_go_of_state_is_not_refused() {
        // 27 GB resident and 4 GB for the prefill is 31 GB on a 30 GB working set; the older
        // points are 2 GB of it, and letting go of them is enough.
        let mut asked = Vec::new();
        let measured = measured_after_shedding(peak(27), |how, overage| {
            asked.push((how, overage));
            Some(peak(25))
        });
        assert!(!measured.exceeds());
        assert_eq!(
            asked,
            [(Shed::OlderPoints, GB)],
            "the cheaper let-go was enough"
        );
    }

    #[test]
    fn the_conversation_is_let_go_of_only_when_the_older_points_were_not_enough() {
        let mut asked = Vec::new();
        let mut older_given = false;
        // 28 GB and 4 for the prefill: 2 GB past the working set. The older points are 1 GB of it.
        let measured = measured_after_shedding(peak(28), |how, overage| {
            asked.push((how, overage));
            match how {
                Shed::OlderPoints if !older_given => {
                    older_given = true;
                    Some(peak(27))
                }
                Shed::OlderPoints => None,
                Shed::Conversation => Some(peak(19)),
            }
        });
        assert!(!measured.exceeds());
        assert_eq!(
            asked,
            [
                (Shed::OlderPoints, 2 * GB),
                (Shed::OlderPoints, GB),
                (Shed::Conversation, GB)
            ],
            "the cheaper let-go first, until it had nothing more, and the second told how far past \
             it still was"
        );
    }

    /// RED when each stage was asked once: a backend that holds many small units (snapshots,
    /// sessions) gives up one a step, and one step is rarely enough.
    #[test]
    fn a_backend_that_gives_up_one_unit_at_a_step_is_asked_again_until_the_prefill_fits() {
        // 33 GB resident and 4 for the prefill is 7 GB past a 30 GB working set; a unit is 2 GB.
        let mut resident = 33;
        let mut asked = Vec::new();
        let measured = measured_after_shedding(peak(resident), |how, overage| {
            asked.push((how, overage));
            resident -= 2;
            Some(peak(resident))
        });
        assert!(!measured.exceeds());
        assert_eq!(
            asked,
            [
                (Shed::OlderPoints, 7 * GB),
                (Shed::OlderPoints, 5 * GB),
                (Shed::OlderPoints, 3 * GB),
                (Shed::OlderPoints, GB),
            ],
            "the cheaper kind until it fits, each told how far past it still was"
        );
    }

    #[test]
    fn the_conversation_is_asked_for_once_the_cheaper_units_have_run_out() {
        let mut older_left = 2;
        let mut resident = 33;
        let mut asked = Vec::new();
        let measured = measured_after_shedding(peak(resident), |how, overage| {
            asked.push((how, overage));
            match how {
                Shed::OlderPoints if older_left > 0 => {
                    older_left -= 1;
                    resident -= 1;
                    Some(peak(resident))
                }
                Shed::OlderPoints => None,
                Shed::Conversation => Some(peak(12)),
            }
        });
        assert!(!measured.exceeds());
        assert_eq!(
            asked,
            [
                (Shed::OlderPoints, 7 * GB),
                (Shed::OlderPoints, 6 * GB),
                (Shed::OlderPoints, 5 * GB),
                (Shed::Conversation, 5 * GB),
            ]
        );
    }

    /// What the backend cannot let go of is refused with what is resident, as before: the measure
    /// stands when it has nothing to give up.
    #[test]
    fn a_prefill_that_still_does_not_fit_is_refused_with_the_last_measure() {
        let measured = measured_after_shedding(peak(29), |_, _| None);
        assert_eq!(measured, peak(29));
        assert!(measured.exceeds());

        // It gave something up and it was not enough: the measure is the one it gave last.
        let mut gave = 0;
        let measured = measured_after_shedding(peak(29), |how, _| {
            if how == Shed::Conversation || gave == 1 {
                return None;
            }
            gave += 1;
            Some(peak(28))
        });
        assert!(measured.exceeds());
        assert_eq!(measured.resident, 28 * GB);
    }

    /// A backend that says yes and gives nothing up does not hold the engine: the steps are
    /// bounded, and the prompt is refused with the measure it has.
    #[test]
    fn a_backend_that_always_says_yes_is_asked_a_bounded_number_of_times() {
        let mut asked = 0;
        let measured = measured_after_shedding(peak(29), |_, _| {
            asked += 1;
            Some(peak(29))
        });
        assert!(measured.exceeds());
        assert_eq!(asked, MAX_SHED_STEPS);
    }

    #[test]
    fn a_prefill_that_fits_asks_for_nothing_to_be_let_go_of() {
        let measured = measured_after_shedding(peak(20), |_, _| {
            panic!("a prefill inside the working set sheds nothing")
        });
        assert_eq!(measured, peak(20));
    }
}

/// Maximum number of images accepted in one chat / messages request.
const MAX_IMAGES_PER_REQUEST: usize = 50;

/// A request whose image count exceeds [`MAX_IMAGES_PER_REQUEST`].
///
/// Typed so the routes can tell it from an inference failure: it is the
/// client's to fix, so it goes out as 400 rather than 500.
#[derive(Debug)]
pub struct TooManyImages(String);

impl std::fmt::Display for TooManyImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TooManyImages {}

/// Reject a request whose image count exceeds [`MAX_IMAGES_PER_REQUEST`].
fn ensure_image_count(n: usize, kind: &str) -> Result<()> {
    if n > MAX_IMAGES_PER_REQUEST {
        Err(TooManyImages(format!(
            "too many images ({n}): at most {MAX_IMAGES_PER_REQUEST} allowed per {kind}"
        ))
        .into())
    } else {
        Ok(())
    }
}

/// A prompt [`guard_prompt_fits`] refused.
///
/// Typed so the routes can tell it from an inference failure: it is the
/// client's to fix, so it goes out as 400 rather than 500 — and SDKs retry a
/// 5xx, which for an oversized prompt only repeats the refusal.
#[derive(Debug)]
pub struct PromptTooLarge(String);

impl std::fmt::Display for PromptTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PromptTooLarge {}

/// Streaming analogue of [`first_json_value_end`]: a stateful tracker fed the
/// decoded text chunks of a `response_format` stream. It emits text up to and
/// including the first complete balanced JSON value, then signals `stopped` so
/// the decode loop ends — trimming the trailing prose that llguidance's
/// JSON-schema grammar permits after the closing `}` (it never forces EOS at
/// completion). String- and escape-aware so braces inside strings don't count.
#[derive(Default)]
struct JsonValueStop {
    started: bool,
    depth: i32,
    in_str: bool,
    escaped: bool,
    done: bool,
}

impl JsonValueStop {
    /// Feed one decoded text chunk. Returns `(emit, stopped)` — `emit` is the
    /// portion of `t` to stream (truncated at the JSON close on completion),
    /// `stopped` is true once the first complete value has closed.
    fn push(&mut self, t: &str) -> (String, bool) {
        if self.done {
            return (String::new(), true);
        }
        for (i, &c) in t.as_bytes().iter().enumerate() {
            if self.in_str {
                if self.escaped {
                    self.escaped = false;
                } else if c == b'\\' {
                    self.escaped = true;
                } else if c == b'"' {
                    self.in_str = false;
                }
                continue;
            }
            match c {
                b'"' => self.in_str = true,
                b'{' | b'[' => {
                    self.started = true;
                    self.depth += 1;
                }
                b'}' | b']' => {
                    self.depth -= 1;
                    if self.started && self.depth == 0 {
                        self.done = true;
                        // `i` lands on a `}`/`]` (ASCII) so `i + 1` is a char
                        // boundary.
                        return (t[..i + 1].to_string(), true);
                    }
                }
                _ => {}
            }
        }
        (t.to_string(), false)
    }
}

fn gen_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    // Append a process-local monotonic counter so concurrent requests within
    // the same second don't collide (unix_timestamp has 1s resolution).
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{:x}-{:x}", unix_timestamp(), n)
}

// ── Tool-calling bridges ─────────────────────────────────────────────────
//
// Convert the OpenAI / Anthropic request types into the backend-facing
// `ToolDef<'_>` shape, and the backend's `ParsedToolCall` output back into
// each API's wire format. Lifetimes flow from the request that owns the
// underlying strings, so the returned `Vec<ToolDef>` borrows from `req.tools`.

/// Decide whether the request needs the structured-history chat path. We
/// route there only when at least one message carries tool metadata that
/// the flat `(role, content)` shape can't preserve (assistant.tool_calls
/// on a prior turn, or a `role:"tool"` response). Vanilla single-turn
/// requests with `tools[]` defined but no history fall through to the
/// plain path — which still renders tool *definitions* via Phase 1.3's
/// `render_to_ids_with_tools`.
fn needs_structured_history(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| {
        m.role == "tool"
            || m.tool_calls
                .as_ref()
                .map(|c| !c.is_empty())
                .unwrap_or(false)
    })
}

/// Every assistant tool call's arguments, parsed in message order — the owned
/// storage [`openai_tool_calls`] borrows from. OpenAI ships them as a
/// JSON-encoded string; malformed input becomes `{}` rather than failing the
/// whole request.
fn openai_tool_call_args(messages: &[ChatMessage]) -> Vec<serde_json::Value> {
    messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flat_map(|calls| calls.iter()))
        .map(|c| {
            serde_json::from_str(&c.function.arguments).unwrap_or_else(|_| serde_json::json!({}))
        })
        .collect()
}

/// Per-message assistant tool calls, taking their arguments from `args` in the
/// order [`openai_tool_call_args`] produced them.
fn openai_tool_calls<'a>(
    messages: &'a [ChatMessage],
    args: &'a [serde_json::Value],
) -> Vec<Vec<AssistantToolCall<'a>>> {
    let mut next_arg = 0;
    messages
        .iter()
        .map(|m| {
            m.tool_calls
                .as_ref()
                .map(|calls| {
                    calls
                        .iter()
                        .map(|c| {
                            let av = &args[next_arg];
                            next_arg += 1;
                            AssistantToolCall {
                                id: c.id.as_str(),
                                name: c.function.name.as_str(),
                                arguments: av,
                            }
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
        .collect()
}

/// The turns a tool-history OpenAI request decodes from, client meta-wrappers
/// already stripped. Both OpenAI paths decode from these and count them.
fn openai_history_turns<'a>(
    messages: &'a [ChatMessage],
    tool_calls: &'a [Vec<AssistantToolCall<'a>>],
) -> Vec<ChatTurn<'a>> {
    let mut turns: Vec<ChatTurn<'a>> = messages
        .iter()
        .enumerate()
        .map(|(i, m)| match m.role.as_str() {
            "system" | "System" | "SYSTEM" => ChatTurn::System(m.content.as_str()),
            "user" | "User" | "USER" => ChatTurn::User(m.content.as_str()),
            "tool" => ChatTurn::Tool {
                tool_call_id: m.tool_call_id.as_deref().unwrap_or(""),
                name: m.name.as_deref(),
                content: m.content.as_str(),
            },
            _ => ChatTurn::Assistant {
                text: m.content.as_str(),
                tool_calls: tool_calls.get(i).map(Vec::as_slice).unwrap_or(&[]),
            },
        })
        .collect();
    lumen_mlx::chat_io::strip_client_meta_wrappers(&mut turns);
    turns
}

/// Text a turn carries, for the chars/4 fallback when the history count
/// itself fails.
fn turn_text_len(turn: &ChatTurn<'_>) -> usize {
    match turn {
        ChatTurn::System(s) | ChatTurn::User(s) => s.len(),
        ChatTurn::Assistant { text, tool_calls } => {
            text.len()
                + tool_calls
                    .iter()
                    .map(|c| c.name.len() + c.arguments.to_string().len())
                    .sum::<usize>()
        }
        ChatTurn::Tool { content, .. } => content.len(),
    }
}

/// Per-message image attachments, re-indexed onto the post-strip message
/// vector: `kept[i]` is the index in `req.messages` that survived as
/// `messages[i]`, so the returned vector lines up index-for-index with the
/// `(role, content)` pairs the backend receives.
///
/// Returns `None` when nothing survived with an image, which is also the
/// "route to the plain text path" signal — a request whose only image rode on
/// a stripped meta-wrapper turn has no image left to encode.
fn images_aligned_to_kept(messages: &[ChatMessage], kept: &[usize]) -> Option<Vec<Vec<Vec<u8>>>> {
    if !ChatMessage::any_images_at(messages, kept) {
        return None;
    }
    Some(kept.iter().map(|&i| messages[i].images.clone()).collect())
}

/// An Anthropic request's system prompt as one text (its blocks joined by
/// newlines); `None` when there is none or it is empty.
fn anthropic_system_text(req: &AnthropicRequest) -> Option<String> {
    req.system
        .as_ref()
        .map(|sys| match sys {
            AnthropicSystem::Text(s) => s.clone(),
            AnthropicSystem::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| b.text.clone())
                .collect::<Vec<_>>()
                .join("\n"),
        })
        .filter(|s| !s.is_empty())
}

/// The flat `(role, content)` view of an Anthropic request: the system prompt,
/// then every message's text (`as_text`). The plain path's input, and what the
/// prompt is counted from when the history needs no structure.
fn anthropic_flat_messages(req: &AnthropicRequest, system: Option<&str>) -> Vec<(String, String)> {
    system
        .map(|s| ("system".to_string(), s.to_string()))
        .into_iter()
        .chain(
            req.messages
                .iter()
                .map(|m| (m.role.clone(), m.content.as_text())),
        )
        .collect()
}

/// Whether any message carries an image block (what `anthropic_images_flat`
/// decodes), without decoding it.
#[cfg(feature = "mlx-native")]
fn anthropic_has_images(messages: &[AnthropicMessage]) -> bool {
    messages.iter().any(|m| match &m.content {
        AnthropicContent::Text(_) => false,
        AnthropicContent::Blocks(blocks) => blocks
            .iter()
            .any(|b| matches!(b, AnthropicContentBlock::Image { .. })),
    })
}

/// An Anthropic request's history as the structured renderer reads it, built
/// once per message so the turns can borrow from it: an assistant message's
/// text (`as_text`, which also folds a replayed `thinking` block into the
/// leading `<think>` envelope) and its `tool_use` calls (Anthropic ships
/// `input` as real JSON, so nothing is parsed), a user message's `tool_result`
/// blocks (a failed one's content prefixed `[ERROR] ` so the model reads it as
/// a failure and can recover) and its text blocks.
struct AnthropicHistory<'r> {
    assistant_text: Vec<String>,
    assistant_calls: Vec<Vec<AssistantToolCall<'r>>>,
    tool_results: Vec<Vec<(String, String)>>,
    user_text: Vec<String>,
}

impl<'r> AnthropicHistory<'r> {
    fn new(messages: &'r [AnthropicMessage]) -> Self {
        let blocks = |m: &'r AnthropicMessage, role: &str| -> &'r [AnthropicContentBlock] {
            match &m.content {
                AnthropicContent::Blocks(b) if m.role == role => b,
                _ => &[],
            }
        };
        Self {
            assistant_text: messages
                .iter()
                .map(|m| {
                    if m.role == "assistant" {
                        m.content.as_text()
                    } else {
                        String::new()
                    }
                })
                .collect(),
            assistant_calls: messages
                .iter()
                .map(|m| {
                    blocks(m, "assistant")
                        .iter()
                        .filter_map(|b| match b {
                            AnthropicContentBlock::ToolUse { id, name, input } => {
                                Some(AssistantToolCall {
                                    id: id.as_str(),
                                    name: name.as_str(),
                                    arguments: input,
                                })
                            }
                            _ => None,
                        })
                        .collect()
                })
                .collect(),
            tool_results: messages
                .iter()
                .map(|m| {
                    blocks(m, "user")
                        .iter()
                        .filter_map(|b| match b {
                            AnthropicContentBlock::ToolResult {
                                tool_use_id,
                                content,
                                is_error,
                            } => {
                                let body = if *is_error {
                                    format!("[ERROR] {}", content.as_text())
                                } else {
                                    content.as_text()
                                };
                                Some((tool_use_id.clone(), body))
                            }
                            _ => None,
                        })
                        .collect()
                })
                .collect(),
            user_text: messages
                .iter()
                .map(|m| match &m.content {
                    _ if m.role != "user" => String::new(),
                    AnthropicContent::Text(s) => s.clone(),
                    AnthropicContent::Blocks(blocks) => blocks
                        .iter()
                        .filter_map(|b| match b {
                            AnthropicContentBlock::Text { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                })
                .collect(),
        }
    }

    /// The turns: the system prompt, then for each message an assistant turn,
    /// or a user message's tool results followed by its text (they belong inside
    /// the preceding model turn, which the renderer handles by consuming the Tool
    /// turns into it). A user message with no text still gets a turn when it
    /// carries an image (`msg_images`, by message): its placeholder run goes
    /// there. A message of any other role goes to `other`, which may refuse it.
    fn turns<'a>(
        &'a self,
        messages: &[AnthropicMessage],
        system: Option<&'a str>,
        msg_images: &[Vec<Vec<u8>>],
        mut other: impl FnMut(&str) -> Result<()>,
    ) -> Result<Vec<ChatTurn<'a>>> {
        let mut turns = Vec::with_capacity(messages.len() + 4);
        turns.extend(system.map(ChatTurn::System));
        for (i, msg) in messages.iter().enumerate() {
            match msg.role.as_str() {
                "assistant" => turns.push(ChatTurn::Assistant {
                    text: self.assistant_text[i].as_str(),
                    tool_calls: self.assistant_calls[i].as_slice(),
                }),
                "user" => {
                    turns.extend(
                        self.tool_results[i]
                            .iter()
                            .map(|(id, body)| ChatTurn::Tool {
                                tool_call_id: id.as_str(),
                                name: None,
                                content: body.as_str(),
                            }),
                    );
                    let image = msg_images.get(i).is_some_and(|v| !v.is_empty());
                    if !self.user_text[i].is_empty() || image {
                        turns.push(ChatTurn::User(self.user_text[i].as_str()));
                    }
                }
                role => other(role)?,
            }
        }
        Ok(turns)
    }

    /// The images of each turn [`Self::turns`] builds, by replaying its
    /// expansion (see `anthropic_turn_images`), checked to be one per turn so
    /// an image cannot bind to the wrong one.
    fn turn_images(
        &self,
        messages: &[AnthropicMessage],
        has_system_turn: bool,
        msg_images: &[Vec<Vec<u8>>],
        turns: usize,
    ) -> Result<Vec<Vec<Vec<u8>>>> {
        let counts: Vec<usize> = self.tool_results.iter().map(Vec::len).collect();
        let has_text: Vec<bool> = self.user_text.iter().map(|s| !s.is_empty()).collect();
        let images =
            anthropic_turn_images(messages, has_system_turn, msg_images, &counts, &has_text)?;
        anyhow::ensure!(
            images.len() == turns,
            "anthropic turn/image expansion disagree ({} vs {} turns)",
            images.len(),
            turns
        );
        Ok(images)
    }
}

/// Per-message image attachments from an Anthropic request, aligned with the
/// flattened `(role, content)` vector.
///
/// That vector may carry a synthesized leading `system` entry which has no
/// counterpart in `req.messages`, so the offset has to be reproduced here or
/// every image binds one turn early.
/// Number of image blocks a message carries.
fn anthropic_image_blocks(msg: &AnthropicMessage) -> usize {
    match &msg.content {
        AnthropicContent::Text(_) => 0,
        AnthropicContent::Blocks(blocks) => blocks
            .iter()
            .filter(|b| matches!(b, AnthropicContentBlock::Image { .. }))
            .count(),
    }
}

fn anthropic_images_flat(
    messages: &[AnthropicMessage],
    has_system: bool,
) -> Result<Vec<Vec<Vec<u8>>>> {
    let mut out: Vec<Vec<Vec<u8>>> = Vec::with_capacity(messages.len() + 1);
    if has_system {
        // A system block carries no images (Anthropic's system field is text
        // or text blocks only), but the slot must exist to keep the indices
        // lined up with `messages`.
        out.push(Vec::new());
    }
    for msg in messages {
        let mut row = Vec::new();
        if let AnthropicContent::Blocks(blocks) = &msg.content {
            for b in blocks {
                if let AnthropicContentBlock::Image { source } = b {
                    row.push(
                        source
                            .decode()
                            .map_err(|e| anyhow::anyhow!("image block: {e}"))?,
                    );
                }
            }
        }
        out.push(row);
    }
    Ok(out)
}

/// Per-turn image attachments for the Anthropic structured path.
///
/// The message-indexed vector cannot be reused here. One Anthropic message
/// expands into several turns — a user message with N `tool_result` blocks
/// becomes N `Tool` turns followed by its `User` turn — so from the first tool
/// result onward, message index and turn index diverge and every later image
/// would bind to the wrong turn. This replays that same expansion and emits
/// exactly one row per turn.
///
/// `has_system_turn` mirrors whatever condition the caller used to push its
/// `ChatTurn::System`; the two Anthropic call sites disagree about the empty
/// system string, so it is passed rather than re-derived.
///
/// Images on an assistant turn are refused. There is nowhere to put them: the
/// renderers place a placeholder run at the head of a user turn, and an
/// assistant turn carrying tool calls may render no text at all.
fn anthropic_turn_images(
    messages: &[AnthropicMessage],
    has_system_turn: bool,
    msg_images: &[Vec<Vec<u8>>],
    tool_result_counts: &[usize],
    user_has_text: &[bool],
) -> Result<Vec<Vec<Vec<u8>>>> {
    let mut out: Vec<Vec<Vec<u8>>> = Vec::with_capacity(messages.len() + 4);
    if has_system_turn {
        out.push(Vec::new());
    }
    for (i, msg) in messages.iter().enumerate() {
        let attached = msg_images.get(i).cloned().unwrap_or_default();
        match msg.role.as_str() {
            "assistant" => {
                if !attached.is_empty() {
                    return Err(anyhow::anyhow!(
                        "images can only be attached to a user message; message {i} is an \
                         assistant turn"
                    ));
                }
                out.push(Vec::new());
            }
            "user" => {
                // Tool turns come first and never carry images.
                for _ in 0..tool_result_counts.get(i).copied().unwrap_or(0) {
                    out.push(Vec::new());
                }
                // The User turn is emitted when the message has text *or*
                // images — an image-only message still needs a turn to hang
                // its placeholder run on.
                if user_has_text.get(i).copied().unwrap_or(false) || !attached.is_empty() {
                    out.push(attached);
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// Anthropic variant of `needs_structured_history`. We scan content blocks
/// for `tool_use` (assistant emitted) or `tool_result` (user replying)
/// since Anthropic encodes tool turns inside the message body rather than
/// via a separate `role:"tool"`.
fn anthropic_needs_structured_history(messages: &[AnthropicMessage]) -> bool {
    messages.iter().any(|m| match &m.content {
        AnthropicContent::Text(_) => false,
        AnthropicContent::Blocks(blocks) => blocks.iter().any(|b| {
            matches!(
                b,
                AnthropicContentBlock::ToolUse { .. } | AnthropicContentBlock::ToolResult { .. }
            )
        }),
    })
}

/// Drop the tool definitions when `tool_choice` resolved to `"none"`.
///
/// `"none"` promises the model generates a message instead of calling a tool.
/// Until this existed the promise was not kept: the resolver produced
/// `ResolvedToolChoice::None`, the backends used it to *skip building a
/// grammar*, and nothing else looked at it — so the tool block still went into
/// the prompt and Qwen 3.6 answered `"What is the weather in Busan?"` with a
/// `get_weather` call. Gemma 4 happened to comply, which is luck, not a
/// guarantee.
///
/// Withholding the definitions makes it structural: a model cannot call what it
/// was never shown. Filtering the parsed call afterwards would be the
/// alternative and is worse — the model would have spent its budget on a call
/// that gets thrown away, leaving an empty reply.
fn tools_visible_to_model<'a>(
    tools: Vec<ToolDef<'a>>,
    tool_choice: &ResolvedToolChoice<'_>,
) -> Vec<ToolDef<'a>> {
    if matches!(tool_choice, ResolvedToolChoice::None) {
        Vec::new()
    } else {
        tools
    }
}

/// Phase 1.6: resolve the OpenAI `tool_choice` into our canonical
/// `ResolvedToolChoice`. Maps `"auto"` / `"required"` / `"none"` and
/// `{type:"function", function:{name}}`. `Required` collapses to
/// `Auto` when no tools are defined (no point in forcing a tool call
/// with nothing to choose from).
fn resolve_openai_tool_choice<'a>(
    tool_choice: Option<&'a ToolChoice>,
    has_tools: bool,
) -> ResolvedToolChoice<'a> {
    let resolved = match tool_choice {
        None => ResolvedToolChoice::Auto,
        Some(ToolChoice::Mode(m)) => match m.as_str() {
            "none" => ResolvedToolChoice::None,
            "required" if has_tools => ResolvedToolChoice::Required,
            _ => ResolvedToolChoice::Auto,
        },
        Some(ToolChoice::Named { function, .. }) if has_tools => {
            ResolvedToolChoice::Tool(function.name.as_str())
        }
        Some(ToolChoice::Named { .. }) => ResolvedToolChoice::Auto,
    };
    auto_to_required_when_env_set(resolved, has_tools)
}

/// When `LUMEN_TOOL_CHOICE_AUTO_AS_REQUIRED` is truthy AND the request
/// supplies tools, upgrade `Auto` → `Required` so the chat-template
/// prefill kicks in (Phase 2 grammar then sees the prefilled
/// `<|tool_call>` and the model emits `call:NAME{…}` natively from
/// training). Used by deployments where the client (e.g. Ayla) emits
/// `tool_choice="auto"` but the model has weak self-emission of
/// `<|tool_call>` (id 48) under uniform-4bit quants
/// (`mlx-community/gemma-4-26b-a4b-it-4bit` etc.). Tools-bearing
/// requests in those deployments effectively always want a tool call —
/// the "final answer" tool's `summary` field carries the user-visible
/// text.
///
/// Conservative default OFF preserves OpenAI-spec semantics for mixed
/// chat/agent clients (Claude Code, Cursor) that depend on `auto`
/// meaning "model decides".
///
/// No-op when the request explicitly chose `None` / `Required` / `Tool`
/// — only the implicit `Auto` is touched.
fn auto_to_required_when_env_set<'a>(
    choice: ResolvedToolChoice<'a>,
    has_tools: bool,
) -> ResolvedToolChoice<'a> {
    if !has_tools || !matches!(choice, ResolvedToolChoice::Auto) {
        return choice;
    }
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *CACHED.get_or_init(|| {
        std::env::var("LUMEN_TOOL_CHOICE_AUTO_AS_REQUIRED")
            .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    });
    if enabled {
        ResolvedToolChoice::Required
    } else {
        choice
    }
}

/// Phase 1.6: Anthropic equivalent — `Auto` / `Any` (≈ OpenAI's
/// `required`) / `Tool{name}`. Anthropic has no explicit `None`;
/// callers omit `tools[]` instead.
fn resolve_anthropic_tool_choice<'a>(
    tool_choice: Option<&'a AnthropicToolChoice>,
    has_tools: bool,
) -> ResolvedToolChoice<'a> {
    let resolved = match tool_choice {
        None => ResolvedToolChoice::Auto,
        // `disable_parallel_tool_use` rides on each variant but says nothing
        // about *whether* a tool is called, so it is deliberately ignored here
        // and read separately via `AnthropicToolChoice::parallel_tool_calls`.
        // Conflating the two is the mistake this whole change undoes.
        Some(AnthropicToolChoice::Auto { .. }) => ResolvedToolChoice::Auto,
        Some(AnthropicToolChoice::Any { .. }) if has_tools => ResolvedToolChoice::Required,
        Some(AnthropicToolChoice::Any { .. }) => ResolvedToolChoice::Auto,
        Some(AnthropicToolChoice::Tool { name, .. }) if has_tools => {
            ResolvedToolChoice::Tool(name.as_str())
        }
        Some(AnthropicToolChoice::Tool { .. }) => ResolvedToolChoice::Auto,
    };
    auto_to_required_when_env_set(resolved, has_tools)
}

fn openai_tools_to_defs(tools: Option<&[Tool]>) -> Vec<ToolDef<'_>> {
    let Some(tools) = tools else {
        return Vec::new();
    };
    tools
        .iter()
        .map(|t| {
            let Tool::Function { function } = t;
            ToolDef {
                name: function.name.as_str(),
                description: function.description.as_deref(),
                parameters: function.parameters.as_ref(),
                response: None,
            }
        })
        .collect()
}

fn anthropic_tools_to_defs(tools: Option<&[AnthropicTool]>) -> Vec<ToolDef<'_>> {
    let Some(tools) = tools else {
        return Vec::new();
    };
    tools
        .iter()
        .map(|t| ToolDef {
            name: t.name.as_str(),
            description: t.description.as_deref(),
            parameters: Some(&t.input_schema),
            response: None,
        })
        .collect()
}

/// The declared tool a call's emitted name means, and how it was repaired:
/// `None` for the repair when the name is exact, `None` altogether when it
/// names no declared tool (or more than one).
///
/// Two repairs, in this order. **Suffix**: the model dropped a namespace
/// (`get_weather` for a declared `mcp__wx__get_weather`), matched only at a
/// separator boundary and only when one declared name fits. **Stutter**: the
/// emitted name is LONGER than a declared one and ends with it, because the
/// model stuttered its opening bytes. Measured on Qwen3.8-27B:
/// `<function=geget_weather>` for a declared `get_weather`, on the second call
/// of a turn — after the one-call grammar released and the tail decoded
/// unconstrained. Repaired only when the extra prefix is itself a prefix of
/// the declared name, which is what makes it a stutter rather than a
/// different word. Without that guard a declared `list` would swallow an
/// emitted `blacklist`; with it, `black` is not a prefix of `list` and
/// nothing happens. An ambiguous suffix is not tried as a stutter.
fn resolve_tool_name<'t>(
    emitted: &str,
    tools: &'t [ToolDef<'t>],
) -> Option<(&'t str, Option<&'static str>)> {
    if let Some(t) = tools.iter().find(|t| t.name == emitted) {
        return Some((t.name, None));
    }
    let mut hit: Option<&str> = None;
    for t in tools {
        let n = t.name;
        if n.len() <= emitted.len() || !n.ends_with(emitted) {
            continue;
        }
        let before = n.as_bytes()[n.len() - emitted.len() - 1];
        if before.is_ascii_alphanumeric() {
            continue; // suffix must start at a separator boundary
        }
        if hit.is_some() {
            return None; // ambiguous
        }
        hit = Some(n);
    }
    if let Some(full) = hit {
        return Some((full, Some("suffix match")));
    }
    unique_stutter_match(emitted, tools).map(|full| (full, Some("stutter")))
}

/// Convert backend-parsed tool calls into OpenAI-shaped `ToolCall`s. The
/// `id` is generated server-side; clients echo it on the next turn as
/// `tool_call_id`. `function.arguments` is JSON-encoded into a string per
/// OpenAI spec (the client `JSON.parse`'s it themselves).
/// Bug A mitigation: resolve a tool name the model abbreviated.
///
/// Weak/quantized models sometimes emit a tool's *documented* short name
/// (`ctx_read`) instead of its *callable* namespaced name
/// (`mcp__lean_ctx_ctx_read`) — the MCP `mcp__<server>_<tool>` prefix appears
/// in the schema but the prose docs use the short form, and the model follows
/// the prose. When an emitted name matches NO tool exactly but UNIQUELY matches
/// one tool by suffix at a separator boundary (the char before the suffix is
/// non-alphanumeric, so `read` can't grab `thread`), remap it to the full name.
/// Ambiguous or absent matches are left untouched. Keeps stock omp working
/// without renaming tools.
///
/// This is also the gate that decides whether a parsed call reaches the client
/// at all: a call whose name is not (after repair) one of `tools` is dropped.
/// An EMPTY `tools` is not a reason to skip that check, it is the case where
/// nothing may pass — the request declared no tool (or `tool_choice:"none"`
/// withheld them), yet the backend parsers run regardless whenever the prompt
/// carries tool history, and a model imitating the `<tool_call>` markup in that
/// history produces a call to a function the client does not have.
fn remap_tool_call_names(calls: &mut Vec<ParsedToolCall>, tools: &[ToolDef<'_>]) {
    if calls.is_empty() {
        return;
    }
    for c in calls.iter_mut() {
        if let Some((full, Some(how))) = resolve_tool_name(&c.name, tools) {
            eprintln!("[mlx] tool-name resolved {:?} -> {full:?} ({how})", c.name);
            c.name = full.to_string();
        }
    }

    // Whatever is still unmatched is a name the client never declared, and
    // handing one over is a contract violation: the client looks up a function
    // it does not have. Dropping is the conservative half; saying so is the
    // other half, because "accepted and then silently not applied" is the
    // failure mode this file keeps paying for.
    let declared = |c: &ParsedToolCall| tools.iter().any(|t| t.name == c.name);
    if !calls.iter().all(declared) {
        for c in calls.iter().filter(|c| !declared(c)) {
            eprintln!(
                "[mlx] tool-call DROPPED: {:?} is not among the {} declared tools",
                c.name,
                tools.len()
            );
        }
        calls.retain(declared);
    }
}

/// The one declared tool that `emitted` is a stutter of, if exactly one is.
///
/// `emitted` must end with the declared name and the leading remainder must be
/// a prefix of it — `ge` + `get_weather`. Ambiguity yields `None`; so does a
/// remainder that is merely extra text.
fn unique_stutter_match<'a>(emitted: &str, tools: &'a [ToolDef<'a>]) -> Option<&'a str> {
    let mut hit: Option<&str> = None;
    for t in tools {
        let n = t.name;
        if n.len() >= emitted.len() || !emitted.ends_with(n) {
            continue;
        }
        let extra = &emitted[..emitted.len() - n.len()];
        if extra.is_empty() || !n.starts_with(extra) {
            continue;
        }
        if hit.is_some() {
            return None; // ambiguous
        }
        hit = Some(n);
    }
    hit
}

fn parsed_to_openai_tool_calls(calls: &[ParsedToolCall]) -> Vec<ToolCall> {
    calls
        .iter()
        .map(|c| ToolCall {
            id: format!("call_{}", gen_id()),
            kind: "function".into(),
            function: FunctionCall {
                name: c.name.clone(),
                arguments: serde_json::to_string(&c.arguments).unwrap_or_else(|_| "{}".into()),
            },
        })
        .collect()
}

// ── Channel-based Engine Handle ──────────────────────────────────────────

use tokio::sync::{mpsc, oneshot};

/// Events emitted during streaming generation.
/// The queue from the engine thread to a client's writer.
///
/// Unbounded on purpose. It was 256 slots and sent with `try_send`, so a client
/// more than 256 events behind lost deltas, tool-argument events and `Done`
/// without a trace. Blocking until there is room is not available — the engine
/// thread runs inside a runtime, where a blocking send panics — and would not
/// be wanted: one slow reader would hold up the batched scheduler's other
/// streams. The events are small and a stream is bounded by `max_tokens`.
pub type StreamTx = mpsc::UnboundedSender<StreamEvent>;
pub type StreamRx = mpsc::UnboundedReceiver<StreamEvent>;

/// A new stream queue: the one place its capacity is decided.
pub fn stream_channel() -> (StreamTx, StreamRx) {
    mpsc::unbounded_channel()
}

/// Queue an event for the client.
trait Deliver {
    /// `false` once the client has gone (its writer dropped the receiver), so a
    /// decode that would only be streaming to nobody can stop.
    fn deliver(&self, event: StreamEvent) -> bool;
}

impl Deliver for StreamTx {
    fn deliver(&self, event: StreamEvent) -> bool {
        self.send(event).is_ok()
    }
}

pub enum StreamEvent {
    /// New visible-text fragment (assistant content).
    Delta(String),
    /// Reasoning-channel fragment (Gemma 4 `<|channel>thought\n…<channel|>`
    /// block content). The SSE handler emits this dual-channel: into the
    /// OpenAI `delta.reasoning` field for spec-compliant clients AND
    /// wrapped in `<think>…</think>` inside `delta.content` for clients
    /// (Ayla UI ChatWindow.tsx) that parse text-tag thinking.
    ReasoningDelta(String),
    /// A tool call has been parsed; emit the OpenAI-style envelope
    /// (id + name once, then incremental `arguments` deltas) or the
    /// Anthropic-style envelope (content_block_start tool_use, then
    /// `input_json_delta` chunks). `index` is monotonically increasing
    /// across all tool calls in the response, NOT counting any
    /// preceding text block.
    ToolCallStart {
        index: u32,
        id: String,
        name: String,
    },
    /// Incremental JSON-string fragment of the tool call's arguments.
    /// Clients accumulate these into a single JSON object. Phase 1.5
    /// MVP emits the full serialized argument string in one chunk per
    /// call; future token-aware backends may emit multiple chunks.
    ToolCallArgumentsDelta { index: u32, partial_json: String },
    /// Closes the tool-call envelope. OpenAI clients ignore this;
    /// Anthropic clients use it to emit `content_block_stop`.
    ToolCallStop { index: u32 },
    /// The prompt has been counted; decode has not started yet.
    ///
    /// OpenAI reports usage in the *final* chunk, so `Done` is soon enough
    /// there. Anthropic puts `input_tokens` in `message_start`, which is on the
    /// wire before the first token — a count that only arrives with `Done` is
    /// hours late by the format's own ordering, and the route was filling the
    /// field with a hardcoded `0`. Emitted immediately after the count and
    /// before prefill, so the wait costs nothing.
    ///
    /// It is also the admission: both streaming routes wait for it (briefly,
    /// see `routes::await_admission`) before writing their head, so an `Error`
    /// ahead of it is a refusal and can still go out as an HTTP error.
    Start { prompt_tokens: u32 },
    /// Generation complete with token counts and a finish-reason hint.
    Done {
        prompt_tokens: u32,
        completion_tokens: u32,
        finish_reason: FinishReason,
        /// The client stop sequence the stream was cut at. Anthropic reports
        /// it (`stop_reason: "stop_sequence"` plus the string, see
        /// [`anthropic_stop`]); OpenAI has no field for it.
        stop_sequence: Option<String>,
    },
    /// Error during generation.
    Error(String),
}

/// Why the model stopped generating. Maps to OpenAI `finish_reason`
/// (`"stop"` / `"tool_calls"` / `"length"`) and Anthropic
/// `stop_reason` (`"end_turn"` / `"tool_use"` / `"max_tokens"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
}

impl FinishReason {
    /// The reason a finished generation reports. Every route decides it here.
    ///
    /// `stop` is the backend's account of why decoding ended. The other two
    /// are things only the engine knows, and they outrank it:
    /// - `has_tool_calls`: a turn that ends in tool calls reports them, even
    ///   if the budget ran out after the last call closed. The routes pass
    ///   [`ParsedResponse::reports_tool_calls`], which is false when the
    ///   budget cut a call short: that turn is `Length`.
    ///
    /// [`ParsedResponse::reports_tool_calls`]: lumen_mlx::chat_io::ParsedResponse::reports_tool_calls
    /// - `trimmed`: the engine cut the text at a client stop sequence, or at
    ///   the end of the first complete JSON value for `response_format`. The
    ///   answer then ends where the request said it should, so it is complete
    ///   even when the model kept going until `max_tokens`. (The `response_format`
    ///   grammar does not force EOS after the closing brace, so the model
    ///   can run on past it.)
    ///
    /// Only then does a [`StopCause::MaxTokens`] become `Length`.
    pub(crate) fn resolve(stop: StopCause, has_tool_calls: bool, trimmed: bool) -> Self {
        if has_tool_calls {
            FinishReason::ToolCalls
        } else if trimmed {
            FinishReason::Stop
        } else {
            match stop {
                StopCause::MaxTokens => FinishReason::Length,
                StopCause::EndOfTurn => FinishReason::Stop,
            }
        }
    }

    pub fn openai_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::Length => "length",
        }
    }
    pub fn anthropic_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "end_turn",
            FinishReason::ToolCalls => "tool_use",
            FinishReason::Length => "max_tokens",
        }
    }
}

/// Anthropic's `stop_reason` and `stop_sequence` for a finished message.
///
/// `matched_stop` is the client stop sequence the text was cut at, if any.
/// Anthropic reports it as its own reason (`"stop_sequence"`) together with
/// the string. When the turn ended in tool calls, `tool_use` wins and the
/// field stays `null`, as before.
pub(crate) fn anthropic_stop(
    finish: FinishReason,
    matched_stop: Option<String>,
) -> (&'static str, Option<String>) {
    match (finish, matched_stop) {
        (FinishReason::ToolCalls, _) => (finish.anthropic_str(), None),
        (_, Some(s)) => ("stop_sequence", Some(s)),
        (_, None) => (finish.anthropic_str(), None),
    }
}

/// Cut `text` at the earliest client stop sequence and return the sequence
/// that matched, or `None` when none occurs (the text is then unchanged).
/// The non-streaming routes all apply stop sequences after decoding, through
/// this one function.
fn trim_at_stop(text: &mut String, stops: &[String]) -> Option<String> {
    let mut earliest: Option<(usize, &String)> = None;
    for s in stops.iter().filter(|s| !s.is_empty()) {
        if let Some(i) = text.find(s.as_str())
            && earliest.is_none_or(|(e, _)| i < e)
        {
            earliest = Some((i, s));
        }
    }
    let (i, s) = earliest?;
    text.truncate(i);
    Some(s.clone())
}

/// The error a streaming sink returns to end the backend's decode loop at a
/// client stop sequence (or, for `response_format`, at the end of the first
/// complete JSON value). The engine tells it from a real failure by its own
/// record of the stop, never by this text.
const STOP_SEQUENCE_BREAK: &str = "__lumen_stop_sequence__";

/// What a sink returns when the client it streams to has gone, so the backend's
/// decode loop ends instead of writing a reply nobody reads: the engine serves
/// one request at a time, and a disconnected client used to keep it busy until
/// `max_tokens`.
const CLIENT_GONE: &str = "client disconnected";

fn client_gone(e: &anyhow::Error) -> bool {
    e.to_string() == CLIENT_GONE
}

/// [`Deliver::deliver`] for a sink: `Err` once the client has gone.
fn deliver_or_gone(tx: &StreamTx, event: StreamEvent) -> Result<()> {
    if tx.deliver(event) {
        Ok(())
    } else {
        Err(anyhow::anyhow!(CLIENT_GONE))
    }
}

/// Pass one streamed text piece through the client's stop sequences and send
/// what is safe to send. A piece that could still grow into a sequence is held
/// back, so a sequence split across pieces is caught before any of it goes out.
/// `Err` once a sequence completes — the text before it has been sent, the
/// sequence and everything after it are dropped, and [`StopMatcher::matched`]
/// names it.
///
/// [`StopMatcher::matched`]: lumen_core::stop::StopMatcher::matched
fn stream_text_through_stops(
    stops: &mut lumen_core::stop::StopMatcher,
    text: &str,
    token_tx: &StreamTx,
) -> Result<()> {
    if stops.is_inert() {
        return deliver_or_gone(token_tx, StreamEvent::Delta(text.to_string()));
    }
    let step = stops.push(text);
    if !step.emit.is_empty() {
        deliver_or_gone(token_tx, StreamEvent::Delta(step.emit))?;
    }
    if step.stopped {
        return Err(anyhow::anyhow!(STOP_SEQUENCE_BREAK));
    }
    Ok(())
}

/// The event sink both streaming `/v1/messages` branches hand the backend.
/// Visible text goes through the request's `stop_sequences` (the trace is
/// not matched, as the non-streaming route trims only the answer).
fn anthropic_stream_sink<'a, 't>(
    token_tx: &'a StreamTx,
    stops: &'a mut lumen_core::stop::StopMatcher,
    calls: &'a mut ToolCallStream<'t>,
) -> impl FnMut(BackendStreamEvent<'_>) -> Result<()> + 'a {
    move |ev| {
        match ev {
            BackendStreamEvent::Text(t) => return stream_text_through_stops(stops, t, token_tx),
            BackendStreamEvent::Reasoning(t) => {
                deliver_or_gone(token_tx, StreamEvent::ReasoningDelta(t.to_string()))?;
            }
            BackendStreamEvent::ToolCallStart { name } => calls.announce(name, token_tx)?,
            BackendStreamEvent::ToolCallArgs { fragment } => calls.args(fragment, token_tx)?,
            BackendStreamEvent::ToolCallEnd => calls.end(token_tx)?,
        }
        Ok(())
    }
}

/// A turn's tool calls on the stream, for both streaming routes.
///
/// A backend that streams a call's arguments (`ToolCallArgs`, Qwen) gets the
/// call out while it is parsed: its start with the first piece of arguments,
/// the pieces, its stop at `ToolCallEnd`. One call at a time, start → pieces →
/// stop, so parallel calls keep their indices: batched starts up front once
/// made clients fold every later call's arguments onto index 0. A call whose
/// name resolves to no declared tool is not streamed at all, since
/// [`remap_tool_call_names`] drops it after decode, and the streamed name is
/// the repaired one. Calls the backend did not stream (Gemma sends no pieces)
/// go out whole after decode ([`Self::finish`]), as they always did.
struct ToolCallStream<'t> {
    tools: &'t [ToolDef<'t>],
    id_prefix: &'static str,
    /// The name the parser announced for the call it is reading.
    announced: Option<String>,
    /// The call whose pieces are arriving: `Some(true)` streaming,
    /// `Some(false)` skipped (an undeclared name), `None` before its first.
    current: Option<bool>,
    /// The declared names of the calls on the stream, by index.
    streamed: Vec<String>,
    /// Whether the last streamed call still lacks its stop.
    open: bool,
}

impl<'t> ToolCallStream<'t> {
    fn new(tools: &'t [ToolDef<'t>], id_prefix: &'static str) -> Self {
        Self {
            tools,
            id_prefix,
            announced: None,
            current: None,
            streamed: Vec::new(),
            open: false,
        }
    }

    /// The parser read a call's name. Its start waits for its first piece of
    /// arguments, so a backend that sends none changes nothing.
    fn announce(&mut self, name: &str, tx: &StreamTx) -> Result<()> {
        self.stop_open(tx)?;
        self.announced = Some(name.to_string());
        self.current = None;
        Ok(())
    }

    fn args(&mut self, fragment: &str, tx: &StreamTx) -> Result<()> {
        if self.current.is_none() {
            let declared = self
                .announced
                .take()
                .and_then(|n| resolve_tool_name(&n, self.tools).map(|(full, _)| full.to_string()));
            self.current = Some(declared.is_some());
            if let Some(name) = declared {
                let index = self.streamed.len() as u32;
                let id = format!("{}{}", self.id_prefix, gen_id());
                deliver_or_gone(
                    tx,
                    StreamEvent::ToolCallStart {
                        index,
                        id,
                        name: name.clone(),
                    },
                )?;
                self.streamed.push(name);
                self.open = true;
            }
        }
        if self.current == Some(true) && self.open {
            let index = self.streamed.len() as u32 - 1;
            let partial_json = fragment.to_string();
            deliver_or_gone(
                tx,
                StreamEvent::ToolCallArgumentsDelta {
                    index,
                    partial_json,
                },
            )?;
        }
        Ok(())
    }

    fn end(&mut self, tx: &StreamTx) -> Result<()> {
        self.current = None;
        self.stop_open(tx)
    }

    fn stop_open(&mut self, tx: &StreamTx) -> Result<()> {
        if std::mem::take(&mut self.open) {
            let index = self.streamed.len() as u32 - 1;
            deliver_or_gone(tx, StreamEvent::ToolCallStop { index })?;
        }
        Ok(())
    }

    /// After decode: `calls` are the turn's calls once names are repaired and
    /// undeclared ones dropped, so call `i` is streamed call `i` where there is
    /// one. Those get their stop if they lack it (a call cut off mid-arguments
    /// keeps what was sent); the rest go out whole, in order.
    fn finish(mut self, calls: &[ParsedToolCall], tx: &StreamTx) {
        for (i, call) in calls.iter().enumerate() {
            if let Some(name) = self.streamed.get(i) {
                if name != &call.name {
                    eprintln!(
                        "[tool-calls] streamed call {i} was {name:?}, the parsed one is {:?}",
                        call.name
                    );
                }
                continue;
            }
            let _ = self.stop_open(tx);
            let index = i as u32;
            let id = format!("{}{}", self.id_prefix, gen_id());
            let _ = tx.deliver(StreamEvent::ToolCallStart {
                index,
                id,
                name: call.name.clone(),
            });
            let partial_json =
                serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".into());
            let _ = tx.deliver(StreamEvent::ToolCallArgumentsDelta {
                index,
                partial_json,
            });
            let _ = tx.deliver(StreamEvent::ToolCallStop { index });
        }
        let _ = self.stop_open(tx);
    }
}

/// Request sent through the channel to the engine thread.
pub enum EngineRequest {
    ChatCompletion {
        req: ChatCompletionRequest,
        reply: oneshot::Sender<Result<ChatCompletionResponse>>,
    },
    StreamingChatCompletion {
        req: ChatCompletionRequest,
        token_tx: StreamTx,
    },
    Completion {
        req: CompletionRequest,
        reply: oneshot::Sender<Result<CompletionResponse>>,
    },
    AnthropicMessages {
        req: AnthropicRequest,
        reply: oneshot::Sender<Result<AnthropicResponse>>,
    },
    StreamingAnthropicMessages {
        req: AnthropicRequest,
        token_tx: StreamTx,
    },
    ListModels {
        reply: oneshot::Sender<ModelListResponse>,
    },
    DropSession {
        session_id: String,
        reply: oneshot::Sender<bool>,
    },
    DropPrefixCache {
        key: String,
        reply: oneshot::Sender<bool>,
    },
    ClearPrefixCache {
        reply: oneshot::Sender<usize>,
    },
}

impl EngineRequest {
    fn generates(&self) -> bool {
        matches!(
            self,
            Self::ChatCompletion { .. }
                | Self::StreamingChatCompletion { .. }
                | Self::Completion { .. }
                | Self::AnthropicMessages { .. }
                | Self::StreamingAnthropicMessages { .. }
        )
    }
}

/// Client-side handle to the engine.
#[derive(Clone)]
pub struct EngineHandle {
    tx: mpsc::Sender<EngineRequest>,
    /// Shared lifetime serving counters for `GET /v1/loads`. The same `Arc`
    /// the engine bumps at each chat completion (handed over at startup).
    load_stats: Arc<ServerLoadStats>,
}

impl EngineHandle {
    pub fn new(tx: mpsc::Sender<EngineRequest>, load_stats: Arc<ServerLoadStats>) -> Self {
        Self { tx, load_stats }
    }

    /// Read-side handle to the shared serving counters for the
    /// `/v1/loads` route.
    pub fn load_stats(&self) -> &Arc<ServerLoadStats> {
        &self.load_stats
    }

    async fn enqueue(&self, req: EngineRequest) -> Result<()> {
        let permit = self
            .tx
            .reserve()
            .await
            .map_err(|_| anyhow::anyhow!("engine channel closed"))?;
        // No cancellation point between counting this request and sending it.
        if req.generates() {
            self.load_stats.enqueue();
        }
        permit.send(req);
        Ok(())
    }

    async fn request<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<T>) -> EngineRequest,
    ) -> Result<T> {
        let (reply, rx) = oneshot::channel();
        self.enqueue(make(reply)).await?;
        rx.await
            .map_err(|_| anyhow::anyhow!("engine dropped reply"))
    }

    pub async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        self.request(|reply| EngineRequest::ChatCompletion { req, reply })
            .await?
    }

    pub async fn completion(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.request(|reply| EngineRequest::Completion { req, reply })
            .await?
    }

    pub async fn anthropic_messages(&self, req: AnthropicRequest) -> Result<AnthropicResponse> {
        self.request(|reply| EngineRequest::AnthropicMessages { req, reply })
            .await?
    }

    pub async fn chat_completion_streaming(&self, req: ChatCompletionRequest) -> Result<StreamRx> {
        let (token_tx, token_rx) = stream_channel();
        self.enqueue(EngineRequest::StreamingChatCompletion { req, token_tx })
            .await?;
        Ok(token_rx)
    }

    pub async fn anthropic_messages_streaming(&self, req: AnthropicRequest) -> Result<StreamRx> {
        let (token_tx, token_rx) = stream_channel();
        self.enqueue(EngineRequest::StreamingAnthropicMessages { req, token_tx })
            .await?;
        Ok(token_rx)
    }

    pub async fn list_models(&self) -> ModelListResponse {
        self.request(|reply| EngineRequest::ListModels { reply })
            .await
            .unwrap_or_else(|_| ModelListResponse {
                object: "list".into(),
                data: vec![],
            })
    }

    pub async fn drop_session(&self, session_id: String) -> bool {
        self.request(|reply| EngineRequest::DropSession { session_id, reply })
            .await
            .unwrap_or(false)
    }

    pub async fn drop_prefix_cache(&self, key: String) -> bool {
        self.request(|reply| EngineRequest::DropPrefixCache { key, reply })
            .await
            .unwrap_or(false)
    }

    pub async fn clear_prefix_cache(&self) -> usize {
        self.request(|reply| EngineRequest::ClearPrefixCache { reply })
            .await
            .unwrap_or(0)
    }
}

/// Send `make(reply)` to a channel actor and wait for its reply.
///
/// `closed` and `dropped` are the caller's wording for the two ways the actor
/// can be gone: before it took the request, and after it took it without
/// answering. The engine, the embedding service and the diffusion worker each
/// name themselves in them.
pub(crate) async fn request_reply<R, T>(
    tx: &mpsc::Sender<R>,
    make: impl FnOnce(oneshot::Sender<T>) -> R,
    closed: &'static str,
    dropped: &'static str,
) -> Result<T> {
    let (reply_tx, reply_rx) = oneshot::channel();
    tx.send(make(reply_tx))
        .await
        .map_err(|_| anyhow::anyhow!(closed))?;
    reply_rx.await.map_err(|_| anyhow::anyhow!(dropped))
}

/// Resolve an MLX multi-request feature flag. An explicit per-feature env var
/// always wins (truthy = `1`/`true`/`on`/`yes`, anything else = off); when the
/// per-feature var is UNSET, the flag inherits from `LUMEN_MLX_SERVER_MODE` —
/// the single "multi-request serving" switch that turns on the whole concurrent
/// path (batched decode + shared-prefix KV dedup) for live multi-user serving
/// OR bulk batch jobs. Most MLX users run solo and leave this off, so the
/// default desktop path stays byte-identical.
#[cfg(feature = "mlx-native")]
pub(crate) fn mlx_feature_on(specific: &str) -> bool {
    fn truthy(v: &str) -> bool {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    }
    match std::env::var(specific) {
        Ok(v) => truthy(&v),
        Err(_) => std::env::var("LUMEN_MLX_SERVER_MODE")
            .map(|v| truthy(&v))
            .unwrap_or(false),
    }
}

impl InferenceEngine {
    /// Run the engine loop. Streaming requests go through the MLX
    /// continuous-batching scheduler when `LUMEN_MLX_BATCH_DECODE` is on;
    /// everything else is sequential.
    ///
    /// `BATCHED_ENGINE=1` used to select a Candle continuous-batching
    /// scheduler for the GGUF and Qwen3.5-MoE backends. Those backends are
    /// gone, and so is the variable — MLX batching has its own switch.
    pub async fn run(mut self, mut rx: mpsc::Receiver<EngineRequest>) {
        self.publish_kv();
        // Wraps the per-feature gate below — `mlx_feature_on` lets a single
        // `LUMEN_MLX_SERVER_MODE=1` switch enable the whole multi-request path
        // (batched decode + shared-prefix dedup), while a per-feature var still
        // overrides it (e.g. `LUMEN_MLX_BATCH_DECODE=0` opts one part back out).
        // Phase 2: opt-in multi-seq scheduler for the MLX-native Qwen3.6 path.
        // Distinct from BATCHED_ENGINE (which gates the Candle paths). Default
        // OFF — the sequential path stays byte-identical until enabled. Computed
        // as a plain bool BEFORE the match so no `&MlxBackend` (which is not
        // `Send`, holding raw Metal pointers) is held across the `.await`.
        // Phase 3 follow-up: both MLX families route here. Gemma 4 emits a
        // reasoning channel even at thinking=false; the batched scheduler now
        // splits visible vs reasoning via `stream_channels` (same
        // `ResponseParser` the sequential path uses), so `delta.content` no
        // longer leaks `thought` content and Gemma 4 batched serving matches
        // the sequential stream.
        #[cfg(feature = "mlx-native")]
        let mlx_batched = mlx_feature_on("LUMEN_MLX_BATCH_DECODE")
            && matches!(&self.backend, ModelBackend::Mlx(b) if b.supports_batched_decode());
        #[cfg(feature = "mlx-native")]
        if mlx_batched {
            self.run_batched_mlx(&mut rx).await;
            return;
        }
        self.run_sequential(&mut rx).await;
    }

    fn publish_kv(&self) {
        let ModelBackend::Mlx(backend) = &self.backend;
        self.load_stats.publish_kv(backend.kv_cache_bytes());
    }

    async fn run_sequential(&mut self, rx: &mut mpsc::Receiver<EngineRequest>) {
        // Requests that were already waiting when an earlier one was taken, oldest first: they
        // are served in arrival order, like the ones still in the channel.
        let mut waiting: std::collections::VecDeque<EngineRequest> = Default::default();
        loop {
            let req = match waiting.pop_front() {
                Some(r) => r,
                None => match rx.recv().await {
                    Some(r) => r,
                    None => return,
                },
            };
            let _reply = req.generates().then(|| self.load_stats.admit());
            #[cfg(feature = "mlx-native")]
            self.prefeed_with_waiting(&req, rx, &mut waiting);
            self.dispatch_admitted(req);
            #[cfg(feature = "mlx-native")]
            if waiting.is_empty() {
                // Every request a feed was computed for has been served now.
                match &mut self.backend {
                    ModelBackend::Mlx(b) => b.clear_prefeed(),
                }
            }
        }
    }

    /// Before serving `current`, compute its prefill together with those of the requests waiting
    /// behind it (`LUMEN_JOINT_PREFILL`, Flash-Next): each layer's experts are then read from the
    /// SSD once for all of them. Each request takes its own result when it is served (see
    /// `MlxBackend::prefeed`), so nothing it returns changes; with the flag off or no request
    /// waiting this does nothing, and the channel is not drained.
    #[cfg(feature = "mlx-native")]
    fn prefeed_with_waiting(
        &mut self,
        current: &EngineRequest,
        rx: &mut mpsc::Receiver<EngineRequest>,
        waiting: &mut std::collections::VecDeque<EngineRequest>,
    ) {
        let enabled = match &self.backend {
            ModelBackend::Mlx(b) => b.joint_prefill_enabled(),
        };
        if !enabled {
            return;
        }
        while let Ok(r) = rx.try_recv() {
            waiting.push_back(r);
        }
        if waiting.is_empty() {
            return;
        }
        // Every request still to be served, so feeds computed for others are dropped too.
        let plans: Vec<lumen_mlx::PlannedPrefeed> = std::iter::once(current)
            .chain(waiting.iter())
            .filter_map(|r| self.plan_prefeed(r))
            .collect();
        match &mut self.backend {
            ModelBackend::Mlx(b) => {
                b.prefeed(plans);
            }
        }
    }

    /// What `req`'s prefill would extend from a prompt snapshot in memory, worked out from the
    /// request as its handler works out the backend call (OpenAI chat and Anthropic Messages).
    #[cfg(feature = "mlx-native")]
    fn plan_prefeed(&mut self, req: &EngineRequest) -> Option<lumen_mlx::PlannedPrefeed> {
        match req {
            EngineRequest::ChatCompletion { req, .. }
            | EngineRequest::StreamingChatCompletion { req, .. } => self.plan_openai_prefeed(req),
            EngineRequest::AnthropicMessages { req, .. }
            | EngineRequest::StreamingAnthropicMessages { req, .. } => {
                self.plan_anthropic_prefeed(req)
            }
            _ => None,
        }
    }

    /// [`Self::plan_prefeed`] for an Anthropic Messages request: the same turns (or flat
    /// messages) `anthropic_messages` and `anthropic_messages_streaming` give the backend, which
    /// has no `response_format` there. Requests with images never use the prefix cache, so they
    /// are left out. A message of a role the handler refuses is left out of the plan, as the
    /// streaming handler leaves it out of the prompt; the non-streaming one then refuses the
    /// request and the feed planned for it is dropped unused.
    #[cfg(feature = "mlx-native")]
    fn plan_anthropic_prefeed(
        &mut self,
        req: &AnthropicRequest,
    ) -> Option<lumen_mlx::PlannedPrefeed> {
        if anthropic_has_images(&req.messages) {
            return None;
        }
        let ov = req.sampling_overrides();
        let tools_owned = anthropic_tools_to_defs(req.tools.as_deref());
        let tool_choice =
            resolve_anthropic_tool_choice(req.tool_choice.as_ref(), !tools_owned.is_empty());
        let tools_owned = tools_visible_to_model(tools_owned, &tool_choice);
        let thinking =
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
        let system_text = anthropic_system_text(req);
        let ModelBackend::Mlx(b) = &mut self.backend;
        if anthropic_needs_structured_history(&req.messages) {
            let history = AnthropicHistory::new(&req.messages);
            let mut turns = history
                .turns(&req.messages, system_text.as_deref(), &[], |_| Ok(()))
                .ok()?;
            lumen_mlx::chat_io::strip_client_meta_wrappers_indexed(&mut turns);
            b.plan_tools_prefeed_from_history(
                &turns,
                thinking,
                &ov,
                &tools_owned,
                &tool_choice,
                None,
            )
        } else {
            let mut messages = anthropic_flat_messages(req, system_text.as_deref());
            lumen_mlx::chat_io::strip_client_meta_wrappers_flat_indexed(&mut messages);
            b.plan_tools_prefeed(&messages, thinking, &ov, &tools_owned, &tool_choice, None)
        }
    }

    /// [`Self::plan_prefeed`] for an OpenAI chat request: the same inputs `chat_completion` and
    /// `chat_completion_streaming` give the backend. Requests with images never use the prefix
    /// cache, so they are left out.
    #[cfg(feature = "mlx-native")]
    fn plan_openai_prefeed(
        &mut self,
        req: &ChatCompletionRequest,
    ) -> Option<lumen_mlx::PlannedPrefeed> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return None;
        }
        let ov = req.sampling_overrides();
        let tools_owned = openai_tools_to_defs(req.tools.as_deref());
        let tool_choice =
            resolve_openai_tool_choice(req.tool_choice.as_ref(), !tools_owned.is_empty());
        let tools_owned = tools_visible_to_model(tools_owned, &tool_choice);
        let thinking =
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
        let schema = req.response_json_schema();
        let ModelBackend::Mlx(b) = &mut self.backend;
        if needs_structured_history(&req.messages) {
            let arg_values = openai_tool_call_args(&req.messages);
            let calls = openai_tool_calls(&req.messages, &arg_values);
            let turns = openai_history_turns(&req.messages, &calls);
            b.plan_tools_prefeed_from_history(
                &turns,
                thinking,
                &ov,
                &tools_owned,
                &tool_choice,
                schema.as_ref(),
            )
        } else {
            let mut messages: Vec<(String, String)> = req
                .messages
                .iter()
                .map(|m| (m.role.clone(), m.content.clone()))
                .collect();
            lumen_mlx::chat_io::strip_client_meta_wrappers_flat_indexed(&mut messages);
            b.plan_tools_prefeed(
                &messages,
                thinking,
                &ov,
                &tools_owned,
                &tool_choice,
                schema.as_ref(),
            )
        }
    }

    #[cfg(feature = "mlx-native")]
    fn dispatch_request_sequential(&mut self, req: EngineRequest) {
        let _reply = req.generates().then(|| self.load_stats.admit());
        self.dispatch_admitted(req);
    }

    fn dispatch_admitted(&mut self, req: EngineRequest) {
        match req {
            EngineRequest::ChatCompletion { req, reply } => {
                let _ = reply.send(self.chat_completion(&req));
            }
            EngineRequest::StreamingChatCompletion { req, token_tx } => {
                self.chat_completion_streaming(&req, &token_tx);
            }
            EngineRequest::Completion { req, reply } => {
                let _ = reply.send(self.completion(&req));
            }
            EngineRequest::AnthropicMessages { req, reply } => {
                let _ = reply.send(self.anthropic_messages(&req));
            }
            EngineRequest::StreamingAnthropicMessages { req, token_tx } => {
                self.anthropic_messages_streaming(&req, &token_tx);
            }
            EngineRequest::ListModels { reply } => {
                let _ = reply.send(self.list_models());
                return;
            }
            EngineRequest::DropSession { session_id, reply } => {
                let _ = reply.send(self.drop_session(&session_id));
            }
            EngineRequest::DropPrefixCache { key, reply } => {
                let _ = reply.send(self.drop_prefix_cache(&key));
            }
            EngineRequest::ClearPrefixCache { reply } => {
                let _ = reply.send(self.clear_prefix_cache());
            }
        }
        self.publish_kv();
    }

    /// Continuous-batching scheduler for streaming chat / anthropic requests.
    /// One decode step processes up to `LUMEN_MLX_BATCH_MAX` active seqs at
    /// once via `forward_batched_decode_v2`. Non-streaming requests are
    /// serviced between decode steps (they temporarily pause the batch).
    #[cfg(feature = "mlx-native")]
    fn mlx_batched_driver(&mut self) -> Option<&mut dyn lumen_mlx::MlxBatchedSeqDriver> {
        match &mut self.backend {
            ModelBackend::Mlx(b) => b.batched_seq_driver_mut(),
        }
    }

    /// Admit one streaming chat request into the MLX batched scheduler, or serve
    /// it inline when it isn't batch-eligible. Shared by both admission sites in
    /// `run_batched_mlx` (the non-blocking `try_recv` loop AND the blocking
    /// empty-batch `recv`) so the FIRST request of a concurrent burst seeds the
    /// batch instead of being dispatched sequentially — which would block the
    /// loop and serialize the whole burst onto the sequential path.
    ///
    /// On success the seq is inserted into `active` (or finalized in place if its
    /// first token already hit EOS / the cap).
    /// Ineligible requests (tools, response_format, stop, non-zero temperature,
    /// or thinking enabled) fall through to `chat_completion_streaming`.
    #[cfg(feature = "mlx-native")]
    fn admit_streaming_mlx(
        &mut self,
        req: ChatCompletionRequest,
        token_tx: StreamTx,
        active: &mut std::collections::HashMap<
            u64,
            (ActiveSeqState, crate::load_stats::ActiveReply),
        >,
        next_seq_id: &mut u64,
    ) {
        let reply = self.load_stats.admit();
        let thinking =
            req.enable_thinking_with_backend_default(self.backend.is_reasoning_first_family());
        if !Self::mlx_batch_eligible(&req) || thinking {
            self.chat_completion_streaming(&req, &token_tx);
            self.publish_kv();
            return;
        }
        // Warmup and sequential fallbacks also allocate Qwen sequence IDs.
        // Reserve before prefill so even a failed admission owns its cleanup.
        let ModelBackend::Mlx(backend) = &self.backend;
        let sid = backend
            .as_qwen35()
            .map_or(*next_seq_id, |m| m.alloc_seq_id());
        *next_seq_id += 1;
        match self.start_streaming_seq_mlx(
            sid,
            &req.messages,
            req.max_tokens,
            thinking,
            token_tx.clone(),
        ) {
            Ok((seq, done)) => {
                if done {
                    seq.finish(&self.load_stats);
                    if let Some(qb) = self.mlx_batched_driver() {
                        let _ = qb.remove_seq(sid);
                    }
                } else {
                    active.insert(sid, (seq, reply));
                }
            }
            Err(e) => {
                if let Some(qb) = self.mlx_batched_driver() {
                    let _ = qb.remove_seq(sid);
                }
                let _ = token_tx.deliver(StreamEvent::Error(e.to_string()));
            }
        }
        self.publish_kv();
    }

    #[cfg(feature = "mlx-native")]
    async fn run_batched_mlx(&mut self, rx: &mut mpsc::Receiver<EngineRequest>) {
        use std::collections::HashMap;

        // `PAGED_MAX_BATCH` is the pre-v9 spelling, kept as a fallback so
        // existing launch scripts keep working. It never had anything to do
        // with PagedAttention — that crate was deleted without ever having read
        // it — so the name it is read under now says what it configures.
        let max_batch: usize = std::env::var("LUMEN_MLX_BATCH_MAX")
            .or_else(|_| std::env::var("PAGED_MAX_BATCH"))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8)
            .max(1);
        self.load_stats.set_capacity(max_batch);
        let mut active = HashMap::new();
        let mut next_seq_id: u64 = 1;

        eprintln!("[mlx batched] active scheduler (max_batch={max_batch})");

        loop {
            // 1. Admit eligible streaming chat requests; route everything else
            //    (non-streaming, tools, response_format, sampled, thinking,
            //    Anthropic) to the sequential path so behavior is unchanged.
            while active.len() < max_batch {
                match rx.try_recv() {
                    Ok(EngineRequest::StreamingChatCompletion { req, token_tx }) => {
                        self.admit_streaming_mlx(req, token_tx, &mut active, &mut next_seq_id);
                    }
                    Ok(other) => {
                        self.dispatch_request_sequential(other);
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => return,
                }
            }

            // Nothing active: block for the next request rather than spin. A
            // streaming chat request is ADMITTED into the batch here (not
            // dispatched sequentially) so the first request of a concurrent
            // burst seeds the batch — the loop then re-enters the non-blocking
            // admission above and picks up the rest of the burst.
            if active.is_empty() {
                match rx.recv().await {
                    Some(EngineRequest::StreamingChatCompletion { req, token_tx }) => {
                        self.admit_streaming_mlx(req, token_tx, &mut active, &mut next_seq_id);
                        continue;
                    }
                    Some(other) => {
                        self.dispatch_request_sequential(other);
                        continue;
                    }
                    None => return,
                }
            }

            // 2. One greedy decode step across all active seqs.
            let ids: Vec<u64> = active.keys().copied().collect();
            let last_tokens: Vec<u32> = ids.iter().map(|id| active[id].0.last_token).collect();
            let positions: Vec<usize> = ids.iter().map(|id| active[id].0.position).collect();

            let t_step = std::time::Instant::now();
            let results = {
                let qb = match self.mlx_batched_driver() {
                    Some(q) => q,
                    None => {
                        eprintln!("[mlx batched] non-Qwen35 backend unreachable");
                        return;
                    }
                };
                qb.decode_step_batch(&ids, &last_tokens, &positions)
            };
            let results = match results {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[mlx batched] decode_step_batch failed: {e}");
                    for (id, (seq, _reply)) in active.drain() {
                        if let Some(qb) = self.mlx_batched_driver() {
                            let _ = qb.remove_seq(id);
                        }
                        let _ = seq.token_tx.deliver(StreamEvent::Error(e.to_string()));
                    }
                    self.publish_kv();
                    continue;
                }
            };

            // 3. Per-seq emit + EOS / max-tokens check.
            self.load_stats
                .output
                .fetch_add(ids.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut to_remove: Vec<u64> = Vec::new();
            for (row, &id) in ids.iter().enumerate() {
                let (next_tok, new_pos) = results[row];
                let read = self.mlx_batched_driver().and_then(|qb| {
                    let (seq, _) = active.get(&id)?;
                    let mut g = seq.generated.clone();
                    g.push(next_tok);
                    Some((qb.stream_channels(&g).ok(), qb.stuck_in_a_loop(id, &g)))
                });
                let (channels, stuck) = read.unwrap_or_default();
                let (seq, _) = active.get_mut(&id).unwrap();
                let last = seq.take(next_tok, new_pos, stuck);
                let open = match channels {
                    Some((visible, reasoning)) => emit_channel_delta(seq, visible, reasoning, last),
                    None => true,
                };
                if !last && (!open || seq.token_tx.is_closed()) {
                    // The client is gone: decoding on would only fill a queue
                    // nobody reads, and the slot is another stream's.
                    eprintln!("[mlx batched] seq {id}: client disconnected — dropped");
                    to_remove.push(id);
                } else if last {
                    seq.finish(&self.load_stats);
                    to_remove.push(id);
                }
            }

            let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            let active_gb = lumen_mlx::metal_memory::get_active_memory().unwrap_or(0) as f64 / 1e9;
            eprintln!(
                "[mlx batched] step: N={} latency={:.1}ms agg={:.1} tok/s active={:.2}GB",
                ids.len(),
                step_ms,
                ids.len() as f64 / (step_ms / 1000.0),
                active_gb,
            );

            if !to_remove.is_empty() {
                for id in to_remove {
                    active.remove(&id);
                    if let Some(qb) = self.mlx_batched_driver() {
                        let _ = qb.remove_seq(id);
                    }
                }
                self.publish_kv();
            }
        }
    }

    /// Eligibility for the greedy MLX batched scheduler: plain chat only.
    ///
    /// Anything ineligible falls back to the sequential path, which is the
    /// full-featured one. In particular **image requests are ineligible**: the
    /// batched driver prefills through `build_chat_input` + `prefill`, neither
    /// of which carries images, so admitting one would answer from the text
    /// alone — the silent drop this whole path is guarded against elsewhere.
    #[cfg(feature = "mlx-native")]
    fn mlx_batch_eligible(req: &ChatCompletionRequest) -> bool {
        req.temperature == 0.0
            && req.tools.as_ref().map(|t| t.is_empty()).unwrap_or(true)
            && req.response_format.is_none()
            && req.stop.is_none()
            && !req.messages.iter().any(|m| !m.images.is_empty())
    }

    /// Prefill a new MLX-native streaming sequence under `seq_id`. Unlike the
    /// Candle `start_streaming_seq_qwen35` (which warms `prompt[..len-1]` and
    /// enters the loop on the last prompt token), the MLX `prefill` consumes the
    /// FULL prompt and returns the FIRST GENERATED token — so that token is
    /// emitted here and seeded into `generated`; the decode loop continues from
    /// it. Returns `(state, done)` where `done` is true when the first token is
    /// already EOS / hits the cap (the caller finalizes without inserting).
    #[cfg(feature = "mlx-native")]
    fn start_streaming_seq_mlx(
        &mut self,
        seq_id: u64,
        messages: &[ChatMessage],
        max_tokens: usize,
        thinking: bool,
        token_tx: StreamTx,
    ) -> Result<(ActiveSeqState, bool)> {
        let msg_pairs: Vec<(String, String)> = messages
            .iter()
            .map(|m| (m.role.clone(), m.content.clone()))
            .collect();
        let driver_missing = || anyhow::anyhow!("start_streaming_seq_mlx: not an MLX backend");
        // `None`, and provably so rather than by omission: `admit_streaming_mlx`
        // routes to the non-batched path whenever `thinking` is true (see its
        // `|| thinking` guard), and Qwen 3.8's template emits the effort block
        // only when thinking is on. A batched sequence therefore never has an
        // effort to carry.
        let (prompt_ids, eos_tokens) = {
            let qb = self.mlx_batched_driver().ok_or_else(driver_missing)?;
            let prompt_ids = qb.build_chat_input(&msg_pairs, thinking, None)?;
            (prompt_ids, qb.eos_tokens().to_vec())
        };
        let prompt_tokens = token_count(prompt_ids.len());
        // The sequential path's context guard and admission. Without the guard
        // an over-cap prompt went straight into prefill here.
        let limit = guard_prompt_fits(&mut self.backend, prompt_tokens, max_tokens)?;
        let _ = token_tx.deliver(StreamEvent::Start { prompt_tokens });
        let output = Arc::clone(&self.load_stats.output);
        let qb = self.mlx_batched_driver().ok_or_else(driver_missing)?;
        // Only a backend with no declared context can return the unlimited sentinel.
        let max_new = if limit == 0 { 256 } else { limit };

        let t_prefill = std::time::Instant::now();
        let (first_tok, position) = qb
            .prefill(seq_id, &prompt_ids)
            .map_err(|e| anyhow::anyhow!("prefill seq {seq_id}: {e}"))?;
        output.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[mlx batched] seq {seq_id} prefill: {} tokens in {prefill_ms:.0}ms ({:.1} tok/s)",
            prompt_ids.len(),
            prompt_ids.len() as f64 / (prefill_ms / 1000.0),
        );

        // first_tok is the first generated token: emit it (channel-aware) and
        // seed `generated`. Using the same `stream_channels` split as the decode
        // loop keeps Gemma 4's reasoning channel out of `delta.content` from
        // token 0 (e.g. when the very first token opens the `<|channel>` span).
        let generated = vec![first_tok];
        let (vis0, rea0) = qb.stream_channels(&generated).unwrap_or_default();
        let mut visible = StreamDetok::whole();
        let mut reasoning = StreamDetok::whole();
        if let Some(delta) = visible.next(&generated, |_| Ok(vis0)) {
            let _ = token_tx.deliver(StreamEvent::Delta(delta));
        }
        if let Some(delta) = reasoning.next(&generated, |_| Ok(rea0)) {
            let _ = token_tx.deliver(StreamEvent::ReasoningDelta(delta));
        }
        let done = eos_tokens.contains(&first_tok) || generated.len() >= max_new;

        let state = ActiveSeqState {
            started_at: t_prefill,
            token_tx,
            generated,
            max_new,
            last_token: first_tok,
            position,
            visible,
            reasoning,
            prompt_tokens,
            eos_tokens,
        };
        Ok((state, done))
    }
}

#[cfg(test)]
mod tool_name_resolve_tests {
    use super::remap_tool_call_names;
    use lumen_mlx::chat_io::{ParsedToolCall, ToolDef};
    use serde_json::Value as JsonValue;

    fn td(name: &str) -> ToolDef<'_> {
        ToolDef {
            name,
            description: None,
            parameters: None,
            response: None,
        }
    }
    fn tc(name: &str) -> ParsedToolCall {
        ParsedToolCall {
            name: name.to_string(),
            arguments: JsonValue::Null,
        }
    }

    #[test]
    fn resolves_dropped_mcp_namespace_by_unique_suffix() {
        let tools = [
            td("read"),
            td("mcp__lean_ctx_ctx_read"),
            td("mcp__lean_ctx_ctx_tree"),
            td("bash"),
        ];
        // Exact native name is kept (exact match wins over suffix).
        let mut a = vec![tc("read")];
        remap_tool_call_names(&mut a, &tools);
        assert_eq!(a[0].name, "read");
        // Abbreviated MCP names → full namespaced names.
        let mut b = vec![tc("ctx_read")];
        remap_tool_call_names(&mut b, &tools);
        assert_eq!(b[0].name, "mcp__lean_ctx_ctx_read");
        let mut c = vec![tc("ctx_tree")];
        remap_tool_call_names(&mut c, &tools);
        assert_eq!(c[0].name, "mcp__lean_ctx_ctx_tree");
    }

    /// A name that resolves to nothing is DROPPED, not forwarded.
    ///
    /// Forwarding it is a contract violation — the client looks up a function
    /// it never declared. Measured on Qwen3.8-27B: `geget_weather` reached the
    /// response for a client that had declared only `get_weather`.
    #[test]
    fn an_unresolvable_name_is_dropped_not_forwarded() {
        let tools = [td("mcp__a_get"), td("mcp__b_get")];
        // Ambiguous suffix `get` matches two tools → cannot be resolved.
        let mut a = vec![tc("get")];
        remap_tool_call_names(&mut a, &tools);
        assert!(a.is_empty(), "ambiguous name must not reach the client");
        // No match at all.
        let mut b = vec![tc("nonexistent")];
        remap_tool_call_names(&mut b, &tools);
        assert!(b.is_empty(), "undeclared name must not reach the client");
        // Dropping is per call, not per turn: the valid ones survive, in order.
        let mut c = vec![tc("mcp__a_get"), tc("nonexistent"), tc("mcp__b_get")];
        remap_tool_call_names(&mut c, &tools);
        let kept: Vec<&str> = c.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(kept, ["mcp__a_get", "mcp__b_get"]);
    }

    /// The `geget_weather` case: the model stuttered the opening bytes of a
    /// declared name once the one-call grammar released and the tail decoded
    /// unconstrained.
    #[test]
    fn resolves_a_stuttered_name() {
        let tools = [td("get_weather"), td("bash")];
        for emitted in ["geget_weather", "gget_weather", "get_get_weather"] {
            let mut a = vec![tc(emitted)];
            remap_tool_call_names(&mut a, &tools);
            assert_eq!(
                a.first().map(|c| c.name.as_str()),
                Some("get_weather"),
                "{emitted}"
            );
        }
    }

    /// The stutter repair must not turn a different word into a declared tool.
    ///
    /// The extra prefix has to be a prefix of the declared name — that is what
    /// makes it a stutter. `black` is not a prefix of `list`, so `blacklist`
    /// stays unresolved (and is therefore dropped, per the rule above).
    #[test]
    fn a_longer_word_is_not_a_stutter() {
        let tools = [td("list")];
        let mut a = vec![tc("blacklist")];
        remap_tool_call_names(&mut a, &tools);
        assert!(a.is_empty(), "blacklist is not a stutter of list");

        // `rrrun` against `run` + `rrun` is NOT ambiguous and must resolve:
        // `run` is rejected (`rr` is not a prefix of `run`), leaving `rrun`
        // alone. Pinned because it reads like a two-candidate case and is not —
        // the prefix guard already eliminated one.
        let tools = [td("run"), td("rrun")];
        let mut b = vec![tc("rrrun")];
        remap_tool_call_names(&mut b, &tools);
        assert_eq!(b.first().map(|c| c.name.as_str()), Some("rrun"));

        // Genuine ambiguity needs self-similar names, and then nothing is
        // guessed: `aaaa` is a one-`a` stutter of `aaa` and a two-`a` stutter
        // of `aa`, so it resolves to neither and is dropped.
        let tools = [td("aa"), td("aaa")];
        let mut c = vec![tc("aaaa")];
        remap_tool_call_names(&mut c, &tools);
        assert!(c.is_empty(), "two candidates must resolve to neither");
    }

    #[test]
    fn requires_separator_boundary() {
        // `read` must NOT be rewritten to `thread` — the suffix has no
        // separator before it. It is now dropped rather than forwarded, which
        // keeps the original point (never `thread`) and adds the new one.
        let tools = [td("thread")];
        let mut a = vec![tc("read")];
        remap_tool_call_names(&mut a, &tools);
        assert!(
            a.is_empty(),
            "read must not become thread, and must not reach the client either"
        );
    }

    /// With NO tool declared, every parsed call is undeclared by definition.
    ///
    /// The Qwen history path always runs the tool-call parser (an agent
    /// transcript with `assistant.tool_calls` / `role:"tool"` turns can only be
    /// rendered through the tool-aware renderer), and the model imitates the
    /// `<tool_call>` markup it sees there. Measured on Qwen3.8-Flash-Next: a
    /// final agent-loop request sent WITHOUT `tools` got back
    /// `finish_reason:"tool_calls"` and a call to `glob`, a function the request
    /// never declared. The name check used to return early on an empty tool
    /// list, which is exactly the case where nothing may pass.
    #[test]
    fn a_request_without_tools_never_gets_a_tool_call_back() {
        let mut a = vec![tc("glob")];
        remap_tool_call_names(&mut a, &[]);
        assert!(
            a.is_empty(),
            "no tools declared: `glob` must not be returned"
        );

        // Parallel calls: all of them go, none is "the first one that survives".
        let mut b = vec![tc("glob"), tc("grep")];
        remap_tool_call_names(&mut b, &[]);
        assert!(b.is_empty());
    }

    /// `tool_choice: "none"` withholds the definitions (`tools_visible_to_model`),
    /// so by the time the name check runs it sees an empty list too. A promise
    /// of "no tool call" has to hold for a model that calls anyway.
    #[test]
    fn a_withheld_tool_list_drops_calls_to_the_withheld_tools() {
        use super::{ResolvedToolChoice, tools_visible_to_model};
        let seen = tools_visible_to_model(vec![td("glob")], &ResolvedToolChoice::None);
        let mut a = vec![tc("glob")];
        remap_tool_call_names(&mut a, &seen);
        assert!(a.is_empty(), "tool_choice=none must not return a tool call");
    }

    /// Declaring other tools was already enough to drop `glob`; pinned so the
    /// empty-list fix and the non-empty rule cannot drift apart again.
    #[test]
    fn a_call_to_an_undeclared_name_is_dropped_whatever_else_is_declared() {
        let tools = [td("grep"), td("read")];
        let mut a = vec![tc("glob")];
        remap_tool_call_names(&mut a, &tools);
        assert!(a.is_empty());
        let mut b = vec![tc("grep"), tc("glob")];
        remap_tool_call_names(&mut b, &tools);
        let kept: Vec<&str> = b.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(kept, ["grep"], "the declared call survives, the other goes");
    }
}

/// Per-sequence state carried by the MLX batched decode loop.
///
/// Several fields (`seq_id`, `prompt_len`, `decode_start`, `temperature`,
/// `top_p`, `repeat_penalty`, `pending_emit`, `prefill_remaining`) were read
/// only by the Candle continuous-batching scheduler and went with it. The MLX
/// scheduler admits greedy requests only — anything with a non-zero
/// temperature, tools, `response_format` or stop strings is routed to the
/// sequential path — so the sampling fields were constants it never consulted.
pub(crate) struct ActiveSeqState {
    started_at: Instant,
    pub token_tx: StreamTx,
    pub generated: Vec<u32>,
    pub max_new: usize,
    pub last_token: u32,
    pub position: usize,
    /// What of the visible channel has gone out as `Delta`.
    pub visible: StreamDetok,
    /// Channel-aware streaming: what of the reasoning channel has gone out as
    /// `ReasoningDelta`. Mirrors `visible`.
    pub reasoning: StreamDetok,
    pub prompt_tokens: u32,
    /// EOS token IDs used by the batched decode loop for this sequence.
    pub eos_tokens: Vec<u32>,
}

#[cfg(feature = "mlx-native")]
impl ActiveSeqState {
    /// Adds a decoded token and says whether the reply ends with it: the model or the budget ended
    /// the turn, or the backend found the reply `stuck` in a loop.
    fn take(&mut self, token: u32, position: usize, stuck: bool) -> bool {
        self.generated.push(token);
        self.last_token = token;
        self.position = position;
        stuck || self.eos_tokens.contains(&token) || self.generated.len() >= self.max_new
    }

    /// End-to-end throughput includes this stream's prefill and time sharing
    /// the scheduler. Only a delivered terminal event counts as a completion.
    fn finish(&self, stats: &ServerLoadStats) {
        let tokens = self.generated.len();
        if !self.token_tx.deliver(StreamEvent::Done {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: tokens as u32,
            finish_reason: self.finish_reason(),
            stop_sequence: None,
        }) {
            return;
        }
        stats.record_elapsed(self.prompt_tokens, tokens as u32, self.started_at);
    }

    /// The finish reason of a sequence the scheduler is retiring. Batched
    /// requests carry no tools and no stop strings (both route to the
    /// sequential path), so only the budget can change it from `Stop`.
    pub(crate) fn finish_reason(&self) -> FinishReason {
        let stop = StopCause::after_decode(&self.generated, self.max_new, &self.eos_tokens);
        FinishReason::resolve(stop, false, false)
    }
}

/// Channel-aware incremental emit for the MLX batched scheduler. Hands the
/// freshly-decoded `(visible, reasoning)` channel strings to the seq's two
/// [`StreamDetok`]s and sends the new tail of each (`Delta` / `ReasoningDelta`).
/// A tail that ends in an incomplete multi-byte UTF-8 character is held until
/// the next token completes it; a replacement character the model wrote is
/// sent like any other text. `last` is the seq's final token: whatever is still
/// held goes out with it. `false` once the client has gone.
#[cfg(feature = "mlx-native")]
fn emit_channel_delta(
    seq: &mut ActiveSeqState,
    visible: String,
    reasoning: String,
    last: bool,
) -> bool {
    let generated = &seq.generated;
    let (visible, reasoning) = if last {
        (
            seq.visible.finish(generated, |_| Ok(visible)),
            seq.reasoning.finish(generated, |_| Ok(reasoning)),
        )
    } else {
        (
            seq.visible.next(generated, |_| Ok(visible)),
            seq.reasoning.next(generated, |_| Ok(reasoning)),
        )
    };
    let mut open = true;
    if let Some(delta) = visible {
        open &= seq.token_tx.deliver(StreamEvent::Delta(delta));
    }
    if let Some(delta) = reasoning {
        open &= seq.token_tx.deliver(StreamEvent::ReasoningDelta(delta));
    }
    open
}

// ─────────────────────────────────────────────────────────────────────────
// Phase 1.4 helpers — unit tests
//
// Pure functions only; full integration (request → backend dispatch →
// response) is exercised via manual smoke tests against a loaded model.
// ─────────────────────────────────────────────────────────────────────────

/// Images and a tool-calling history need different renderers, and the
/// structured one wins the branch. Without an explicit refusal a request
/// carrying both would answer from the text alone — the silent-drop failure
/// this whole change set exists to remove.
/// The batched scheduler's driver prefills through `build_chat_input` +
/// `prefill`, neither of which carries images. Admitting an image request there
/// would answer from the text alone, so eligibility has to exclude it — the
/// sequential fallback is the path that knows about images.
#[cfg(all(test, feature = "mlx-native"))]
mod batch_eligibility {
    use super::*;
    use serde_json::json;

    const TINY_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    fn req(content: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": content }],
            "temperature": 0.0,
        }))
        .expect("parse request")
    }

    #[test]
    fn plain_greedy_chat_is_eligible() {
        assert!(InferenceEngine::mlx_batch_eligible(&req(json!("hello"))));
    }

    #[test]
    fn image_requests_are_not_eligible() {
        let url = format!("data:image/png;base64,{TINY_PNG_B64}");
        let r = req(json!([
            { "type": "text", "text": "what is this?" },
            { "type": "image_url", "image_url": { "url": url } },
        ]));
        assert!(
            !InferenceEngine::mlx_batch_eligible(&r),
            "an image request must fall back to the sequential path"
        );
    }
}

/// Alignment of the Anthropic structured path's per-turn image vector.
///
/// This is the one place in the image plumbing with no runtime error signal to
/// fall back on: a misaligned row does not fail, it splices one image's pixels
/// onto another turn's placeholder rows and the model answers confidently about
/// the wrong picture. So the expansion is pinned directly.
#[cfg(test)]
mod tool_choice_none_withholds_tools {
    use super::{ResolvedToolChoice, ToolDef, tools_visible_to_model};

    fn one_tool() -> Vec<ToolDef<'static>> {
        vec![ToolDef {
            name: "get_weather",
            description: None,
            parameters: None,
            response: None,
        }]
    }

    #[test]
    fn none_hides_them() {
        assert!(
            tools_visible_to_model(one_tool(), &ResolvedToolChoice::None).is_empty(),
            "a model cannot call what it was never shown"
        );
    }

    #[test]
    fn every_other_choice_keeps_them() {
        for choice in [
            ResolvedToolChoice::Auto,
            ResolvedToolChoice::Required,
            ResolvedToolChoice::Tool("get_weather"),
        ] {
            assert_eq!(
                tools_visible_to_model(one_tool(), &choice).len(),
                1,
                "{choice:?} must still see the tools"
            );
        }
    }
}

#[cfg(test)]
mod anthropic_turn_image_alignment {
    use super::anthropic_turn_images;
    use crate::types::{AnthropicContent, AnthropicMessage};

    fn msg(role: &str) -> AnthropicMessage {
        AnthropicMessage {
            role: role.to_string(),
            content: AnthropicContent::Text(String::new()),
        }
    }

    fn img(tag: u8) -> Vec<Vec<u8>> {
        vec![vec![tag]]
    }

    #[test]
    fn tool_results_expand_one_message_into_several_turns() {
        // user(2 tool_results + text + image) → Tool, Tool, User(image).
        // A message-indexed vector would have put the image on the first Tool
        // turn, two rows early.
        let messages = vec![msg("assistant"), msg("user")];
        let rows = anthropic_turn_images(
            &messages,
            false,
            &[Vec::new(), img(7)],
            &[0, 2],
            &[false, true],
        )
        .expect("build rows");
        assert_eq!(rows.len(), 4, "1 assistant + 2 tool + 1 user turn");
        assert!(rows[0].is_empty(), "assistant turn");
        assert!(rows[1].is_empty(), "first tool_result turn");
        assert!(rows[2].is_empty(), "second tool_result turn");
        assert_eq!(rows[3], img(7), "the image belongs to the user turn");
    }

    #[test]
    fn a_system_turn_shifts_every_row() {
        let messages = vec![msg("user")];
        let rows =
            anthropic_turn_images(&messages, true, &[img(1)], &[0], &[true]).expect("build rows");
        assert_eq!(rows.len(), 2);
        assert!(rows[0].is_empty(), "system turn carries no image");
        assert_eq!(rows[1], img(1));
    }

    #[test]
    fn an_image_only_message_still_gets_a_turn() {
        // No text, so the turn builder would previously have emitted nothing —
        // and the image would have had no turn to attach to.
        let messages = vec![msg("user")];
        let rows =
            anthropic_turn_images(&messages, false, &[img(3)], &[0], &[false]).expect("build rows");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0], img(3));
    }

    #[test]
    fn a_textless_imageless_message_emits_no_turn() {
        // A user message that is nothing but tool_results contributes its Tool
        // turns and no User turn.
        let messages = vec![msg("user")];
        let rows = anthropic_turn_images(&messages, false, &[Vec::new()], &[1], &[false])
            .expect("build rows");
        assert_eq!(rows.len(), 1, "the tool turn only");
        assert!(rows[0].is_empty());
    }

    #[test]
    fn an_image_on_an_assistant_turn_is_refused() {
        let messages = vec![msg("assistant")];
        let err = anthropic_turn_images(&messages, false, &[img(9)], &[0], &[false])
            .expect_err("an assistant turn has nowhere to put an image");
        assert!(err.to_string().contains("user message"), "{err}");
    }
}

/// The one history builder both Anthropic handlers and the joint-prefill planner use.
#[cfg(test)]
mod anthropic_history_turns {
    use super::{AnthropicHistory, anthropic_flat_messages, anthropic_system_text};
    use crate::types::{AnthropicMessage, AnthropicRequest};
    use lumen_mlx::chat_io::ChatTurn;
    use serde_json::json;

    fn messages(v: serde_json::Value) -> Vec<AnthropicMessage> {
        serde_json::from_value(v).expect("anthropic messages")
    }

    fn show(turns: &[ChatTurn<'_>]) -> Vec<String> {
        turns
            .iter()
            .map(|t| match t {
                ChatTurn::System(s) => format!("system:{s}"),
                ChatTurn::User(s) => format!("user:{s}"),
                ChatTurn::Assistant { text, tool_calls } => {
                    let calls: Vec<String> = tool_calls
                        .iter()
                        .map(|c| format!("{}#{}({})", c.name, c.id, c.arguments))
                        .collect();
                    format!("assistant:{text}|{}", calls.join(","))
                }
                ChatTurn::Tool {
                    tool_call_id,
                    content,
                    ..
                } => format!("tool:{tool_call_id}:{content}"),
            })
            .collect()
    }

    fn agent_round() -> Vec<AnthropicMessage> {
        messages(json!([
            {"role": "user", "content": "find it"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": "t1", "name": "grep", "input": {"q": "x"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "a.rs:1"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "no file", "is_error": true},
                {"type": "text", "text": "and?"}]},
        ]))
    }

    #[test]
    fn a_messages_tool_results_come_before_its_text() {
        let m = agent_round();
        let h = AnthropicHistory::new(&m);
        let turns = h.turns(&m, Some("S"), &[], |_| Ok(())).unwrap();
        assert_eq!(
            show(&turns),
            [
                "system:S",
                "user:find it",
                "assistant:Looking.|grep#t1({\"q\":\"x\"})",
                "tool:t1:a.rs:1",
                "tool:t2:[ERROR] no file",
                "user:and?",
            ]
        );
        let images = h.turn_images(&m, true, &[], turns.len()).unwrap();
        assert_eq!(images.len(), turns.len());
    }

    /// The non-streaming handler refuses a message of another role, the streaming one (and the
    /// planner) leave it out; an image-only user message gets a turn, a text-less one without
    /// an image none.
    #[test]
    fn other_roles_go_to_the_caller_and_images_keep_their_turn() {
        let m = messages(json!([
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "late"},
            {"role": "user", "content": [{"type": "text", "text": ""}]},
        ]));
        let h = AnthropicHistory::new(&m);
        let mut seen = Vec::new();
        let turns = h
            .turns(&m, None, &[], |role| {
                seen.push(role.to_string());
                Ok(())
            })
            .unwrap();
        assert_eq!(show(&turns), ["user:hi"]);
        assert_eq!(seen, ["system"]);
        assert!(
            h.turns(&m, None, &[], |r| Err(anyhow::anyhow!(
                "unsupported role {r:?}"
            )))
            .is_err()
        );
        let with_image = [Vec::new(), Vec::new(), vec![vec![1u8]]];
        let turns = h.turns(&m, None, &with_image, |_| Ok(())).unwrap();
        assert_eq!(show(&turns), ["user:hi", "user:"]);
    }

    #[test]
    fn an_empty_system_prompt_is_none_and_blocks_join_by_line() {
        let req = |system: serde_json::Value| -> AnthropicRequest {
            serde_json::from_value(json!({
                "model": "m", "max_tokens": 1, "system": system,
                "messages": [{"role": "user", "content": "q"}]
            }))
            .expect("request")
        };
        assert_eq!(anthropic_system_text(&req(json!(""))), None);
        let blocks = req(json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]));
        let system = anthropic_system_text(&blocks);
        assert_eq!(system.as_deref(), Some("a\nb"));
        assert_eq!(
            anthropic_flat_messages(&blocks, system.as_deref()),
            [
                ("system".to_string(), "a\nb".to_string()),
                ("user".to_string(), "q".to_string())
            ]
        );
    }
}

#[cfg(test)]
mod phase_1_4_dispatch_tests {
    use super::*;

    fn mk_msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage::new_text(role, content)
    }

    #[test]
    fn needs_structured_history_plain_chat_returns_false() {
        let msgs = vec![mk_msg("user", "weather?")];
        assert!(!needs_structured_history(&msgs));
    }

    #[test]
    fn needs_structured_history_with_tool_role_returns_true() {
        let msgs = vec![
            mk_msg("user", "weather?"),
            mk_msg("assistant", ""),
            ChatMessage {
                role: "tool".into(),
                content: "20C".into(),
                tool_call_id: Some("call_abc".into()),
                ..Default::default()
            },
        ];
        assert!(needs_structured_history(&msgs));
    }

    #[test]
    fn needs_structured_history_with_assistant_tool_calls_returns_true() {
        let msgs = vec![
            mk_msg("user", "weather?"),
            ChatMessage {
                role: "assistant".into(),
                content: "".into(),
                tool_calls: Some(vec![ToolCall {
                    id: "call_abc".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "get_weather".into(),
                        arguments: "{}".into(),
                    },
                }]),
                ..Default::default()
            },
        ];
        assert!(needs_structured_history(&msgs));
    }

    #[test]
    fn needs_structured_history_empty_tool_calls_array_returns_false() {
        let msgs = vec![
            mk_msg("user", "weather?"),
            ChatMessage {
                role: "assistant".into(),
                content: "Seoul is sunny".into(),
                tool_calls: Some(vec![]),
                ..Default::default()
            },
        ];
        // An assistant message with an explicit-but-empty tool_calls array
        // is just a normal text turn — the structured path would add
        // no value here.
        assert!(!needs_structured_history(&msgs));
    }
}

/// The non-streaming half of the Anthropic trace round-trip.
///
/// The Messages API puts `thinking` first in `content[]`, ahead of text and
/// tool_use, and only when the request enabled extended thinking. Lumen emitted
/// no thinking block at all, so an Anthropic client could neither see the trace
/// nor hand it back — and handing it back is what lets a `thinking`-enabled
/// conversation extend its KV instead of re-prefilling every turn.
#[cfg(test)]
mod anthropic_thinking_blocks {
    use super::{AnthropicResponseBlock, anthropic_content_blocks};
    use lumen_mlx::chat_io::ParsedToolCall;

    fn ids() -> impl FnMut() -> String {
        let mut n = 0;
        move || {
            n += 1;
            format!("toolu_{n}")
        }
    }

    fn kinds(blocks: &[AnthropicResponseBlock]) -> Vec<&'static str> {
        blocks
            .iter()
            .map(|b| match b {
                AnthropicResponseBlock::Thinking { .. } => "thinking",
                AnthropicResponseBlock::Text { .. } => "text",
                AnthropicResponseBlock::ToolUse { .. } => "tool_use",
            })
            .collect()
    }

    #[test]
    fn the_trace_comes_first_then_text_then_tools() {
        let call = ParsedToolCall {
            name: "get_weather".into(),
            arguments: serde_json::json!({"city": "Seoul"}),
        };
        let blocks = anthropic_content_blocks("  weighing it up  ", "Red", &[call], true, ids());
        assert_eq!(kinds(&blocks), ["thinking", "text", "tool_use"]);
        let v = serde_json::to_value(&blocks[0]).unwrap();
        assert_eq!(v["type"], "thinking");
        assert_eq!(
            v["thinking"], "weighing it up",
            "trimmed, like the template"
        );
        assert_eq!(
            v["signature"],
            super::LUMEN_THINKING_SIGNATURE,
            "the SDK types signature as required, so it cannot be omitted"
        );
    }

    #[test]
    fn a_client_that_did_not_ask_for_thinking_gets_no_thinking_block() {
        // The no-regression case, and the one that decides whether this is safe
        // to ship on by default: every request that leaves `thinking` unset must
        // see exactly the content[] it saw before.
        let blocks = anthropic_content_blocks("weighing it up", "Red", &[], false, ids());
        assert_eq!(kinds(&blocks), ["text"]);
    }

    #[test]
    fn no_trace_means_no_block_even_with_thinking_on() {
        for trace in ["", "   ", "\n"] {
            let blocks = anthropic_content_blocks(trace, "Red", &[], true, ids());
            assert_eq!(kinds(&blocks), ["text"], "blank trace {trace:?}");
        }
    }

    #[test]
    fn a_turn_that_only_thought_still_carries_an_empty_text_block() {
        // `content[]` must not be empty, and a client reading `content[0].text`
        // after a budget-exhausted turn should still find a text block rather
        // than index past the end.
        let blocks = anthropic_content_blocks("still thinking", "", &[], true, ids());
        assert_eq!(kinds(&blocks), ["thinking", "text"]);
        let v = serde_json::to_value(&blocks[1]).unwrap();
        assert_eq!(v["text"], "");
    }

    #[test]
    fn an_empty_turn_is_unchanged() {
        let blocks = anthropic_content_blocks("", "", &[], true, ids());
        assert_eq!(kinds(&blocks), ["text"]);
    }
}

/// Engine tests over a real Gemma 4 checkpoint.
///
/// The engine has no test backend, so a defect in what it hands the prompt
/// guard can only be caught by running it. `LUMEN_GEMMA4_MODEL_DIR` names the
/// checkpoint; without it these tests print a skip line and pass, as the rest
/// of the suite's checkpoint tests do.
#[cfg(test)]
mod real_checkpoint {
    use super::InferenceEngine;
    use std::ffi::{OsStr, OsString};

    /// Sets a variable until dropped, then puts the shell's value back — panic
    /// included, so nothing leaks into a later test in the same process.
    pub(super) struct ScopedEnv {
        key: &'static str,
        prev: Option<OsString>,
    }

    impl ScopedEnv {
        pub(super) fn set(key: &'static str, value: impl AsRef<OsStr>) -> Self {
            let prev = std::env::var_os(key);
            // SAFETY: only ever called on the test thread while no request is
            // in flight — before the load, or between two requests.
            unsafe { std::env::set_var(key, value) };
            Self { key, prev }
        }
    }

    impl Drop for ScopedEnv {
        fn drop(&mut self) {
            // SAFETY: as in `set`.
            unsafe {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    /// Runs `f` with the prompt cap (`LUMEN_MAX_PROMPT_TOKENS`) at `cap`.
    pub(super) fn with_cap<T>(cap: u32, f: impl FnOnce() -> T) -> T {
        let _cap = ScopedEnv::set("LUMEN_MAX_PROMPT_TOKENS", cap.to_string());
        f()
    }

    /// The engine over `LUMEN_GEMMA4_MODEL_DIR`, with its vision tower when
    /// asked (`LUMEN_VISION` is read at load only).
    pub(super) fn gemma4(vision: bool) -> Option<InferenceEngine> {
        let Ok(dir) = std::env::var("LUMEN_GEMMA4_MODEL_DIR") else {
            eprintln!("skip: set LUMEN_GEMMA4_MODEL_DIR to a Gemma 4 checkpoint");
            return None;
        };
        let _vision = vision.then(|| ScopedEnv::set("LUMEN_VISION", "1"));
        Some(InferenceEngine::load(&dir).expect("load Gemma 4"))
    }
}

/// `SKIP_WARMUP` leaves out the passes that used to be the first to read Gemma 4's weights, on the
/// thread that loaded them; the engine's own thread cannot.
#[cfg(test)]
mod start_without_warmup {
    use super::real_checkpoint::{ScopedEnv, gemma4};
    use serde_json::json;

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn the_model_answers_on_another_thread() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        let _skip = ScopedEnv::set("SKIP_WARMUP", "1");
        engine.warmup().expect("start without the warm-up");
        let engine = lumen_mlx::Handoff::new(engine);
        let answered = std::thread::spawn(move || {
            let request = serde_json::from_value(json!({
                "model": "gemma-4", "max_tokens": 1, "temperature": 0,
                "messages": [{"role": "user", "content": "Say hi."}],
            }))
            .expect("a valid chat request");
            let reply = engine.into_inner().chat_completion(&request);
            reply.map(|r| r.usage.completion_tokens)
        })
        .join()
        .expect("the serving thread");
        assert_eq!(answered.expect("an answer"), 1);
    }
}

/// Task 018: a batch `/v1/messages` request is admitted on the figure it
/// reports — its rendered text plus the placeholder runs its images expand
/// into — on both the flat and the tool-history branch.
///
/// Every number is the checkpoint's own — the text count from a text-only twin
/// of each request, the image's from the backend — so a budget or template
/// change moves the cap with it instead of breaking the test.
#[cfg(test)]
mod anthropic_batch_image_admission {
    use super::real_checkpoint::{gemma4, with_cap};
    use crate::types::AnthropicRequest;
    use base64::Engine as _;
    use serde_json::{Value, json};

    const PROBE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../lumen-mlx/tests/fixtures/gemma4_vision_probe.png"
    );

    fn request(messages: Value, tools: bool) -> AnthropicRequest {
        let mut body = json!({
            "model": "gemma-4",
            "max_tokens": 1,
            "temperature": 0,
            "messages": messages,
        });
        if tools {
            body["tools"] = json!([{
                "name": "read_file",
                "description": "Read a file from disk.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }]);
        }
        serde_json::from_value(body).expect("a valid Messages request")
    }

    /// One user message — the flat branch.
    fn flat(image: Option<&Value>) -> AnthropicRequest {
        let mut content = vec![json!({"type": "text", "text": "What is in this picture?"})];
        content.extend(image.cloned());
        request(json!([{"role": "user", "content": content}]), false)
    }

    /// A tool call and its result ahead of the image — the tool-history branch.
    fn tool_history(image: Option<&Value>) -> AnthropicRequest {
        let mut last = vec![
            json!({
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": "notes.txt: the picture is attached below.",
            }),
            json!({"type": "text", "text": "What does the picture show?"}),
        ];
        last.extend(image.cloned());
        request(
            json!([
                {"role": "user", "content": "Read notes.txt."},
                {"role": "assistant", "content": [{
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "notes.txt"},
                }]},
                {"role": "user", "content": last},
            ]),
            true,
        )
    }

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint with its vision tower; set LUMEN_GEMMA4_MODEL_DIR"]
    fn the_batch_guard_admits_on_the_count_it_reports() {
        let Some(mut engine) = gemma4(true) else {
            return;
        };

        let png = std::fs::read(PROBE).expect("read the probe image");
        let image_tokens = engine.backend.image_prompt_tokens(&[vec![png.clone()]]);
        assert!(
            image_tokens > 0,
            "no vision tower loaded: the image would cost nothing and prove nothing"
        );
        let image = json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": base64::engine::general_purpose::STANDARD.encode(&png),
            },
        });

        let shapes: [(&str, fn(Option<&Value>) -> AnthropicRequest); 2] =
            [("flat", flat), ("tool history", tool_history)];
        for (shape, build) in shapes {
            // The same request without the image renders the same text.
            let text = with_cap(1_000_000, || engine.anthropic_messages(&build(None)))
                .unwrap_or_else(|e| panic!("{shape}: text-only twin: {e:#}"))
                .usage
                .input_tokens;
            let total = text + image_tokens;

            let rejected = with_cap(total - 1, || {
                engine.anthropic_messages(&build(Some(&image)))
            });
            let err = match rejected {
                Ok(_) => panic!(
                    "{shape}: admitted under a cap of {} — the guard did not count the \
                     image's {image_tokens} tokens on top of the text's {text}",
                    total - 1
                ),
                Err(e) => e.to_string(),
            };
            let expected = format!("prompt too large: {total} tokens > limit {}", total - 1);
            assert!(err.starts_with(&expected), "{shape}: {err}");

            let admitted = with_cap(total, || engine.anthropic_messages(&build(Some(&image))))
                .unwrap_or_else(|e| panic!("{shape}: rejected at a cap of exactly {total}: {e:#}"));
            assert_eq!(
                admitted.usage.input_tokens, total,
                "{shape}: reported a different figure than it was admitted on"
            );
        }
    }
}

/// `/v1/completions` was the one surface with no prompt-size guard: a raw
/// prompt of any size went straight to prefill.
#[cfg(test)]
mod completion_admission {
    use super::real_checkpoint::{gemma4, with_cap};
    use crate::types::CompletionRequest;
    use serde_json::json;

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_raw_prompt_over_the_cap_is_refused() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        let req: CompletionRequest = serde_json::from_value(json!({
            "model": "gemma-4",
            "prompt": "The quick brown fox jumps over the lazy dog.",
            "max_tokens": 1,
            "temperature": 0,
        }))
        .expect("a valid completions request");

        let tokens = with_cap(1_000_000, || engine.completion(&req))
            .unwrap_or_else(|e| panic!("refused under a cap of 1M: {e:#}"))
            .usage
            .prompt_tokens;
        let refused = match with_cap(tokens - 1, || engine.completion(&req)) {
            Ok(_) => panic!(
                "a {tokens}-token prompt was admitted under a cap of {}",
                tokens - 1
            ),
            Err(e) => e.to_string(),
        };
        let expected = format!("prompt too large: {tokens} tokens > limit {}", tokens - 1);
        assert!(refused.starts_with(&expected), "{refused}");
    }
}

/// Gemma 4's cached streaming routes rendered a `response_format` request with
/// the thought channel open. The JSON grammar masks from token 0, so the model
/// was pushed off the `<|channel>` it opens every reply with and degenerated —
/// the defect `gemma-thought-channel` fixed on the uncached routes only.
#[cfg(test)]
mod gemma_structured_stream {
    use super::StreamEvent;
    use super::real_checkpoint::gemma4;
    use crate::types::ChatCompletionRequest;
    use serde_json::json;

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_cached_stream_with_response_format_returns_the_schema() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        // The system message gives the request a prefix-cache key, which is
        // what sends it down the cached route.
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "gemma-4",
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Summarize the plot of Romeo and Juliet in two sentences."},
            ],
            "max_tokens": 160,
            "temperature": 0,
            "stream": true,
            "chat_template_kwargs": {"enable_thinking": false},
            // A free-form string: with the channel open, short values (an
            // integer) still come out right, and free text degenerates.
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "summary",
                    "schema": {
                        "type": "object",
                        "properties": {"summary": {"type": "string"}},
                        "required": ["summary"],
                        "additionalProperties": false,
                    },
                },
            },
        }))
        .expect("a valid chat request");

        let (tx, mut rx) = crate::engine::stream_channel();
        engine.chat_completion_streaming(&req, &tx);
        drop(tx);
        let mut text = String::new();
        let mut finish = None;
        while let Ok(event) = rx.try_recv() {
            match event {
                StreamEvent::Delta(t) => text.push_str(&t),
                StreamEvent::Done { finish_reason, .. } => finish = Some(finish_reason),
                StreamEvent::Error(e) => panic!("stream error: {e}"),
                _ => {}
            }
        }
        assert!(
            matches!(finish, Some(super::FinishReason::Stop)),
            "ran to max_tokens ({finish:?}): {text:?}"
        );
        let value: serde_json::Value = serde_json::from_str(text.trim())
            .unwrap_or_else(|e| panic!("not the requested JSON ({e}): {text:?}"));
        let summary = value["summary"].as_str().unwrap_or_default();
        assert!(summary.split_whitespace().count() >= 8, "{text}");
    }
}

/// A grammar was applied only on the sampled decode branch, so a greedy
/// request — temperature 0 with every penalty off — decoded unconstrained:
/// `response_format` became a suggestion.
#[cfg(test)]
mod gemma_greedy_grammar {
    use super::real_checkpoint::gemma4;
    use crate::types::ChatCompletionRequest;
    use serde_json::json;

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_greedy_request_still_gets_its_schema() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        // Nothing in the prompt asks for JSON: only the grammar can produce it.
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "gemma-4",
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
            "max_tokens": 48,
            "temperature": 0,
            "repeat_penalty": 1.0,
            "chat_template_kwargs": {"enable_thinking": false},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "sum",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"],
                        "additionalProperties": false,
                    },
                },
            },
        }))
        .expect("a valid chat request");
        let resp = engine
            .chat_completion(&req)
            .unwrap_or_else(|e| panic!("{e:#}"));
        let text = resp.choices[0].message.content.clone().unwrap_or_default();
        let value: serde_json::Value = serde_json::from_str(text.trim())
            .unwrap_or_else(|e| panic!("not the requested JSON ({e}): {text:?}"));
        assert!(value["answer"].is_i64(), "{text}");
    }
}

/// Gemma 4 prefilled the boundary snapshot, and every non-streaming prompt, in
/// one forward. Its global layers materialize `[heads, L, L]` attention
/// scores, so a 35.8K-token boundary asked Metal for 41 GB and failed. Checked
/// here as peak memory at a size that is safe either way.
#[cfg(test)]
mod gemma_chunked_prefill {
    use super::real_checkpoint::{ScopedEnv, gemma4};
    use crate::types::ChatCompletionRequest;
    use lumen_mlx::metal_memory::{get_active_memory, get_peak_memory, reset_peak_memory};
    use serde_json::{Value, json};

    fn request(messages: Value) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "gemma-4",
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
        }))
        .expect("a valid chat request")
    }

    /// Runs `f` and returns how far peak memory rose above where it started.
    fn peak_growth<T>(f: impl FnOnce() -> T) -> (u64, T) {
        let before = get_active_memory().expect("active memory") as u64;
        reset_peak_memory();
        let out = f();
        let peak = get_peak_memory().expect("peak memory") as u64;
        (peak.saturating_sub(before), out)
    }

    /// One unchunked pass over `tokens` holds at least a bf16 `[16, L, L]`
    /// scores buffer for a global layer; a 512-token chunk holds a sliver.
    fn assert_chunked(path: &str, growth: u64, tokens: u64) {
        let whole = 16 * tokens * tokens * 2;
        assert!(
            growth < whole * 6 / 10,
            "{path}: peak rose {:.2} GB over a {tokens}-token prefill — one \
             unchunked pass's scores alone are {:.2} GB",
            growth as f64 / 1e9,
            whole as f64 / 1e9
        );
    }

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_long_prompt_is_prefilled_in_chunks() {
        // With the disk tier on, the boundary resumes from a cold state the
        // batch request above it (or an earlier run) wrote, which leaves a few
        // hundred tokens to prefill: nothing for this to measure.
        let _disk = ScopedEnv::set("LUMEN_KV_DISK", "0");
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        // The first request materializes the weights; measure after it.
        engine
            .chat_completion(&request(json!([{"role": "user", "content": "Hi"}])))
            .unwrap_or_else(|e| panic!("warm-up: {e:#}"));
        let _chunk = ScopedEnv::set("LUMEN_GEMMA4_PREFILL_CHUNK", "512");
        let filler = "The quick brown fox jumps over the lazy dog. ".repeat(1000);

        // No system message, so no prefix-cache key: `generate`'s own prefill.
        let batch = request(json!([{"role": "user", "content": filler}]));
        let (growth, resp) = peak_growth(|| engine.chat_completion(&batch));
        let tokens = resp.unwrap_or_else(|e| panic!("{e:#}")).usage.prompt_tokens;
        assert!(
            tokens > 8_000,
            "the filler should be ~10K tokens, got {tokens}"
        );
        assert_chunked("batch prefill", growth, u64::from(tokens));

        // A system message keys the prefix cache; on a miss everything but the
        // last message is prefilled as the boundary snapshot.
        let history = request(json!([
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": filler},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Done?"},
        ]));
        let (growth, resp) = peak_growth(|| engine.chat_completion(&history));
        let tokens = resp.unwrap_or_else(|e| panic!("{e:#}")).usage.prompt_tokens;
        assert_chunked("boundary prefill", growth, u64::from(tokens));
    }
}

/// The chat routes got their completion count by encoding the visible text and the tool calls
/// again, so a reply cut while it was still thinking reported 0 tokens, and every reply left out
/// its reasoning and its end-of-turn token. `max_tokens` counts them all, which makes the budget
/// the exact figure to check against.
#[cfg(test)]
mod reply_usage {
    use super::real_checkpoint::gemma4;
    use super::{FinishReason, InferenceEngine, StreamEvent};
    use serde_json::{Value, json};

    const SURFACES: [(&str, bool); 4] = [
        ("chat", false),
        ("chat", true),
        ("messages", false),
        ("messages", true),
    ];

    /// The completion tokens a surface reports, and whether the budget ended the reply.
    fn reply(
        engine: &mut InferenceEngine,
        (api, stream): (&str, bool),
        repeat_penalty: f32,
        thinking: bool,
        max_tokens: u32,
    ) -> (u32, bool) {
        let ask = "How many months have 31 days?";
        let mut body = json!({
            "model": "gemma-4",
            "messages": [{"role": "user", "content": ask}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "repeat_penalty": repeat_penalty,
            "stream": stream,
        });
        if api == "chat" {
            body["chat_template_kwargs"] = json!({"enable_thinking": thinking});
        } else {
            body["thinking"] = json!(thinking);
        }
        fn parse<T: serde::de::DeserializeOwned>(body: Value) -> T {
            serde_json::from_value(body).expect("a valid request")
        }
        if !stream {
            return if api == "chat" {
                let r = engine.chat_completion(&parse(body)).expect("a reply");
                let cut = r.choices[0].finish_reason == "length";
                (r.usage.completion_tokens, cut)
            } else {
                let r = engine.anthropic_messages(&parse(body)).expect("a reply");
                (r.usage.output_tokens, r.stop_reason == "max_tokens")
            };
        }
        let (tx, mut rx) = crate::engine::stream_channel();
        if api == "chat" {
            engine.chat_completion_streaming(&parse(body), &tx);
        } else {
            engine.anthropic_messages_streaming(&parse(body), &tx);
        }
        drop(tx);
        while let Ok(event) = rx.try_recv() {
            match event {
                StreamEvent::Done {
                    completion_tokens,
                    finish_reason,
                    ..
                } => return (completion_tokens, finish_reason == FinishReason::Length),
                StreamEvent::Error(e) => panic!("stream error: {e}"),
                _ => {}
            }
        }
        panic!("the stream never finished");
    }

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_reply_reports_every_token_it_took_from_its_budget() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        // Without the penalty a greedy request takes a loop of its own.
        for (surface, penalty) in SURFACES.iter().flat_map(|&s| [(s, 1.1), (s, 1.0)]) {
            let mut ask = |thinking, budget| reply(&mut engine, surface, penalty, thinking, budget);
            // Cut in the reasoning: no visible text at all.
            let at = format!("{surface:?}, penalty {penalty}");
            assert_eq!(ask(true, 24), (24, true), "{at}: cut while thinking");
            // A finished reply took its end-of-turn token from the budget as well: that budget
            // is just enough, and one less is not.
            let (whole, cut) = ask(false, 400);
            assert!(!cut, "{at}: ran to 400 tokens");
            let short = ask(false, whole - 1);
            assert_eq!(short, (whole - 1, true), "{at}: one token short");
        }
    }
}

/// `DELETE /v1/prefix-cache/{key}` removed Gemma 4's full-prompt snapshot but
/// not the system-boundary one stored beside it, so the next request with that
/// key forked the boundary right back — the one entry worth evicting after a
/// failed prefill.
#[cfg(test)]
mod gemma_prefix_cache_drop {
    use super::real_checkpoint::gemma4;
    use crate::types::ChatCompletionRequest;
    use serde_json::json;

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn dropping_a_key_drops_its_boundary_snapshot_too() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        // Two turns of history: everything but the last message is the
        // boundary, so a miss stores a boundary snapshot as well.
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "gemma-4",
            "session_id": "drop-me",
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Remember the number 7."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "Which number?"},
            ],
            "max_tokens": 1,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
        }))
        .expect("a valid chat request");
        engine
            .chat_completion(&req)
            .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(
            engine.drop_prefix_cache("drop-me"),
            "nothing stored under the key"
        );
        assert_eq!(
            engine.clear_prefix_cache(),
            0,
            "a snapshot under the dropped key survived the drop"
        );
    }
}

/// Gemma 4 sent every non-streaming request with tools — or `response_format` —
/// down a route that never touched the prefix cache, so an agent, which sends
/// tools on every turn, paid a cold prefill each time.
#[cfg(test)]
mod gemma_batch_grammar_prefix_cache {
    use super::real_checkpoint::gemma4;
    use crate::types::ChatCompletionRequest;
    use serde_json::{Value, json};

    fn request(messages: Value) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "gemma-4",
            "messages": messages,
            "tools": [{"type": "function", "function": {
                "name": "get_weather",
                "description": "Current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }}],
            "tool_choice": "required",
            "max_tokens": 48,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
        }))
        .expect("a valid chat request")
    }

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_batch_tool_request_leaves_a_snapshot_for_the_next_turn() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        let system = json!({"role": "system", "content": "You are a weather assistant."});
        let ask = json!({"role": "user", "content": "What is the weather in Paris?"});
        let flat = request(json!([system.clone(), ask.clone()]));
        let history = request(json!([
            system,
            ask,
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C."},
            {"role": "user", "content": "And in Rome?"},
        ]));
        for (shape, req) in [("flat", flat), ("tool history", history)] {
            let resp = engine
                .chat_completion(&req)
                .unwrap_or_else(|e| panic!("{shape}: {e:#}"));
            let name = resp.choices[0]
                .message
                .tool_calls
                .as_ref()
                .and_then(|calls| calls.first())
                .map(|call| call.function.name.clone());
            assert_eq!(
                name.as_deref(),
                Some("get_weather"),
                "{shape}: the forced tool call is gone"
            );
            assert!(
                engine.clear_prefix_cache() > 0,
                "{shape}: no prefix snapshot left for the next turn — the request took the \
                 uncached route"
            );
        }
    }
}

/// A refused prompt is the client's error (400), an inference failure the
/// server's (500) — the status is what an SDK's retry policy keys on.
#[cfg(test)]
mod prompt_refusal_status {
    use super::{compute_effective_prompt_cap, refuse_oversized_prompt};
    use crate::types::inference_error_status;

    #[test]
    fn prompt_only_limit_does_not_consume_reply_room() {
        let window = super::ContextWindow::new(100);
        let (cap, operator) = compute_effective_prompt_cap(Some(60), Some(100));
        assert!(refuse_oversized_prompt(60, cap, operator, Some(100), None).is_ok());
        assert_eq!(window.reply_limit(60, usize::MAX), 40);
        let (cap, operator) = compute_effective_prompt_cap(None, Some(100));
        let err = refuse_oversized_prompt(100, cap, operator, Some(100), None).unwrap_err();
        assert_eq!(inference_error_status(&err), 400);
        assert_eq!(window.reply_limit(99, 0), 1);
        assert_eq!(super::token_count(usize::MAX), u32::MAX);
    }

    #[test]
    fn context_limit_governs_prompt_cap_unless_explicit_cap_is_set() {
        // Without explicit LUMEN_MAX_PROMPT_TOKENS, max_context alone governs.
        assert_eq!(
            compute_effective_prompt_cap(None, Some(131_072)),
            (131_071, None)
        );
        // Explicit cap lowers max_context, never raises it.
        assert_eq!(
            compute_effective_prompt_cap(Some(32_768), Some(131_072)),
            (32_768, Some(32_768))
        );
        assert_eq!(
            compute_effective_prompt_cap(Some(262_144), Some(131_072)),
            (131_071, Some(262_144))
        );
        // Backend with no declared max_context falls back to 16K unless overridden.
        assert_eq!(
            compute_effective_prompt_cap(None, None),
            (16_384, Some(16_384))
        );
        assert_eq!(
            compute_effective_prompt_cap(Some(32_768), None),
            (32_768, Some(32_768))
        );
    }

    #[test]
    fn a_refused_prompt_goes_out_as_a_client_error() {
        let refused = refuse_oversized_prompt(9, 8, Some(8), None, None).expect_err("over the cap");
        assert!(
            refused
                .to_string()
                .starts_with("prompt too large: 9 tokens > limit 8.")
        );
        assert_eq!(inference_error_status(&refused), 400);
        // A route that adds context keeps the classification.
        assert_eq!(inference_error_status(&refused.context("chat")), 400);
    }

    #[test]
    fn an_equal_context_and_cap_name_both_knobs() {
        for cap in [7, 8] {
            let text = refuse_oversized_prompt(8, 7, Some(cap), Some(8), None)
                .expect_err("no room for a reply")
                .to_string();
            assert!(text.contains("LUMEN_MAX_CTX") && text.contains("LUMEN_MAX_PROMPT_TOKENS"));
            assert!(text.contains("leaving 7 input tokens"));
        }
        // Only one of them binds otherwise: that one is named.
        let ctx = refuse_oversized_prompt(9, 7, Some(16), Some(8), None)
            .unwrap_err()
            .to_string();
        assert!(ctx.contains("LUMEN_MAX_CTX") && !ctx.contains("LUMEN_MAX_PROMPT_TOKENS"));
        let ctx_only = refuse_oversized_prompt(9, 7, None, Some(8), None)
            .unwrap_err()
            .to_string();
        assert!(
            ctx_only.contains("LUMEN_MAX_CTX") && !ctx_only.contains("LUMEN_MAX_PROMPT_TOKENS")
        );
        let cap = refuse_oversized_prompt(9, 8, Some(8), Some(16), None)
            .unwrap_err()
            .to_string();
        assert!(cap.contains("LUMEN_MAX_PROMPT_TOKENS") && !cap.contains("LUMEN_MAX_CTX"));
    }

    #[test]
    fn the_refusal_names_the_machine_s_real_ceiling_when_known() {
        // A memory-backed hint: the operator can raise the cap to at most the
        // number of tokens the machine can hold right now.
        let refused =
            refuse_oversized_prompt(9, 8, Some(8), None, Some(4_096)).expect_err("over the cap");
        let text = refused.to_string();
        assert!(text.contains("4096 tokens"), "{text}");
        // No prediction (None) → no memory sentence at all.
        let refused = refuse_oversized_prompt(9, 8, Some(8), None, None).expect_err("over the cap");
        assert!(!refused.to_string().contains("right now"));
    }

    #[test]
    fn everything_else_stays_a_server_error() {
        refuse_oversized_prompt(8, 8, Some(8), None, None).expect("at the cap is admitted");
        let failed = anyhow::anyhow!("prefill forward (seq_id=3)");
        assert_eq!(inference_error_status(&failed), 500);
    }
}

/// Every route decides `finish_reason` / `stop_reason` through
/// [`FinishReason::resolve`] (and, for Anthropic, `anthropic_stop`), so the
/// table below is what the four chat surfaces and `/v1/completions` report.
/// The backend half — which `StopCause` a decode loop hands up — is tested
/// against scripted loops in `lumen-mlx`.
#[cfg(test)]
mod finish_reason_mapping {
    use super::{FinishReason, StopCause, anthropic_stop, first_json_value_end, trim_at_stop};

    /// RED before the fix: nothing produced `Length`, so a cut reply said
    /// `"stop"` / `"end_turn"`.
    #[test]
    fn a_turn_cut_by_the_budget_reports_length_on_both_apis() {
        let f = FinishReason::resolve(StopCause::MaxTokens, false, false);
        assert_eq!(f, FinishReason::Length);
        assert_eq!(f.openai_str(), "length");
        assert_eq!(f.anthropic_str(), "max_tokens");
        assert_eq!(anthropic_stop(f, None), ("max_tokens", None));
    }

    #[test]
    fn a_turn_the_model_ended_reports_stop() {
        let f = FinishReason::resolve(StopCause::EndOfTurn, false, false);
        assert_eq!(f, FinishReason::Stop);
        assert_eq!(f.openai_str(), "stop");
        assert_eq!(anthropic_stop(f, None), ("end_turn", None));
    }

    #[test]
    fn tool_calls_outrank_everything_else() {
        for stop in [StopCause::EndOfTurn, StopCause::MaxTokens] {
            for trimmed in [false, true] {
                let f = FinishReason::resolve(stop, true, trimmed);
                assert_eq!(f, FinishReason::ToolCalls, "{stop:?} trimmed={trimmed}");
                assert_eq!(f.openai_str(), "tool_calls");
            }
        }
        // A stop sequence found in the text beside the calls is not reported.
        assert_eq!(
            anthropic_stop(FinishReason::ToolCalls, Some("X".into())),
            ("tool_use", None)
        );
    }

    /// The non-streaming routes apply stop sequences after decoding, so the
    /// model may have run on to `max_tokens` past the match. The client asked
    /// for the answer to end there, so what it receives is complete.
    #[test]
    fn a_stop_sequence_outranks_the_budget() {
        let stops = vec!["STOP".to_string()];
        let mut text = "one two STOP three four".to_string();
        let matched = trim_at_stop(&mut text, &stops);
        assert_eq!(text, "one two ");
        let f = FinishReason::resolve(StopCause::MaxTokens, false, matched.is_some());
        assert_eq!(f.openai_str(), "stop");
        assert_eq!(
            anthropic_stop(f, matched),
            ("stop_sequence", Some("STOP".to_string()))
        );
    }

    /// `response_format`: the grammar does not force EOS at the closing brace,
    /// so a value can close on the last token of the budget with text after it.
    #[test]
    fn a_complete_json_value_outranks_the_budget_and_a_cut_one_does_not() {
        let ran_on = r#"{"a": 1} and then prose until the budget ran out"#;
        let complete = first_json_value_end(ran_on).is_some();
        assert!(complete);
        assert_eq!(
            FinishReason::resolve(StopCause::MaxTokens, false, complete),
            FinishReason::Stop
        );
        let cut_open = first_json_value_end(r#"{"a": [1, 2"#).is_some();
        assert!(!cut_open);
        assert_eq!(
            FinishReason::resolve(StopCause::MaxTokens, false, cut_open),
            FinishReason::Length
        );
    }

    #[test]
    fn trim_at_stop_cuts_at_the_earliest_match_and_names_it() {
        let stops = vec!["world".to_string(), "lo".to_string()];
        let mut t = "hello world".to_string();
        assert_eq!(trim_at_stop(&mut t, &stops).as_deref(), Some("lo"));
        assert_eq!(t, "hel");
        // A tie goes to the sequence listed first.
        let tie = vec!["bc".to_string(), "b".to_string()];
        let mut t = "abc".to_string();
        assert_eq!(trim_at_stop(&mut t, &tie).as_deref(), Some("bc"));
        assert_eq!(t, "a");
        // No match leaves the text alone.
        let mut t = "abc".to_string();
        assert_eq!(trim_at_stop(&mut t, &stops), None);
        assert_eq!(t, "abc");
        // An empty sequence would match at 0 and blank the reply.
        let mut t = "abc".to_string();
        assert_eq!(trim_at_stop(&mut t, &[String::new()]), None);
        assert_eq!(t, "abc");
    }

    /// `/v1/completions` gets token ids back and reads the cause off them with
    /// the rule the chat loops use.
    #[test]
    fn completions_read_the_cause_off_the_returned_tokens() {
        let eos = [2];
        let reason = |ids: &[u32]| {
            FinishReason::resolve(StopCause::after_decode(ids, 3, &eos), false, false).openai_str()
        };
        assert_eq!(reason(&[5, 6, 7]), "length");
        assert_eq!(reason(&[5, 6, 2]), "stop", "EOS on the last allowed token");
        assert_eq!(reason(&[5, 2]), "stop");
    }

    /// A batched reply that has generated these tokens of the 3 it may, with 2 as its EOS.
    #[cfg(feature = "mlx-native")]
    fn batched(generated: Vec<u32>) -> super::ActiveSeqState {
        super::ActiveSeqState {
            started_at: std::time::Instant::now(),
            token_tx: crate::engine::stream_channel().0,
            generated,
            max_new: 3,
            last_token: 0,
            position: 0,
            visible: lumen_mlx::stream_detok::StreamDetok::whole(),
            reasoning: lumen_mlx::stream_detok::StreamDetok::whole(),
            prompt_tokens: 0,
            eos_tokens: vec![2],
        }
    }

    #[cfg(feature = "mlx-native")]
    #[test]
    fn the_batched_scheduler_reports_a_budget_cut() {
        let seq = batched;
        assert_eq!(seq(vec![5, 6, 7]).finish_reason(), FinishReason::Length);
        assert_eq!(seq(vec![5, 6, 2]).finish_reason(), FinishReason::Stop);
        assert_eq!(seq(vec![2]).finish_reason(), FinishReason::Stop);
    }

    /// The scheduler retires a reply at its EOS, at its budget and where the backend calls it
    /// stuck in a loop. That is a finished turn: a batched reply has no reasoning, call or JSON
    /// value to get stuck in.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn a_batched_reply_ends_with_its_turn_its_budget_or_a_loop() {
        let ends = |so_far: Vec<u32>, token: u32, stuck: bool| {
            let mut seq = batched(so_far);
            let ends = seq.take(token, 9, stuck);
            assert_eq!((seq.last_token, seq.position), (token, 9));
            ends.then(|| seq.finish_reason())
        };
        assert_eq!(ends(vec![5], 5, false), None);
        assert_eq!(ends(vec![5], 5, true), Some(FinishReason::Stop));
        assert_eq!(ends(vec![5], 2, false), Some(FinishReason::Stop));
        assert_eq!(ends(vec![5, 5], 5, false), Some(FinishReason::Length));
    }

    #[cfg(feature = "mlx-native")]
    #[test]
    fn batch_counts_only_delivered_completions_including_first_token_caps() {
        let stats = super::ServerLoadStats::new_arc("test");
        let (tx, rx) = super::stream_channel();
        let mut seq = super::ActiveSeqState {
            started_at: std::time::Instant::now() - std::time::Duration::from_secs(1),
            token_tx: tx,
            generated: vec![3],
            max_new: 1,
            last_token: 3,
            position: 4,
            visible: lumen_mlx::stream_detok::StreamDetok::whole(),
            reasoning: lumen_mlx::stream_detok::StreamDetok::whole(),
            prompt_tokens: 4,
            eos_tokens: vec![2],
        };
        seq.finish(&stats);
        let active = stats.admit();
        assert_eq!(stats.snapshot().active_seqs, Some(1));
        seq.max_new = 8;
        seq.generated.push(2);
        seq.finish(&stats);
        drop(rx);
        seq.finish(&stats);
        drop(active);
        let snapshot = stats.snapshot();
        assert_eq!(snapshot.active_seqs, Some(0));
        assert_eq!(snapshot.requests_total, 2);
        assert_eq!(snapshot.lifetime_prompt_tokens, 8);
        assert_eq!(snapshot.lifetime_gen_tokens, 3);
        assert!(snapshot.last_tok_per_sec > 0.0 && snapshot.last_tok_per_sec <= 2.0);
    }

    /// What the batched scheduler's per-token emit sends for a channel whose
    /// text so far is, step by step, `steps`; the last one ends the sequence
    /// when `last` is set.
    #[cfg(feature = "mlx-native")]
    fn batched_stream(steps: &[&str], last: bool) -> String {
        let (tx, mut rx) = crate::engine::stream_channel();
        let mut seq = super::ActiveSeqState {
            started_at: std::time::Instant::now(),
            token_tx: tx,
            generated: Vec::new(),
            max_new: 100,
            last_token: 0,
            position: 0,
            visible: lumen_mlx::stream_detok::StreamDetok::whole(),
            reasoning: lumen_mlx::stream_detok::StreamDetok::whole(),
            prompt_tokens: 0,
            eos_tokens: Vec::new(),
        };
        for (n, text) in steps.iter().enumerate() {
            seq.generated.push(n as u32);
            let is_last = last && n + 1 == steps.len();
            super::emit_channel_delta(&mut seq, (*text).to_string(), String::new(), is_last);
        }
        let mut sent = String::new();
        while let Ok(event) = rx.try_recv() {
            if let super::StreamEvent::Delta(text) = event {
                sent.push_str(&text);
            }
        }
        sent
    }

    /// A sequence whose client has hung up is dropped from the batch instead of
    /// decoding to `max_tokens` for nobody.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn the_batched_scheduler_notices_a_client_that_left() {
        let (tx, rx) = crate::engine::stream_channel();
        let mut seq = super::ActiveSeqState {
            started_at: std::time::Instant::now(),
            token_tx: tx,
            generated: vec![1],
            max_new: 100,
            last_token: 0,
            position: 0,
            visible: lumen_mlx::stream_detok::StreamDetok::whole(),
            reasoning: lumen_mlx::stream_detok::StreamDetok::whole(),
            prompt_tokens: 0,
            eos_tokens: Vec::new(),
        };
        assert!(super::emit_channel_delta(
            &mut seq,
            "a".into(),
            String::new(),
            false
        ));
        drop(rx);
        seq.generated.push(2);
        assert!(!super::emit_channel_delta(
            &mut seq,
            "ab".into(),
            String::new(),
            false
        ));
        assert!(seq.token_tx.is_closed());
    }

    /// A replacement character the model wrote used to end the stream: the
    /// channel's text contained it from then on, so nothing after it was sent.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn a_replacement_character_the_model_wrote_does_not_end_the_batched_stream() {
        let steps = [
            "a",
            "a\u{FFFD}",
            "a\u{FFFD}b",
            "a\u{FFFD}bc",
            "a\u{FFFD}bcd",
        ];
        assert_eq!(batched_stream(&steps, false), "a\u{FFFD}bcd");
    }

    /// A character the model began and never finished is held for the token
    /// that would complete it, and goes out with the last one.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn the_last_token_sends_what_the_batched_stream_held() {
        let steps = ["a", "a\u{FFFD}"];
        assert_eq!(batched_stream(&steps, false), "a");
        assert_eq!(batched_stream(&steps, true), "a\u{FFFD}");
    }
}

/// `/v1/messages` streaming and `stop_sequences`, against the sink the engine
/// hands the backend, driven the way a backend decode loop drives it (each
/// piece through the callback, `?` on its result). No model needed: the sink is
/// the whole of what the route does with the text.
#[cfg(test)]
mod anthropic_stream_stops {
    use super::{Deliver, StreamEvent, anthropic_stream_sink};
    use lumen_core::stop::StopMatcher;
    use lumen_mlx::chat_io::BackendStreamEvent;

    /// What a backend decode loop does with the sink: one callback per piece,
    /// stopping at the first `Err`.
    fn decode(
        sink: &mut impl FnMut(BackendStreamEvent<'_>) -> anyhow::Result<()>,
        pieces: &[BackendStreamEvent<'_>],
    ) -> anyhow::Result<()> {
        for p in pieces {
            sink(p.clone())?;
        }
        Ok(())
    }

    fn drain(rx: &mut crate::engine::StreamRx) -> (String, String) {
        let (mut text, mut trace) = (String::new(), String::new());
        while let Ok(ev) = rx.try_recv() {
            match ev {
                StreamEvent::Delta(t) => text.push_str(&t),
                StreamEvent::ReasoningDelta(t) => trace.push_str(&t),
                _ => {}
            }
        }
        (text, trace)
    }

    /// The engine serves one request at a time, so a decode for a client that
    /// has gone holds up everyone behind it until `max_tokens`. The sink is how
    /// the backend's loop hears of it: text and reasoning alike end it.
    #[test]
    fn a_sink_ends_the_decode_once_the_client_has_gone() {
        use BackendStreamEvent::{Reasoning, Text};
        let (tx, rx) = crate::engine::stream_channel();
        let mut stops = StopMatcher::new(Vec::new());
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut stops, &mut calls);
        assert!(sink(Text("still here")).is_ok());
        drop(rx);
        for ev in [Text("x"), Reasoning("y")] {
            let err = sink(ev).expect_err("a sink with no reader must end the decode");
            assert!(super::client_gone(&err), "{err:#}");
        }
        let mut stops = StopMatcher::new(vec!["END".into()]);
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut stops, &mut calls);
        let err = sink(Text("held? no: sent")).expect_err("with a matcher too");
        assert!(super::client_gone(&err), "{err:#}");
    }

    /// A client that reads more slowly than the model writes: the engine does
    /// not wait for it, so the queue between them has to hold the whole
    /// reply. Built the way the engine builds it. RED before: 256 slots, and
    /// every delta, tool-argument event and `Done` past the 256th was dropped
    /// without a trace.
    #[test]
    fn a_reader_that_falls_behind_still_gets_every_event() {
        use BackendStreamEvent::Text;
        let (tx, mut rx) = crate::engine::stream_channel();
        let mut stops = StopMatcher::new(Vec::new());
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut stops, &mut calls);
        for n in 0..1000 {
            let _ = sink(Text(&format!("{n},")));
        }
        drop(sink);
        let _ = tx.deliver(StreamEvent::Done {
            prompt_tokens: 1,
            completion_tokens: 1000,
            finish_reason: super::FinishReason::Stop,
            stop_sequence: None,
        });
        let (mut deltas, mut done) = (0, false);
        while let Ok(ev) = rx.try_recv() {
            match ev {
                StreamEvent::Delta(_) => deltas += 1,
                StreamEvent::Done { .. } => done = true,
                _ => {}
            }
        }
        assert_eq!((deltas, done), (1000, true));
    }

    /// RED before: the sink forwarded every piece, so the stream ran past the
    /// sequence to the end of the turn and nothing recorded which one hit.
    #[test]
    fn a_sequence_split_across_pieces_ends_the_stream_and_is_named() {
        use BackendStreamEvent::Text;
        let (tx, mut rx) = crate::engine::stream_channel();
        let mut stops = StopMatcher::new(vec!["\n\nHuman:".into(), "END".into()]);
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut stops, &mut calls);

        // "EN" could still be the start of "END": it must be held, not sent.
        decode(&mut sink, &[Text("The answer is 4. "), Text("EN")]).expect("no stop yet");
        assert_eq!(drain(&mut rx).0, "The answer is 4. ");

        let r = decode(&mut sink, &[Text("D of"), Text(" story"), Text(" more")]);
        assert!(r.is_err(), "a completed sequence breaks the decode loop");
        drop(sink);
        assert_eq!(
            drain(&mut rx).0,
            "",
            "neither the sequence nor anything after it reaches the client"
        );
        assert_eq!(stops.matched(), Some("END"));
        assert_eq!(stops.flush(), "", "nothing is left to release");
    }

    /// Qwen's plain streaming loop calls the sink as `let _ = on_event(..)`, so
    /// it decodes on past the stop to EOS or the budget. Seen on Flash-Next:
    /// `stop_sequences: [", four"]` streamed "one, two, three, five, six, …" —
    /// the sequence cut out of the middle and the answer carried on after it.
    /// RED before: the matcher went back to matching after a stop.
    #[test]
    fn a_decode_loop_that_ignores_the_break_streams_nothing_after_the_stop() {
        use BackendStreamEvent::Text;
        let (tx, mut rx) = crate::engine::stream_channel();
        let mut stops = StopMatcher::new(vec![", four".into()]);
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut stops, &mut calls);
        for p in ["one", ", two", ", three", ", fo", "ur", ", five", ", six"] {
            let _ = sink(Text(p));
        }
        drop(sink);
        assert_eq!(drain(&mut rx).0, "one, two, three");
        assert_eq!(stops.matched(), Some(", four"));
        assert_eq!(
            stops.flush(),
            "",
            "the Ok arm's flush releases nothing either"
        );
    }

    #[test]
    fn a_held_tail_that_never_completes_is_released_by_the_flush() {
        use BackendStreamEvent::Text;
        let (tx, mut rx) = crate::engine::stream_channel();
        let mut stops = StopMatcher::new(vec!["END".into()]);
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut stops, &mut calls);
        decode(&mut sink, &[Text("THE E"), Text("N")]).expect("no stop");
        drop(sink);
        assert_eq!(drain(&mut rx).0, "THE ");
        assert_eq!(stops.matched(), None);
        // What the engine's Ok arm sends before the tool blocks and `Done`.
        assert_eq!(stops.flush(), "EN");
    }

    /// The non-streaming route trims only the answer, so the trace is not
    /// matched here either; and a request without sequences is a pass-through.
    #[test]
    fn the_trace_is_not_matched_and_no_sequences_pass_everything() {
        use BackendStreamEvent::{Reasoning, Text};
        let (tx, mut rx) = crate::engine::stream_channel();
        let mut stops = StopMatcher::new(vec!["END".into()]);
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut stops, &mut calls);
        decode(&mut sink, &[Reasoning("think END think"), Text("ok")]).expect("no stop");
        drop(sink);
        assert_eq!(drain(&mut rx), ("ok".into(), "think END think".into()));

        let mut none = StopMatcher::new(Vec::new());
        let mut calls = super::ToolCallStream::new(&[], "toolu_");

        let mut sink = anthropic_stream_sink(&tx, &mut none, &mut calls);
        decode(&mut sink, &[Text("END"), Text(" of it")]).expect("no stops requested");
        drop(sink);
        assert_eq!(drain(&mut rx).0, "END of it");
    }
}

/// The same table against a real model, for every surface at once.
#[cfg(test)]
mod gemma_finish_reason {
    use super::real_checkpoint::gemma4;
    use super::{FinishReason, StreamEvent};
    use crate::types::{AnthropicRequest, ChatCompletionRequest};
    use serde_json::json;

    fn finish_of(rx: &mut crate::engine::StreamRx) -> Option<FinishReason> {
        let mut finish = None;
        while let Ok(event) = rx.try_recv() {
            match event {
                StreamEvent::Done { finish_reason, .. } => finish = Some(finish_reason),
                StreamEvent::Error(e) => panic!("stream error: {e}"),
                _ => {}
            }
        }
        finish
    }

    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_reply_cut_by_max_tokens_says_so_on_every_surface() {
        let Some(mut engine) = gemma4(false) else {
            return;
        };
        let long = "Count from 1 to 200, separated by spaces.";
        let openai = |content: &str, max_tokens: usize, stream: bool| -> ChatCompletionRequest {
            serde_json::from_value(json!({
                "model": "gemma-4",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": stream,
                "chat_template_kwargs": {"enable_thinking": false},
            }))
            .expect("a valid chat request")
        };
        let anthropic = |max_tokens: usize, stream: bool| -> AnthropicRequest {
            serde_json::from_value(json!({
                "model": "gemma-4",
                "messages": [{"role": "user", "content": long}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": stream,
            }))
            .expect("a valid messages request")
        };

        let resp = engine
            .chat_completion(&openai(long, 8, false))
            .expect("chat");
        assert_eq!(resp.choices[0].finish_reason, "length");

        let (tx, mut rx) = crate::engine::stream_channel();
        engine.chat_completion_streaming(&openai(long, 8, true), &tx);
        drop(tx);
        assert_eq!(finish_of(&mut rx), Some(FinishReason::Length));

        let resp = engine
            .anthropic_messages(&anthropic(8, false))
            .expect("messages");
        assert_eq!(resp.stop_reason, "max_tokens");
        assert_eq!(resp.stop_sequence, None);

        let (tx, mut rx) = crate::engine::stream_channel();
        engine.anthropic_messages_streaming(&anthropic(8, true), &tx);
        drop(tx);
        assert_eq!(finish_of(&mut rx), Some(FinishReason::Length));

        // A reply that fits its budget still says stop.
        let resp = engine
            .chat_completion(&openai("Reply with the single word OK.", 64, false))
            .expect("chat");
        assert_eq!(resp.choices[0].finish_reason, "stop");
    }
}

/// Tool calls on the stream, against [`ToolCallStream`] the way the stream
/// sinks drive it: what reaches the wire, in order.
#[cfg(test)]
mod tool_call_stream {
    use super::{ParsedToolCall, StreamEvent, ToolCallStream, ToolDef};

    fn tools() -> [ToolDef<'static>; 2] {
        let tool = |name| ToolDef {
            name,
            description: None,
            parameters: None,
            response: None,
        };
        [tool("get_weather"), tool("mcp__fs__read_file")]
    }

    fn call(name: &str, arguments: serde_json::Value) -> ParsedToolCall {
        ParsedToolCall {
            name: name.to_string(),
            arguments,
        }
    }

    fn wire(rx: &mut crate::engine::StreamRx) -> Vec<String> {
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(match ev {
                StreamEvent::ToolCallStart { index, name, .. } => format!("start {index} {name}"),
                StreamEvent::ToolCallArgumentsDelta {
                    index,
                    partial_json,
                } => format!("args {index} {partial_json}"),
                StreamEvent::ToolCallStop { index } => format!("stop {index}"),
                _ => "other".to_string(),
            });
        }
        out
    }

    #[test]
    fn streamed_calls_go_out_one_at_a_time_and_are_not_sent_again() {
        let (tx, mut rx) = crate::engine::stream_channel();
        let tools = tools();
        let mut s = ToolCallStream::new(&tools, "call_");
        s.announce("get_weather", &tx).unwrap();
        for piece in ["{\"city\":", "\"Seo", "ul\"", "}"] {
            s.args(piece, &tx).unwrap();
        }
        s.end(&tx).unwrap();
        // A dropped namespace goes out under the declared name.
        s.announce("read_file", &tx).unwrap();
        s.args("{}", &tx).unwrap();
        s.end(&tx).unwrap();
        s.finish(
            &[
                call("get_weather", serde_json::json!({"city": "Seoul"})),
                call("mcp__fs__read_file", serde_json::json!({})),
            ],
            &tx,
        );
        assert_eq!(
            wire(&mut rx),
            [
                "start 0 get_weather",
                "args 0 {\"city\":",
                "args 0 \"Seo",
                "args 0 ul\"",
                "args 0 }",
                "stop 0",
                "start 1 mcp__fs__read_file",
                "args 1 {}",
                "stop 1",
            ]
        );
    }

    /// The post-decode list has no undeclared call, so neither may the
    /// stream: it would be a call the client cannot make, at an index the
    /// list then gives to the next one.
    #[test]
    fn an_undeclared_call_is_not_streamed_and_the_next_keeps_index_zero() {
        let (tx, mut rx) = crate::engine::stream_channel();
        let tools = tools();
        let mut s = ToolCallStream::new(&tools, "call_");
        s.announce("delete_everything", &tx).unwrap();
        s.args("{}", &tx).unwrap();
        s.end(&tx).unwrap();
        s.announce("get_weather", &tx).unwrap();
        s.args("{}", &tx).unwrap();
        s.end(&tx).unwrap();
        s.finish(&[call("get_weather", serde_json::json!({}))], &tx);
        assert_eq!(
            wire(&mut rx),
            ["start 0 get_weather", "args 0 {}", "stop 0"]
        );
    }

    /// Gemma announces calls but streams no arguments: its calls go out after
    /// decode exactly as before, start / arguments / stop per call.
    #[test]
    fn calls_without_streamed_arguments_go_out_after_decode() {
        let (tx, mut rx) = crate::engine::stream_channel();
        let tools = tools();
        let mut s = ToolCallStream::new(&tools, "toolu_");
        s.announce("get_weather", &tx).unwrap();
        s.announce("get_weather", &tx).unwrap();
        assert!(wire(&mut rx).is_empty(), "nothing before decode ends");
        s.finish(
            &[
                call("get_weather", serde_json::json!({"city": "Seoul"})),
                call("get_weather", serde_json::json!({"city": "Tokyo"})),
            ],
            &tx,
        );
        assert_eq!(
            wire(&mut rx),
            [
                "start 0 get_weather",
                "args 0 {\"city\":\"Seoul\"}",
                "stop 0",
                "start 1 get_weather",
                "args 1 {\"city\":\"Tokyo\"}",
                "stop 1",
            ]
        );
    }

    /// A reply that runs out mid-call (max_tokens) keeps what was sent and
    /// gets its stop, so a client is not left with an open block.
    #[test]
    fn a_call_cut_off_mid_arguments_is_stopped_at_the_end() {
        let (tx, mut rx) = crate::engine::stream_channel();
        let tools = tools();
        let mut s = ToolCallStream::new(&tools, "call_");
        s.announce("get_weather", &tx).unwrap();
        s.args("{\"city\":", &tx).unwrap();
        s.finish(&[], &tx);
        assert_eq!(
            wire(&mut rx),
            ["start 0 get_weather", "args 0 {\"city\":", "stop 0"]
        );
    }
}
