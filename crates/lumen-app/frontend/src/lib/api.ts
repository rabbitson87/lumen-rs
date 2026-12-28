import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

// ── Types — mirror src/config.rs ─────────────────────────────────────

export type CorsMode = "off" | "localhost" | "all";

export interface ServerConfig {
  gpu_cap_percent: number;
  host: string;
  port: number;
  cors: CorsMode;
  api_key: string | null;
  wired_limit_gb: number | null;
  cache_limit_gb: number | null;
  memory_limit_gb: number | null;
  disable_wired_limit: boolean;
  embedding_model_id: string | null;
  local_model_dir: string | null;
  skip_warmup: boolean;
  /** → LUMEN_KV_DISK (1 / 0) — persist prefix-cache KV to disk across restarts. Default on. */
  kv_disk_enabled: boolean;
  /** → LUMEN_KV_DISK_MAX_GB — on-disk budget in GB, default 10, 0 = unlimited. */
  kv_disk_max_gb: number;
  /** → LUMEN_KV_DISK_TTL_SECS — disk entry idle TTL in seconds, default 30 days, 0 = never. */
  kv_disk_ttl_secs: number;
  /** Start the server when the app opens (e.g. after login at reboot). */
  auto_start_server: boolean;
}

export interface QuantConfig {
  /** KV-cache quantization bits (3 / 4 / 6 / 8). Drives
   *  `LUMEN_GEMMA4_QUANT_KV_BITS`. */
  bits: number;
  /** Three-way KV-cache quantization control (v8+).
   *   - `off`  — never quantize; KV stays in bf16 (fastest, most memory).
   *   - `on`   — always quantize at `bits` (4–5× memory savings, ≈ same decode).
   *   - `auto` — quantize only when `prompt_tokens >= kv_auto_threshold_tokens`.
   *              Short chats stay at full bf16 speed; long context pays the
   *              quant trade-off to keep memory bounded. */
  kv_mode: "off" | "on" | "auto";
  /** Prompt-length threshold (tokens) at which `auto` mode turns quantization
   *  ON. Default 16384 (16K). Ignored unless mode = auto. */
  kv_auto_threshold_tokens: number;
}

export interface MemoryPlan {
  supports_batch: boolean;
  output_uses_remaining_context: boolean;
  dedicated: boolean;
  exceeds_budget: boolean;
  budget_gb: number;
  effective_budget_bytes: number;
  weights_bytes: number;
  cache_bytes: number;
  overhead_bytes: number;
  kv_bytes: number;
  bytes_per_token: number;
  sessions: number;
  context_tokens: number;
  prompt_tokens: number;
  /** Whether the server holds every routed expert in memory (`true`) or serves them from a
   *  pool (`false`); `null` for a model with no expert pool. */
  resident_experts: boolean | null;
  /** The draft head's weights, counted because it is on; `null` when it is off or not installed. */
  draft_head_bytes: number | null;
}

/** Where the Qwen4 text model keeps its routed experts: every one in memory, even when other
 *  apps hold it, or a pool sized to the memory free at launch. */
export type ExpertMemory = "resident" | "pool";

export interface ContextConfig {
  auto_memory: boolean;
  max: number;
  sliding: number;
  prefill: number;
  /** Default `max_tokens` (generation budget) for OpenAI-compatible chat /
   *  completion requests that omit the field. Default 2048. Emitted as the
   *  `LUMEN_DEFAULT_MAX_TOKENS` env var; explicit `max_tokens` in the request
   *  body always wins. */
  default_max_tokens: number;
  /** → LUMEN_QWEN4_RESIDENT_EXPERTS (`pool` sends 0). Read only for the Qwen4 text model. */
  expert_memory: ExpertMemory;
}

export type BackendMode = "auto" | "mlx-native";
export type SpecKind = "off" | "lookup" | "mtp";

export interface AdvancedConfig {
  backend_mode: BackendMode;
  spec_kind: SpecKind;
  spec_draft_n_max: number | null;
  batched_engine: boolean;
  /** Sequences the MLX scheduler decodes per step; null uses the server's 8.
   *  Was `paged_attention.max_batch` before schema v9. */
  mlx_batch_max: number | null;
}

export type FlashNextPack = "auto" | "off" | "build";
export type FlashNextDraftHead = "off" | "auto" | "on";
export type FlashNextIoMode = "auto" | "direct" | "buffered";
/** The 3-bit copy of the routed experts: `auto` serves it once it is built, `off` serves the
 *  checkpoint's own experts. */
export type FlashNextCopy = "auto" | "off";

/** The Flash-Next card's settings (`[flash_next]`). `null` / `"auto"` leave the option to the
 *  server: only a value chosen away from its default reaches the server, and only for a
 *  Flash-Next launch. */
export interface FlashNextSettings {
  /** → LUMEN_MOE_EXPERT_CACHE_GB (a plain number of GB); null = auto. */
  expert_cache_gb: number | null;
  /** → LUMEN_MAX_PROMPT_TOKENS; null = this Mac's default, which the app sends itself. */
  max_prompt_tokens: number | null;
  /** → LUMEN_QWEN35_PREFILL_CHUNK; null = this Mac's default. */
  prefill_chunk: number | null;
  /** → LUMEN_MOE_PACK */
  pack: FlashNextPack;
  /** → LUMEN_QWEN4_MTP: `off` (the default) sends nothing; `auto` uses the head when installed,
   *  `on` refuses to start without it. */
  draft_head: FlashNextDraftHead;
  /** → LUMEN_MOE_IO_MODE */
  io_mode: FlashNextIoMode;
  /** → LUMEN_MOE_IO_LANES (1-64); null = the server's 32. */
  io_lanes: number | null;
  /** → LUMEN_QWEN4_EXPERT_COPY=3,64,top, which the launch sends only while the copy is complete
   *  and this is `auto` (not part of `FlashNextConfig::env`). */
  expert_copy: FlashNextCopy;
}

/** What this Mac measured of itself (`[measured_hardware]`); the card reads it through
 *  `FlashNextStatus.hardware`, which knows which SSD number still counts. */
export interface MeasuredHardware {
  memory_gbps: number | null;
  memory_measured_at: number | null;
  ssd_random_gbps: number | null;
  ssd_sequential_gbps: number | null;
  ssd_volume: string | null;
  ssd_measured_at: number | null;
}

export interface PersistentConfig {
  server: ServerConfig;
  quant: QuantConfig;
  context: ContextConfig;
  advanced: AdvancedConfig;
  flash_next: FlashNextSettings;
  measured_hardware: MeasuredHardware;
  env_overrides: Record<string, string>;
  active_model: string | null;
  /** Active diffusion image model id; independent of `active_model` so a chat
   *  model and an image model can be selected together (→ hybrid serve). */
  active_image_model: string | null;
  server_binary_path: string | null;
  models_dir: string;
}

export interface ModelEntry {
  supports_batch: boolean | null;
  id: string;
  path: string;
  size_bytes: number;
  ready: boolean;
  supported: boolean;
  label: string | null;
  /** HF Hub commit SHA recorded at download time. `null` for legacy installs
   * (pre-v0.1.3) and for local-only models. Used together with `UpdateStatus`
   * to detect "same id, new weights" rebuilds. */
  local_sha: string | null;
}

/** Result of an HF Hub revision check for one installed model. `needs_update`
 * is true iff both `local_sha` and `remote_sha` are known and differ.
 * Drives the "Update available" badge + Start-button gating in App.svelte. */
export interface UpdateStatus {
  repo_id: string;
  local_sha: string | null;
  remote_sha: string | null;
  needs_update: boolean;
}

export type ModelFamily =
  | "qwen25"
  | "qwen35-dense"
  | "qwen35-moe"
  | "gemma4"
  | "qwen4-exp"
  | "qwen4-moe"
  | "inkling2";

export interface FamilyInfo {
  family: ModelFamily;
  label: string;
  backend: string;
  notes: string;
}

export interface RecommendedModel {
  id: string;
  family: ModelFamily;
  label: string;
  approx_size_gb: number;
  min_ram_gb: number;
  notes: string;
  /** The repository asks for its terms to be accepted on its model page, with the
   *  account whose token the app sends. `#[serde(default)]` on the Rust side, so it
   *  is absent against an older server binary. */
  gated?: boolean;
}

/** What the Hub says about this machine's Hugging Face login for one repository
 *  (`check_model_access`). `token_source` names a variable or a file, never the token. */
export type AccessState =
  | "allowed"
  | "no_token"
  | "invalid_token"
  | "terms_not_accepted"
  | "not_found"
  | "unreachable";

export interface HubAccess {
  state: AccessState;
  account: string | null;
  token_source: string | null;
}

export interface RecommendedEmbedding {
  id: string;
  label: string;
  approx_size_gb: number;
  min_ram_gb: number;
  notes: string;
}

/** Text-to-image (diffusion) model entry. Served in `LUMEN_SERVE=image` mode
 *  via `POST /v1/images/generations`. Mirrors `RecommendedImageModel` (Rust). */
export interface RecommendedImageModel {
  id: string;
  label: string;
  approx_size_gb: number;
  min_ram_gb: number;
  notes: string;
}

export interface Catalog {
  families: FamilyInfo[];
  recommended: RecommendedModel[];
  embeddings: RecommendedEmbedding[];
  /** `#[serde(default)]` on the Rust side → may be absent against an older
   *  server binary, so default to `[]` at the call site. */
  image_models?: RecommendedImageModel[];
}

/** One generated image (base-64 PNG, no `data:` prefix). */
export interface GeneratedImage {
  b64_json: string;
}

export interface MemoryDefaults {
  wired_limit_gb: number;
  cache_limit_gb: number;
  memory_limit_gb: number;
}

export interface SystemInfo {
  gpu_working_set_bytes: number | null;
  ram_gb: number;
  arch: string;
  recommended: MemoryDefaults;
}

export interface MemoryUsage {
  used_bytes: number;
  total_bytes: number;
  /** Wired (kernel-locked) bytes; the rest of `used` is reclaimable. */
  wired_bytes: number;
  /** What the rest of the machine gives up without anyone being compressed or swapped: free,
   *  file-backed and purgeable pages. Flash-Next's server plans its expert pool within it. */
  reclaimable_bytes: number;
  /** The running lumen-server's footprint (0 when none runs). */
  server_footprint_bytes: number;
}

export type LifecycleState = "stopped" | "starting" | "running" | "stopping" | "crashed";

export interface ServerStatus {
  state: LifecycleState;
  pid: number | null;
  port: number;
  host: string;
  model_id: string | null;
  uptime_secs: number | null;
  last_error: string | null;
}

export interface ServerMetrics {
  live: {
    active: number;
    capacity: number;
    queued: number;
    generated: number;
    tps: number;
    last: number;
  } | null;
  tokens_per_sec: number | null;
  ms_per_step: number | null;
  kv_cache_mb: number | null;
  requests_per_min: number | null;
}

export interface LogLine {
  stream: "stdout" | "stderr";
  line: string;
  ts_unix_ms: number;
}

export interface DownloadProgress {
  repo_id: string;
  file: string;
  downloaded_bytes: number;
  total_bytes: number | null;
  done: boolean;
}

export type CheckStatus = "pass" | "warn" | "fail";
export type OverallHealth = "healthy" | "degraded" | "blocked" | "unknown";

export interface CheckResult {
  id: string;
  name: string;
  status: CheckStatus;
  message: string;
  detail: string | null;
  fix_hint: string | null;
  fix_command: string | null;
  fix_action: string | null;
}

export interface DoctorReport {
  overall: OverallHealth;
  checks: CheckResult[];
}

/** What a build makes from the weights: the expert pack (`experts.lpack`) or the 3-bit copy of
 *  the experts (`experts.3b64.top.lpack`). One build runs at a time. */
export type BuildKind = "pack" | "copy";

/** A derived file next to the weights: `incomplete` is an interrupted copy the server ignores. */
export type ExpertFileState = "absent" | "incomplete" | "complete";

/** Why a build button is refused. */
export type BuildBlock =
  | "not_installed"
  | "building"
  | "already_built"
  | "server_running"
  | "not_enough_disk";

/** What this Mac measured, as the card uses it (`flash_next_status`). Times are unix seconds. */
export interface HardwareView {
  /** GPU memory read bandwidth, GB/s. */
  memory_gbps: number | null;
  memory_measured_at: number | null;
  /** The SSD's random-read speed, GB/s: null when never measured, or when it was measured on
   *  another model folder (`ssd_stale`). */
  ssd_random_gbps: number | null;
  ssd_sequential_gbps: number | null;
  ssd_measured_at: number | null;
  ssd_stale: boolean;
}

/** What the Flash-Next settings show about the model on disk (`flash_next_status`). */
export interface FlashNextStatus {
  installed: boolean;
  dir: string | null;
  pack: ExpertFileState;
  pack_bytes: number;
  /** The 3-bit copy, by the same rule as the pack. */
  copy: ExpertFileState;
  copy_bytes: number;
  mtp_present: boolean;
  free_bytes: number | null;
  /** Free space the pack build needs. */
  need_bytes: number;
  /** Free space the copy build needs. */
  copy_need_bytes: number;
  server_running: boolean;
  /** A build of either kind is running; `building_kind` says which. */
  building: boolean;
  building_kind: BuildKind | null;
  /** Why the pack build is refused, and the copy's. */
  build_block: BuildBlock | null;
  copy_block: BuildBlock | null;
  hardware: HardwareView;
}

export type MeasureState = "running" | "done" | "failed" | "cancelled";
export type MeasureStage = "memory" | "ssd";

/** One report of the Measure action (`lumen://measure`; the last one is also the command's
 *  result). */
export interface MeasureProgress {
  state: MeasureState;
  /** What is being measured now (while running). */
  stage: MeasureStage | null;
  memory_gbps: number | null;
  ssd_random_gbps: number | null;
  /** The SSD part did not run: the model is not installed. */
  ssd_skipped: boolean;
  memory_error: string | null;
  ssd_error: string | null;
}

export type PackBuildState = "running" | "done" | "failed" | "cancelled";

/** One report of a build (`lumen://pack`), the pack's or the copy's. `layers` is 0 until the
 *  server says. */
export interface PackProgress {
  kind: BuildKind;
  state: PackBuildState;
  layer: number;
  layers: number;
  error: string | null;
}

export interface UpdateInfo {
  available: boolean;
  current_version: string;
  latest_version: string | null;
  release_notes: string | null;
  published_at: string | null;
}

export interface UpdateProgress {
  downloaded_bytes: number;
  total_bytes: number | null;
  done: boolean;
}

// ── Commands ─────────────────────────────────────────────────────────

export const api = {
  getConfig: () => invoke<PersistentConfig>("get_config"),
  previewMemoryPlan: (memoryGb: number, gpuCapPercent?: number) =>
    invoke<MemoryPlan | null>("preview_memory_plan", { memoryGb, gpuCapPercent }),
  updateServerConfig: (server: ServerConfig) =>
    invoke<PersistentConfig>("update_server_config", { server }),
  updateQuantConfig: (quant: QuantConfig) =>
    invoke<PersistentConfig>("update_quant_config", { quant }),
  updateContextConfig: (context: ContextConfig) =>
    invoke<PersistentConfig>("update_context_config", { context }),
  updateAdvancedConfig: (advanced: AdvancedConfig) =>
    invoke<PersistentConfig>("update_advanced_config", { advanced }),
  updateFlashNextConfig: (flashNext: FlashNextSettings) =>
    invoke<PersistentConfig>("update_flash_next_config", { flashNext }),
  updateEnvOverrides: (env_overrides: Record<string, string>) =>
    invoke<PersistentConfig>("update_env_overrides", { envOverrides: env_overrides }),
  typedEnvKeys: () => invoke<string[]>("typed_env_keys"),

  listModels: () => invoke<ModelEntry[]>("list_models"),
  getCatalog: () => invoke<Catalog>("get_catalog"),
  refreshCatalog: () => invoke<Catalog>("refresh_catalog"),
  setActiveModel: (model_id: string) =>
    invoke<PersistentConfig>("set_active_model", { modelId: model_id }),
  deleteModel: (model_id: string) => invoke<void>("delete_model", { modelId: model_id }),
  /** Query HF Hub for the current commit SHA of each provided repo id and
   * compare against the locally-recorded SHA. Side-effect: backend updates
   * its outdated-set so `startServer` will refuse to launch a stale model. */
  checkModelUpdates: (repo_ids: string[]) =>
    invoke<UpdateStatus[]>("check_model_updates", { repoIds: repo_ids }),
  /** Ask the Hub whether this machine's login may download a catalog model. */
  checkModelAccess: (repo_id: string) =>
    invoke<HubAccess>("check_model_access", { repoId: repo_id }),
  downloadModel: (repo_id: string, files: string[] | null = null) =>
    invoke<void>("download_model", { repoId: repo_id, files }),

  /** Proxy a text-to-image request through the Rust backend to the running
   *  server's `POST /v1/images/generations`. Returns a base-64 PNG. */
  generateImage: (args: {
    prompt: string;
    size: string;
    steps: number;
    seed: number;
    guidance: number;
  }) => invoke<GeneratedImage>("generate_image", args),

  getLaunchAtLogin: () => invoke<boolean>("get_launch_at_login"),
  setLaunchAtLogin: (enabled: boolean) =>
    invoke<boolean>("set_launch_at_login", { enabled }),

  startServer: () => invoke<ServerStatus>("start_server"),
  stopServer: () => invoke<ServerStatus>("stop_server"),
  serverStatus: () => invoke<ServerStatus>("server_status"),
  serverMetrics: () => invoke<ServerMetrics>("server_metrics"),

  openConfigDir: () => invoke<string>("open_config_dir"),

  getSystemInfo: () => invoke<SystemInfo>("get_system_info"),
  getMemoryUsage: () => invoke<MemoryUsage | null>("get_memory_usage"),
  resetMemoryCaps: () => invoke<PersistentConfig>("reset_memory_caps"),

  doctorRun: () => invoke<DoctorReport>("doctor_run"),
  doctorFix: (action: string) => invoke<string>("doctor_fix", { action }),
  /** Flash-Next's SSD read test (~1 GB, a few seconds). `null` = cancelled. */
  doctorProbeSsd: () => invoke<CheckResult | null>("doctor_probe_ssd"),
  doctorProbeCancel: () => invoke<void>("doctor_probe_cancel"),
  measureHardware: () => invoke<MeasureProgress>("measure_hardware"),
  cancelMeasure: () => invoke<void>("cancel_measure"),

  flashNextStatus: () => invoke<FlashNextStatus>("flash_next_status"),
  /** Start `lumen-server --pack-experts` in the background; progress arrives as `lumen://pack`. */
  startPackBuild: () => invoke<void>("start_pack_build"),
  /** Start `lumen-server --build-expert-copy <dir> 3,64,top` the same way. */
  startCopyBuild: () => invoke<void>("start_copy_build"),
  /** Stop whichever build runs (only one does). */
  cancelPackBuild: () => invoke<boolean>("cancel_pack_build"),

  currentVersion: () => invoke<string>("current_version"),
  checkForUpdates: () => invoke<UpdateInfo>("check_for_updates"),
  installUpdate: () => invoke<void>("install_update"),
};

export function onUpdateProgress(cb: (p: UpdateProgress) => void): Promise<UnlistenFn> {
  return listen<UpdateProgress>("lumen://update-progress", (e) => cb(e.payload));
}

// ── Events ───────────────────────────────────────────────────────────

// Backend coalesces log lines and emits a batch (Vec<LogLine>) per event to
// avoid per-line IPC flooding the main loop under heavy logging.
export function onLog(cb: (lines: LogLine[]) => void): Promise<UnlistenFn> {
  return listen<LogLine[]>("lumen://log", (e) => cb(e.payload));
}

export function onStatus(cb: (s: ServerStatus) => void): Promise<UnlistenFn> {
  return listen<ServerStatus>("lumen://status", (e) => cb(e.payload));
}

export function onPack(cb: (p: PackProgress) => void): Promise<UnlistenFn> {
  return listen<PackProgress>("lumen://pack", (e) => cb(e.payload));
}

export function onDownload(cb: (p: DownloadProgress) => void): Promise<UnlistenFn> {
  return listen<DownloadProgress>("lumen://download", (e) => cb(e.payload));
}

export function onMeasure(cb: (p: MeasureProgress) => void): Promise<UnlistenFn> {
  return listen<MeasureProgress>("lumen://measure", (e) => cb(e.payload));
}
