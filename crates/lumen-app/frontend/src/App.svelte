<script lang="ts">
  import { onMount, onDestroy } from "svelte";
  import { SvelteMap } from "svelte/reactivity";
  import {
    api,
    onLog,
    onStatus,
    onDownload,
    onPack,
    onMeasure,
    type MeasureProgress,
    type PersistentConfig,
    type ModelEntry,
    type ServerStatus,
    type ServerMetrics,
    type LogLine,
    type DownloadProgress,
    type DoctorReport,
    type Catalog,
    type RecommendedModel,
    type HubAccess,
    type SystemInfo,
    type FlashNextSettings,
    type FlashNextStatus,
    type BuildKind,
    type PackProgress,
    type MemoryUsage,
    type MemoryPlan,
    type CorsMode,
    type ExpertMemory,
  } from "./lib/api";
  import { open as openExternal } from "@tauri-apps/plugin-shell";
  import EnvOverrides from "./lib/EnvOverrides.svelte";
  import FlashNextCard from "./lib/FlashNextCard.svelte";
  import ChoiceChips from "./lib/ChoiceChips.svelte";
  import type { Chip } from "./lib/chips";
  import MemoryCalculator from "./lib/MemoryCalculator.svelte";
  import {
    FLASH_NEXT_DEFAULTS,
    flashNextBuildOf,
    flashNextEnv,
    flashNextFits,
    flashNextLaunchBuild,
    flashNextMaxContext,
    flashNextSettingsEnabled,
    flashNextUsableBytes,
    gpuCapBytes,
    gpuCapPercent,
    isFlashNextModelId,
    type ModelFamily,
  } from "./lib/memory-estimate";
  import DoctorPanel from "./lib/DoctorPanel.svelte";
  import UpdatePanel from "./lib/UpdatePanel.svelte";
  import ApiTabs from "./lib/ApiTabs.svelte";
  import ImagePanel from "./lib/ImagePanel.svelte";
  import { bytes, duration, fill } from "./lib/format";
  import { i18n, t, LOCALE_LABELS, type Locale } from "./lib/i18n.svelte";

  // Tooltip action: portals tooltip into <body> on hover so it escapes any
  // ancestor overflow / stacking-context clipping (cards near the window edge
  // were truncating absolute-positioned tooltips). Reads `data-tooltip` from
  // the bound element, clamps position into the viewport with an 8 px margin,
  // and flips below the trigger if there's no room above.
  function tooltip(node: HTMLElement) {
    let tip: HTMLElement | null = null;

    function show() {
      const text = node.getAttribute("data-tooltip");
      if (!text) return;
      tip = document.createElement("div");
      tip.className = "tooltip-portal";
      tip.textContent = text;
      document.body.appendChild(tip);

      const margin = 8;
      const rect = node.getBoundingClientRect();
      const tipRect = tip.getBoundingClientRect();

      let top = rect.top - tipRect.height - 8;
      if (top < margin) top = rect.bottom + 8;

      let left = rect.left + rect.width / 2 - tipRect.width / 2;
      const maxLeft = window.innerWidth - tipRect.width - margin;
      left = Math.max(margin, Math.min(maxLeft, left));

      tip.style.top = `${top}px`;
      tip.style.left = `${left}px`;
    }

    function hide() {
      tip?.remove();
      tip = null;
    }

    node.addEventListener("mouseenter", show);
    node.addEventListener("mouseleave", hide);
    node.addEventListener("blur", hide);

    return {
      destroy() {
        hide();
        node.removeEventListener("mouseenter", show);
        node.removeEventListener("mouseleave", hide);
        node.removeEventListener("blur", hide);
      },
    };
  }

  // ── Reactive state ────────────────────────────────────────────────
  let config = $state<PersistentConfig | null>(null);
  let models = $state<ModelEntry[]>([]);
  let status = $state<ServerStatus>({
    state: "stopped",
    pid: null,
    port: 8080,
    host: "127.0.0.1",
    model_id: null,
    uptime_secs: null,
    last_error: null,
  });
  const emptyMetrics: ServerMetrics = {
    live: null,
    tokens_per_sec: null,
    ms_per_step: null,
    kv_cache_mb: null,
    requests_per_min: null,
  };
  let latestMetrics = $state<ServerMetrics>(emptyMetrics);
  const metrics = $derived(status.state === "running" ? latestMetrics : emptyMetrics);
  const live = $derived(metrics.live);
  const throughput = $derived(live ? (live.active ? live.tps.toFixed(1) : "0") : "—");
  const average = $derived(live?.active && live.tps > 0 ? (live.tps / live.active).toFixed(1) : null);
  const lastRate = $derived(live && live.last > 0 ? live.last.toFixed(1) : null);
  const speedHint = $derived.by(() => {
    if (!live) return metrics.tokens_per_sec == null ? "" : t("metrics.legacy");
    if (live.active) return average ? fill(t("metrics.each"), { rate: average }) : t("metrics.preparing");
    if (live.queued) return fill(t("metrics.waiting"), { count: live.queued.toLocaleString() });
    return lastRate ? fill(t("metrics.previous"), { rate: lastRate }) : "";
  });

  function showMetrics() {
    showTab("tuning");
    requestAnimationFrame(() => {
      const panel = document.getElementById("generation-metrics");
      panel?.focus({ preventScroll: true });
      panel?.scrollIntoView({ block: "center" });
    });
  }

  function formatKv(mib: number | null): string {
    if (mib == null) return "—";
    if (mib === 0) return "0 MiB";
    if (mib < 0.01) return "<0.01 MiB";
    return `${mib.toFixed(mib < 1 ? 2 : 1)} MiB`;
  }
  let logs = $state<LogLine[]>([]);
  let logsOpen = $state(false);
  // Container ref + sticky-bottom state for the log viewer.
  // Auto-scrolls to the latest line unless the user has scrolled up to
  // read older entries (then we leave the scroll alone until they reach
  // the bottom again). Threshold = 30 px below the bottom counts as "at
  // the bottom".
  let logsContainer = $state<HTMLDivElement | undefined>(undefined);
  let logsStickToBottom = $state(true);
  const LOG_STICK_THRESHOLD_PX = 30;
  const LOG_MAX_LINES = 2000;
  let envOpen = $state(false);
  let doctorOpen = $state(false);
  let doctorReport = $state<DoctorReport | null>(null);
  let updateOpen = $state(false);

  const tabs = {
    main: "m12 3 10 5-10 5L2 8z M2 12l10 5 10-5 M2 16l10 5 10-5",
    tuning: "M3 7h4m4 0h10M3 17h10m4 0h4 M7 5h4v4H7z M13 15h4v4h-4z",
    api: "m8 7-5 5 5 5m8-10 5 5-5 5M14 4l-4 16",
    debug: "M4 5h16v14H4z M7 9l3 3-3 3m6 0h4",
    language: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M3 12h18 M12 3q-8 9 0 18 8-9 0-18",
  };
  type TopTab = "dashboard" | keyof typeof tabs;
  let activeTab = $state<TopTab>("dashboard");
  const simple = $derived(activeTab === "dashboard");

  function showTab(tab: TopTab) {
    if (!savingPlan) {
      draftBudget = null;
      draftGpu = null;
    }
    if (tab === "dashboard") {
      logsOpen = false;
      envOpen = false;
      updateOpen = false;
    }
    activeTab = tab;
    window.scrollTo(0, 0);
  }

  function showDoctor(open: boolean) {
    doctorOpen = open;
    if (open) {
      logsOpen = false;
      envOpen = false;
      updateOpen = false;
    }
  }

  // Memory calculator card (Tuning tab) — collapsed by default.
  let calcOpen = $state(false);
  // SvelteMap (not plain Map) so `.set()`/`.delete()` mutations trigger UI
  // updates without manual reassignment — fixes the case where completed
  // download lines wouldn't disappear after the 3s auto-dismiss timer.
  let downloads = new SvelteMap<string, DownloadProgress>();

  // Per-repo cumulative bytes for COMPLETED shards. The live `downloads` map
  // auto-clears finished shards after 3s (to declutter the per-file list), but
  // the per-MODEL aggregate (`downloadByRepo`) derives from that map — so
  // without this persistent tally the model-level total/percent would reset to
  // just the in-flight shard each time a shard finished (looked per-file, not
  // cumulative). `files` guards against double-counting on retry/duplicate
  // `done` events; the whole repo entry is reset when a re-download begins.
  let completedByRepo = new SvelteMap<
    string,
    { downloaded: number; total: number; files: Set<string> }
  >();
  let statusMessage = $state<string | null>(null);
  // Optional inline action attached to the current statusMessage. Used by
  // `savedToast()` to surface a "Restart now" button on the same toast when
  // a config save would otherwise require manual Stop → Start. `null` =
  // plain informational toast (legacy behavior).
  let statusAction = $state<{ label: string; onClick: () => Promise<void> } | null>(null);
  let typedEnvKeys = $state<Set<string>>(new Set());
  let catalog = $state<Catalog>({ families: [], recommended: [], embeddings: [] });
  let systemInfo = $state<SystemInfo | null>(null);
  // Whether the OS opens the app at login (a login item, read from the OS, not config.toml).
  let launchAtLogin = $state(false);
  // The Flash-Next model on disk (pack, 3-bit copy, draft head, free space) and the latest report
  // of each kind of build (one runs at a time, but each keeps how its last run ended).
  let flashStatus = $state<FlashNextStatus | null>(null);
  let builds = $state<Record<BuildKind, PackProgress | null>>({ pack: null, copy: null });
  // The latest Measure (memory bandwidth + SSD read speed) report of this session.
  let measureReport = $state<MeasureProgress | null>(null);
  const MEASURE_STARTING: MeasureProgress = {
    state: "running",
    stage: "memory",
    memory_gbps: null,
    ssd_random_gbps: null,
    ssd_skipped: false,
    memory_error: null,
    ssd_error: null,
  };
  let memoryUsage = $state<MemoryUsage | null>(null);
  let selectedRecommend = $state<string>("");

  // A gated model (its repository asks for terms to be accepted) is checked with the Hub when it
  // is selected: no login, a login the Hub refuses, an account that has not accepted the terms, or
  // fine. `result` is null while the Hub is being asked.
  let access = $state<{ id: string; result: HubAccess | null } | null>(null);
  let accessSeq = 0;
  async function checkAccess(id: string) {
    const seq = ++accessSeq;
    access = { id, result: null };
    let result: HubAccess;
    try {
      result = await api.checkModelAccess(id);
    } catch {
      result = { state: "unreachable", account: null, token_source: null };
    }
    // A newer check (another model, or Check again) has replaced this one.
    if (seq === accessSeq) access = { id, result };
  }
  let selectedRow = $derived(catalog.recommended.find((x) => x.id === selectedRecommend));
  $effect(() => {
    const row = selectedRow;
    if (row?.gated) {
      void checkAccess(row.id);
    } else {
      accessSeq++;
      access = null;
    }
  });
  // The terms are accepted in a browser: come back to the window and the answer is asked again.
  $effect(() => {
    const recheck = () => {
      const row = selectedRow;
      if (row?.gated && access?.result && access.result.state !== "allowed") {
        void checkAccess(row.id);
      }
    };
    window.addEventListener("focus", recheck);
    return () => window.removeEventListener("focus", recheck);
  });
  // The download cannot work until the login is right; a Hub that did not answer does not block it.
  let accessBlocksDownload = $derived(
    selectedRow?.gated === true &&
      (access?.result === null ||
        access?.result?.state === "no_token" ||
        access?.result?.state === "invalid_token" ||
        access?.result?.state === "terms_not_accepted"),
  );
  function openHub(path: string) {
    openExternal(`https://huggingface.co${path}`).catch((e) => {
      statusMessage = String(e);
    });
  }

  // Set of repo ids whose local SHA differs from HF Hub `main` — driven by
  // `api.checkModelUpdates(...)` after every model-list refresh. Drives the
  // "Update available" badge + Start-button gating.  Cleared/repopulated on
  // every refresh; never persisted to disk (backend owns the cache).
  let outdatedModels = $state<Set<string>>(new Set());

  let visibleModels = $derived(models.filter((m) => m.supported));

  // Aggregate the per-FILE download events into per-MODEL progress (the
  // `downloads` map is keyed `repo_id/file`, so a 4-shard model has 4 lines).
  // `total` sums only the shards seen so far — it self-corrects upward as the
  // backend probes each file, so the bar starts conservative and fills in.
  let downloadByRepo = $derived.by(() => {
    const agg = new Map<
      string,
      { downloaded: number; total: number; active: boolean }
    >();
    // Seed with the persistent completed-shard tallies so finished shards keep
    // counting toward the model total even after they leave the live map.
    for (const [repo, c] of completedByRepo) {
      agg.set(repo, { downloaded: c.downloaded, total: c.total, active: false });
    }
    // Add the live (in-flight or not-yet-cleared) shards, skipping any already
    // folded into the completed tally so a still-visible `done` shard isn't
    // counted twice.
    for (const p of downloads.values()) {
      if (p.done && completedByRepo.get(p.repo_id)?.files.has(p.file)) continue;
      const a = agg.get(p.repo_id) ?? { downloaded: 0, total: 0, active: false };
      a.downloaded += p.downloaded_bytes;
      a.total += p.total_bytes ?? 0;
      if (!p.done) a.active = true;
      agg.set(p.repo_id, a);
    }
    return agg;
  });

  let activeOutdated = $derived(
    config?.active_model != null && outdatedModels.has(config.active_model)
  );

  // No model in either slot → nothing to serve. Blocks the Start button (the
  // server would otherwise reject the launch). Both slots are independent, so
  // this is only true when chat AND image are both unselected.
  let noModelSelected = $derived(
    config?.active_model == null && config?.active_image_model == null
  );

  // True when the configured active model exists on disk but its
  // download is incomplete (truncated shard, missing index, stray
  // .part file). Block the Start button so the server doesn't crash
  // mid-load with a missing-weight error — the user must Re-download
  // from the MODELS card first.
  let activeBroken = $derived.by(() => {
    if (!config?.active_model) return false;
    const m = models.find((x) => x.id === config!.active_model);
    return m != null && !m.ready;
  });

  /// Refresh the outdated-set against HF Hub. Best-effort: any network failure
  /// just leaves the previous state in place (we never auto-flag-as-outdated
  /// on a transient offline check, otherwise users would be blocked from
  /// starting the server on flaky wifi). Called from `onMount`, after every
  /// `setActive`, and after each download completes.
  async function refreshOutdated() {
    if (models.length === 0) {
      outdatedModels = new Set();
      return;
    }
    try {
      const statuses = await api.checkModelUpdates(models.map((m) => m.id));
      const next = new Set<string>();
      for (const s of statuses) {
        if (s.needs_update) next.add(s.repo_id);
      }
      outdatedModels = next;
    } catch (e) {
      console.warn("check_model_updates failed:", e);
    }
  }

  // Family of the model that is selected or being served, when it is one with settings of its own.
  // `null` = none.
  let activeFamily = $derived(
    isFlashNextModelId(config?.active_model) ||
      ((status.state === "running" || status.state === "starting") &&
        isFlashNextModelId(status.model_id))
      ? "qwen4-exp"
      : null,
  );

  // The Flash-Next card works only while the Flash-Next model is the selected one (the model
  // picker's choice, so it can be set up before the server starts). Its stored values are
  // kept either way.
  let flashNextEnabled = $derived(flashNextSettingsEnabled(config?.active_model));

  // The Flash-Next the card plans for, which names its build: the selected model when it is one
  // (as the launch would run it), else the one being served, else the installed one the status
  // describes. `null` when there is none: the card then plans the uniform build, the rule for a
  // name that does not say "mixed".
  let flashNextModelId = $derived.by(() => {
    if (isFlashNextModelId(config?.active_model)) return config!.active_model;
    const serving = status.state === "running" || status.state === "starting";
    if (serving && isFlashNextModelId(status.model_id)) return status.model_id;
    return flashStatus?.dir ?? null;
  });

  // Selected chat model and its on-disk size.
  let activeModel = $derived.by(() => {
    if (!config?.active_model) return null;
    return models.find((m) => m.id === config!.active_model) ?? null;
  });

  // Text-to-image catalog entries. `image_models` is `#[serde(default)]` on the
  // Rust side so it may be absent against an older server binary — default [].
  let imageModels = $derived(catalog.image_models ?? []);

  // The active model id, if it is a diffusion image model. Drives both the
  // image-models card's ✓ state and the generation panel's visibility.
  let activeImageModelId = $derived.by(() => {
    const id = config?.active_image_model;
    if (!id) return null;
    return imageModels.some((m) => m.id === id) ? id : null;
  });

  // Show the generation panel only when an image model is active AND the
  // server is up (image mode serves POST /v1/images/generations).
  let imagePanelVisible = $derived(
    activeImageModelId != null && status.state === "running",
  );

  // Memory the model can realistically claim, reclaim-aware. macOS evicts /
  // swap-compresses inactive + compressor + other apps' active pages when a big
  // MLX allocation arrives, so the only genuinely-unavailable memory is WIRED
  // (kernel-locked). Budget ≈ total − wired(of OTHER processes) − headroom.
  // When the server is up the model is itself wired, so subtract its resident
  // footprint from `wired` to isolate the OS/other-app wired floor. Capped at
  // 92% of RAM. This is why the live "free" (total − used) badly undercounts:
  // it treats reclaimable compressed/cache as used.
  let availableGb = $derived.by(() => {
    if (!memoryUsage) return undefined;
    const GB = 1024 ** 3;
    const totalGb = memoryUsage.total_bytes / GB;
    // Backend that predates `wired_bytes` → fall back to the 85%-of-RAM
    // convention the SERVER card already uses for the recommended cap.
    if (!memoryUsage.wired_bytes)
      return Math.max(4, Math.round(totalGb * 0.85));
    const wiredGb = memoryUsage.wired_bytes / GB;
    const running =
      status.state === "running" || status.state === "starting";
    const modelResidentGb =
      running && activeModel ? (activeModel.size_bytes / GB) * 1.13 : 0;
    // Wired held by everything EXCEPT our model (floor ~3 GB for the OS).
    const otherWiredGb = Math.max(3, wiredGb - modelResidentGb);
    const avail = totalGb - otherWiredGb - 2;
    return Math.max(4, Math.min(Math.round(avail), Math.round(totalGb * 0.92)));
  });

  // Bit-width detected from the active model id. The base model determines its
  // own quantization — TurboQuant's `bits` knob is a KV-cache concept but in
  // practice it shadows the model's native quant for display purposes.
  let modelBitsLabel = $derived.by(() => {
    const id = config?.active_model?.toLowerCase() ?? "";
    if (!id) return null;
    if (id.includes("mxfp4")) return "4 (MXFP4)";
    const m = id.match(/(\d)\s*-?\s*bit/);
    if (m) return m[1];
    return "16 (fp16)";
  });

  // KV compression ratio under the current simple-Q4 config. bf16=16 bits,
  // quantized = `bits` bits/scalar (group_size=64 has negligible overhead
  // for this ratio estimate). Off → 1.0 (no compression).
  let kvCompressRatio = $derived.by(() => {
    if (!config || config.quant.kv_mode === "off") return 1.0;
    const bits = config.quant.bits;
    return bits > 0 ? 16 / bits : 1.0;
  });

  let kvQuantStateLabel = $derived.by(() => {
    if (!config) return "—";
    const mode = config.quant.kv_mode;
    if (mode === "off") return "OFF (bf16 KV)";
    const stage = `${config.quant.bits}-bit`;
    const suffix = mode === "auto"
      ? ` (auto ≥${config.quant.kv_auto_threshold_tokens}t)`
      : "";
    return `${stage}${suffix}`;
  });

  // The memory cap (GiB) a launch hands the server (`LUMEN_MEMORY_LIMIT_GB`): an override
  // wins, then the SERVER card's value, then the server's own 32. `null` when the caps are off.
  let flashNextMemoryLimitGb = $derived.by(() => {
    if (!config) return null;
    const raw = config.env_overrides.LUMEN_MEMORY_LIMIT_GB?.trim();
    if (raw != null) {
      // A malformed override still shadows the configured allowance.
      const value = /^\+?[0-9]+$/.test(raw) ? BigInt(raw) : 0n;
      if (value > 0n && value <= 0xffff_ffff_ffff_ffffn) return Number(value);
      return gpuBypassed ? null : 32;
    }
    return gpuBypassed ? null : (config.server.memory_limit_gb ?? 32);
  });

  // Only Flash-Next uses the dedicated streaming-expert planner.
  let realisticMaxCtxK = $derived.by(() => {
    if (!systemInfo || !activeModel) return null;
    if (isFlashNextModelId(activeModel.id)) {
      // The 97 or 106 GB on disk is not what has to fit — the experts stream from the SSD. The
      // longest prompt this Mac can hold is what the smallest expert pool of the build the launch
      // runs leaves (f32 KV, no quant).
      const launchEnv = flashNextEnv(
        config?.flash_next ?? FLASH_NEXT_DEFAULTS,
        config?.env_overrides ?? {},
        flashStatus,
      );
      const chunk = Number(launchEnv.LUMEN_QWEN35_PREFILL_CHUNK) || null;
      const usable = flashNextUsableBytes(systemInfo.ram_gb, flashNextMemoryLimitGb, capBytes);
      const build = flashNextLaunchBuild(activeModel.id, launchEnv);
      return Math.round(flashNextMaxContext(build, usable, chunk) / 1024);
    }
    return null;
  });
  let recommendedWiredLabel = $derived.by(() => {
    if (!activeModel) return null;
    return `${(activeModel.size_bytes / 1024 ** 3).toFixed(3)} GB (exact)`;
  });
  // Whether this Mac can run a catalog entry. Flash-Next's 97 or 106 GB is mostly streamed from
  // the SSD, so it is the trunk of its build + smallest pool + one prefill chunk that must fit the
  // GPU's share of RAM, not the file size (the catalog's `min_ram_gb` stays the other families'
  // rule). An entry listed here is not downloaded yet, so its first launch serves no 3-bit copy.
  function recFits(r: RecommendedModel): boolean {
    if (!systemInfo) return true;
    return r.family === "qwen4-exp"
      ? flashNextFits(flashNextBuildOf(r.id), systemInfo.ram_gb, flashNextMemoryLimitGb, capBytes)
      : r.min_ram_gb <= systemInfo.ram_gb;
  }

  let availableRecommended = $derived.by(() => {
    // A copy the app cannot launch is not listed above, so its row stays here.
    const have = new Set(visibleModels.map((m) => m.id));
    // Sort: fits-in-RAM first (ascending min_ram_gb), then over-budget last.
    return catalog.recommended
      .filter((r) => !have.has(r.id))
      .slice()
      .sort((a, b) => {
        const aOk = recFits(a) ? 0 : 1;
        const bOk = recFits(b) ? 0 : 1;
        if (aOk !== bOk) return aOk - bOk;
        return a.min_ram_gb - b.min_ram_gb;
      });
  });

  let doctorCounts = $derived.by(() => {
    if (!doctorReport) return { pass: 0, warn: 0, fail: 0 };
    let pass = 0, warn = 0, fail = 0;
    for (const c of doctorReport.checks) {
      if (c.status === "pass") pass++;
      else if (c.status === "warn") warn++;
      else fail++;
    }
    return { pass, warn, fail };
  });

  // ── Lifecycle ────────────────────────────────────────────────────
  let unlistenLog: (() => void) | undefined;
  let unlistenStatus: (() => void) | undefined;
  let unlistenDownload: (() => void) | undefined;
  let unlistenPack: (() => void) | undefined;
  let unlistenMeasure: (() => void) | undefined;
  let pollHandle: ReturnType<typeof setInterval> | undefined;
  let memoryPollHandle: ReturnType<typeof setInterval> | undefined;
  let polling = false;
  let statusRevision = 0;

  function applyStatus(next: ServerStatus) {
    statusRevision++;
    if (next.state !== "running" || next.pid !== status.pid) latestMetrics = emptyMetrics;
    status = next;
  }

  async function readStatus(request: () => Promise<ServerStatus>) {
    const revision = ++statusRevision;
    const next = await request();
    // A lifecycle event or a newer command supersedes an in-flight poll.
    if (revision === statusRevision) applyStatus(next);
  }

  async function pollServer() {
    if (polling || serverBusy) return;
    polling = true;
    try {
      await readStatus(api.serverStatus);
      const revision = statusRevision;
      if (!serverBusy && status.state === "running") {
        const sample = await api.serverMetrics();
        if (statusRevision === revision) latestMetrics = sample;
      }
    } catch (e) {
      latestMetrics = emptyMetrics;
      console.error("Server status refresh failed", e);
    } finally {
      polling = false;
    }
  }

  onMount(async () => {
    config = await api.getConfig();
    models = await api.listModels();
    // Background revision check — fire-and-forget so app boot isn't blocked
    // on HF Hub round-trip. Result drives the "Update available" UI state.
    refreshOutdated();
    unlistenStatus = await onStatus(applyStatus);
    await pollServer();
    typedEnvKeys = new Set(await api.typedEnvKeys());
    try {
      catalog = await api.getCatalog();
    } catch (e) {
      console.error("get_catalog failed:", e);
    }
    try {
      systemInfo = await api.getSystemInfo();
    } catch (e) {
      console.error("get_system_info failed:", e);
    }
    try {
      launchAtLogin = await api.getLaunchAtLogin();
    } catch (e) {
      console.error("get_launch_at_login failed:", e);
    }
    // Refresh the Doctor badge without interrupting the dashboard.
    try {
      doctorReport = await api.doctorRun();
    } catch (e) {
      console.error("doctor run failed:", e);
    }

    unlistenLog = await onLog((lines) => {
      // One reactive update per batch (not per line): trim once after appending.
      logs = [...logs, ...lines].slice(-LOG_MAX_LINES);
      // Watch for the server's prompt-too-large guard line and surface the
      // explainer modal. Format (engine.rs guard_prompt_fits):
      //   [mlx-guard] PROMPT_REJECTED prompt_tokens=N effective_cap=M max_ctx=K|none prompt_cap=C
      for (const l of lines) {
        const m = l.line.match(
          /\[mlx-guard\] PROMPT_REJECTED prompt_tokens=(\d+) effective_cap=(\d+) max_ctx=(\d+|none)/,
        );
        if (m) {
          oomError = {
            promptTokens: Number(m[1]),
            effectiveCap: Number(m[2]),
            maxCtx: m[3] === "none" ? null : Number(m[3]),
          };
        }
      }
    });
    unlistenDownload = await onDownload((p) => {
      const key = `${p.repo_id}/${p.file}`;
      // A previously-completed shard downloading again means a new session for
      // this repo (re-download / update) — drop the stale cumulative tally so
      // the model percent restarts from zero instead of inheriting old bytes.
      if (!p.done && completedByRepo.get(p.repo_id)?.files.has(p.file)) {
        completedByRepo.delete(p.repo_id);
      }
      downloads.set(key, p);
      if (p.done) {
        // Fold this finished shard into the persistent per-repo tally BEFORE
        // the live entry is auto-cleared below, so the model total stays
        // cumulative. Guard against double-counting duplicate `done` events.
        const c = completedByRepo.get(p.repo_id) ?? {
          downloaded: 0,
          total: 0,
          files: new Set<string>(),
        };
        if (!c.files.has(p.file)) {
          c.downloaded += p.downloaded_bytes;
          c.total += p.total_bytes ?? 0;
          c.files.add(p.file);
          completedByRepo.set(p.repo_id, c);
        }
        api.listModels().then((m) => {
          models = m;
          refreshOutdated();
        });
        // Auto-clear completed lines after 3s so the progress panel
        // doesn't crowd up during back-to-back downloads. Re-check `done`
        // first so an in-flight resume on the same key (rare but possible
        // with retry logic) doesn't drop a now-active entry.
        setTimeout(() => {
          if (downloads.get(key)?.done) {
            downloads.delete(key);
          }
        }, 3000);
      } else if (p.downloaded_bytes === 0) {
        // The backend emits a `0 bytes / done:false` placeholder right before
        // each HTTP GET, then `continue`s silently on 404 (common for the
        // optional metadata files in the default probe list: tokenizer.model,
        // special_tokens_map.json, added_tokens.json, preprocessor_config.json
        // — most modern repos ship a subset). Those entries never get a
        // follow-up event and would sit in the UI forever. Auto-remove after
        // 10s IFF still at 0 bytes and not done — any real file is throttled
        // to emit chunks every 512 KB, so a true active download will bump
        // downloaded_bytes well before the timeout fires.
        setTimeout(() => {
          const curr = downloads.get(key);
          if (curr && !curr.done && curr.downloaded_bytes === 0) {
            downloads.delete(key);
          }
        }, 10000);
      }
    });

    // A build (the pack's or the copy's) reports per layer. Its end changes what is on disk, so
    // the status and the Doctor's rows are read again. A build the status does not know of yet is
    // shown running at once, and the status read again for what it now refuses.
    unlistenPack = await onPack((p) => {
      builds = { ...builds, [p.kind]: p };
      if (p.state !== "running") {
        refreshFlashStatus();
        api.doctorRun().then((r) => (doctorReport = r)).catch(() => {});
      } else if (flashStatus && flashStatus.building_kind !== p.kind) {
        flashStatus = { ...flashStatus, building: true, building_kind: p.kind };
        refreshFlashStatus();
      }
    });

    // The Measure action reports as it goes; its end changes what the speed estimate rests on,
    // so the status (which carries the stored numbers) is read again.
    unlistenMeasure = await onMeasure((p) => {
      measureReport = p;
      if (p.state !== "running") refreshFlashStatus();
    });
    refreshFlashStatus();

    try {
      memoryUsage = await api.getMemoryUsage();
    } catch (e) {
      console.error("get_memory_usage failed:", e);
    }

    pollHandle = setInterval(pollServer, 500);
    memoryPollHandle = setInterval(async () => {
      try {
        memoryUsage = await api.getMemoryUsage();
      } catch {}
    }, 2000);
  });

  onDestroy(() => {
    unlistenLog?.();
    unlistenStatus?.();
    unlistenDownload?.();
    unlistenPack?.();
    unlistenMeasure?.();
    if (pollHandle) clearInterval(pollHandle);
    if (memoryPollHandle) clearInterval(memoryPollHandle);
  });

  // Track scroll position so auto-scroll only fires when the user is
  // already at (or near) the bottom. Detached from the DOM until the
  // logs panel is opened — `logsContainer` is `undefined` while
  // `logsOpen=false`.
  function onLogsScroll() {
    if (!logsContainer) return;
    const el = logsContainer;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    logsStickToBottom = distanceFromBottom < LOG_STICK_THRESHOLD_PX;
  }

  // Auto-scroll to bottom when new logs arrive, but only if the user
  // hasn't scrolled up. `requestAnimationFrame` defers until after the
  // DOM has been updated with the new line. Also fires when the panel
  // re-opens so the user lands at the latest entry rather than wherever
  // the scrollTop was last frame.
  $effect(() => {
    // Reactive deps: re-run whenever a log is appended OR the panel
    // opens.
    logs.length;
    logsOpen;
    if (!logsOpen || !logsStickToBottom || !logsContainer) return;
    const el = logsContainer;
    requestAnimationFrame(() => {
      el.scrollTop = el.scrollHeight;
    });
  });

  // ── Mutators ─────────────────────────────────────────────────────
  const running = $derived(status.state === "running");
  const canStop = $derived(running || status.state === "starting");
  const gib = 1024 ** 3;
  const savedBudget = $derived(config?.server.memory_limit_gb ?? systemInfo?.recommended.memory_limit_gb ?? 32);
  const maxBudget = $derived(Math.max(savedBudget, systemInfo?.ram_gb ?? 512));
  let draftBudget = $state<number | null>(null);
  const budget = $derived(draftBudget ?? savedBudget);
  let preview = $state<{ model: string; plan: MemoryPlan } | null>(null);
  const plan = $derived(preview && preview.model === config?.active_model ? preview.plan : null);
  let planPending = $state(false);
  let planError = $state("");
  let previewRetry = $state(0);
  let planSaveError = $state("");
  let savingPlan = $state(false);
  const dedicated = $derived(!!plan?.dedicated);
  const automatic = $derived(!dedicated && !!config?.context.auto_memory && (!!plan || planPending || !!planError));
  const flexibleReply = $derived(plan?.output_uses_remaining_context);
  const insufficient = $derived(automatic && plan?.context_tokens === 0);
  const supportsBatch = $derived(plan?.supports_batch ?? activeModel?.supports_batch ?? true);
  const overrides = $derived(config?.env_overrides ?? {});
  // Where the Qwen4 text model keeps its experts. `plan.resident_experts` is what the launch will
  // do; the choice can land on a pool when this Mac's GPU cannot hold every expert, or when the
  // draft head is on.
  const expertMemory = $derived(config?.context.expert_memory ?? "resident");
  const expertOverride = $derived(overrides.LUMEN_QWEN4_RESIDENT_EXPERTS);
  const expertChips = $derived<Chip[]>([
    { value: "resident", label: t("memory.experts.resident"), title: t("memory.experts.resident.hint") },
    { value: "pool", label: t("memory.experts.pool"), title: t("memory.experts.pool.hint") },
  ]);
  const expertHint = $derived(
    expertOverride != null
      ? t("memory.override")
      : expertMemory === "pool"
        ? t("memory.experts.pool.hint")
        : plan?.resident_experts
          ? t("memory.experts.resident.hint")
          : plan?.draft_head_bytes != null
            ? t("memory.experts.head")
            : t("memory.experts.cannot"),
  );
  const gpuBypassed = $derived(!!config?.active_image_model || !!config?.server.disable_wired_limit ||
    overrides.LUMEN_DISABLE_WIRED_LIMIT === "1");
  const gpuOverride = $derived(overrides.LUMEN_GPU_CAP_PERCENT);
  const savedGpu = $derived(gpuCapPercent(gpuOverride ?? (gpuBypassed ? undefined : config?.server.gpu_cap_percent)));
  let draftGpu = $state<number | null>(null);
  const gpuPercent = $derived(draftGpu ?? savedGpu);
  const drafting = $derived(draftBudget != null || draftGpu != null);
  const blockedByPlan = $derived(savingPlan || drafting || (config?.context.auto_memory &&
    (planPending || !!planError || insufficient)));
  const workingSet = $derived(systemInfo?.gpu_working_set_bytes);
  const maxGpuBytes = $derived(gpuCapBytes(systemInfo?.ram_gb ?? 16, workingSet, 100));
  const capBytes = $derived(gpuCapBytes(systemInfo?.ram_gb ?? 16, workingSet, gpuPercent));
  const allowanceGb = $derived(draftBudget ?? flashNextMemoryLimitGb ?? savedBudget);
  const effectiveBytes = $derived(Math.min(allowanceGb * gib, capBytes));

  const batchOverride = $derived(overrides.LUMEN_MLX_BATCH_DECODE ??
    (/^(1|on|yes|true)$/i.test(overrides.LUMEN_MLX_SERVER_MODE?.trim() ?? "") ? "1" : undefined));
  const widthOverride = $derived(overrides.LUMEN_MLX_BATCH_MAX ??
    (config?.advanced.mlx_batch_max == null ? overrides.PAGED_MAX_BATCH : undefined));
  const parallel = $derived(supportsBatch && (batchOverride != null
    ? /^(1|on|yes|true)$/i.test(batchOverride.trim()) : !!config?.advanced.batched_engine));

  // Keep the last complete estimate visible while dragging. Only the latest
  // input waits behind an in-flight IPC call, and saves refresh immediately.
  let previewBusy = false;
  let nextPreview: (() => void) | null = null;
  let draftSource: PersistentConfig | null = null;
  $effect(() => {
    void previewRetry;
    const source = config;
    const selected = source?.active_model;
    const amount = budget;
    const percent = gpuPercent;
    let stale = false;
    planError = "";
    if (!selected) {
      preview = null;
      draftBudget = null;
      planPending = false;
      return;
    }

    planPending = true;
    draftSource = drafting ? source : null;
    const run = async () => {
      previewBusy = true;
      try {
        const result = await api.previewMemoryPlan(amount, percent);
        // Requests run serially, so a slower slider sample can still advance
        // the display during a drag, but never across a save or model switch.
        if (stale && (!result || draftSource !== source || savingPlan)) return;
        preview = result ? { model: selected, plan: result } : null;
        if (!result) draftBudget = null;
      } catch (error) {
        if (!stale) planError = String(error);
      } finally {
        if (!stale) planPending = false;
        previewBusy = false;
        const next = nextPreview;
        nextPreview = null;
        next?.();
      }
    };
    const schedule = () => {
      if (previewBusy) nextPreview = run;
      else void run();
    };
    const frame = drafting ? requestAnimationFrame(schedule) : null;
    if (frame == null) schedule();
    return () => {
      stale = true;
      draftSource = null;
      if (frame != null) cancelAnimationFrame(frame);
      nextPreview = null;
    };
  });

  function previewBudget(input: HTMLInputElement) {
    if (input.validity.valid) {
      draftBudget = input.valueAsNumber === savedBudget ? null : input.valueAsNumber;
    }
  }

  async function savePlan(update: (current: PersistentConfig) => Promise<PersistentConfig>) {
    if (!config || savingPlan) return;
    const previous = config;
    savingPlan = true;
    planSaveError = "";
    try {
      const next = await update(previous);
      config = previous === config ? next : await api.getConfig();
      savedToast();
    } catch (error) {
      planSaveError = String(error);
    } finally {
      draftBudget = null;
      draftGpu = null;
      savingPlan = false;
    }
  }

  function previewGpu(input: HTMLInputElement) {
    if (input.validity.valid) {
      draftGpu = input.valueAsNumber === savedGpu ? null : input.valueAsNumber;
    }
  }

  function commitGpu(input: HTMLInputElement) {
    planSaveError = "";
    const percent = input.valueAsNumber;
    if (!input.checkValidity() || !Number.isInteger(percent)) {
      draftGpu = null;
      input.value = String(savedGpu);
      planSaveError = t("gpu.range");
      return;
    }
    if (percent === savedGpu) {
      draftGpu = null;
      return;
    }
    void savePlan(c => api.updateServerConfig({ ...c.server, gpu_cap_percent: percent }));
  }

  function commitBudget(input: HTMLInputElement) {
    planSaveError = "";
    if (!input.checkValidity() || !Number.isSafeInteger(input.valueAsNumber)) {
      draftBudget = null;
      input.value = String(savedBudget);
      planSaveError = t("memory.range");
      return;
    }
    const amount = input.valueAsNumber;
    if (amount === savedBudget) {
      draftBudget = null;
      return;
    }
    void savePlan(c => api.updateServerConfig({ ...c.server, memory_limit_gb: amount }));
  }

  function setParallel(input: HTMLInputElement) {
    const enabled = input.checked;
    input.checked = parallel;
    void savePlan(c => api.updateAdvancedConfig({ ...c.advanced, batched_engine: enabled }));
  }

  function setWidth(input: HTMLInputElement) {
    const width = input.value === "" ? null : input.valueAsNumber;
    if (!input.validity.valid || (width != null && (!Number.isInteger(width) || width < 1 || width > 32))) {
      planSaveError = t("memory.widthRange");
      input.value = String(config?.advanced.mlx_batch_max ?? "");
      return;
    }
    input.value = String(config?.advanced.mlx_batch_max ?? "");
    void savePlan(c => api.updateAdvancedConfig({ ...c.advanced, mlx_batch_max: width }));
  }

  const needsModel = $derived(noModelSelected || activeOutdated || activeBroken);
  const transitioning = $derived(status.state === "starting" || status.state === "stopping");
  const readyModels = $derived(visibleModels.filter((m) =>
    m.ready && !outdatedModels.has(m.id) && !downloadByRepo.get(m.id)?.active
  ));
  let switching = $state(false);
  let serverBusy = $state(false);

  function openModelPicker() {
    const select = document.getElementById("home-model");
    if (!(select instanceof HTMLSelectElement) || select.disabled) return;
    select.focus();
    try {
      select.showPicker?.();
    } catch {
      // Some webviews restrict native pickers. Keep keyboard focus on the select.
    }
  }

  async function chooseModel(select: HTMLSelectElement) {
    if (!config || !select.value || select.value === config.active_model) return;
    switching = true;
    try {
      await setActive(select.value);
    } catch (e) {
      select.value = config.active_model ?? "";
      statusMessage = String(e);
    } finally {
      switching = false;
    }
  }

  async function toggleServer() {
    if (serverBusy || status.state === "stopping" || (!canStop && (needsModel || switching || blockedByPlan))) return;
    serverBusy = true;
    statusMessage = null;
    try {
      await readStatus(canStop ? api.stopServer : api.startServer);
    } catch (e) {
      statusMessage = String(e);
    } finally {
      serverBusy = false;
    }
  }

  async function setActive(id: string) {
    if (!config) return;
    config = await api.setActiveModel(id);
  }

  // One-click "Stop → wait → Start" — used by the inline action button on
  // the savedToast when the server is running. Polls `serverStatus` until
  // it drains to `stopped` (or `errored`) before issuing `startServer` so
  // the new env vars from `spawn_server_command` are actually used. Without
  // the drain wait, `startServer` would race the still-tearing-down
  // supervisor and surface a stale state.
  async function restartServer() {
    if (blockedByPlan || serverBusy || status.state === "stopping") return;
    serverBusy = true;
    statusMessage = t("config.restarting");
    statusAction = null;
    try {
      if (canStop) {
        await readStatus(api.stopServer);
        let waited = 0;
        const POLL_MS = 200;
        const TIMEOUT_MS = 30_000;
        while (
          status.state !== "stopped" &&
          // `crashed`, not `errored` — there is no `errored` in
          // `LifecycleState`, so this arm was always true and a restart after
          // a crash spun the full 30 s timeout before starting again.
          status.state !== "crashed" &&
          waited < TIMEOUT_MS
        ) {
          await new Promise((r) => setTimeout(r, POLL_MS));
          await readStatus(api.serverStatus);
          waited += POLL_MS;
        }
      }
      await readStatus(api.startServer);
      statusMessage = t("config.restarted");
      setTimeout(() => (statusMessage = null), 2000);
    } catch (e) {
      statusMessage = String(e);
      setTimeout(() => (statusMessage = null), 4000);
    } finally {
      serverBusy = false;
    }
  }

  // Shared post-save toast. Two modes:
  //   * server running   → "Saved. Restart to apply" + inline [Restart now]
  //                        button (calls `restartServer`).
  //   * server stopped   → plain "Saved." (next start picks up the change
  //                        naturally — no restart needed).
  // Without this, users who change TurboQuant / KV-quant / ctx caps while
  // the server is running see the UI update but the running process keeps
  // the OLD env vars until manual Stop → Start. The QUANT / CONTEXT /
  // SERVER cards previously had no hint at all (only env_overrides did).
  function savedToast() {
    if (status.state === "running" || status.state === "starting") {
      statusMessage = t("config.savedRestartHint");
      statusAction = { label: t("config.restartNow"), onClick: restartServer };
      setTimeout(() => {
        if (statusMessage === t("config.savedRestartHint")) {
          statusMessage = null;
          statusAction = null;
        }
      }, 6000);
    } else {
      statusMessage = t("config.saved");
      statusAction = null;
      setTimeout(() => {
        if (statusMessage === t("config.saved")) {
          statusMessage = null;
        }
      }, 2000);
    }
  }

  async function saveServer() {
    if (!config) return;
    config = await api.updateServerConfig(config.server);
    savedToast();
  }

  // The two launch-behaviour toggles take effect at the next app launch, never on the running
  // server, so they skip `savedToast`'s "restart to apply" hint.
  function launchSavedToast() {
    statusMessage = t("config.saved");
    statusAction = null;
    setTimeout(() => {
      if (statusMessage === t("config.saved")) statusMessage = null;
    }, 2000);
  }

  let savingStartup = $state(false);

  async function saveAutoStartServer(input: HTMLInputElement) {
    if (!config) return;
    savingStartup = true;
    try {
      config = await api.updateServerConfig({ ...config.server, auto_start_server: input.checked });
      launchSavedToast();
    } catch (e) {
      input.checked = config.server.auto_start_server;
      statusMessage = String(e);
    } finally {
      savingStartup = false;
    }
  }

  async function toggleLaunchAtLogin(input: HTMLInputElement) {
    savingStartup = true;
    try {
      launchAtLogin = await api.setLaunchAtLogin(input.checked);
      launchSavedToast();
    } catch (e) {
      statusMessage = String(e);
      launchAtLogin = await api.getLaunchAtLogin().catch(() => launchAtLogin);
    } finally {
      input.checked = launchAtLogin;
      savingStartup = false;
    }
  }

  async function saveQuant() {
    if (!config) return;
    config = await api.updateQuantConfig(config.quant);
    savedToast();
  }

  async function saveAdvanced() {
    if (!config) return;
    config = await api.updateAdvancedConfig(config.advanced);
    savedToast();
  }

  async function saveContext() {
    if (!config) return;
    config = await api.updateContextConfig(config.context);
    savedToast();
  }

  async function resetMemoryCaps() {
    if (!config) return;
    config = await api.resetMemoryCaps();
    savedToast();
  }

  // Apply the memory calculator's previewed config to the real tuning state,
  // model-aware (Qwen3.6 vs Gemma 4 — the calculator resolves the family from
  // the loaded model). Three structured/env hops, each persisted; env is read
  // once at spawn, so the single restart toast tells the user to Stop → Start.
  //
  //  1. QUANT card  — kv_mode + bits land on the structured quant config. For
  //     Gemma 4 this also auto-emits LUMEN_GEMMA4_QUANT_KV_MODE/BITS via
  //     apply_env, so that family needs NO KV env override (avoids the
  //     "shadowed by override" warning on the same key).
  //  2. CONTEXT card — the chosen context cap lands on context.max
  //     (→ LUMEN_MAX_CTX); the chunk mirrors into context.prefill so the card
  //     stays coherent with the calculator.
  //  3. Env overrides — prefix cache (shared) + the family's own prefill-chunk
  //     knob, plus Qwen3.6's TQ-KV activation (its structured config does not
  //     emit LUMEN_QWEN35_* keys, unlike Gemma 4's).
  async function applyCalcSelection(sel: {
    family: ModelFamily;
    kvOn: boolean;
    bits: number;
    chunk: number;
    prefix: boolean;
    ctx: number;
    prefillLimit: number;
    outMaxTokens: number;
    budgetGB: number | null;
  }) {
    if (!config || automatic) return;
    // The manual calculator changes the allowance only with explicit opt-in.
    if (sel.budgetGB != null) {
      config = await api.updateServerConfig({
        ...config.server,
        memory_limit_gb: sel.budgetGB,
      });
    }
    let next = await api.updateQuantConfig({
      ...config.quant,
      kv_mode: sel.kvOn ? "on" : "off",
      bits: sel.bits,
    });
    // CONTEXT card. NOTE: `context.prefill` (→ LUMEN_PREFILL_CHUNK /
    // LUMEN_MAX_PROMPT_TOKENS) is the prompt-size REJECT cap, NOT the per-step
    // OOM chunk (`sel.chunk` → LUMEN_<FAMILY>_PREFILL_CHUNK). They are distinct
    // knobs — conflating them caps prompts at the tiny chunk size and rejects
    // big prompts (e.g. omp's system prompt). `max` ≥ prompt cap + output.
    next = await api.updateContextConfig({
      ...next.context,
      auto_memory: false,
      max: sel.ctx,
      prefill: sel.prefillLimit,
      default_max_tokens: sel.outMaxTokens,
    });
    const envPatch: Record<string, string> = {
      LUMEN_MLX_PREFIX_CACHE: sel.prefix ? "1" : "0",
    };
    if (sel.family === "qwen35") {
      envPatch.LUMEN_QWEN35_TQ_KV = sel.kvOn ? "1" : "0";
      envPatch.LUMEN_QWEN35_PREFILL_CHUNK = String(sel.chunk);
      if (sel.kvOn) envPatch.LUMEN_QWEN35_TQ_KV_BITS = String(sel.bits);
    } else {
      // gemma4: KV is driven by the structured quant config above.
      envPatch.LUMEN_GEMMA4_PREFILL_CHUNK = String(sel.chunk);
    }
    next = await api.updateEnvOverrides({ ...next.env_overrides, ...envPatch });
    config = next;
    savedToast();
  }

  async function refreshFlashStatus() {
    try {
      flashStatus = await api.flashNextStatus();
    } catch (e) {
      console.warn("flash_next_status failed:", e);
    }
  }

  // Whether the server is up changes whether the pack can be built, and a model that finished
  // downloading may be the Flash-Next one. Switching tabs reads it again too: the pack
  // or the draft head can be added or deleted on disk while the app is open.
  $effect(() => {
    void status.state;
    void models.length;
    void activeTab;
    refreshFlashStatus();
  });

  async function startBuild(kind: BuildKind) {
    builds = { ...builds, [kind]: null };
    await (kind === "copy" ? api.startCopyBuild() : api.startPackBuild());
    await refreshFlashStatus();
  }

  // Stops whichever build runs: only one does.
  async function cancelBuild() {
    await api.cancelPackBuild();
  }

  // Measure this Mac: memory bandwidth, then the SSD (the model's own folder). The events carry
  // the progress; the result also comes back here so a run whose events were missed still ends
  // with its report, and the stored numbers are read again either way.
  async function startMeasure() {
    if (!flashNextEnabled) return;
    measureReport = { ...MEASURE_STARTING };
    try {
      measureReport = await api.measureHardware();
    } catch (e) {
      // Refused (another SSD test is running) or failed outright: no run to show progress for.
      measureReport = null;
      throw e;
    } finally {
      await refreshFlashStatus();
    }
  }

  async function cancelMeasure() {
    await api.cancelMeasure();
  }

  // The Flash-Next card: each choice is stored as a typed setting (`[flash_next]`), saved straight
  // away; an option's default is stored as unset, which sends nothing to the server. The longest
  // prompt is the server's prompt cap, which its memory plan reads, lowered to Max context. Max
  // context is the model's own cap, so it is left alone unless it is below the chosen prompt,
  // which the server would then reject.
  //
  // Writes are queued: each one starts from the config the one before it saved, so two choices
  // made in quick succession both land.
  let flashNextWrites: Promise<void> = Promise.resolve();
  function queueFlashNextWrite(write: () => Promise<void>): void {
    flashNextWrites = flashNextWrites.then(write).catch((e) => {
      statusMessage = String(e);
    });
  }

  function setFlashNext(patch: Partial<FlashNextSettings>): void {
    queueFlashNextWrite(() => writeFlashNext(patch));
  }

  function resetFlashNext(): void {
    queueFlashNextWrite(() => writeFlashNext({ ...FLASH_NEXT_DEFAULTS }));
  }

  async function writeFlashNext(patch: Partial<FlashNextSettings>) {
    if (!config || !flashNextEnabled) return;
    const tokens = patch.max_prompt_tokens ?? null;
    if (tokens != null && config.context.max < tokens) {
      config = await api.updateContextConfig({ ...config.context, max: tokens });
    }
    // An override of Max context below the prompt would lower the plan to it.
    const maxCtx = config.env_overrides.LUMEN_MAX_CTX;
    if (tokens != null && maxCtx != null && !(Number(maxCtx) >= tokens)) {
      config = await api.updateEnvOverrides({ ...config.env_overrides, LUMEN_MAX_CTX: String(tokens) });
    }
    config = await api.updateFlashNextConfig({ ...(config.flash_next ?? FLASH_NEXT_DEFAULTS), ...patch });
    savedToast();
  }

  // Remove env overrides that replace the card's settings (they are applied last, so they win).
  function clearFlashNextOverrides(keys: string[]): void {
    queueFlashNextWrite(async () => {
      if (!config) return;
      const next = { ...config.env_overrides };
      for (const key of keys) delete next[key];
      config = await api.updateEnvOverrides(next);
      savedToast();
    });
  }

  async function saveEnvOverrides(next: Record<string, string>) {
    if (!config) return;
    config = await api.updateEnvOverrides(next);
    // Same restart semantics as the QUANT / CONTEXT / SERVER cards: env
    // overrides are read once at server spawn, so a running process keeps the
    // OLD values until Stop → Start. Surface the actionable "Restart now"
    // toast instead of saving silently (which reads as "nothing happened").
    savedToast();
  }

  async function startDownload() {
    const id = selectedRecommend;
    if (!id) return;
    try {
      await api.downloadModel(id);
      selectedRecommend = "";
    } catch (e) {
      statusMessage = String(e);
    }
  }

  // Confirmation modal state. Used by both chat-model row Delete buttons
  // (kind="chat") and the embedding picker's Delete button (kind="embedding").
  // The kind controls labelling + post-delete cleanup (clearing the active
  // embedding_model_id from config when its weights are removed).
  let confirmDel = $state<{ id: string; kind: "chat" | "embedding" } | null>(null);
  let confirmDelBusy = $state(false);

  // Prompt-too-large / OOM-guard modal. Populated from the server's
  // `[mlx-guard] PROMPT_REJECTED ...` stderr line (see onLog below). The app
  // is a control plane that tails server logs — it is not the chat client —
  // so the trigger is the log line, not an HTTP response.
  let oomError = $state<{
    promptTokens: number;
    effectiveCap: number;
    maxCtx: number | null;
  } | null>(null);

  function removeModel(id: string) {
    confirmDel = { id, kind: "chat" };
  }

  function deleteEmbedding(id: string) {
    confirmDel = { id, kind: "embedding" };
  }

  async function performConfirmedDelete() {
    if (!confirmDel || confirmDelBusy) return;
    const { id, kind } = confirmDel;
    confirmDelBusy = true;
    try {
      await api.deleteModel(id);
      models = await api.listModels();
      refreshOutdated();
      // If we just deleted the currently-selected embedding, clear it from
      // config so /v1/embeddings doesn't keep pointing at a missing dir.
      if (
        kind === "embedding" &&
        config &&
        config.server.embedding_model_id === id
      ) {
        config.server.embedding_model_id = null;
        await saveServer();
      }
      confirmDel = null;
    } catch (e) {
      statusMessage = `Delete failed: ${e}`;
    } finally {
      confirmDelBusy = false;
    }
  }

  function cancelConfirmedDelete() {
    if (confirmDelBusy) return;
    confirmDel = null;
  }

  /// "Update" button handler for an out-of-date installed model.  Deletes
  /// the local directory + triggers a fresh download against the current
  /// Hub `main` SHA.  Re-uses the existing download path so the user sees
  /// the same progress UI; SHA marker is rewritten at the end.
  async function updateOutdated(id: string) {
    if (!confirm(
      `Update ${id}? Old weights will be removed and the latest version downloaded.`
    )) return;
    try {
      await api.deleteModel(id);
      models = await api.listModels();
      await api.downloadModel(id, null);
      // listModels + refreshOutdated happen on download completion (see the
      // onDownload listener above) — no explicit refresh needed here.
    } catch (e) {
      statusMessage = `Update failed: ${e}`;
    }
  }

  // Re-download for a model whose previous download was interrupted
  // (truncated shard, missing index, etc.). Wipes any stale .part / partial
  // files and starts the download fresh. The downloader itself will skip
  // any file that already exists at its full advertised size — so resumed
  // model dirs only re-transfer the broken / missing pieces.
  async function repairModel(id: string) {
    // A folder without an owner in its name does not say which repository it is from, so there is
    // nothing to fetch it from again and nothing may be wiped.
    if (!id.includes("/")) {
      statusMessage = `${id} is incomplete, and its folder name does not say where to download it from. Complete it the way you got it, or delete it and download a model from the list.`;
      return;
    }
    if (!confirm(
      `Re-download ${id}? Existing files in the model directory will be wiped first to ensure a clean state.`
    )) return;
    try {
      await api.deleteModel(id);
      models = await api.listModels();
      await api.downloadModel(id, null);
    } catch (e) {
      statusMessage = `Re-download failed: ${e}`;
    }
  }

  // ── Shared utility-class chains (Tailwind 4) ─────────────────────
  // Declared as plain string consts because Svelte's `{@const}` can only
  // live at the top of `{#if}`/`{#each}`/etc. — not at the top of `<main>`.
  // Hoisting here keeps the template DRY while letting the same chain be
  // reused across cards in different conditional branches.
  const cardBase = "bg-panel border border-border rounded-[10px] px-5 py-4.5 min-h-0";
  const metricHeading = "flex items-center gap-2 text-text-dim text-[13px]";
  const metricRow = "flex items-baseline gap-2 mt-1 tabular-nums";
  const metricValue = "text-3xl leading-tight font-semibold";
  const cardH2 = "m-0 mb-3.5 text-xs font-semibold tracking-[0.08em] text-text-dim uppercase";
  const kvRow = "grid grid-cols-[120px_1fr] items-center gap-2.5 py-1.5";
  const helpIcon = "inline-flex items-center justify-center w-3.5 h-3.5 ml-1 rounded-full border border-border text-text-dim text-[10px] leading-none cursor-help select-none transition-[color,border-color] duration-120 hover:text-text hover:border-text";
  const toggleLabel = "flex items-center gap-2 cursor-pointer";
  const ctxHint = "dim -mt-0.5 mb-2 ml-32.5 text-[11px] leading-[1.55]";
  const inlineCode = "px-1 bg-bg border border-border rounded-[3px] text-[10.5px]";
  const cardSection = "mt-4 mb-1.5 text-[11px] font-semibold tracking-[0.06em] text-text-dim uppercase border-t border-border pt-2.5";
  const sectionGrid = "grid grid-cols-3 gap-x-6 gap-y-0";
  const colSpanFull = "col-span-full";
  const ramTunedHint = "dim text-[10px] font-normal normal-case tracking-normal ml-2";
  const resetMemBtn = "ml-2 px-2 py-0.5 text-[10px] font-normal normal-case tracking-normal";
  const debugHint = "dim col-span-full -mt-0.5 mb-1.5 ml-32.5 text-[11px] leading-[1.55]";
  const panelScroll = "max-h-[40vh] overflow-y-auto bg-panel";
  // Vertical-divider tabs: each footer tab carries only a right border
  // (`border-r border-border`) so they line up cleanly with the container's
  // own `border-t` and don't show any bottom/top notches against the nav
  // row above. `last:border-r-0` keeps the rightmost tab's edge clean.
  // `!rounded-none` (Tailwind 4 important prefix) overrides the unlayered
  // `button { border-radius: 6px }` rule in app.css — without it the
  // hover/active background's rounded corners pushed past the divider
  // lines and produced visible notches.
  //
  // Active state is signalled inline (text color → accent) rather than via
  // an outline-style background tint or underline. Hover keeps `bg-panel-2`
  // as a separate cue so hovering an active tab still gives feedback
  // without two signals competing for the same channel.
  const footerTabBase = "text-left !border-0 !border-r !border-border last:!border-r-0 bg-transparent px-3.5 py-1 text-xs !rounded-none hover:bg-panel-2";
  const footerTabActive = "text-accent";
</script>

{#snippet allowance()}
  {#if config}
    {@const busy = savingPlan || savingStartup || switching}
    <div class="grid grid-cols-[1.45fr_1fr] gap-6 tabular-nums" aria-busy={planPending || savingPlan}>
      <div class="min-w-0">
        <div class="flex items-center gap-3">
          <h2 class="font-semibold text-[15px]">{t("memory.title")}</h2>
          {#if !simple && !dedicated}
            <label class="flex gap-2 items-center text-[13px]">
              <input type="checkbox" class="accent-accent" checked={config.context.auto_memory}
                disabled={busy} onchange={(e) => {
                  const auto_memory = e.currentTarget.checked;
                  e.currentTarget.checked = !auto_memory;
                  void savePlan(c => api.updateContextConfig({ ...c.context, auto_memory }));
                }}/>
              {t("memory.auto")}
            </label>
          {/if}
          {#if (automatic || dedicated) && plan}
            <span class="ml-auto text-[12px] text-accent font-semibold" title={t("memory.contextHint")}>
              {fill(t("memory.tokens"), { count: plan.context_tokens.toLocaleString() })}
            </span>
          {/if}
        </div>
        {#if (automatic || dedicated) && plan}
          {#if dedicated}
            <button class="link my-2" onclick={() => showTab("tuning")}>{t("memory.streamed")} →</button>
          {:else}
          <div class="flex items-center gap-2 my-2">
            <input type="range" class="flex-1 min-w-0 accent-accent" min="1" max={maxBudget} step="1"
              aria-label={t("memory.title")} value={budget} disabled={busy}
              oninput={(e) => previewBudget(e.currentTarget)}
              onchange={(e) => commitBudget(e.currentTarget)}/>
            <input type="number" class="!w-22 !py-1" min="1" max={maxBudget} step="1" required
              aria-label={t("memory.title") + " (GiB)"} value={budget} disabled={busy}
              oninput={(e) => previewBudget(e.currentTarget)}
              onchange={(e) => commitBudget(e.currentTarget)}/>
            <span class="dim text-[13px]">GiB</span>
          </div>
          {/if}
          <div class="text-[12px] flex flex-wrap items-center gap-x-3" aria-live="polite">
            <span class="dim">{t("memory.weights")} {(plan.weights_bytes / gib).toFixed(1)} GiB</span>
            <span class="dim">{dedicated ? t("memory.pool") : t("memory.cache")} {dedicated ? (plan.cache_bytes / gib).toFixed(1) : plan.cache_bytes / gib} GiB</span>
            <span class="dim">{t("memory.overhead")} {(plan.overhead_bytes / gib).toFixed(1)} GiB</span>
            <span class="text-accent">{t("memory.kv")} {(plan.kv_bytes / gib).toFixed(2)} GiB</span>
            {#if plan.prompt_tokens > 0}
              <span class="dim">{fill(t("memory.prompt"), { count: plan.prompt_tokens.toLocaleString() })}</span>
              {#if flexibleReply}<span class="dim">{t("memory.flexibleReply")}</span>{/if}
            {/if}
          </div>
          {#if insufficient}
            <p class="text-warn text-[13px]" role="alert">{t("memory.low")}</p>
          {:else if plan.exceeds_budget}
            <p class="text-warn text-[13px]" role="alert">
              {t(plan.resident_experts ? "memory.experts.beyond" : "memory.streamedWarning")}
            </p>
          {/if}
        {:else if planPending}
          <p class="dim mt-2">{t("memory.checking")}</p>
        {:else}
          <p class="dim text-[13px] mt-2">{t(config.context.auto_memory ? "memory.custom" : "memory.manual")}</p>
          {#if simple}
            <button class="link" onclick={() => {
              showTab("main");
              requestAnimationFrame(() => document.getElementById("memory-settings")?.scrollIntoView({ block: "center" }));
            }}>{t("memory.settings")} →</button>
          {/if}
        {/if}
        {#if plan && plan.resident_experts != null}
          <div class="mt-3 flex flex-col gap-1">
            <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px]">
              <span class="font-medium">{t("memory.experts")}</span>
              <ChoiceChips
                options={expertChips}
                value={expertMemory}
                label={t("memory.experts")}
                disabled={busy || expertOverride != null}
                onSelect={(v) => void savePlan((c) => api.updateContextConfig({ ...c.context, expert_memory: v as ExpertMemory }))}
              />
            </div>
            <div class="dim text-[11px] leading-snug">{expertHint}</div>
          </div>
        {/if}
      </div>
      <div class="border-l border-border pl-6">
        <div class="flex flex-wrap gap-2 items-center justify-between">
          <label class="flex items-center gap-3 text-[15px] font-semibold" class:dim={!supportsBatch} class:unsupported={!supportsBatch}>
            {t("memory.parallel")}
            <input class="startup" type="checkbox" role="switch" checked={parallel}
              aria-describedby={supportsBatch ? undefined : "single-reply-hint"}
              disabled={busy || !supportsBatch || batchOverride != null} onchange={(e) => setParallel(e.currentTarget)}/>
          </label>
          {#if !supportsBatch}
            <span class="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-panel-2 border border-border text-xs font-medium">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                <rect x="5" y="10" width="14" height="11" rx="2"/>
                <path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/>
              </svg>
              {t("memory.unsupported")}
            </span>
          {:else if parallel}
            <input class="!w-20 !py-1" type="number" min="1" max="32" step="1" placeholder="8"
              aria-label={t("memory.width")} disabled={busy || widthOverride != null}
              value={widthOverride ?? config.advanced.mlx_batch_max ?? ""} onchange={(e) => setWidth(e.currentTarget)}/>
          {/if}
        </div>
        <p class="text-[12px] text-text-dim mt-1" id="single-reply-hint">
          {#if !supportsBatch}
            {t("memory.singleOnly")}
          {:else if parallel}
            {planPending && !plan ? "…" : fill(t("memory.split"), {
              count: plan?.sessions ?? widthOverride ?? config.advanced.mlx_batch_max ?? 8,
            })}
          {:else}
            {t("memory.serial")}
          {/if}
          {#if supportsBatch && (batchOverride != null || widthOverride != null)} {t("memory.override")}{/if}
        </p>
        {#if supportsBatch}
          <details class="text-[12px] mt-1">
            <summary class="text-accent cursor-pointer">{t("memory.eligible")}</summary>
            <p class="dim mt-1">{t("memory.rules")}</p>
          </details>
        {/if}
      </div>
    </div>
    {#if systemInfo}
      {#if gpuBypassed}
        <p class="text-[12px] dim mt-2">{t("gpu.bypass")}</p>
      {:else}
        {@const gpuLocked = busy || gpuOverride != null}
        {@const high = gpuPercent >= 88}
        {@const canRaise = overrides.LUMEN_MEMORY_LIMIT_GB == null && allowanceGb * gib < capBytes}
        <div class="gpu-row border-t border-border mt-2 pt-2 tabular-nums">
          <div class="flex items-center gap-3">
            <label for="gpu-percent" class="font-semibold text-[13px]">{t("gpu.title")}</label>
            <input type="range" id="gpu-percent" class="flex-1 min-w-0 {high ? 'accent-warn' : 'accent-accent'}"
              min="1" max="100" step="1" disabled={gpuLocked} value={gpuPercent}
              oninput={(e) => previewGpu(e.currentTarget)} onchange={(e) => commitGpu(e.currentTarget)}/>
            <div class="flex items-center gap-1" class:text-warn={high}>
              <input type="number" min="1" max="100" step="1" required
                class="!w-20 !py-1 {high ? '!text-warn !border-warn' : ''}" aria-label={t("gpu.title") + " (%)"}
                disabled={gpuLocked} value={gpuPercent}
                oninput={(e) => previewGpu(e.currentTarget)} onchange={(e) => commitGpu(e.currentTarget)}/>
              %
            </div>
            <span class="text-[12px]">
              {#if !workingSet}<span class="dim">{t("gpu.estimated")}</span>{/if}
              {(capBytes / gib).toFixed(2)} GiB <span class="dim">/ {t("gpu.max")} {(maxGpuBytes / gib).toFixed(2)} GiB</span>
            </span>
            <strong class="text-[13px] text-accent">{t("gpu.effective")} {(effectiveBytes / gib).toFixed(2)} GiB</strong>
          </div>
          <div class="flex flex-wrap items-center gap-x-3 text-[12px] mt-1 min-h-6">
            <span class="dim">{t("gpu.default")}</span>
            {#if high}<span class="text-warn">{t("gpu.warning")}</span>{/if}
            {#if gpuOverride != null || overrides.LUMEN_MEMORY_LIMIT_GB != null}
              <span class="dim">{t("memory.override")}</span>
            {/if}
            {#if canRaise}
              <button class="link ml-auto !py-0" disabled={busy || drafting}
                onclick={() => savePlan(c => api.updateServerConfig({ ...c.server, memory_limit_gb: Math.ceil(capBytes / gib) }))}>
                {t("gpu.use")} · {Math.ceil(capBytes / gib)} GiB
              </button>
            {/if}
          </div>
        </div>
      {/if}
    {/if}
    {#if running}<p class="dim text-[12px] mt-2">{t("memory.restart")}</p>{/if}
    {#if planError || planSaveError}
      <div class="flex items-center gap-3">
        <p class="text-err text-[13px] break-words" role="alert">{planError || planSaveError}</p>
        {#if planError}
          <button class="link" disabled={busy} onclick={() => previewRetry++}>{t("models.access.recheck")}</button>
        {/if}
      </div>
    {/if}
  {/if}
{/snippet}

<!-- ── Top bar ──────────────────────────────────────────────────── -->
<div class="sticky top-0 z-10">
<header class="flex items-center gap-4 px-4 py-2.5 bg-panel border-b border-border shrink-0">
  <div class="flex items-center gap-2 font-semibold text-xl tracking-tight">
    <svg width="26" height="26" viewBox="0 0 24 24" class="text-accent" aria-hidden="true">
      {#each [0, 45, 90, 135] as angle}
        <ellipse cx="12" cy="12" rx="4" ry="11" transform="rotate({angle} 12 12)" stroke="currentColor" stroke-width="1.5" fill="none"/>
      {/each}
    </svg>
    Lumen
  </div>
  <div class="mode-switch" role="group" aria-label={t("mode.label")}>
    <button aria-pressed={simple} onclick={() => showTab("dashboard")}>{t("mode.simple")}</button>
    <button aria-pressed={!simple} onclick={() => { if (simple) showTab("main"); }}>{t("mode.advanced")}</button>
  </div>
  {#if !simple}
  <div class="flex items-center gap-1.5">
    <span class="dot {status.state}"></span>
    <span class="mono">{t(`status.${status.state}`)}</span>
    {#if status.state === "running"}
      <span class="dim mono">:{status.port}</span>
      {#if status.uptime_secs != null}
        <span class="dim">·</span>
        <span class="dim mono">{duration(status.uptime_secs)}</span>
      {/if}
    {/if}
    {#if status.last_error}
      <span class="text-err" title={status.last_error}>{t("header.statusError")}</span>
    {/if}
  </div>
  {/if}
  <div class="ml-auto flex min-w-0 items-center gap-2.5">
    {#if statusMessage}
      <span class="dim truncate" title={statusMessage}>{statusMessage}</span>
      {#if statusAction}
        <button
          class="text-[11px] px-2 py-0.5 border border-accent text-accent rounded-md hover:bg-accent/6 transition-colors"
          onclick={statusAction.onClick} disabled={statusAction.onClick === restartServer && blockedByPlan}
        >{statusAction.label}</button>
      {/if}
    {/if}
    {#if memoryUsage && !simple}
      {@const usedGb = memoryUsage.used_bytes / 1024 ** 3}
      {@const totalGb = memoryUsage.total_bytes / 1024 ** 3}
      {@const pct = (usedGb / totalGb) * 100}
      {@const memHot = pct >= 92}
      {@const memWarn = pct >= 80 && pct < 92}
      <span
        class={`mono inline-flex items-center gap-1.5 text-[11px] px-2 py-0.5 border rounded-md bg-panel ${
          memHot ? "text-err border-err" :
          memWarn ? "text-warn border-warn" :
          "text-text-dim border-border"
        }`}
        title="System memory: {usedGb.toFixed(1)} / {totalGb.toFixed(0)} GB ({pct.toFixed(0)}%) — wired + active + compressor"
      >
        <span class="inline-block w-12 h-1.5 bg-border rounded-[3px] overflow-hidden">
          <span
            class={`block h-full transition-[width] duration-400 ease-out ${
              memHot ? "bg-err" : memWarn ? "bg-warn" : "bg-text-dim"
            }`}
            style="width: {Math.min(100, pct).toFixed(1)}%"
          ></span>
        </span>
        {usedGb.toFixed(1)}/{totalGb.toFixed(0)} GB
      </span>
    {/if}
    <button
      class="inline-flex items-center gap-1.5 text-xs"
      onclick={() => showDoctor(!doctorOpen)}
      title={doctorReport ? `${doctorCounts.pass} pass · ${doctorCounts.warn} warn · ${doctorCounts.fail} fail` : "Run preflight checks"}
    >
      <span class={`w-2 h-2 rounded-full ${
        doctorReport?.overall === "healthy" ? "bg-ok shadow-[0_0_6px_var(--color-ok)]" :
        doctorReport?.overall === "degraded" ? "bg-warn" :
        doctorReport?.overall === "blocked" ? "bg-err shadow-[0_0_6px_var(--color-err)]" :
        "bg-text-dim"
      }`}></span>
      {t("header.doctor")}
      {#if doctorReport && (doctorCounts.warn > 0 || doctorCounts.fail > 0)}
        <span class="text-text-dim text-[11px] ml-0.5 mono">
          {#if doctorCounts.fail > 0}{doctorCounts.fail}✗{/if}
          {#if doctorCounts.warn > 0}{doctorCounts.warn}!{/if}
        </span>
      {/if}
    </button>
    {#if !simple}
    <button
      class={canStop ? "danger" : "primary"}
      onclick={toggleServer}
      disabled={serverBusy || status.state === "stopping" || (!canStop && (needsModel || switching || blockedByPlan))}
      title={canStop
        ? ""
        : noModelSelected
          ? t("header.title.noModel")
          : activeBroken
            ? t("header.title.brokenActive")
            : activeOutdated
              ? t("header.title.outdatedActive")
              : ""}
    >
      {canStop ? t("header.stop") : status.state === "stopping" ? t("header.stopping") : t("header.start")}
    </button>
    {/if}
  </div>
</header>

<!-- ── Tab bar (top-level grouping) ─────────────────────────────── -->
{#if !simple}
<nav class="flex gap-1 px-4 bg-panel border-b border-border">
  {#each Object.entries(tabs) as [tab, path]}
    <button
      aria-current={activeTab === tab ? "page" : undefined}
      onclick={() => showTab(tab as TopTab)}
    >
      <svg width="16" height="16" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
        <path d={path}/>
      </svg>
      {t("tabs." + tab)}
    </button>
  {/each}
</nav>
{/if}
</div>

<!-- ── Card grid ───────────────────────────────────────────────── -->
<main class:simple class={`grid gap-4 p-4.5 ${activeTab === "tuning" ? "grid-cols-6" : "grid-cols-3"}`}>
  {#if simple}
    {@const setup = !running && !transitioning && needsModel}
    {@const canPick = noModelSelected && readyModels.length > 0}
    {@const ram = memoryUsage && memoryUsage.total_bytes > 0 ? memoryUsage : null}
    {@const pct = ram ? Math.round(100 * ram.used_bytes / ram.total_bytes) : 0}
    <div class="dashboard col-span-full grid grid-cols-2 gap-4 max-w-350 mx-auto w-full">
      <section class="{cardBase} col-span-full flex items-center gap-6 min-h-34" data-state={status.state}>
        <span class="power-icon" aria-hidden="true"></span>
        <div class="min-w-0 flex-1">
          <h1 class="text-[26px] font-semibold tracking-tight" aria-live="polite">{t("home." + status.state)}</h1>
          <p class="mt-1 text-text-dim truncate" title={status.last_error ?? status.model_id ?? ""}>
            {#if running}
              {status.model_id ?? "—"} · {status.host}:{status.port}
            {:else if !setup && !transitioning && insufficient}
              <span class="text-warn">{t("memory.warning")}</span>
            {:else if status.last_error}
              {status.last_error}
            {:else if !transitioning}
              {t(activeBroken ? "header.title.brokenActive" : activeOutdated ? "header.title.outdatedActive" :
                noModelSelected ? (canPick ? "home.pickHint" : "home.downloadHint") : "home.ready")}
            {/if}
          </p>
        </div>
        {#if running}
          <button class="link" onclick={() => showTab("api")}>{t("home.connect")} →</button>
        {/if}
        <button
          class="launch" class:danger={canStop}
          disabled={serverBusy || status.state === "stopping" || (!canStop && (switching || (!setup && blockedByPlan)))}
          onclick={() => {
            if (!setup) return toggleServer();
            if (canPick) openModelPicker();
            else showTab("main");
          }}
        >
          {#if setup}
            {t(canPick ? "home.choose" : activeBroken || activeOutdated ? "home.manage" : "home.get")} →
          {:else}
            {t(canStop ? "home.stop" : status.state === "stopping" ? "header.stopping" : "home.start")}
          {/if}
        </button>
      </section>

      <section class="{cardBase} col-span-full grid grid-cols-4 divide-x divide-border">
        <button type="button" class="speed-card flex flex-col min-w-0" onclick={showMetrics} title={t("metrics.details")}>
          <span class={metricHeading}>
            <svg width="18" height="18" class="text-accent" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" fill="none" aria-hidden="true">
              <path d="M4 19a10 10 0 1 1 16 0H4Z" stroke-linejoin="round"/>
              <path d="M12 14l5-5"/>
              <circle cx="12" cy="14" r="1.5" fill="currentColor" stroke="none"/>
            </svg>
            {t("home.speed")} <span aria-hidden="true">›</span>
          </span>
          <span class={metricRow}>
            <strong class={metricValue}>{live ? throughput : metrics.tokens_per_sec?.toFixed(1) ?? "—"}</strong>
            <span class="dim text-[12px]">{t("metrics.tokensPerSec")}</span>
            {#if live}
              <span class="text-[12px]" class:text-ok={live.active > 0}>
                {live.active ? fill(t("metrics.activeCount"), { count: live.active.toLocaleString() }) : live.queued ? t("metrics.queued") : t("metrics.idle")}
              </span>
            {/if}
          </span>
          <span class="min-h-3.5 text-text-dim text-[12px] leading-none tabular-nums">{speedHint}</span>
        </button>
        {#each [
          ["requests", running ? metrics.requests_per_min : null, "metrics.requestsPerMin", "M2 12h5l3-8 4 16 3-8h5"],
          ["uptime", running && status.uptime_secs != null ? duration(status.uptime_secs) : null, "", "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 6v6l4 2"],
          ["memory", ram ? pct + "%" : null, "", "M3 6h18v11H3zM7 10v3m5-3v3m5-3v3M6 17v2m6-2v2m6-2v2"]
        ] as [label, value, unit, path]}
          <div class="flex flex-col min-w-0 px-6 last:pr-0">
            <h2 class={metricHeading}>
              <svg width="18" height="18" class="text-accent" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" fill="none" aria-hidden="true">
                <path d={String(path)}/>
              </svg>
              {t("home." + label)}
            </h2>
            <div class={metricRow}>
              <strong class={metricValue}>{value ?? "—"}</strong>
              <span class="text-text-dim text-[12px]">{unit ? t(String(unit)) : label === "memory" && ram ? bytes(ram.used_bytes) + " / " + bytes(ram.total_bytes) : ""}</span>
            </div>
            {#if label === "memory" && ram}
              <div class="h-1 rounded-full bg-border overflow-hidden mt-1">
                <div class="h-full {pct >= 92 ? 'bg-err' : pct >= 80 ? 'bg-warn' : 'bg-accent'}" style:width={Math.min(100, pct) + "%"}></div>
              </div>
            {/if}
          </div>
        {/each}
      </section>

      {#if config && config.active_model}
        <section class="{cardBase} col-span-full">{@render allowance()}</section>
      {/if}
      <section class="{cardBase} min-w-0">
        <div class="flex items-center justify-between mb-4">
          <h2 class="text-lg font-semibold">{t("home.model")}</h2>
          <button class="link" onclick={() => showTab("main")}>{t("home.manage")} →</button>
        </div>
        <label for="home-model" class="text-text-dim text-[13px]">{t(running ? "home.next" : "home.chat")}</label>
        <select id="home-model" class="mt-2" disabled={!config || !readyModels.length || savingPlan || savingStartup || switching || transitioning || serverBusy}
          value={config?.active_model ?? ""} onchange={(e) => chooseModel(e.currentTarget)}>
          <option value="" disabled>{t(readyModels.length ? "home.choose" : "home.empty")}</option>
          {#if config?.active_model && !readyModels.some(m => m.id === config?.active_model)}
            <option value={config.active_model} disabled>{config.active_model}</option>
          {/if}
          {#each readyModels as model}
            <option value={model.id}>{model.id}</option>
          {/each}
        </select>
        <p class="mt-3 truncate text-[13px] text-text-dim" title={config?.active_image_model ?? ""}>
          {#if config?.active_image_model}
            {t("home.image")} · {config.active_image_model}
          {:else if activeModel}
            {bytes(activeModel.size_bytes)} · {activeModel.label || activeModel.id}
          {:else}
            {t(readyModels.length ? "home.pickHint" : "home.downloadHint")}
          {/if}
        </p>
      </section>
      <section class={cardBase}>
        <div class="flex items-center justify-between mb-2">
          <h2 class="text-lg font-semibold">{t("home.easy")}</h2>
          <button class="link" onclick={() => showTab("tuning")}>{t("home.advanced")} →</button>
        </div>
        {#each ["launchAtLogin", "autoStart"] as key}
          <label class="flex items-center justify-between gap-4 py-2 border-b border-border last:border-0 cursor-pointer">
            <span>{t("server." + key)}<span class="block text-[12px] text-text-dim">{t("server." + key + ".hint")}</span></span>
            <input type="checkbox" role="switch" class="startup" disabled={!config || savingStartup || savingPlan || switching}
              checked={key === "launchAtLogin" ? launchAtLogin : config?.server.auto_start_server ?? false}
              onchange={(e) => key === "launchAtLogin" ? toggleLaunchAtLogin(e.currentTarget) : saveAutoStartServer(e.currentTarget)}/>
          </label>
        {/each}
      </section>
    </div>
  {/if}
  {#if activeTab === "tuning"}
  {#if config}
    <section class="{cardBase} col-span-full">{@render allowance()}</section>
  {/if}
  <!-- QUANT -->
  <section class="{cardBase} col-span-3">
    <h2 class={cardH2}>{t("quant.title")} <span class="dim">{t("quant.titleHint")}</span></h2>
    {#if config}
      <div class={kvRow}>
        <span class="dim">
          {t("quant.mode")}
          <span
            class={helpIcon}
            use:tooltip
            data-tooltip={t("quant.tooltip.mode")}
          >?</span>
        </span>
        <div class="flex gap-1">
          {#each [["off","quant.mode.off"],["on","quant.mode.on"],["auto","quant.mode.auto"]] as [v, key]}
            <button
              class={`px-2.5 py-1 min-w-12 ${config.quant.kv_mode === v ? "primary" : ""}`}
              onclick={() => {
                if (!config) return;
                config.quant.kv_mode = v as "off" | "on" | "auto";
                saveQuant();
              }}
            >{t(key)}</button>
          {/each}
        </div>
      </div>
      {#if config.quant.kv_mode === "auto"}
        <div class={kvRow}>
          <span class="dim">
            {t("quant.autoThreshold")}
            <span
              class={helpIcon}
              use:tooltip
              data-tooltip={t("quant.tooltip.autoThreshold")}
            >?</span>
          </span>
          <input
            class="mono w-24 text-right"
            type="number"
            min="1"
            max="1000000"
            step="1024"
            value={config.quant.kv_auto_threshold_tokens}
            onchange={(e) => {
              if (!config) return;
              const v = parseInt((e.currentTarget as HTMLInputElement).value, 10);
              if (!isNaN(v) && v >= 1) {
                config.quant.kv_auto_threshold_tokens = v;
                saveQuant();
              }
            }}
          />
        </div>
      {/if}
      <div class={kvRow}>
        <span class="dim">
          {t("quant.bits")}
          <span
            class={helpIcon}
            use:tooltip
            data-tooltip={t("quant.tooltip.bits")}
          >?</span>
        </span>
        <div class="flex gap-1">
          {#each [3, 4, 6, 8] as b}
            <button
              class={`px-2.5 py-1 min-w-9 ${config.quant.bits === b ? "primary" : ""}`}
              disabled={config.quant.kv_mode === "off"}
              onclick={() => {
                if (!config) return;
                config.quant.bits = b;
                saveQuant();
              }}
            >{b}</button>
          {/each}
        </div>
      </div>
      <div class="dim flex flex-col gap-0.5 mt-1 ml-32.5 text-[11px] leading-normal">
        {#if config.quant.kv_mode === "off"}
          <span class="text-warn">{t("quant.hint.kvOff")}</span>
        {:else if config.quant.bits === 3}
          <span><b class="text-text">3-bit</b> · ~5.3{t("quant.hint.smallerVsFp16")}</span>
          <span class="text-text-dim">{t("quant.hint.lowestMemory")}</span>
        {:else if config.quant.bits === 4}
          <span><b class="text-text">4-bit</b> · ~4{t("quant.hint.smallerVsFp16")}</span>
          <span class="text-text-dim">{t("quant.hint.baseline")}</span>
        {:else if config.quant.bits === 6}
          <span><b class="text-text">6-bit</b> · ~2.7{t("quant.hint.smallerVsFp16")}</span>
          <span class="text-text-dim">{t("quant.hint.balancedQuality")}</span>
        {:else if config.quant.bits === 8}
          <span><b class="text-text">8-bit</b> · 2{t("quant.hint.smallerVsFp16")}</span>
          <span class="text-text-dim">{t("quant.hint.highestQuality")}</span>
        {/if}
      </div>
    {/if}
  </section>

  <!-- METRICS -->
  <section class="{cardBase} col-span-3 scroll-mt-32" id="generation-metrics" tabindex="-1" aria-labelledby="generation-metrics-title">
    <h2 class={cardH2} id="generation-metrics-title">{t("metrics.title")}</h2>
    {#each [
      ["throughput", live ? throughput + " tok/s" : "—"],
      ["active", live ? live.active + " / " + live.capacity : "—"],
      ["average", average ? average + " tok/s" : "—"],
      ["queued", live?.queued.toLocaleString() ?? "—"],
      ["generated", live?.generated.toLocaleString() ?? "—"],
      ["last", lastRate ? lastRate + " tok/s" : "—"],
    ] as [key, value]}
      <div class="flex items-center justify-between gap-3 py-1">
        <span class="dim">{t("metrics." + key)}</span>
        <span class="mono">{value}</span>
      </div>
    {/each}
    {#if !live && metrics.tokens_per_sec != null}
      <div class="flex justify-between gap-3 py-1">
        <span class="dim">{t("metrics.legacy")}</span>
        <span class="mono">{metrics.tokens_per_sec.toFixed(1)} tok/s</span>
      </div>
    {/if}
    <div class={kvRow}>
      <span class="dim">{t("metrics.msPerStep")}</span>
      <span class="mono">{metrics.ms_per_step?.toFixed(2) ?? "—"}</span>
    </div>
    <div class={kvRow}>
      <span class="dim">
        {t("metrics.kvCache")}
        <span class={helpIcon} use:tooltip data-tooltip={t("metrics.kvCacheHint")}>?</span>
      </span>
      <span class="mono">{formatKv(metrics.kv_cache_mb)}</span>
    </div>
    <div class={kvRow}>
      <span class="dim">{t("metrics.requestsPerMin")}</span>
      <span class="mono">{metrics.requests_per_min ?? "—"}</span>
    </div>
    <p class="text-xs text-text-dim mt-2">{t("metrics.generatedHint")}</p>
  </section>

  <!-- FLASH-NEXT: always listed, operable only while the Flash-Next model is the selected one -->
  {#if config}
  <section class="{cardBase} col-span-6">
    <h2 class={cardH2}>{t("flashnext.card.title")} <span class="dim">{t("flashnext.card.titleHint")}</span></h2>
    <FlashNextCard
      settings={config.flash_next ?? FLASH_NEXT_DEFAULTS}
      overrides={config.env_overrides}
      modelId={flashNextModelId}
      enabled={flashNextEnabled}
      ramGb={systemInfo?.ram_gb}
      memoryLimitGb={flashNextMemoryLimitGb}
      {capBytes}
      contextMax={config.context.max}
      memoryNow={memoryUsage}
      status={flashStatus}
      {builds}
      measure={measureReport}
      onChange={setFlashNext}
      onReset={resetFlashNext}
      onClearOverrides={clearFlashNextOverrides}
      onBuild={startBuild}
      onCancelBuild={cancelBuild}
      onMeasure={startMeasure}
      onCancelMeasure={cancelMeasure}
    />
  </section>
  {/if}

  <!-- CONTEXT -->
  <section class="{cardBase} col-span-6">
    <h2 class={cardH2}>{t("context.title")} <span class="dim">{t("context.titleHint")}</span></h2>

    {#if !automatic}
    <!-- Memory calculator: borderless disclosure at the top of the context card -->
    <button
      class="flex items-center gap-2 w-full text-left bg-transparent p-0 m-0 mb-2 pb-2 border-b border-border hover:text-text"
      onclick={() => (calcOpen = !calcOpen)}
    >
      <span class="dim text-[11px] font-semibold tracking-[0.06em] uppercase">{t("memcalc.title")}</span>
      <span class="dim ml-auto text-[11px]">{calcOpen ? "▾" : "▸"}</span>
    </button>
    {#if calcOpen}
      <div class="mb-3.5">
        <MemoryCalculator
          modelId={config?.active_model ?? null}
          env={config?.env_overrides ?? {}}
          contextMax={config?.context.max}
          contextPrefill={config?.context.prefill}
          defaultMaxTokens={config?.context.default_max_tokens}
          ramGb={systemInfo?.ram_gb}
          capBytes={gpuBypassed ? undefined : capBytes}
          budgetDefault={config?.server.memory_limit_gb ?? undefined}
          availableGb={availableGb}
          activeModelBytes={activeModel?.size_bytes}
          onApply={applyCalcSelection}
        />
      </div>
    {/if}

    {/if}
    {#if config}
      {#if !automatic}
      <div class={`-mt-1 mb-3 px-2.5 py-2 bg-panel-2 border border-border border-l-[3px] rounded text-xs leading-[1.55] flex flex-col gap-0.5 ${
        config.quant.kv_mode !== "off" ? "border-l-accent" : "border-l-warn"
      }`}>
        <div>
          <span class="dim">{t("context.kvQuant.label")}</span>
          <b class="text-text">{kvQuantStateLabel}</b>
          {#if config.quant.kv_mode !== "off"}
            <span class="dim">· {t("context.banner.kvCache")}{kvCompressRatio.toFixed(1)}{t("context.banner.smallerThanBf16")}</span>
          {:else}
            <span class="dim">{t("context.kvQuant.offHint")}</span>
          {/if}
        </div>
        {#if plan}
          <div class="dim">
            {t("memory.title")} · {plan.budget_gb} GiB · {fill(t("memory.tokens"), { count: plan.context_tokens.toLocaleString() })}
          </div>
        {:else if realisticMaxCtxK != null}
          <div class="dim">
            {t("context.recommended")} ({systemInfo?.ram_gb} GB):
            <b class="text-text">~{realisticMaxCtxK}K {t("context.recommended.suffix")}</b>
            {#if config.quant.kv_mode === "off" && activeFamily !== "qwen4-exp"}
              <span class="text-warn">{t("context.warn.turnOnKvQuant")}</span>
            {/if}
          </div>
        {/if}
      </div>

      <div class={kvRow}>
        <span class="dim">{t("context.max")}</span>
        <input
          type="number"
          min="512"
          step="512"
          bind:value={config.context.max}
          onchange={saveContext}
        />
      </div>
      <div class={ctxHint}>
        {t("context.hint.max.prefix")}
        {#if config.quant.kv_mode !== "off"}
          {t("context.hint.max.kvOn")}
          {#if realisticMaxCtxK != null}
            {t("context.hint.max.kvOnRealistic")} <b class="text-text">~{realisticMaxCtxK}K</b>.
          {:else}.{/if}
        {:else}
          {t("context.hint.max.kvOff")}
          {#if realisticMaxCtxK != null}<b class="text-text">~{realisticMaxCtxK}K</b>{:else}{t("context.hint.max.kvOffFallback")}{/if}.
        {/if}
        {t("context.hint.max.env")} <code class={inlineCode}>LUMEN_MAX_CTX</code>.
      </div>

      {:else}
        <div class={kvRow}>
          <span class="dim">{t("context.max")}</span>
          <output class="tabular-nums" aria-busy={planPending}>{plan?.context_tokens.toLocaleString() ?? "—"}</output>
        </div>
        <div class={kvRow}>
          <span class="dim">{t("context.prefill")}</span>
          <output class="tabular-nums" aria-busy={planPending}>{plan?.prompt_tokens.toLocaleString() ?? "—"}</output>
        </div>
        {#if flexibleReply}<div class={ctxHint}>{t("memory.flexibleReply")}</div>{/if}
      {/if}
      <div class={kvRow}>
        <span class="dim">{t("context.sliding")}</span>
        <input
          type="number"
          min="0"
          step="256"
          bind:value={config.context.sliding}
          onchange={saveContext}
        />
      </div>
      <div class={ctxHint}>
        {t("context.hint.sliding")}
        {#if config.quant.kv_mode !== "off"}
          {t("context.hint.sliding.kvStacks")}
        {/if}
        {t("context.hint.max.env")} <code class={inlineCode}>LUMEN_SLIDING_WINDOW</code>.
      </div>

      {#if !automatic}
      <div class={kvRow}>
        <span class="dim">{t("context.prefill")}</span>
        <input
          type="number"
          min="512"
          step="512"
          bind:value={config.context.prefill}
          onchange={saveContext}
        />
      </div>
      <div class={ctxHint}>
        {t("context.hint.prefill")}{#if config.quant.kv_mode !== "off"}, ~{kvCompressRatio.toFixed(1)}×{/if}).
        {t("context.hint.max.env")} <code class={inlineCode}>LUMEN_PREFILL_CHUNK</code>.
      </div>

      {/if}
      <div class={kvRow}>
        <span class="dim">{t("context.defaultMaxTokens")}</span>
        <input
          type="number"
          min="1"
          step="256"
          bind:value={config.context.default_max_tokens}
          onchange={saveContext}
        />
      </div>
      <div class={ctxHint}>
        {t("context.hint.defaultMaxTokens")}
        {t("context.hint.max.env")} <code class={inlineCode}>LUMEN_DEFAULT_MAX_TOKENS</code>.
      </div>
    {/if}
  </section>

  <!-- DISK KV CACHE -->
  {#if config}
  <section class="{cardBase} col-span-6">
    <h2 class={cardH2}>{t("diskkv.title")} <span class="dim">{t("diskkv.titleHint")}</span></h2>

    <div class={kvRow}>
      <span class="dim">{t("diskkv.enable")}</span>
      <div class="flex gap-1">
        <button
          class={`px-2.5 py-1 min-w-12 ${!config.server.kv_disk_enabled ? "primary" : ""}`}
          onclick={() => { if (!config) return; config.server.kv_disk_enabled = false; saveServer(); }}
        >{t("diskkv.off")}</button>
        <button
          class={`px-2.5 py-1 min-w-12 ${config.server.kv_disk_enabled ? "primary" : ""}`}
          onclick={() => { if (!config) return; config.server.kv_disk_enabled = true; saveServer(); }}
        >{t("diskkv.on")}</button>
      </div>
    </div>
    <div class={ctxHint}>
      {t("diskkv.hint.enable")} <code class={inlineCode}>LUMEN_KV_DISK</code>.
    </div>

    <div class={kvRow}>
      <span class="dim">{t("diskkv.maxGb")}</span>
      <input
        type="number"
        min="0"
        step="1"
        bind:value={config.server.kv_disk_max_gb}
        onchange={saveServer}
        disabled={!config.server.kv_disk_enabled}
      />
    </div>
    <div class={ctxHint}>
      {t("diskkv.hint.maxGb")} <code class={inlineCode}>LUMEN_KV_DISK_MAX_GB</code>.
    </div>

    <div class={kvRow}>
      <span class="dim">{t("diskkv.ttl")}</span>
      <input
        type="number"
        min="0"
        step="3600"
        bind:value={config.server.kv_disk_ttl_secs}
        onchange={saveServer}
        disabled={!config.server.kv_disk_enabled}
      />
    </div>
    <div class={ctxHint}>
      {t("diskkv.hint.ttl")} <code class={inlineCode}>LUMEN_KV_DISK_TTL_SECS</code>.
    </div>
  </section>
  {/if}

  <!-- SPECULATIVE DECODING -->
  {#if config}
  <section class="{cardBase} col-span-6">
    <h2 class={cardH2}>{t("spec.title")} <span class="dim">{t("spec.titleHint")}</span></h2>

    <div class={kvRow}>
      <span class="dim">{t("spec.kind")}</span>
      <div class="flex gap-1">
        <button
          class={`px-2.5 py-1 min-w-12 ${config.advanced.spec_kind === "off" ? "primary" : ""}`}
          onclick={() => { if (!config) return; config.advanced.spec_kind = "off"; saveAdvanced(); }}
        >{t("spec.off")}</button>
        <button
          class={`px-2.5 py-1 min-w-12 ${config.advanced.spec_kind === "lookup" ? "primary" : ""}`}
          onclick={() => { if (!config) return; config.advanced.spec_kind = "lookup"; saveAdvanced(); }}
        >{t("spec.lookup")}</button>
        <button
          class={`px-2.5 py-1 min-w-12 ${config.advanced.spec_kind === "mtp" ? "primary" : ""}`}
          onclick={() => { if (!config) return; config.advanced.spec_kind = "mtp"; saveAdvanced(); }}
        >{t("spec.mtp")}</button>
      </div>
    </div>
    <div class={ctxHint}>
      {t("spec.hint.kind")} <code class={inlineCode}>LUMEN_SPEC</code>.
    </div>

    <div class={kvRow}>
      <span class="dim">{t("spec.draftK")}</span>
      <input
        type="number"
        min="1"
        max="8"
        step="1"
        bind:value={config.advanced.spec_draft_n_max}
        onchange={saveAdvanced}
        disabled={config.advanced.spec_kind === "off"}
      />
    </div>
    <div class={ctxHint}>
      {t("spec.hint.draftK")} <code class={inlineCode}>LUMEN_SPEC_K</code>.
    </div>
  </section>
  {/if}

  {/if}

  {#if activeTab === "main"}
  <!-- MODELS -->
  <section class="{cardBase} col-span-3">
    <h2 class={cardH2}>{t("models.title")}</h2>
    <div class="grid grid-cols-2 gap-x-3 gap-y-1.5 mb-3.5">
      {#each visibleModels as m}
        {@const needsUpdate = outdatedModels.has(m.id)}
        {@const isActive = config?.active_model === m.id}
        {@const dl = downloadByRepo.get(m.id)}
        {@const isDownloading = !!dl && dl.active}
        {@const dlTotal = (catalog.recommended.find((x) => x.id === m.id)?.approx_size_gb ?? 0) * 1024 ** 3 || (dl?.total ?? 0)}
        {@const dlPct = dl && dlTotal > 0 ? Math.min(100, (dl.downloaded / dlTotal) * 100) : 0}
        {@const isBroken = !m.ready && !isDownloading}
        <div
          class={`grid grid-cols-[18px_minmax(0,1fr)_90px_auto_auto] items-center gap-3 px-2.5 py-2 rounded-md bg-panel-2 border hover:border-border ${
            !m.supported ? "opacity-55" : ""
          } ${
            isDownloading ? "border-accent shadow-[0_0_0_1px_var(--color-accent)_inset] bg-accent/[0.06]" :
            isBroken ? "border-err shadow-[0_0_0_1px_var(--color-err)_inset] bg-err/10" :
            needsUpdate && isActive ? "border-warn shadow-[0_0_0_1px_var(--color-warn)_inset] bg-warn/15" :
            needsUpdate ? "border-warn bg-warn/10" :
            isActive ? "border-accent shadow-[0_0_0_1px_var(--color-accent)_inset] bg-accent/[0.06]" :
            "border-transparent"
          }`}
        >
          <span class="mono text-ok font-bold">{isActive ? "✓" : ""}</span>
          <div class="min-w-0 flex flex-col gap-0.5">
            <div class="mono overflow-hidden text-ellipsis whitespace-nowrap text-[13px]">{m.id}</div>
            {#if isDownloading}
              <div class="text-[11px] overflow-hidden text-ellipsis whitespace-nowrap text-accent">
                {t("models.downloading.label")}{#if dl && dlTotal > 0} {dlPct.toFixed(0)}% · {bytes(dl.downloaded)} / {bytes(dlTotal)}{:else if dl} {bytes(dl.downloaded)}…{/if}
              </div>
              <div class="h-1 w-full bg-panel rounded-sm overflow-hidden mt-0.5">
                <div class="h-full bg-accent transition-[width] duration-300" style={`width: ${dlPct}%`}></div>
              </div>
            {:else if isBroken}
              <div class="text-[11px] overflow-hidden text-ellipsis whitespace-nowrap text-err">{t("models.broken.label")}</div>
            {:else if needsUpdate}
              <div class="text-[11px] overflow-hidden text-ellipsis whitespace-nowrap text-warn">{t("models.outdated.label")}</div>
            {:else if m.label}
              <div class="text-[11px] overflow-hidden text-ellipsis whitespace-nowrap text-text-dim">{m.label}</div>
            {:else if !m.supported}
              <div class="text-[11px] overflow-hidden text-ellipsis whitespace-nowrap text-warn">{t("models.unsupported.label")}</div>
            {/if}
          </div>
          <span class="mono text-text-dim text-right text-xs">{bytes(m.size_bytes)}</span>
          {#if isDownloading}
            <button disabled title={t("models.downloading.label")}
            >{dl && dlTotal > 0 ? `${dlPct.toFixed(0)}%` : t("action.downloading")}</button>
          {:else if isBroken}
            <button
              class="primary"
              onclick={() => repairModel(m.id)}
              title={t("models.action.title.redownload")}
            >{t("action.redownload")}</button>
          {:else if needsUpdate}
            <button
              class="primary"
              onclick={() => updateOutdated(m.id)}
              title={t("models.action.title.update")}
            >{t("action.update")}</button>
          {:else}
            <button
              onclick={() => setActive(m.id)}
              disabled={!m.supported}
              title={!m.supported
                ? t("models.action.title.unsupported")
                : isActive
                  ? t("models.action.title.deselect")
                  : ""}
            >{isActive ? t("action.deselect") : t("action.use")}</button>
          {/if}
          <button class="danger" onclick={() => removeModel(m.id)}>{t("action.delete")}</button>
        </div>
      {/each}
      {#if visibleModels.length === 0 && models.length > 0}
        <p class="dim col-span-full m-0">{t("models.empty.unsupported")}</p>
      {:else if models.length === 0}
        <p class="dim col-span-full m-0">{t("models.empty.none")}</p>
      {/if}
    </div>
    {#if systemInfo}
      <div class="dim mono text-[11px] mb-1.5">
        {t("models.thisMac")} <b class="text-text">{systemInfo.ram_gb} {t("models.thisMac.ramSuffix")}</b> ({systemInfo.arch}) {t("models.thisMac.overflow")}
      </div>
    {/if}
    <div class="grid grid-cols-[minmax(0,1fr)_auto] gap-2.5">
      <select bind:value={selectedRecommend}>
        <option value="" disabled>{t("models.picker.placeholder")}</option>
        {#each availableRecommended as r}
          {@const fits = recFits(r)}
          <option value={r.id}>
            {fits ? "" : "⚠ "}{r.gated ? "🔒 " : ""}{r.label} · {r.approx_size_gb}GB · ≥{r.min_ram_gb}GB RAM
          </option>
        {/each}
        {#if availableRecommended.length === 0}
          <option value="" disabled>{t("models.picker.allDownloaded")}</option>
        {/if}
      </select>
      <button
        class="primary"
        onclick={startDownload}
        disabled={!selectedRecommend || accessBlocksDownload}
        title={accessBlocksDownload ? t("models.access.downloadBlocked") : ""}
      >{t("action.download")}</button>
    </div>
    {#if selectedRecommend}
      {@const r = catalog.recommended.find((x) => x.id === selectedRecommend)}
      {#if r}
        {#if r.gated}
          <div class="mt-1.5 text-[11px]">
            <span class="text-warn" title={t("models.access.badgeTitle")}>{t("models.access.badge")}</span>
          </div>
        {/if}
        {#if r.gated && access?.id === r.id}
          {@const res = access.result}
          <div class="mt-2 flex flex-col gap-1.5 rounded-md border border-border bg-panel-2 px-3 py-2 text-[11px] leading-normal">
            {#if res === null}
              <div class="dim">{t("models.access.checking")}</div>
            {:else}
              {#if res.state === "allowed"}
                <div class="text-ok">{t("models.access.allowed")}</div>
              {:else if res.state === "no_token"}
                <div class="text-warn">{t("models.access.noToken")}</div>
              {:else if res.state === "invalid_token"}
                <div class="text-err">{t("models.access.invalidToken")}</div>
              {:else if res.state === "terms_not_accepted"}
                <div class="text-warn">{t("models.access.termsNotAccepted")}</div>
              {:else if res.state === "not_found"}
                <div class="text-warn">{t("models.access.notFound")}</div>
              {:else}
                <div class="dim">{t("models.access.unreachable")}</div>
              {/if}
              {#if res.account || res.token_source}
                <div class="dim mono">
                  {#if res.account}{t("models.access.account")} <b class="text-text">{res.account}</b>{/if}
                  {#if res.account && res.token_source} · {/if}
                  {#if res.token_source}{t("models.access.tokenFrom")} {res.token_source}{/if}
                </div>
              {/if}
              <div class="flex flex-wrap gap-2">
                {#if res.state !== "allowed"}
                  <button onclick={() => openHub("/settings/tokens")}>{t("models.access.createToken")}</button>
                {/if}
                <button onclick={() => openHub(`/${r.id}`)}>{t("models.access.openModelPage")}</button>
                <button onclick={() => void checkAccess(r.id)}>{t("models.access.recheck")}</button>
              </div>
            {/if}
          </div>
        {/if}
        <div class="dim mt-1.5 text-[11px] leading-normal">{r.notes}</div>
      {/if}
    {/if}
    {#if downloads.size > 0}
      <div class="mt-2 flex flex-col gap-1">
        {#each [...downloads.entries()] as [key, p]}
          {@const pct = p.total_bytes && p.total_bytes > 0 ? Math.min(100, (p.downloaded_bytes / p.total_bytes) * 100) : 0}
          {@const fname = key.split("/").pop()}
          <div class="flex flex-col gap-0.5">
            <div class="mono grid grid-cols-[16px_minmax(0,1fr)_auto] text-[11px] gap-1.5 items-baseline">
              <span class={p.done ? "text-ok" : "text-accent"}>{p.done ? "✓" : "…"}</span>
              <span class="overflow-hidden text-ellipsis whitespace-nowrap" title={key}>{fname}</span>
              <span class="dim whitespace-nowrap">{p.total_bytes && p.total_bytes > 0 ? `${bytes(p.downloaded_bytes)} / ${bytes(p.total_bytes)} · ${pct.toFixed(0)}%` : bytes(p.downloaded_bytes)}</span>
            </div>
            {#if !p.done && p.total_bytes && p.total_bytes > 0}
              <div class="h-1 w-full bg-panel rounded-sm overflow-hidden">
                <div class="h-full bg-accent transition-[width] duration-300" style={`width: ${pct}%`}></div>
              </div>
            {/if}
          </div>
        {/each}
      </div>
    {/if}
    {#if catalog && catalog.embeddings.length > 0}
      {@const activeEmb = config?.server.embedding_model_id ?? null}
      {@const embDownloaded = activeEmb ? models.some((m) => m.id === activeEmb) : false}
      <div class="mt-3 pt-2.5 border-t border-border flex flex-wrap items-center gap-x-2 gap-y-1 text-xs">
        <span class="dim">{t("models.embedding.label")}</span>
        {#if !activeEmb}
          <span class="dim">{t("models.embedding.disabled")}</span>
        {:else if embDownloaded}
          <span class="mono text-ok">✓</span>
          <span class="mono">{activeEmb}</span>
        {:else}
          <span class="mono text-warn">⚠</span>
          <span class="mono">{activeEmb}</span>
          <span class="text-warn text-[11px]">{t("models.embedding.autoFetched")}</span>
        {/if}
        <span class="dim ml-auto text-[11px]">{t("models.embedding.pickHint")}</span>
      </div>
    {/if}
  </section>

  <!-- IMAGE MODELS (text-to-image / diffusion) -->
  {#if imageModels.length > 0}
  <section class="{cardBase} col-span-3">
    <h2 class={cardH2}>{t("imageModels.title")} <span class="dim">{t("imageModels.titleHint")}</span></h2>
    <div class="flex flex-col gap-2">
      {#each imageModels as im}
        {@const isActive = config?.active_image_model === im.id}
        {@const fits = !systemInfo || im.min_ram_gb <= systemInfo.ram_gb}
        <div
          class={`image-card relative overflow-hidden flex flex-col gap-1.5 px-3 py-2.5 rounded-md bg-panel-2 border ${
            isActive
              ? "border-accent shadow-[0_0_0_1px_var(--color-accent)_inset] bg-accent/6"
              : "border-transparent hover:border-border"
          }`}
        >
          <!-- Diagonal corner ribbon marking this as an image / diffusion model -->
          <span class="image-ribbon" aria-hidden="true">{t("imageModels.badge")}</span>
          <div class="flex items-center gap-2 pl-5">
            <span class="mono text-ok font-bold w-4">{isActive ? "✓" : ""}</span>
            <div class="min-w-0 flex-1">
              <div class="text-[13px] text-text">{im.label}</div>
              <div class="dim mono text-[11px]">{im.id} · {im.approx_size_gb}GB · ≥{im.min_ram_gb}GB RAM</div>
            </div>
            <button
              class={isActive ? "" : "primary"}
              onclick={() => setActive(im.id)}
              title={isActive
                ? t("imageModels.action.title.deselect")
                : fits
                  ? ""
                  : t("imageModels.action.title.overBudget")}
            >{isActive ? t("imageModels.active") : t("action.use")}</button>
          </div>
          {#if !fits}
            <div class="text-warn text-[11px] leading-normal">⚠ {t("imageModels.overBudget")}</div>
          {/if}
          <div class="dim text-[11px] leading-normal">{im.notes}</div>
        </div>
      {/each}
    </div>
    {#if activeImageModelId != null && status.state !== "running"}
      <div class="dim mt-2.5 text-[11px] leading-normal">{t("imageModels.startHint")}</div>
    {/if}
  </section>
  {/if}

  <!-- SERVER -->
  <section class="{cardBase} col-span-3">
    <h2 class={cardH2}>{t("server.title")}</h2>
    {#if config}
      <div class={sectionGrid}>
      <div class={kvRow}>
        <span class="dim">{t("server.cors")}</span>
        <select
          value={config.server.cors}
          onchange={(e) => {
            if (!config) return;
            const v = (e.target as HTMLSelectElement).value as CorsMode;
            config.server.cors = v;
            // Host binding follows CORS scope by default — most users don't
            // need them independent. `off` lets the user pin a specific IP.
            if (v === "localhost") config.server.host = "127.0.0.1";
            else if (v === "all") config.server.host = "0.0.0.0";
            saveServer();
          }}
        >
          <option value="off">{t("server.cors.off")}</option>
          <option value="localhost">{t("server.cors.localhost")}</option>
          <option value="all">{t("server.cors.all")}</option>
        </select>
      </div>
      <div class={kvRow}>
        <span class="dim">{t("server.host")}</span>
        <input
          type="text"
          bind:value={config.server.host}
          disabled={config.server.cors !== "off"}
          onchange={saveServer}
          title={config.server.cors === "off" ? t("server.host.title.pin") : t("server.host.title.auto")}
        />
      </div>
      <div class={kvRow}>
        <span class="dim">{t("server.port")}</span>
        <input type="number" min="1" max="65535" bind:value={config.server.port} onchange={saveServer} />
      </div>
      <div class={kvRow}>
        <span class="dim">{t("server.apiKey")}</span>
        <span class="dim text-[11px] italic">{t("server.apiKey.hint")}</span>
      </div>
      <div class={kvRow}>
        <span class="dim">{t("server.launchAtLogin")}</span>
        <label class={toggleLabel}>
          <input
            class="w-3.5 h-3.5 m-0 accent-accent"
            type="checkbox"
            checked={launchAtLogin}
            disabled={savingStartup || switching}
            onchange={(e) => toggleLaunchAtLogin(e.currentTarget)}
          />
          <span class="dim">{t("server.launchAtLogin.hint")}</span>
        </label>
      </div>
      <div class={kvRow}>
        <span class="dim">{t("server.autoStart")}</span>
        <label class={toggleLabel}>
          <input
            class="w-3.5 h-3.5 m-0 accent-accent"
            type="checkbox"
            checked={config.server.auto_start_server}
            disabled={savingStartup || switching}
            onchange={(e) => saveAutoStartServer(e.currentTarget)}
          />
          <span class="dim">{t("server.autoStart.hint")}</span>
        </label>
      </div>

      <div id="memory-settings" class="col-span-full mt-4 border-t border-border pt-4">
        {@render allowance()}
      </div>
      {#if !automatic}
      <h3 class="{cardSection} {colSpanFull}">
        {t("server.memory.title")} <span class="dim">{t("server.memory.titleHint")}</span>
        {#if systemInfo}
          <span class={ramTunedHint}>
            · {t("server.memory.systemDefault")} {systemInfo.ram_gb} GB
            ({systemInfo.recommended.wired_limit_gb.toFixed(3)}/{systemInfo.recommended.cache_limit_gb.toFixed(3)}/{systemInfo.recommended.memory_limit_gb.toFixed(3)} GB)
          </span>
          <button class={resetMemBtn} onclick={resetMemoryCaps}>{t("action.reset")}</button>
        {/if}
      </h3>
      <details class="mem-explainer {colSpanFull} my-0.5 mb-1.5 text-xs">
        <summary class="dim cursor-pointer list-none py-1">{t("server.memory.explainer")}</summary>
        <div class="dim py-1.5 pb-1 leading-relaxed">
          {t("server.memory.explainer.intro")}
          <ul class="mt-1.5 pl-4.5 list-disc">
            <li class="mb-1">{t("server.memory.explainer.wired")}</li>
            <li class="mb-1">{t("server.memory.explainer.cache")}</li>
            <li class="mb-1">{t("server.memory.explainer.memory")}</li>
          </ul>
        </div>
      </details>
      <div class={kvRow}>
        <span class="dim">{t("server.memory.wired")}</span>
        <div class="flex items-center gap-2">
          <input
            class="flex-1"
            type="number"
            placeholder={recommendedWiredLabel ?? String(systemInfo?.recommended.wired_limit_gb ?? 28)}
            value={config.server.wired_limit_gb ?? ""}
            oninput={(e) => {
              if (!config) return;
              const v = (e.target as HTMLInputElement).value;
              config.server.wired_limit_gb = v === "" ? null : Number(v);
            }}
            onchange={saveServer}
          />
          {#if activeModel && config.server.wired_limit_gb == null}
            <span class="dim mono text-[11px] whitespace-nowrap" title={t("server.memory.wired.titleHint")}>
              = {Math.round(activeModel.size_bytes / 1024 ** 2).toLocaleString()} MB
            </span>
          {/if}
        </div>
      </div>
      <div class={kvRow}>
        <span class="dim">{t("server.memory.cache")}</span>
        <input
          type="number"
          placeholder={String(systemInfo?.recommended.cache_limit_gb ?? 8)}
          value={config.server.cache_limit_gb ?? ""}
          oninput={(e) => {
            if (!config) return;
            const v = (e.target as HTMLInputElement).value;
            config.server.cache_limit_gb = v === "" ? null : Number(v);
          }}
          onchange={saveServer}
        />
      </div>
      <div class={kvRow}>
        <span class="dim">{t("server.memory.memory")}</span>
        <input
          type="number"
          placeholder={String(systemInfo?.recommended.memory_limit_gb ?? 32)}
          value={config.server.memory_limit_gb ?? ""}
          oninput={(e) => {
            if (!config) return;
            const v = (e.target as HTMLInputElement).value;
            config.server.memory_limit_gb = v === "" ? null : Number(v);
          }}
          onchange={saveServer}
        />
      </div>
      {/if}
      </div>
    {/if}
  </section>

  <!-- IMAGE GENERATION PANEL — only when a diffusion model is active and the
       server is running in image mode (serves POST /v1/images/generations). -->
  {#if imagePanelVisible && activeImageModelId}
    <ImagePanel modelId={activeImageModelId} />
  {/if}

  {/if}

  {#if activeTab === "debug"}
  <!-- DEBUG / power-user knobs (A/B testing, loader overrides) -->
  <section class="{cardBase} col-span-3">
    <h2 class={cardH2}>{t("debug.title")} <span class="dim">{t("debug.titleHint")}</span></h2>
    {#if config}
      <p class="dim m-0 mb-3 px-3 py-2 bg-panel-2 rounded-[5px] text-xs leading-normal">
        {t("debug.intro")}
      </p>
      <div class={sectionGrid}>
        <h3 class="{cardSection} {colSpanFull}">{t("debug.memoryBypass")}</h3>
        <div class={kvRow}>
          <span class="dim">{t("debug.memoryBypass.label")}</span>
          <label class={toggleLabel}>
            <input class="w-3.5 h-3.5 m-0 accent-accent" type="checkbox" bind:checked={config.server.disable_wired_limit} onchange={saveServer} />
            <span class="dim">{t("debug.memoryBypass.hint")}</span>
          </label>
        </div>

        <h3 class="{cardSection} {colSpanFull}">{t("debug.loader")}</h3>
        <div class={kvRow}>
          <span class="dim">{t("debug.weightsDir")}</span>
          <input
            type="text"
            placeholder={t("debug.weightsDir.placeholder")}
            value={config.server.local_model_dir ?? ""}
            oninput={(e) => {
              if (!config) return;
              const v = (e.target as HTMLInputElement).value;
              config.server.local_model_dir = v === "" ? null : v;
            }}
            onchange={saveServer}
          />
        </div>
        <div class={kvRow}>
          <span class="dim">{t("debug.skipWarmup")}</span>
          <label class={toggleLabel}>
            <input class="w-3.5 h-3.5 m-0 accent-accent" type="checkbox" bind:checked={config.server.skip_warmup} onchange={saveServer} />
            <span class="dim">{t("debug.skipWarmup.hint")}</span>
          </label>
        </div>
      </div>
    {/if}
  </section>
  {/if}

  {#if activeTab === "api"}
  <!-- API (OpenAI / Claude tabs) -->
  <section class="{cardBase} col-span-3">
    {#if config}
      <ApiTabs
        {config}
        {status}
        {catalog}
        {models}
        {systemInfo}
        {downloads}
        onEmbeddingChange={(v) => {
          if (!config) return;
          config.server.embedding_model_id = v;
          saveServer();
        }}
        onApiKeyChange={(v) => {
          if (!config) return;
          config.server.api_key = v;
          saveServer();
        }}
        onDownloadEmbedding={async (id) => {
          try {
            await api.downloadModel(id, null);
          } catch (e) {
            statusMessage = `Embedding download failed: ${e}`;
          }
        }}
        onDeleteEmbedding={deleteEmbedding}
      />
    {/if}
  </section>

  {/if}

  {#if activeTab === "language"}
  <!-- LANGUAGE picker. Persisted to localStorage by `i18n.svelte.ts`; switch
       takes effect immediately because every translated string reads
       `i18n.locale` reactively. -->
  <section class="{cardBase} col-span-3">
    <h2 class={cardH2}>{t("language.title")}</h2>
    <p class="dim m-0 mb-3 px-3 py-2 bg-panel-2 rounded-[5px] text-xs leading-normal">
      {t("language.note")}
    </p>
    <h3 class={cardSection}>{t("language.choose")}</h3>
    <div class="flex flex-col gap-1 mt-1">
      {#each Object.entries(LOCALE_LABELS) as [code, label]}
        <label class="flex items-center gap-2 px-2.5 py-2 rounded-md bg-panel-2 cursor-pointer hover:border-border border border-transparent">
          <input
            type="radio"
            name="locale"
            value={code}
            checked={i18n.locale === code}
            onchange={() => i18n.set(code as Locale)}
            class="w-3.5 h-3.5 m-0 accent-accent"
          />
          <span>{label}</span>
          <span class="dim mono text-[11px] ml-auto">{code}</span>
        </label>
      {/each}
    </div>
  </section>
  {/if}

</main>

<!-- ── Delete confirmation modal ─────────────────────────────────
     Used by both the chat-model row Delete buttons and the embedding
     picker's Delete button. Backdrop click + Esc dismiss. -->
{#if confirmDel}
  <div
    class="fixed inset-0 z-100 flex items-center justify-center bg-black/55 backdrop-blur-sm"
    onclick={cancelConfirmedDelete}
    onkeydown={(e) => { if (e.key === "Escape") cancelConfirmedDelete(); }}
    role="presentation"
  >
    <div
      class="bg-panel border border-border rounded-xl shadow-[0_8px_32px_rgba(0,0,0,0.5)] p-5 min-w-105 max-w-135"
      onclick={(e) => e.stopPropagation()}
      onkeydown={(e) => e.stopPropagation()}
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-del-title"
      tabindex="-1"
    >
      <h3 id="confirm-del-title" class="m-0 mb-2.5 text-sm font-semibold text-text">
        {confirmDel.kind === "embedding" ? t("confirm.delete.embedding.title") : t("confirm.delete.chat.title")}
      </h3>
      <p class="mb-1.5 text-[13px] text-text leading-normal break-all">
        <span class="mono text-accent">{confirmDel.id}</span>
      </p>
      <p class="mb-4 text-xs text-text-dim leading-[1.55]">
        {t("confirm.delete.warning")}{confirmDel.kind === "embedding" && config && config.server.embedding_model_id === confirmDel.id ? t("confirm.delete.embedding.activeNote") : ""}
      </p>
      <div class="flex justify-end gap-2">
        <button onclick={cancelConfirmedDelete} disabled={confirmDelBusy}>{t("action.cancel")}</button>
        <button class="danger" onclick={performConfirmedDelete} disabled={confirmDelBusy}>
          {confirmDelBusy ? t("confirm.delete.busy") : t("action.delete")}
        </button>
      </div>
    </div>
  </div>
{/if}

<!-- ── Prompt-too-large / OOM-guard modal ────────────────────────
     Triggered by the server's `[mlx-guard] PROMPT_REJECTED` log line
     (parsed in onLog). Explains the cause + recommended settings.
     Backdrop click + Esc dismiss. -->
{#if oomError}
  <div
    class="fixed inset-0 z-100 flex items-center justify-center bg-black/55 backdrop-blur-sm"
    onclick={() => (oomError = null)}
    onkeydown={(e) => { if (e.key === "Escape") oomError = null; }}
    role="presentation"
  >
    <div
      class="bg-panel border border-border rounded-xl shadow-[0_8px_32px_rgba(0,0,0,0.5)] p-5 min-w-105 max-w-150"
      onclick={(e) => e.stopPropagation()}
      onkeydown={(e) => e.stopPropagation()}
      role="dialog"
      aria-modal="true"
      aria-labelledby="oom-title"
      tabindex="-1"
    >
      <h3 id="oom-title" class="m-0 mb-2.5 text-sm font-semibold text-err">
        {t("oom.title")}
      </h3>
      <p class="mb-3 text-xs text-text-dim leading-[1.55]">
        {t("oom.body")}
      </p>
      <!-- token figures (locale-neutral) -->
      <div class="mb-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-xs">
        <span class="text-text-dim">{t("oom.label.prompt")}</span>
        <span class="mono text-err">{oomError.promptTokens.toLocaleString()} tok</span>
        <span class="text-text-dim">{t("oom.label.limit")}</span>
        <span class="mono text-text">{oomError.effectiveCap.toLocaleString()} tok</span>
        {#if oomError.maxCtx !== null}
          <span class="text-text-dim">{t("oom.label.context")}</span>
          <span class="mono text-text">{oomError.maxCtx.toLocaleString()} tok</span>
        {/if}
      </div>
      <h4 class="m-0 mb-1.5 text-xs font-semibold text-text">
        {t("oom.recommend.title")}
      </h4>
      <ul class="mb-4 pl-4 list-disc text-xs text-text-dim leading-[1.55] flex flex-col gap-1">
        <li>{t("oom.recommend.trim")}</li>
        <li>{t("oom.recommend.ctx")}</li>
        <li>{t("oom.recommend.kv")}</li>
        <li>{t("oom.recommend.calc")}</li>
      </ul>
      <div class="flex justify-end gap-2">
        <button onclick={() => (oomError = null)}>{t("oom.action.dismiss")}</button>
        <button
          class="primary"
          onclick={() => { showTab("tuning"); oomError = null; }}
        >
          {t("oom.action.tuning")}
        </button>
      </div>
    </div>
  </div>
{/if}

<!-- ── Footer panel: logs + env overrides ──────────────────────── -->
{#if !simple || doctorOpen}
<footer class="border-t border-border bg-panel flex flex-col fixed left-0 right-0 bottom-0 z-8">
  {#if logsOpen}
    <div
      bind:this={logsContainer}
      onscroll={onLogsScroll}
      class="{panelScroll} mono px-4 py-1.5 pb-2.5 text-xs"
    >
      <!-- Virtualization via `content-visibility: auto`: the browser
           skips layout + paint for off-screen entries even though all
           ${LOG_MAX_LINES} live in the DOM. `contain-intrinsic-size`
           gives a per-line estimate so scrollbar height stays stable
           before items are first measured. Combined with the 2000-line
           cap this keeps the panel responsive on multi-hour sessions. -->
      {#each logs as l}
        <div
          class={`whitespace-pre-wrap break-all ${l.stream === "stderr" ? "text-[#d6b9ff]" : "text-text-dim"}`}
          style="content-visibility: auto; contain-intrinsic-size: auto 18px;"
        >{l.line}</div>
      {/each}
      {#if logs.length === 0}
        <div class="dim">{t("footer.logs.empty")}</div>
      {/if}
    </div>
  {/if}
  {#if envOpen && config}
    <div class={panelScroll}>
      <EnvOverrides
        value={config.env_overrides}
        typedKeys={typedEnvKeys}
        onSave={saveEnvOverrides}
        flashNextActive={flashNextEnabled}
      />
    </div>
  {/if}
  {#if doctorOpen}
    <div class={panelScroll}>
      <DoctorPanel
        report={doctorReport}
        onReport={(r) => (doctorReport = r)}
        flashStatus={flashStatus}
        {builds}
        onBuild={startBuild}
        onCancelBuild={cancelBuild}
        onProbed={refreshFlashStatus}
      />
    </div>
  {/if}
  {#if updateOpen}
    <div class={panelScroll}>
      <UpdatePanel serverRunning={status.state === "running" || status.state === "starting"} />
    </div>
  {/if}
  {#if simple}
    <button class="self-end" onclick={() => showDoctor(false)}>{t("action.close")}</button>
  {:else}
  <div class="flex items-center h-9 shrink-0 border-t border-border bg-panel">
    <button
      class={`${footerTabBase} ${logsOpen ? footerTabActive : ""}`}
      onclick={() => {
        logsOpen = !logsOpen;
        if (logsOpen) {
          envOpen = false;
          doctorOpen = false;
          updateOpen = false;
        }
      }}
    >
      {t("footer.logs")} {logsOpen ? "▾" : "▸"} <span class="dim mono">({logs.length})</span>
    </button>
    <button
      class={`${footerTabBase} ${envOpen ? footerTabActive : ""}`}
      onclick={() => {
        envOpen = !envOpen;
        if (envOpen) {
          logsOpen = false;
          doctorOpen = false;
          updateOpen = false;
        }
      }}
    >
      {t("footer.env")} {envOpen ? "▾" : "▸"}
      <span class="dim mono">({config ? Object.keys(config.env_overrides).length : 0})</span>
    </button>
    <button
      class={`${footerTabBase} ${doctorOpen ? footerTabActive : ""}`}
      onclick={() => showDoctor(!doctorOpen)}
    >
      {t("footer.doctor")} {doctorOpen ? "▾" : "▸"}
      {#if doctorReport}
        <span class="dim mono">
          ({doctorCounts.pass}✓{doctorCounts.warn > 0 ? ` ${doctorCounts.warn}!` : ""}{doctorCounts.fail > 0 ? ` ${doctorCounts.fail}✗` : ""})
        </span>
      {/if}
    </button>
    <button
      class={`${footerTabBase} ${updateOpen ? footerTabActive : ""}`}
      onclick={() => {
        updateOpen = !updateOpen;
        if (updateOpen) {
          logsOpen = false;
          envOpen = false;
          doctorOpen = false;
        }
      }}
    >
      {t("footer.update")} {updateOpen ? "▾" : "▸"}
    </button>
  </div>
  {/if}
</footer>
{/if}

<style>
  .dashboard .speed-card {
    background: transparent;
    padding: 0 8px 0 0;
    text-align: left;
    border: 0;
    border-right: 1px solid var(--border);
    border-radius: 0;
  }
  .speed-card:hover strong { color: var(--accent); }
  .speed-card:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  @media (max-height: 800px) {
    main.simple { padding-block: 12px; }
    .dashboard { gap: 12px; }
    .dashboard > section { padding-block: 12px; }
    .dashboard > section:first-child { min-height: 0; }
  }
  @media (max-height: 720px) {
    main.simple { padding-block: 8px; }
    .dashboard { gap: 8px; }
    .dashboard > section { padding-block: 8px; }
    .dashboard .power-icon { width: 64px; }
    .dashboard > section:last-child > label { padding-block: 4px; }
    .dashboard > section:nth-last-child(2) > div:first-child { margin-bottom: 4px; }
    .dashboard .gpu-row { margin-top: 4px; padding-top: 4px; }
    .dashboard .gpu-row + p { margin-top: 4px; }
  }

  @media (max-height: 639px) {
    main.simple { padding-block: 4px; }
  }

  [data-state="running"] { --status-color: var(--ok); }
  [data-state="starting"] { --status-color: var(--accent); }
  [data-state="crashed"] { --status-color: var(--err); }
  /* Keep the glyph upright while the color layer turns behind it. */
  .power-icon {
    flex: none;
    width: 80px;
    aspect-ratio: 1;
    mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 80 80' fill='none' stroke='currentColor'%3E%3Ccircle cx='40' cy='40' r='38' stroke-dasharray='1 4' stroke-width='3'/%3E%3Ccircle cx='40' cy='40' r='31' fill='currentColor' fill-opacity='.09' stroke-opacity='.25'/%3E%3Cpath d='M40 24v16M31 29a15 15 0 1 0 18 0' stroke-width='3' stroke-linecap='round'/%3E%3C/svg%3E") center / contain no-repeat;
  }
  .power-icon::before {
    content: "";
    display: block;
    width: 100%;
    aspect-ratio: 1;
    border-radius: 50%;
    background: var(--status-color, var(--accent));
  }
  :is([data-state="running"], [data-state="starting"]) h1 {
    width: fit-content;
    color: var(--status-color);
  }
  @media (prefers-reduced-motion: no-preference) and (forced-colors: none) {
    @supports (background-clip: text) and (color: color-mix(in srgb, currentColor, white)) {
      :is([data-state="running"], [data-state="starting"]) {
        --status-cycle: 4s linear infinite;
        --status-stops:
          var(--status-color) 0%,
          color-mix(in srgb, var(--status-color) 80%, var(--text)) 28%,
          color-mix(in srgb, var(--status-color) 25%, var(--text)) 46%,
          var(--status-color) 72%,
          var(--status-color) 100%;
      }
      :is([data-state="running"], [data-state="starting"]) .power-icon::before {
        background-image: conic-gradient(var(--status-stops));
        animation: power-flow var(--status-cycle);
      }
      :is([data-state="running"], [data-state="starting"]) h1 {
        background-image: linear-gradient(90deg, var(--status-stops));
        background-size: 200% 100%;
        background-clip: text;
        color: transparent;
        animation: status-flow var(--status-cycle);
      }
    }
  }
  @keyframes power-flow {
    to { transform: rotate(1turn); }
  }
  @keyframes status-flow {
    to { background-position: -200% 0; }
  }
  .mode-switch {
    display: inline-flex;
    padding: 4px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .mode-switch button {
    background: transparent;
    border: 0;
    color: var(--text-dim);
    font-size: 13px;
    font-weight: 600;
    padding: 4px 16px;
  }
  .mode-switch button:hover { color: var(--text); }
  .mode-switch button[aria-pressed="true"] {
    background: var(--panel-2);
    color: var(--accent);
  }

  nav button, button.link {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    background: transparent;
    border: 0;
    color: var(--text-dim);
    padding: 12px 16px;
    border-radius: 0;
  }
  nav button:hover, button.link:hover { color: var(--text); }
  nav button[aria-current] {
    box-shadow: inset 0 -2px var(--accent);
    color: var(--accent);
    font-weight: 600;
  }
  button.link { color: var(--accent); padding: 4px 0; }
  button.launch {
    padding: 12px 24px;
    border-radius: 8px;
    font-weight: 600;
  }
  button.launch:not(.danger) { background: var(--accent); color: var(--bg); }
  button.launch:hover { filter: brightness(1.1); }
  .startup {
    appearance: none;
    width: 38px;
    height: 22px;
    border-radius: 16px;
    flex-shrink: 0;
    background: var(--border);
    cursor: pointer;
    padding: 3px;
  }
  .startup::after {
    content: "";
    display: block;
    width: 16px;
    height: 16px;
    background: var(--text);
    border-radius: 50%;
  }
  .startup:checked { background: var(--accent); }
  .startup:checked::after { transform: translateX(16px); background: var(--bg); }
  .startup:disabled { opacity: .6; }
  .unsupported, .unsupported .startup { cursor: not-allowed; }
  .startup:focus-visible, #home-model:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  /* Tooltip portal: appended to <body> by the `tooltip` action so it
     escapes ancestor overflow / stacking clipping. Must be :global() since
     the element lives outside this component's scoped CSS. */
  :global(.tooltip-portal) {
    position: fixed;
    max-width: 280px;
    padding: 8px 10px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--text);
    font-size: 11px;
    line-height: 1.45;
    text-align: left;
    white-space: normal;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    pointer-events: none;
    z-index: 10000;
  }

  /* Custom `<details>` marker — pseudo-elements (`::before` and the
     webkit-specific `::-webkit-details-marker`) aren't reachable via Tailwind
     utility classes, so the "What do these mean?" Metal-memory explainer in
     the SERVER card keeps a small CSS rule here. */
  details.mem-explainer > summary::-webkit-details-marker {
    display: none;
  }
  details.mem-explainer > summary::before {
    content: "▸ ";
    color: var(--text-dim);
  }
  details.mem-explainer[open] > summary::before {
    content: "▾ ";
  }

  /* Diagonal "IMAGE" corner ribbon for text-to-image / diffusion model cards.
     Classic technique: a wide banner pinned beyond the top-left corner and
     rotated -45° so it crosses the corner at a diagonal. The parent card sets
     `position: relative; overflow: hidden;` (Tailwind `relative overflow-hidden`)
     so the banner is clipped to a neat triangle. Colors come from the app's
     accent token — no hardcoded brand values. */
  .image-ribbon {
    position: absolute;
    top: 9px;
    left: -30px;
    width: 96px;
    transform: rotate(-45deg);
    transform-origin: center;
    text-align: center;
    background: var(--accent);
    color: var(--bg);
    font-size: 8px;
    font-weight: 700;
    letter-spacing: 0.12em;
    line-height: 14px;
    text-transform: uppercase;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.45);
    pointer-events: none;
    user-select: none;
    z-index: 1;
  }

  /* When this image model is the selected / active one, brighten the ribbon
     so the active image model is unmistakably distinguished. */
  .image-card.border-accent .image-ribbon {
    background: var(--accent);
    color: var(--bg);
    box-shadow:
      0 0 0 1px var(--accent),
      0 1px 4px rgba(0, 0, 0, 0.55);
  }
</style>
