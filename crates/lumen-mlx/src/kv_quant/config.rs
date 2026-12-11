//! How the KV-quantization settings resolve: mode, bit width, group size and the prompt length
//! at which `auto` quantizes.
//!
//! Each setting has a family-neutral name (`LUMEN_KV_QUANT_MODE`, `_BITS`, `_GROUP_SIZE`,
//! `_AUTO_THRESHOLD_TOKENS`), a family's older name where it has one, and a default. The
//! neutral name wins; when both are set and disagree the result says so. An older name keeps
//! doing what it always did: the families that had them behave exactly as before when no
//! neutral name is set.
//!
//! Nothing here reads the process environment on its own: every resolver takes an
//! [`EnvSource`], so the rules are tested over plain maps.

use std::collections::HashMap;

/// `LUMEN_KV_QUANT_MODE`: `off`, `on` or `auto`.
pub const MODE_ENV: &str = "LUMEN_KV_QUANT_MODE";
/// `LUMEN_KV_QUANT_BITS`: the bit width of the quantized cache.
pub const BITS_ENV: &str = "LUMEN_KV_QUANT_BITS";
/// `LUMEN_KV_QUANT_GROUP_SIZE`: the quantization group, along the head dimension.
pub const GROUP_SIZE_ENV: &str = "LUMEN_KV_QUANT_GROUP_SIZE";
/// `LUMEN_KV_QUANT_AUTO_THRESHOLD_TOKENS`: the prompt length from which `auto` quantizes.
pub const AUTO_THRESHOLD_ENV: &str = "LUMEN_KV_QUANT_AUTO_THRESHOLD_TOKENS";

/// Group sizes the quantized cache is built and tested for.
const GROUP_SIZES: &[i32] = &[32, 64, 128];
/// The group a family quantizes with unless told otherwise.
const DEFAULT_GROUP_SIZE: i32 = 64;
/// The prompt length from which `auto` quantizes unless told otherwise.
const DEFAULT_AUTO_THRESHOLD_TOKENS: usize = 16384;

/// Off / on / auto, the shape of every KV-quantization switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantMode {
    /// Never quantize.
    Off,
    /// Always quantize.
    On,
    /// Quantize a request whose prompt reaches the auto threshold.
    Auto,
}

impl KvQuantMode {
    /// The mode a spelling names, or `None` for anything else. Case and surrounding spaces do
    /// not matter: `off`/`0`/`false`/`no`, `on`/`1`/`true`/`yes`, `auto`.
    pub fn from_spelling(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" => Some(Self::Off),
            "on" | "1" | "true" | "yes" => Some(Self::On),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// The models whose KV cache can be quantized, each with its own older settings and limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFamily {
    /// Gemma 4: 3, 4, 6 or 8 bits (4 unless told otherwise); `auto` by prompt length.
    Gemma4,
    /// Qwen 3.5: 8 bits only (at 4 the attention output drifts to cos 0.991 against bf16);
    /// the cache is built before a prompt is known, so no `auto`.
    Qwen35,
    /// Inkling 2: the eight global-layer visits only (the sliding-window ones keep a short window
    /// of bf16 rows); 4 or 8 bits, 4 and groups of 32 unless told otherwise (measured: 4-bit
    /// keys and values in groups of 32 are the one setting that saves over 1 GB at 64K tokens
    /// and costs no more than 0.2 ms on a verify block); no `auto`, as the cache is built before
    /// a prompt is known; off unless asked.
    Inkling2,
}

/// What a family allows and what its older names are.
struct Rules {
    /// Bit widths the family's cache is validated for; the first is the default.
    bits: &'static [u32],
    /// The group the family's cache quantizes with unless told otherwise.
    group_size: i32,
    /// Whether the cache can be chosen by prompt length.
    auto: bool,
    /// The family's own names for what the neutral names set.
    mode_env: Option<&'static str>,
    bits_env: Option<&'static str>,
    threshold_env: Option<&'static str>,
}

impl KvFamily {
    fn rules(self) -> Rules {
        match self {
            Self::Gemma4 => Rules {
                bits: &[4, 3, 6, 8],
                group_size: DEFAULT_GROUP_SIZE,
                auto: true,
                mode_env: Some("LUMEN_GEMMA4_QUANT_KV_MODE"),
                bits_env: Some("LUMEN_GEMMA4_QUANT_KV_BITS"),
                threshold_env: Some("LUMEN_GEMMA4_QUANT_KV_AUTO_THRESHOLD_TOKENS"),
            },
            Self::Qwen35 => Rules {
                bits: &[8],
                group_size: DEFAULT_GROUP_SIZE,
                auto: false,
                mode_env: None,
                bits_env: None,
                threshold_env: None,
            },
            Self::Inkling2 => Rules {
                bits: &[4, 8],
                group_size: 32,
                auto: false,
                mode_env: None,
                bits_env: None,
                threshold_env: None,
            },
        }
    }
}

/// Where the settings are read from.
pub trait EnvSource {
    /// The value of the variable `name`, if it is set (and text).
    fn get(&self, name: &str) -> Option<String>;
}

/// The process environment.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessEnv;

impl EnvSource for ProcessEnv {
    fn get(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

impl EnvSource for HashMap<String, String> {
    fn get(&self, name: &str) -> Option<String> {
        HashMap::get(self, name).cloned()
    }
}

/// Whether the on/off switch `name` is set to exactly `1`: how the families' old gates read.
pub fn gate_is_one(env: &dyn EnvSource, name: &str) -> bool {
    env.get(name).is_some_and(|v| v == "1")
}

/// Print `line` to stderr, unless the same line was printed before by this process: the
/// settings are read on every request, and a wrong value should be said once.
pub fn warn_once(line: &str) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    if seen
        .lock()
        .map(|mut s| s.insert(line.to_string()))
        .unwrap_or(true)
    {
        eprintln!("{line}");
    }
}

/// A resolved setting and what to tell the operator about how it was reached (nothing, or one
/// or two lines).
pub type Resolved<T> = (T, Vec<String>);

/// The mode of a family, from `MODE_ENV` first, then the family's own name, then
/// `legacy_gate`: the family's old on/off switch, asked only when no mode is set at all, where
/// it means `on`. A value that is not a spelling of a mode is `off`, and does not fall back to
/// the gate. A family without `auto` that is asked for it gets `off` and a line saying so.
pub fn resolve_mode(
    family: KvFamily,
    env: &dyn EnvSource,
    legacy_gate: impl FnOnce() -> bool,
) -> Resolved<KvQuantMode> {
    let rules = family.rules();
    let mut notes = Vec::new();
    let parse = |name: &str, raw: &str, notes: &mut Vec<String>| {
        KvQuantMode::from_spelling(raw).unwrap_or_else(|| {
            notes.push(format!("unknown {name}={raw:?}, defaulting to off"));
            KvQuantMode::Off
        })
    };
    let own_raw = rules
        .mode_env
        .and_then(|name| env.get(name).map(|v| (name, v)));
    let mode = match env.get(MODE_ENV) {
        Some(raw) => {
            let neutral = parse(MODE_ENV, &raw, &mut notes);
            if let Some((name, own_value)) = &own_raw {
                let own = KvQuantMode::from_spelling(own_value).unwrap_or(KvQuantMode::Off);
                if own != neutral {
                    notes.push(format!("{MODE_ENV}={raw:?} overrides {name}={own_value:?}"));
                }
            }
            neutral
        }
        None => match &own_raw {
            Some((name, raw)) => parse(name, raw, &mut notes),
            None if legacy_gate() => KvQuantMode::On,
            None => KvQuantMode::Off,
        },
    };
    if mode == KvQuantMode::Auto && !rules.auto {
        notes.push(format!(
            "{family:?} chooses its cache before the prompt is known: auto is not available, using off"
        ));
        return (KvQuantMode::Off, notes);
    }
    (mode, notes)
}

/// The bit width of a family, from `BITS_ENV` first, then the family's own name, then its
/// default. A number the family's cache is not validated for is the default, with a line.
pub fn resolve_bits(family: KvFamily, env: &dyn EnvSource) -> Resolved<u32> {
    let rules = family.rules();
    let default = rules.bits[0];
    let mut notes = Vec::new();
    let named = |name: &'static str| env.get(name).map(|v| (name, v));
    let own = rules.bits_env.and_then(named);
    let neutral = named(BITS_ENV);
    let pick = |entry: &Option<(&'static str, String)>, notes: &mut Vec<String>| {
        let (name, raw) = entry.as_ref()?;
        match raw.parse::<u32>().ok() {
            Some(b) if rules.bits.contains(&b) => Some(b),
            Some(b) => {
                notes.push(format!(
                    "{name}={b} is not one of {:?}, defaulting to {default}",
                    sorted(rules.bits)
                ));
                None
            }
            None => None,
        }
    };
    let own_bits = pick(&own, &mut notes);
    let neutral_bits = pick(&neutral, &mut notes);
    if let (Some((own_name, own_raw)), Some((_, neutral_raw))) = (&own, &neutral)
        && own_raw != neutral_raw
    {
        notes.push(format!(
            "{BITS_ENV}={neutral_raw:?} overrides {own_name}={own_raw:?}"
        ));
    }
    let bits = if neutral.is_some() {
        neutral_bits
    } else {
        own_bits
    };
    (bits.unwrap_or(default), notes)
}

/// The group size of a family, from `GROUP_SIZE_ENV`, else the family's own (64, or 32 for
/// Inkling 2). A group the cache is not validated for (anything but 32, 64 or 128) is the
/// family's own, with a line.
pub fn resolve_group_size(family: KvFamily, env: &dyn EnvSource) -> Resolved<i32> {
    let default = family.rules().group_size;
    let mut notes = Vec::new();
    let size = match env.get(GROUP_SIZE_ENV).and_then(|v| v.parse::<i32>().ok()) {
        Some(g) if GROUP_SIZES.contains(&g) => g,
        Some(g) => {
            notes.push(format!(
                "{GROUP_SIZE_ENV}={g} is not one of {GROUP_SIZES:?}, defaulting to {default}"
            ));
            default
        }
        None => default,
    };
    (size, notes)
}

/// The prompt length from which `auto` quantizes: `AUTO_THRESHOLD_ENV`, else the family's own
/// name, else 16,384. A number is taken as it is, never below 1; anything else is the default.
pub fn resolve_auto_threshold(family: KvFamily, env: &dyn EnvSource) -> Resolved<usize> {
    let rules = family.rules();
    let mut notes = Vec::new();
    let read = |name: &str| {
        env.get(name)
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.max(1))
    };
    let own = rules
        .threshold_env
        .and_then(|name| read(name).map(|n| (name, n)));
    let threshold = match read(AUTO_THRESHOLD_ENV) {
        Some(n) => {
            if let Some((name, own_n)) = own
                && own_n != n
            {
                notes.push(format!("{AUTO_THRESHOLD_ENV}={n} overrides {name}={own_n}"));
            }
            n
        }
        None => own.map_or(DEFAULT_AUTO_THRESHOLD_TOKENS, |(_, n)| n),
    };
    (threshold, notes)
}

fn sorted(bits: &[u32]) -> Vec<u32> {
    let mut v = bits.to_vec();
    v.sort_unstable();
    v
}

/// Everything a quantized KV cache is built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvQuantConfig {
    /// Whether, and when, the cache is quantized.
    pub mode: KvQuantMode,
    /// Bits per element.
    pub bits: u32,
    /// Elements per scale and bias, along the head dimension.
    pub group_size: i32,
    /// The prompt length from which `Auto` quantizes.
    pub auto_threshold_tokens: usize,
}

impl KvQuantConfig {
    /// All four settings of `family`, and every line the resolvers had for the operator.
    /// `legacy_gate` is the family's old on/off switch (see [`resolve_mode`]).
    pub fn resolve(
        family: KvFamily,
        env: &dyn EnvSource,
        legacy_gate: impl FnOnce() -> bool,
    ) -> Resolved<Self> {
        let (mode, mut notes) = resolve_mode(family, env, legacy_gate);
        let (bits, n) = resolve_bits(family, env);
        notes.extend(n);
        let (group_size, n) = resolve_group_size(family, env);
        notes.extend(n);
        let (auto_threshold_tokens, n) = resolve_auto_threshold(family, env);
        notes.extend(n);
        (
            Self {
                mode,
                bits,
                group_size,
                auto_threshold_tokens,
            },
            notes,
        )
    }

    /// Whether a request of `prompt_tokens` gets a quantized cache: `Auto` from the threshold
    /// itself.
    pub fn quantize_for(&self, prompt_tokens: usize) -> bool {
        match self.mode {
            KvQuantMode::Off => false,
            KvQuantMode::On => true,
            KvQuantMode::Auto => prompt_tokens >= self.auto_threshold_tokens,
        }
    }

    /// Whether a head of `head_dim` elements divides into this config's groups.
    pub fn validate(&self, head_dim: usize) -> Result<(), String> {
        let group = self.group_size as usize;
        if !head_dim.is_multiple_of(group) {
            return Err(format!(
                "head_dim {head_dim} is not a multiple of the quantization group {group}"
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use KvFamily::{Gemma4, Inkling2, Qwen35};
    use KvQuantMode::{Auto, Off, On};

    fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn never() -> bool {
        panic!("the legacy gate was asked although a mode is set")
    }

    #[test]
    fn a_gate_is_on_for_exactly_one() {
        assert!(gate_is_one(&env(&[("G", "1")]), "G"));
        for v in ["0", "true", "on", "", " 1", "11"] {
            assert!(!gate_is_one(&env(&[("G", v)]), "G"), "{v:?}");
        }
        assert!(!gate_is_one(&env(&[]), "G"));
    }

    #[test]
    fn a_mode_spelling_ignores_case_and_spaces() {
        for (s, want) in [
            ("off", Some(Off)),
            ("0", Some(Off)),
            ("No", Some(Off)),
            ("on", Some(On)),
            ("1", Some(On)),
            ("TRUE", Some(On)),
            ("yes", Some(On)),
            ("  auto ", Some(Auto)),
            ("maybe", None),
            ("", None),
        ] {
            assert_eq!(KvQuantMode::from_spelling(s), want, "{s:?}");
        }
    }

    /// The families' own switches keep doing what they did when no neutral name is set.
    #[test]
    fn gemma_reads_its_own_mode_and_asks_the_legacy_gate_only_when_it_is_unset() {
        for (raw, want) in [
            ("auto", Auto),
            ("on", On),
            ("0", Off),
            ("maybe", Off),
            ("", Off),
        ] {
            let (mode, _) =
                resolve_mode(Gemma4, &env(&[("LUMEN_GEMMA4_QUANT_KV_MODE", raw)]), never);
            assert_eq!(mode, want, "{raw:?}");
        }
        assert_eq!(resolve_mode(Gemma4, &env(&[]), || true).0, On);
        assert_eq!(resolve_mode(Gemma4, &env(&[]), || false).0, Off);
        // An unknown value says so, and is off even when the gate would have said on.
        let (mode, notes) = resolve_mode(
            Gemma4,
            &env(&[("LUMEN_GEMMA4_QUANT_KV_MODE", "maybe")]),
            never,
        );
        assert_eq!((mode, notes.len()), (Off, 1));
        assert!(notes[0].contains("LUMEN_GEMMA4_QUANT_KV_MODE"), "{notes:?}");
    }

    #[test]
    fn the_neutral_mode_wins_and_says_so_when_it_disagrees() {
        let e = env(&[(MODE_ENV, "off"), ("LUMEN_GEMMA4_QUANT_KV_MODE", "on")]);
        let (mode, notes) = resolve_mode(Gemma4, &e, never);
        assert_eq!(mode, Off);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].contains("overrides"), "{notes:?}");
        // The same value under both names is no conflict.
        let e = env(&[(MODE_ENV, "on"), ("LUMEN_GEMMA4_QUANT_KV_MODE", "1")]);
        assert_eq!(resolve_mode(Gemma4, &e, never), (On, vec![]));
        // The neutral name alone, and over the gate.
        assert_eq!(
            resolve_mode(Gemma4, &env(&[(MODE_ENV, "auto")]), never).0,
            Auto
        );
        assert_eq!(
            resolve_mode(Qwen35, &env(&[(MODE_ENV, "off")]), never).0,
            Off
        );
    }

    #[test]
    fn qwen_is_on_by_its_flag_and_has_no_auto() {
        assert_eq!(resolve_mode(Qwen35, &env(&[]), || true), (On, vec![]));
        assert_eq!(resolve_mode(Qwen35, &env(&[]), || false), (Off, vec![]));
        let (mode, notes) = resolve_mode(Qwen35, &env(&[(MODE_ENV, "auto")]), never);
        assert_eq!(mode, Off);
        assert!(notes[0].contains("auto is not available"), "{notes:?}");
        // Qwen has no name of its own for the mode: the Gemma one means nothing to it.
        let e = env(&[("LUMEN_GEMMA4_QUANT_KV_MODE", "on")]);
        assert_eq!(resolve_mode(Qwen35, &e, || false).0, Off);
    }

    #[test]
    fn gemma_bits_are_3_4_6_or_8_and_anything_else_is_4() {
        assert_eq!(resolve_bits(Gemma4, &env(&[])), (4, vec![]));
        for b in [3, 4, 6, 8] {
            let e = env(&[("LUMEN_GEMMA4_QUANT_KV_BITS", &b.to_string())]);
            assert_eq!(resolve_bits(Gemma4, &e), (b, vec![]));
        }
        for v in ["5", "2", "16", "0"] {
            let (bits, notes) = resolve_bits(Gemma4, &env(&[("LUMEN_GEMMA4_QUANT_KV_BITS", v)]));
            assert_eq!((bits, notes.len()), (4, 1), "{v:?}");
        }
        // Text is not a number: the default, without a line (as it always was).
        for v in ["x", ""] {
            let e = env(&[("LUMEN_GEMMA4_QUANT_KV_BITS", v)]);
            assert_eq!(resolve_bits(Gemma4, &e), (4, vec![]), "{v:?}");
        }
    }

    #[test]
    fn the_neutral_bits_win_and_qwen_takes_eight_only() {
        let e = env(&[(BITS_ENV, "8"), ("LUMEN_GEMMA4_QUANT_KV_BITS", "6")]);
        let (bits, notes) = resolve_bits(Gemma4, &e);
        assert_eq!(bits, 8);
        assert!(notes.iter().any(|n| n.contains("overrides")), "{notes:?}");
        // A neutral width the family does not allow is the family's default, not the older
        // name's.
        let e = env(&[(BITS_ENV, "5"), ("LUMEN_GEMMA4_QUANT_KV_BITS", "6")]);
        assert_eq!(resolve_bits(Gemma4, &e).0, 4);
        assert_eq!(resolve_bits(Qwen35, &env(&[])), (8, vec![]));
        let (bits, notes) = resolve_bits(Qwen35, &env(&[(BITS_ENV, "4")]));
        assert_eq!((bits, notes.len()), (8, 1));
    }

    #[test]
    fn the_group_is_64_unless_32_or_128_is_asked_for() {
        assert_eq!(resolve_group_size(Gemma4, &env(&[])), (64, vec![]));
        assert_eq!(resolve_group_size(Qwen35, &env(&[])), (64, vec![]));
        for g in [32, 64, 128] {
            let e = env(&[(GROUP_SIZE_ENV, &g.to_string())]);
            assert_eq!(resolve_group_size(Gemma4, &e), (g, vec![]));
        }
        for v in ["48", "0", "-32"] {
            let (g, notes) = resolve_group_size(Gemma4, &env(&[(GROUP_SIZE_ENV, v)]));
            assert_eq!((g, notes.len()), (64, 1), "{v:?}");
        }
        assert_eq!(
            resolve_group_size(Gemma4, &env(&[(GROUP_SIZE_ENV, "x")])),
            (64, vec![])
        );
    }

    /// Inkling 2 is off unless asked, quantizes in 4 bits and groups of 32, takes 4 or 8 bits,
    /// reads only the neutral names, and has no `auto`.
    #[test]
    fn inkling_is_off_by_default_and_takes_4_bits_in_groups_of_32() {
        let (cfg, notes) = KvQuantConfig::resolve(Inkling2, &env(&[]), || false);
        assert_eq!(
            cfg,
            KvQuantConfig {
                mode: Off,
                bits: 4,
                group_size: 32,
                auto_threshold_tokens: 16384,
            }
        );
        assert!(notes.is_empty(), "{notes:?}");
        let e = env(&[(MODE_ENV, "on"), (BITS_ENV, "8"), (GROUP_SIZE_ENV, "64")]);
        let (cfg, notes) = KvQuantConfig::resolve(Inkling2, &e, never);
        assert_eq!((cfg.mode, cfg.bits, cfg.group_size), (On, 8, 64));
        assert!(notes.is_empty(), "{notes:?}");
        // Widths Inkling's cache was not measured at fall back to its own default, with a line;
        // so does a group it is not built for.
        for v in ["3", "6", "16"] {
            let (bits, notes) = resolve_bits(Inkling2, &env(&[(BITS_ENV, v)]));
            assert_eq!((bits, notes.len()), (4, 1), "{v:?}");
        }
        let (g, notes) = resolve_group_size(Inkling2, &env(&[(GROUP_SIZE_ENV, "48")]));
        assert_eq!((g, notes.len()), (32, 1));
        // The other families' own names mean nothing to it.
        let e = env(&[
            ("LUMEN_GEMMA4_QUANT_KV_MODE", "on"),
            ("LUMEN_GEMMA4_QUANT_KV_BITS", "8"),
        ]);
        let (cfg, _) = KvQuantConfig::resolve(Inkling2, &e, || false);
        assert_eq!((cfg.mode, cfg.bits), (Off, 4));
        // `auto` is not available: it is off, with a line.
        let (mode, notes) = resolve_mode(Inkling2, &env(&[(MODE_ENV, "auto")]), never);
        assert_eq!(mode, Off);
        assert!(notes[0].contains("auto is not available"), "{notes:?}");
    }

    #[test]
    fn the_auto_threshold_is_16384_unless_a_number_is_given_and_never_below_one() {
        assert_eq!(resolve_auto_threshold(Gemma4, &env(&[])), (16384, vec![]));
        let own = "LUMEN_GEMMA4_QUANT_KV_AUTO_THRESHOLD_TOKENS";
        assert_eq!(
            resolve_auto_threshold(Gemma4, &env(&[(own, "4096")])).0,
            4096
        );
        assert_eq!(resolve_auto_threshold(Gemma4, &env(&[(own, "0")])).0, 1);
        for v in ["abc", "", "-5", "1.5"] {
            assert_eq!(
                resolve_auto_threshold(Gemma4, &env(&[(own, v)])).0,
                16384,
                "{v:?}"
            );
        }
        // The neutral name wins, and says so when it disagrees.
        let e = env(&[(AUTO_THRESHOLD_ENV, "2048"), (own, "4096")]);
        let (n, notes) = resolve_auto_threshold(Gemma4, &e);
        assert_eq!((n, notes.len()), (2048, 1));
        assert_eq!(
            resolve_auto_threshold(Qwen35, &env(&[(AUTO_THRESHOLD_ENV, "100")])).0,
            100
        );
    }

    #[test]
    fn a_request_is_quantized_by_the_mode_and_auto_starts_at_the_threshold_itself() {
        let cfg = |mode| KvQuantConfig {
            mode,
            bits: 4,
            group_size: 64,
            auto_threshold_tokens: 16384,
        };
        assert!(!cfg(Off).quantize_for(1_000_000));
        assert!(cfg(On).quantize_for(0));
        assert!(!cfg(Auto).quantize_for(16383));
        assert!(cfg(Auto).quantize_for(16384));
        assert!(cfg(Auto).quantize_for(16385));
    }

    #[test]
    fn a_head_must_divide_into_whole_groups() {
        let cfg = |group_size| KvQuantConfig {
            mode: On,
            bits: 8,
            group_size,
            auto_threshold_tokens: 1,
        };
        assert!(cfg(64).validate(128).is_ok());
        assert!(cfg(64).validate(512).is_ok());
        assert!(cfg(32).validate(96).is_ok());
        assert!(cfg(64).validate(96).is_err());
        assert!(cfg(128).validate(64).is_err());
    }

    #[test]
    fn resolving_all_of_a_family_collects_every_line() {
        let e = env(&[
            ("LUMEN_GEMMA4_QUANT_KV_MODE", "auto"),
            ("LUMEN_GEMMA4_QUANT_KV_BITS", "5"),
            (GROUP_SIZE_ENV, "48"),
        ]);
        let (cfg, notes) = KvQuantConfig::resolve(Gemma4, &e, never);
        assert_eq!(
            cfg,
            KvQuantConfig {
                mode: Auto,
                bits: 4,
                group_size: 64,
                auto_threshold_tokens: 16384,
            }
        );
        assert_eq!(notes.len(), 2, "{notes:?}");
    }
}
