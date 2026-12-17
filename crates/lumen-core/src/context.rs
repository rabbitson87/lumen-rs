//! Token limits shared by the memory planner and inference backends.

/// The model's effective window after memory and operator limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextWindow(usize);

impl ContextWindow {
    #[must_use]
    pub const fn new(tokens: usize) -> Self {
        Self(tokens)
    }

    /// Zero requested means until EOS. A zero result means no space remains,
    /// so callers must reject it before passing a limit to a decoder.
    #[must_use]
    pub fn reply_limit(self, prompt: usize, requested: usize) -> usize {
        let room = self.0.saturating_sub(prompt);
        if requested == 0 {
            room
        } else {
            requested.min(room)
        }
    }

    /// Suggested input capacity reserving the preferred output allowance.
    /// A whole-window or unlimited ceiling shares the space dynamically.
    #[must_use]
    pub fn prompt_capacity(self, output: usize) -> usize {
        let reserve = if output == 0 || output >= self.0 {
            1
        } else {
            output
        };
        self.0.saturating_sub(reserve)
    }
}

#[cfg(test)]
mod tests {
    use super::ContextWindow;

    #[test]
    fn ceiling_never_overspends_or_wraps_the_window() {
        for total in [0, 1, 2, 512, 134_033, usize::MAX] {
            let window = ContextWindow::new(total);
            for requested in [0, 1, 2048, total, 781_000, usize::MAX] {
                let capacity = window.prompt_capacity(requested);
                assert_eq!(capacity + window.reply_limit(capacity, requested), total);
                assert_eq!(window.reply_limit(total, requested), 0);
                assert_eq!(window.reply_limit(usize::MAX, requested), 0);
            }
        }
        let window = ContextWindow::new(4096);
        assert_eq!(window.prompt_capacity(1024), 3072);
        assert_eq!(window.prompt_capacity(781_000), 4095);
        assert_eq!(window.reply_limit(3000, 2048), 1096);
        assert_eq!(window.reply_limit(3000, 128), 128);
    }
}
