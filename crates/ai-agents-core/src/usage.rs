//! Optional observations for one provider invocation. Never used to authorize or settle work.
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::future::{Future, poll_fn};

/// Source of a provider result, independent of whether the token counts were estimated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageOrigin {
    #[default]
    Provider,
    Mock,
    Replay,
    Record,
}

/// Bounded facts from the selected protocol, not a copy of the provider payload.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UsageDetails {
    pub origin: UsageOrigin,
    /// Sends started by an instrumented generation transport, not acknowledged requests.
    pub http_attempts: Option<u64>,
    pub reported_model: Option<String>,
    pub model_conflict: bool,
    pub cached_input: Option<u32>,
    pub cache_creation_input: Option<u32>,
    pub reasoning_output: Option<u32>,
    pub invalid_usage: bool,
    pub adapter_estimate: bool,
    pub partial_usage: bool,
}

// Install only for a single poll. A future or stream can move workers between polls;
// restoring the outer capture also isolates nested calls, cancellation and unwinding.
thread_local! { static CURRENT: Cell<Option<UsageDetails>> = const { Cell::new(None) }; }
struct Restore<'a>(&'a mut UsageDetails, Option<UsageDetails>);
impl Drop for Restore<'_> {
    fn drop(&mut self) {
        *self.0 = CURRENT
            .replace(self.1.take())
            .expect("active usage capture");
    }
}

impl UsageDetails {
    /// Wrap each poll of a returned stream with the same state as its opening future.
    pub fn during<T>(&mut self, run: impl FnOnce() -> T) -> T {
        let previous = CURRENT.replace(Some(std::mem::take(self)));
        let _restore = Restore(self, previous);
        run()
    }

    /// Capture the provider future without spawning work or requiring a particular executor.
    pub async fn capture<F: Future>(&mut self, future: F) -> F::Output {
        let mut future = std::pin::pin!(future);
        poll_fn(|cx| self.during(|| future.as_mut().poll(cx))).await
    }
}

fn update(f: impl FnOnce(&mut UsageDetails)) {
    if let Some(mut details) = CURRENT.take() {
        f(&mut details);
        CURRENT.set(Some(details));
    }
}

/// Called immediately before an instrumented generation POST, including retries.
pub fn http_attempt() {
    update(|d| d.http_attempts = Some(d.http_attempts.unwrap_or_default().saturating_add(1)));
}

/// Keep only a bounded model identifier. Conflicting frames cannot establish a single identity.
pub fn reported_model(model: &str) {
    update(|d| {
        if d.model_conflict {
            return;
        }
        if !is_model_id(model) || d.reported_model.as_deref().is_some_and(|old| old != model) {
            d.reported_model = None;
            d.model_conflict = true;
        } else if d.reported_model.is_none() {
            d.reported_model = Some(model.to_owned());
        }
    });
}

/// Export identifiers, not arbitrary provider text or URLs.
pub fn is_model_id(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= 256
        && model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_./:-@+".contains(&b))
        && !model.contains("://")
}

/// Cache creation tokens already included in the input total.
pub fn cache_creation(tokens: Option<u32>) {
    update(|d| d.cache_creation_input = tokens);
}

/// These counts are subsets of input and output, never additional tokens.
pub fn token_details(cached_input: Option<u32>, reasoning_output: Option<u32>) {
    update(|d| {
        d.cached_input = cached_input;
        d.reasoning_output = reasoning_output;
    });
}

/// The adapter synthesized its counters rather than receiving a protocol receipt.
pub fn estimated_tokens() {
    update(|d| d.adapter_estimate = true);
}

/// A receipt was present but failed protocol validation.
pub fn invalid_usage() {
    update(|d| d.invalid_usage = true);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn provider_usage_is_isolated_across_interleaved_polls_and_nested_calls() {
        let mut a = UsageDetails::default();
        let mut b = UsageDetails::default();
        let mut nested = UsageDetails::default();
        futures::executor::block_on(async {
            let (tx, rx) = futures::channel::oneshot::channel();
            futures::join!(
                a.capture(async {
                    http_attempt();
                    reported_model("first");
                    rx.await.unwrap();
                    nested.during(|| reported_model("nested"));
                    http_attempt();
                }),
                b.capture(async {
                    http_attempt();
                    reported_model("second");
                    tx.send(()).unwrap();
                })
            );
        });
        assert_eq!((a.http_attempts, b.http_attempts), (Some(2), Some(1)));
        assert_eq!(a.reported_model.as_deref(), Some("first"));
        assert_eq!(b.reported_model.as_deref(), Some("second"));
        assert_eq!(nested.reported_model.as_deref(), Some("nested"));
        a.during(|| reported_model("another"));
        assert!(a.model_conflict && a.reported_model.is_none());
    }
}
