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

/// Where one visible token count came from. Derived values never qualify as settlement receipts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountSource {
    Reported,
    Derived,
    Estimated,
}

/// A present field may be zero. An absent field carries no numeric value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageCount {
    pub value: u64,
    pub source: CountSource,
}

impl UsageCount {
    /// A count explicitly supplied by the protocol or a compatible provider.
    pub fn reported(value: u64) -> Self {
        Self {
            value,
            source: CountSource::Reported,
        }
    }
    /// A structural sum of known protocol fields.
    pub fn derived(value: u64) -> Self {
        Self {
            value,
            source: CountSource::Derived,
        }
    }
    /// An optional approximation of visible text only.
    pub fn estimated(value: u64) -> Self {
        Self {
            value,
            source: CountSource::Estimated,
        }
    }
}

/// Invalid fields are identified without retaining untrusted diagnostic text or malformed payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageField {
    Input,
    Output,
    Total,
    CachedInput,
    CacheCreationInput,
    ReasoningOutput,
}

/// Independent observations within a single cumulative receipt. Never merge unrelated frames.
#[derive(Default, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct UsageFields {
    pub input: Option<UsageCount>,
    pub output: Option<UsageCount>,
    pub total: Option<UsageCount>,
    /// Independently reported components when a protocol uses disjoint classes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncached_input: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_output: Option<u32>,
    #[serde(skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub invalid: std::collections::BTreeSet<UsageField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conflicting_total: Option<u64>,
}

impl UsageFields {
    /// Preserve the independent sides on overflow or disagreement. A total alone cannot reveal the split.
    pub fn reported(input: Option<u32>, output: Option<u32>, total: Option<u32>) -> Self {
        let field = |n: u32| UsageCount::reported(n.into());
        let mut fields = Self {
            input: input.map(field),
            output: output.map(field),
            total: total.map(field),
            ..Self::default()
        };
        if let (Some(a), Some(b)) = (input, output) {
            match (a.checked_add(b), total) {
                (Some(sum), None) => fields.total = Some(UsageCount::derived(sum.into())),
                (Some(sum), Some(t)) if sum == t => (),
                _ => {
                    fields.invalid.insert(UsageField::Total);
                    fields.conflicting_total = total.map(u64::from);
                    fields.total = None;
                }
            }
        } else if total.is_some_and(|sum| input.or(output).is_some_and(|side| side > sum)) {
            fields.invalid.insert(UsageField::Total);
            fields.conflicting_total = total.map(u64::from);
            fields.total = None;
        }
        fields
    }

    /// A legacy total-only constructor uses zero placeholders for the absent split.
    pub fn from_usage(usage: crate::TokenUsage) -> Self {
        let only_total =
            usage.total_tokens != 0 && usage.prompt_tokens == 0 && usage.completion_tokens == 0;
        Self::reported(
            (!only_total).then_some(usage.prompt_tokens),
            (!only_total).then_some(usage.completion_tokens),
            Some(usage.total_tokens),
        )
    }

    pub fn has_counts(&self) -> bool {
        self.input.is_some()
            || self.output.is_some()
            || self.total.is_some()
            || self.uncached_input.is_some()
            || self.candidate_output.is_some()
    }
}

/// Bounded facts from the selected protocol, not a copy of the provider payload.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UsageDetails {
    /// Per-field provenance survives a missing or incomplete settlement receipt.
    #[serde(default)]
    pub fields: UsageFields,
    /// Latest non-final sample. This is never summed or priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provisional: Option<UsageFields>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_terminal: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clean_eof: Option<bool>,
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

/// Observe a protocol's terminal candidate without constructing or altering the provider receipt.
pub fn observe(
    fields: UsageFields,
    cached: Option<u32>,
    creation: Option<u32>,
    reasoning: Option<u32>,
) {
    update(|d| {
        d.fields = fields;
        d.cached_input = cached;
        d.cache_creation_input = creation;
        d.reasoning_output = reasoning;
    });
}

/// Keep only the last cumulative sample; a clean terminal candidate is handled separately.
pub fn provisional(fields: UsageFields) {
    update(|d| d.provisional = Some(fields));
}

/// A cumulative protocol frame preceded the terminal candidate. Do not mix its breakdown with a later receipt.
pub fn demote_sample() {
    update(|d| {
        d.provisional = Some(std::mem::take(&mut d.fields));
        d.cached_input = None;
        d.cache_creation_input = None;
        d.reasoning_output = None;
    });
}

/// Called immediately before an instrumented generation POST, including retries.
pub fn http_attempt() {
    update(|d| {
        let n = d.http_attempts.unwrap_or_default();
        if n > 0 {
            // Discard the previous attempt's candidate counts, never its model attribution or conflict.
            let prior = if d.fields.has_counts() {
                Some(std::mem::take(&mut d.fields))
            } else {
                d.provisional.take()
            };
            *d = UsageDetails {
                origin: d.origin,
                reported_model: d.reported_model.take(),
                model_conflict: d.model_conflict,
                provisional: prior,
                ..Default::default()
            };
        }
        d.http_attempts = Some(n.saturating_add(1));
    });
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
                    observe(
                        UsageFields::reported(Some(17), None, None),
                        Some(7),
                        None,
                        None,
                    );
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
        assert!(a.cached_input.is_none() && !a.fields.has_counts());
        assert_eq!(a.provisional.as_ref().unwrap().input.unwrap().value, 17);
        assert!(b.provisional.is_none() && !b.fields.has_counts());
        assert_eq!(b.reported_model.as_deref(), Some("second"));
        assert_eq!(nested.reported_model.as_deref(), Some("nested"));
        a.during(|| reported_model("another"));
        assert!(a.model_conflict && a.reported_model.is_none());
    }
}
