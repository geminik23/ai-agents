// A tiny synthetic corpus shows how an application supplies verifiable research evidence.
// Flow: catalog -> actual reads -> structured facts -> managed semantic comparison -> completion.
// Replace these documents and the domain predicate for your application; keep execution in the shared runtime.
use ai_agents::autonomy::*;
use ai_agents::tools::{Tool, ToolExecutionContext, ToolResult};
use ai_agents::{AgentError, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

pub const VERSION: &str = "synthetic-alerts-v1";

fn listing(docs: &Value) -> Value {
    json!({"version":VERSION,"sources":docs.as_array().unwrap().iter().map(|d|json!({"id":d["id"],"title":d["title"]})).collect::<Vec<_>>()})
}

/// Immutable, invented service facts; these are not current product claims or public network sources.
pub fn documents() -> Value {
    json!([
        {"id":"alerts-a","title":"Aster alerts","monthly_usd":20,"events_per_minute":100,"p95_ms":800,"body":"Aster costs 20 USD/month for 100 events/minute. Measured p95 delivery is 800 ms in a synthetic single-region test. Email only; no regional failover. Real outage delivery was not measured."},
        {"id":"alerts-b","title":"Birch alerts","monthly_usd":40,"events_per_minute":400,"p95_ms":250,"body":"Birch costs 40 USD/month for 400 events/minute. Measured p95 delivery is 250 ms in a synthetic two-region test. Email and webhook delivery; failover is manual. Real outage delivery was not measured."},
        {"id":"alerts-c","title":"Cedar alerts","monthly_usd":70,"events_per_minute":1000,"p95_ms":120,"body":"Cedar costs 70 USD/month for 1000 events/minute. Measured p95 delivery is 120 ms in a synthetic two-region test. Email, webhook and SMS; SMS has an unspecified extra fee. Real outage delivery was not measured."}
    ])
}

#[derive(Default)]
pub struct Corpus {
    read: Mutex<BTreeMap<String, String>>,
    revision: AtomicU64,
}
/// Actual read receipts and their revision belong to the application, not the model's citation text.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusSnapshot {
    read: BTreeMap<String, String>,
    revision: u64,
}
impl Corpus {
    pub fn snapshot(&self) -> CorpusSnapshot {
        let read = self.read.lock().expect("corpus state");
        CorpusSnapshot {
            read: read.clone(),
            revision: self.revision.load(Ordering::SeqCst),
        }
    }
    pub fn from_snapshot(saved: CorpusSnapshot) -> Result<Self> {
        let known = documents();
        if saved.revision != saved.read.len() as u64
            || saved.read.values().any(|id| {
                !known
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|document| document["id"] == *id)
            })
        {
            return Err(AgentError::Config("invalid corpus recovery state".into()));
        }
        Ok(Self {
            read: Mutex::new(saved.read),
            revision: AtomicU64::new(saved.revision),
        })
    }
}
impl HostRevisionSource for Corpus {
    fn revision(&self) -> Result<String> {
        Ok(self.revision.load(Ordering::SeqCst).to_string())
    }
}
pub struct Catalog(pub Arc<Corpus>);
#[async_trait]
impl Tool for Catalog {
    fn id(&self) -> &str {
        "research_catalog"
    }
    fn name(&self) -> &str {
        "Synthetic alert service catalog"
    }
    fn description(&self) -> &str {
        "List synthetic source IDs or read one complete source. Only successful reads count as research evidence."
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","additionalProperties":false,"properties":{"op":{"type":"string","enum":["list","read"]},"id":{"type":"string"}},"required":["op"]})
    }
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        if args
            .as_object()
            .is_none_or(|a| a.keys().any(|k| k != "op" && k != "id"))
        {
            return ToolResult::error("unknown catalog argument");
        }
        let docs = documents();
        match args["op"].as_str() {
            Some("list") if args.get("id").is_none() => ToolResult::ok(listing(&docs).to_string()),
            Some("read") => {
                let Some(doc) = docs
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|d| d["id"].is_string() && d["id"] == args["id"])
                else {
                    return ToolResult::error("unknown synthetic source ID");
                };
                let id = doc["id"].as_str().unwrap();
                let mut receipts = self.0.read.lock().unwrap();
                if let Some(previous) = receipts.get(&ctx.call_id) {
                    if previous != id {
                        return ToolResult::error("catalog call identity conflict");
                    }
                } else {
                    if receipts.len() >= 4096 {
                        return ToolResult::error(
                            "catalog receipt capacity reached; start a fresh host",
                        );
                    }
                    receipts.insert(ctx.call_id, id.to_owned());
                    self.0.revision.fetch_add(1, Ordering::SeqCst);
                }
                ToolResult::ok(json!({"version":VERSION,"source":doc}).to_string())
            }
            _ => ToolResult::error("expected list or read with a registered ID"),
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CorpusConfig {
    llm: String,
    pass_threshold: f64,
    question: Option<String>,
    // Omission keeps open-ended comparisons. An explicit report is a list-first, whole-catalog task.
    #[serde(default, deserialize_with = "deserialize_fields")]
    catalog_report_fields: Option<Vec<String>>,
}

// Reject explicit null instead of silently turning off a required report.
fn deserialize_fields<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<Vec<String>>, D::Error> {
    Vec::<String>::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceDecision {
    reference: Reference,
    scope: ComparisonScope,
    budget: BudgetSource,
    #[serde(default)]
    selected: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ComparisonScope {
    Catalog,
    Selection,
    Sample,
}

// Resolve names extracted from the request, never from the answer or the set already read.
// Extra reads are allowed: a later cycle can repair a wrong selection without erasing its history.
impl ReferenceDecision {
    fn required_sources(&self, catalog: &Value) -> Option<BTreeSet<String>> {
        let docs = catalog.as_array()?;
        match self.scope {
            ComparisonScope::Catalog if self.selected.is_empty() => docs
                .iter()
                .map(|d| d["id"].as_str().map(str::to_owned))
                .collect(),
            ComparisonScope::Sample if self.selected.is_empty() => Some(BTreeSet::new()),
            ComparisonScope::Selection if (2..=docs.len()).contains(&self.selected.len()) => {
                let mut ids = BTreeSet::new();
                for name in &self.selected {
                    let mut matches = docs.iter().filter(|doc| {
                        let title = doc["title"].as_str().unwrap_or_default();
                        doc["id"] == *name
                            || title.eq_ignore_ascii_case(name)
                            || title
                                .strip_suffix(" alerts")
                                .is_some_and(|short| short.eq_ignore_ascii_case(name))
                    });
                    let id = matches.next()?["id"].as_str()?;
                    if matches.next().is_some() || !ids.insert(id.to_owned()) {
                        return None;
                    }
                }
                Some(ids)
            }
            _ => None,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum BudgetSource {
    None,
    Current,
    Prior,
    Missing,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Reference {
    Independent,
    Prior,
    Missing,
}

pub struct CorpusValidator {
    descriptor: AdapterDescriptor,
    corpus: Arc<Corpus>,
}
impl CorpusValidator {
    pub fn new(corpus: Arc<Corpus>) -> Self {
        Self {
            descriptor: AdapterDescriptor {
                id: "host.corpus".into(),
                contract_version: 1,
                needs_judge: true,
                requires_host_revision: true,
                ..Default::default()
            },
            corpus,
        }
    }
}
fn decision(outcome: GateOutcome, unique: usize, score: f64, reason: &str) -> ValidationDecision {
    ValidationDecision::Complete {
        outcome,
        reason: reason.into(),
        metrics: json!({"unique":unique,"score":score}),
        evidence_refs: vec![],
    }
}

/// Checks only structural facts and actual eligible reads; natural-language reasoning belongs to the managed judge.
pub(crate) fn factual_answer(answer: &Value, read: &BTreeSet<String>) -> bool {
    let Some(rows) = answer["sources"].as_array() else {
        return false;
    };
    let mut ids = BTreeSet::new();
    let docs = documents();
    for row in rows {
        let Some(id) = row["id"].as_str() else {
            return false;
        };
        if !ids.insert(id.to_string()) || !read.contains(id) {
            return false;
        }
        let Some(doc) = docs.as_array().unwrap().iter().find(|d| d["id"] == id) else {
            return false;
        };
        if row.as_object().is_none_or(|fields| {
            fields
                .iter()
                .any(|(key, value)| doc.get(key) != Some(value))
        }) {
            return false;
        }
    }
    ids.len() >= 2
        && &ids == read
        && ["comparison", "uncertainty"]
            .iter()
            .all(|k| answer[k].as_str().is_some_and(|s| !s.trim().is_empty()))
}
impl AutonomyValidator for CorpusValidator {
    // Only a verified missing set can permit further catalog reads. Scores do not grant tool access.
    fn rework(&self, result: &ValidationResult) -> Option<ValidationRework> {
        if result.outcome == GateOutcome::Unknown {
            return Some(ValidationRework::Clarify);
        }
        if result.metrics["read_before_list"] == true {
            return Some(ValidationRework::Stop);
        }
        Some(match result.metrics.get("missing_reads") {
            Some(value) => serde_json::from_value(value.clone())
                .map(ValidationRework::Evidence)
                .unwrap_or(ValidationRework::Clarify),
            None => ValidationRework::Response,
        })
    }
    fn descriptor(&self) -> &AdapterDescriptor {
        &self.descriptor
    }
    fn validate_config(&self, config: &Value) -> Result<()> {
        let config: CorpusConfig = serde_json::from_value(config.clone())
            .map_err(|_| AgentError::Config("invalid host.corpus settings; check llm, pass_threshold and optional catalog_report_fields".into()))?;
        if let Some(fields) = &config.catalog_report_fields {
            let docs = documents();
            let names: BTreeSet<_> = fields.iter().map(String::as_str).collect();
            if !names.contains("id")
                || names.len() != fields.len()
                || docs
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|doc| names.iter().any(|key| doc.get(*key).is_none()))
            {
                return Err(AgentError::Config("catalog_report_fields must include id and contain only distinct fields present in every document".into()));
            }
        }
        if config
            .question
            .as_deref()
            .is_some_and(|q| q.trim().is_empty())
            || config.llm.is_empty()
            || !(0.0..=1.0).contains(&config.pass_threshold)
        {
            return Err(AgentError::Config("invalid corpus judge settings".into()));
        }
        Ok(())
    }
    // Standalone drivers have no task objective. Only an explicitly configured question can stand in for it.
    fn evaluate(&self, input: &ValidationInput<'_>) -> Result<ValidationDecision> {
        self.evaluate_for(input, None)
    }
    fn evaluate_task(
        &self,
        input: &ValidationInput<'_>,
        task: &TaskValidationContext<'_>,
    ) -> Result<ValidationDecision> {
        self.evaluate_for(input, Some(task))
    }
}
impl CorpusValidator {
    fn evaluate_for(
        &self,
        input: &ValidationInput<'_>,
        task: Option<&TaskValidationContext<'_>>,
    ) -> Result<ValidationDecision> {
        let receipts = self.corpus.read.lock().unwrap().clone();
        let Some(current) = input
            .evidence
            .current
            .as_ref()
            .filter(|c| c.complete && c.identity.eligible(input.scope, true, true))
        else {
            return Ok(decision(
                GateOutcome::Unknown,
                0,
                0.0,
                "current answer unavailable",
            ));
        };
        let answer = serde_json::from_str::<Value>(&current.value.response).unwrap_or(Value::Null);
        let observed: BTreeSet<String> = input
            .evidence
            .tools
            .iter()
            .filter_map(|entry| {
                if !entry.complete || !entry.identity.eligible(input.scope, false, false) {
                    return None;
                }
                let r = &entry.value;
                if !tool_record_eligible(r)
                    || !r.success
                    || r.output_truncated
                    || r.canonical_id != "research_catalog"
                    || r.executed_arguments["op"] != "read"
                {
                    return None;
                }
                let value: Value = serde_json::from_str(&r.output).ok()?;
                let id = value["source"]["id"].as_str()?;
                (value["version"] == VERSION
                    && r.executed_arguments["id"] == id
                    && receipts.get(&r.call_id).is_some_and(|stored| stored == id))
                .then(|| id.to_owned())
            })
            .collect();
        // Only receipts matched to this run and objective can contribute; earlier REPL tasks never supply credit.
        let read = observed;
        let config: CorpusConfig = serde_json::from_value(input.config.clone())
            .map_err(|e| AgentError::Config(e.to_string()))?;
        // A later list cannot repair a read made before discovery. Only an actual list of this catalog counts.
        if config.catalog_report_fields.is_some() {
            let docs = documents();
            let listing = listing(&docs);
            let mut listed = false;
            let calls = input.evidence.tools.iter().filter(|e| {
                e.identity.eligible(input.scope, false, false)
                    && e.value.canonical_id == "research_catalog"
                    && e.value.executed
            });
            let first_read = calls
                .clone()
                .filter(|e| e.value.executed_arguments["op"] == "read")
                .map(|e| e.identity.sequence)
                .min();
            for entry in calls {
                let record = &entry.value;
                if first_read.is_some_and(|seq| entry.identity.sequence >= seq) {
                    continue;
                }
                listed |= entry.complete
                    && tool_record_eligible(record)
                    && record.success
                    && !record.output_truncated
                    && record.executed_arguments == json!({"op":"list"})
                    && serde_json::from_str::<Value>(&record.output).ok().as_ref()
                        == Some(&listing);
            }
            if !listed {
                if first_read.is_some() {
                    return Ok(ValidationDecision::Complete {
                        outcome: GateOutcome::Fail,
                        reason: "catalog read preceded the required list".into(),
                        metrics: json!({"unique":read.len(),"score":0.0,"read_before_list":true}),
                        evidence_refs: vec![],
                    });
                }
                return Ok(ValidationDecision::Complete {
                    outcome: GateOutcome::Fail,
                    reason: "list the current catalog before reading".into(),
                    metrics: json!({"unique":0,"score":0.0,"missing_reads":[ReworkCall::new("research_catalog", &json!({"op":"list"}))?]}),
                    evidence_refs: vec![],
                });
            }
        }
        let objective = task
            .map(|t| t.objective)
            .or(config.question.as_deref())
            .filter(|q| !q.trim().is_empty())
            .ok_or_else(|| {
                AgentError::Config(
                    "standalone corpus evaluation requires an explicit question".into(),
                )
            })?;
        let docs: Vec<_> = documents()
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| read.contains(d["id"].as_str().unwrap()))
            .cloned()
            .collect();
        // Prior operator constraints can resolve references, but neither old answers nor old reads are sources.
        let data = json!({"candidate":answer,"retrieved_sources":docs,"version":VERSION});
        let mut judge_objective = objective.to_owned();
        if let Some(task) = task {
            let prior = task.previous_exchange().map(|(goal, _)| goal);
            let guidance = task.operator_guidance();
            // A fluent candidate can supply a plausible but invented constraint. Resolve the question without it.
            let lookup = ValidationObservationRequest::Interpret {
                id: "reference".into(),
                config: JudgeGate {
                    llm: Some(config.llm.clone()), pass_threshold: None,
                    criteria: vec![
                        r#"Extract requirements only, without answering. Return exactly one JSON object: {"reference":"independent|prior|missing","scope":"catalog|selection|sample","budget":"none|current|prior|missing","selected":[]}. Choose one value per classification."#.into(),
                        "A reference to a previous user constraint requires the actual value in prior_operator_objective. Use missing if absent or ambiguous. Use prior for a comparison of old and new limits even when the new limit is explicit. Otherwise current values override old ones. An unrelated new question is independent.".into(),
                        "For budget, use none ONLY when the question does not require a spending limit. Use current for an explicit amount in the question or clarification, prior for an earlier amount needed now, and missing if the amount is required but unavailable. An implicit earlier budget is never a request to ignore price.".into(),
                        "Choose scope by the set the operator asked to compare, not the subset you predict will qualify. Default to catalog, including price, feature or eligibility questions without named alternatives. A constraint is not a selection. When the user names the alternatives to compare, a price limit or feature filters those alternatives; it does not expand the comparison to the whole catalog. Use selection ONLY if you can list at least two distinct requested service names or IDs in selected. Use sample only for an explicitly unrestricted sample. For catalog and sample return selected: []. The catalog itself is not a prior user constraint.".into(),
                    ],
                },
                objective: objective.to_owned(),
                context: json!({"prior_operator_objective":prior,"current_operator_guidance":guidance}),
            };
            let Some(item) = input.observations.get("reference") else {
                if task
                    .validate_model_observation_checkpoint(
                        &lookup,
                        &Value::Null,
                        &json!({"unique": read.len(), "score": 0.0}),
                    )
                    .is_err()
                {
                    return Ok(decision(
                        GateOutcome::Unknown,
                        read.len(),
                        0.0,
                        "reference exceeds checkpoint bound",
                    ));
                }
                return Ok(ValidationDecision::NeedObservations {
                    requests: vec![lookup],
                    checkpoint: Value::Null,
                });
            };

            let reference = match &item.result {
                ObservationResult::Interpretation { json } if item.request == lookup => {
                    serde_json::from_str::<ReferenceDecision>(json).ok()
                }
                _ => None,
            };
            let Some(requirements) = reference else {
                return Ok(decision(
                    GateOutcome::Unknown,
                    read.len(),
                    0.0,
                    "comparison requirements unavailable",
                ));
            };
            if matches!(requirements.reference, Reference::Missing)
                || matches!(requirements.budget, BudgetSource::Missing)
            {
                return Ok(decision(
                    GateOutcome::Unknown,
                    read.len(),
                    0.0,
                    "required question reference unavailable",
                ));
            }
            if matches!(requirements.reference, Reference::Prior)
                || matches!(requirements.budget, BudgetSource::Prior)
            {
                let Some(goal) = prior else {
                    return Ok(decision(
                        GateOutcome::Unknown,
                        read.len(),
                        0.0,
                        "prior constraint unavailable",
                    ));
                };
                judge_objective = format!(
                    "Prior operator objective (reference only): {goal}\nCurrent question: {objective}"
                );
            }
            // A narrower interpretation is not authority to change the specified report or widen a conflicting request.
            if config.catalog_report_fields.is_some()
                && !matches!(requirements.scope, ComparisonScope::Catalog)
            {
                return Ok(decision(
                    GateOutcome::Unknown,
                    read.len(),
                    0.0,
                    "question conflicts with whole-catalog report",
                ));
            }
            let Some(required) = requirements.required_sources(&documents()) else {
                return Ok(decision(
                    GateOutcome::Unknown,
                    read.len(),
                    0.0,
                    "requested sources unavailable or ambiguous",
                ));
            };
            let required = if required.is_empty() && read.len() < 2 {
                // An unrestricted sample can use any unseen catalog entry until it has two distinct sources.
                documents()
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|doc| doc["id"].as_str().unwrap().to_owned())
                    .collect()
            } else {
                required
            };
            if !required.is_subset(&read) {
                let mut missing = required
                    .difference(&read)
                    .map(|id| ReworkCall::new("research_catalog", &json!({"op":"read","id":id})))
                    .collect::<Result<Vec<_>>>()?;
                // Discovery can be necessary before the first read. An earlier task's list is not current evidence.
                if read.is_empty()
                    && !input.evidence.tools.iter().any(|entry| {
                        let record = &entry.value;
                        entry.complete
                            && entry.identity.eligible(input.scope, false, false)
                            && record.canonical_id == "research_catalog"
                            && record.executed_arguments == json!({"op":"list"})
                            && tool_record_eligible(record)
                            && record.success
                            && !record.output_truncated
                    })
                {
                    missing.push(ReworkCall::new("research_catalog", &json!({"op":"list"}))?);
                }
                return Ok(ValidationDecision::Complete {
                    outcome: GateOutcome::Fail,
                    reason: "comparison needs current reads of every requested source".into(),
                    metrics: json!({"unique":read.len(),"score":0.0,"missing_reads":missing}),
                    evidence_refs: vec![],
                });
            }
            if let Some(guidance) = guidance {
                judge_objective.push_str(&format!("\nCurrent operator clarification: {guidance}"));
            }
        }
        // Coverage is independent of the reply. A malformed answer may still need missing reads first.
        if let Some(fields) = &config.catalog_report_fields {
            if read.len() != documents().as_array().unwrap().len() {
                return Ok(decision(
                    GateOutcome::Unknown,
                    read.len(),
                    0.0,
                    "whole catalog unavailable",
                ));
            }
            if answer["sources"].as_array().is_none_or(|rows| {
                rows.iter()
                    .any(|row| fields.iter().any(|key| row.get(key).is_none()))
            }) {
                return Ok(decision(
                    GateOutcome::Fail,
                    read.len(),
                    0.0,
                    "required source field missing",
                ));
            }
        }
        if !factual_answer(&answer, &read) {
            return Ok(decision(
                GateOutcome::Fail,
                read.len(),
                0.0,
                "cite every distinct document read, using at least two sources and exact values for any reported source fields; include comparison and uncertainty",
            ));
        }
        let request = ValidationObservationRequest::Judge {
            id: "comparison".into(),
            config: JudgeGate {
                llm: Some(config.llm), pass_threshold: Some(config.pass_threshold),
                criteria: vec![
                    "Read the operator constraints in the objective before the candidate. Determine the eligible alternatives from retrieved_sources yourself, then check whether the answer includes an ineligible alternative or excludes an eligible one. A contradiction of a constraint, a missing necessary reference or an invented fact fails the entire answer: return {\"overall_score\":0.0}.".into(),
                    "Reject internally contradictory conclusions, including a wrong change from the prior eligible set. An unknown surcharge cannot make an already unaffordable base price affordable. Do not infer an absent limit from the proposed answer. Assess the requested priorities, trade-offs and uncertainty in any language. Distinguish known base costs from unknown extras. A supported negative conclusion can be correct. Return a JSON object with overall_score, never a bare number.".into(),
                ],
            },
            response: data.to_string(),
            objective: judge_objective,
        };
        if let Some(observation) = input.observations.get("comparison") {
            // A fixed standalone input can change independently of a task driver. Never reuse a score for another comparison.
            if observation.request != request {
                return Ok(decision(
                    GateOutcome::Unknown,
                    read.len(),
                    0.0,
                    "comparison request changed",
                ));
            }
            let ObservationResult::Judge { score } = observation.result else {
                return Ok(decision(
                    GateOutcome::Unknown,
                    read.len(),
                    0.0,
                    "judge unavailable",
                ));
            };
            return Ok(decision(
                if score >= config.pass_threshold {
                    GateOutcome::Pass
                } else {
                    GateOutcome::Fail
                },
                read.len(),
                score,
                if score >= config.pass_threshold {
                    "grounded comparison"
                } else {
                    "comparison below required score"
                },
            ));
        }
        // Never silently drop a constraint to fit the journal or dispatch a result that cannot be acknowledged.
        if task.is_some_and(|t| {
            t.validate_judge_checkpoint(
                &request,
                &Value::Null,
                &json!({"unique": read.len(), "score": f64::MIN_POSITIVE}),
            )
            .is_err()
        }) {
            return Ok(decision(
                GateOutcome::Unknown,
                read.len(),
                0.0,
                "comparison context exceeds checkpoint bound",
            ));
        }
        Ok(ValidationDecision::NeedObservations {
            requests: vec![request],
            checkpoint: Value::Null,
        })
    }
}

pub fn register(extensions: &mut AutonomyExtensions, corpus: Arc<Corpus>) -> Result<Arc<dyn Tool>> {
    extensions.register_validator(Arc::new(CorpusValidator::new(corpus.clone())))?;
    extensions.register_validation_target("corpus", "research-corpus", corpus.clone())?;
    Ok(Arc::new(Catalog(corpus)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn catalog_rejects_unknown_ids_and_counts_distinct_actual_reads() {
        let state = Arc::new(Corpus::default());
        let tool = Catalog(state.clone());
        let call = |args| tool.execute(args, ToolExecutionContext::test("research_catalog"));
        assert!(!call(json!({"op":"read","id":"fabricated"})).await.success);
        assert!(
            !call(json!({"op":"read","id":"alerts-a","path":"/tmp"}))
                .await
                .success
        );
        assert!(call(json!({"op":"list"})).await.success);
        assert_eq!(state.revision().unwrap(), "0");
        for _ in 0..2 {
            assert!(call(json!({"op":"read","id":"alerts-a"})).await.success);
        }
        assert_eq!(state.revision().unwrap(), "1");
        assert_eq!(state.read.lock().unwrap().len(), 1);
        assert!(Corpus::default().read.lock().unwrap().is_empty());
    }
    #[test]
    fn structural_answer_rejects_duplicates_unknowns_and_wrong_facts() {
        let mut answer = json!({"sources":[{"id":"alerts-a","monthly_usd":20,"events_per_minute":100,"p95_ms":800},{"id":"alerts-b","monthly_usd":40,"events_per_minute":400,"p95_ms":250}],"comparison":"trade-offs","uncertainty":"synthetic measurements"});
        let read = BTreeSet::from(["alerts-a".into(), "alerts-b".into()]);
        assert!(factual_answer(&answer, &read));
        let mut invented = answer.clone();
        invented["sources"][1]["sms_fee"] = json!(5);
        assert!(!factual_answer(&invented, &read));
        let mut wrong_type = answer.clone();
        wrong_type["sources"][0]["monthly_usd"] = json!("20");
        assert!(!factual_answer(&wrong_type, &read));
        wrong_type = answer.clone();
        wrong_type["comparison"] = json!(["a comparison"]);
        assert!(!factual_answer(&wrong_type, &read));
        wrong_type = answer.clone();
        wrong_type["uncertainty"] = json!({"note":"synthetic"});
        assert!(!factual_answer(&wrong_type, &read));
        assert!(!factual_answer(
            &answer,
            &BTreeSet::from(["alerts-a".into()])
        ));
        answer["sources"][1]["monthly_usd"] = json!(0);
        assert!(!factual_answer(&answer, &read));
        answer["sources"][1] = answer["sources"][0].clone();
        assert!(!factual_answer(&answer, &read));
    }
}
