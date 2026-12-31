// Rust-first observability example that prints aggregate metrics after chat turns.
//
// Flow: load YAML -> build observed agent -> run chat turns -> print report -> export files
//
// Run cargo run --bin report from examples/rust/observability with OPENAI_API_KEY set.
// The configured model receives two prompts and can incur charges. Keep the local report private.
// Remove the pricing entry in a copy of the YAML to see unpriced calls without a zero-cost claim.

use ai_agents::{Agent, AgentBuilder, Result};

#[tokio::main]
async fn main() -> Result<()> {
    let agent = AgentBuilder::from_yaml_file("agents/report_agent.yaml")?
        .auto_configure_llms()?
        .auto_configure_features()?
        .build()?;

    let prompts = [
        "Explain observability in one sentence.",
        "Why should unknown model prices not be counted as zero?",
    ];

    for prompt in prompts {
        let response = agent.chat(prompt).await?;
        println!("User: {}", prompt);
        println!("Agent: {}\n", response.content);
    }

    if let Some(observability) = agent.observability() {
        let report = observability.generate_report();
        println!("Total events: {}", report.summary.total_events);
        println!("LLM calls: {}", report.summary.total_llm_calls);
        let usage = observability.provider_usage();
        println!(
            "Provider calls with a price estimate {}/{} ({} simulated calls excluded)",
            usage.provider.priced, usage.provider.calls, usage.simulation.calls
        );
        println!(
            "Reported tokens {} / estimated tokens {} / missing calls {} / mixed calls {}",
            usage.provider.reported_tokens,
            usage.provider.estimated_tokens,
            usage.provider.missing,
            usage.provider.mixed,
        );
        let label = if usage.observations_incomplete || usage.provider.partial {
            "Partial estimate"
        } else {
            "Estimate"
        };
        match usage.provider.estimated_usd {
            Some(usd) => println!("{label} USD {usd:.8}"),
            None => println!("Full-call estimate unavailable"),
        }
        if let Some(usd) = usage.provider.subtotal_usd {
            println!("Known components USD {usd:.8} (can overlap the estimate)");
        }
        for call in usage.calls {
            let fields = &call.details.fields;
            println!(
                "{} via {:?} input={:?} output={:?} total={:?}",
                call.purpose, call.pricing_key, fields.input, fields.output, fields.total
            );
        }

        for metric in report.by_purpose {
            let purpose = metric
                .dimensions
                .get("purpose")
                .cloned()
                .unwrap_or_else(|| "unknown".to_string());
            println!(
                "purpose={} count={} p50={}ms p90={}ms tokens={}",
                purpose,
                metric.count,
                metric.latency.p50_ms,
                metric.latency.p90_ms,
                metric.tokens.total_tokens
            );
        }

        let export = observability.export().await?;
        for path in export.paths {
            println!("wrote {}", path.display());
        }
    }

    Ok(())
}
