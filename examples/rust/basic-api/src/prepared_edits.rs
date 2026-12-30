//! Run `cargo run --bin prepared-edits` from examples/rust/basic-api with the workspace toolchain.
//! No credentials, providers or storage are needed. The example only prepares declarations.
//! Flow: parse YAML -> edit the agent name -> compare source policies and legacy projections
//! Change the interval from 3 to 4 to see the edited value change while the legacy triple still gives 1.

use ai_agents::Result;
use ai_agents::spec::{PreparedAgentSpec, TaskIterationPolicy};

fn rename(source: &PreparedAgentSpec) -> Result<PreparedAgentSpec> {
    let mut edited = source.spec().clone();
    edited.name = "Intake".into();
    source.with_edited_spec(edited)
}

fn main() -> Result<()> {
    // Both inputs materialize 10 for ordinary chat. Only the second selects that cap for Tasks.
    for (setting, explicit) in [("", false), ("max_iterations: 10", true)] {
        let yaml = format!("name: Desk\nsystem_prompt: Respond\n{setting}\n");
        let source = PreparedAgentSpec::from_yaml_strict(&yaml)?;
        let edited = rename(&source)?;
        let expected = TaskIterationPolicy::unbounded().with_root_limit(explicit);
        assert_eq!(edited.task_iteration_policy(), &expected);

        // The old typed schema has only the number. Rebuilding with from_spec treats it as configured.
        let typed = edited.clone().try_into_spec()?;
        println!(
            "{} has chat limit {}, explicit Task limit = {explicit}",
            typed.name, typed.max_iterations
        );
        assert_eq!(typed.max_iterations, 10);
    }

    let source = PreparedAgentSpec::from_yaml_strict(
        r#"
name: Desk
system_prompt: Respond
memory:
  facts:
    enabled: true
    extraction: {interval_turns: 3}
"#,
    )?;
    let edited = rename(&source)?;
    assert_eq!(edited.fact_interval(), source.fact_interval());
    assert!(edited.clone().try_into_spec().is_err());

    // Demonstrate the old triple's omission only. Pass the edited declaration directly to real builders.
    let (typed, iterations, images) = edited.clone().into_complete_parts();
    let projected = PreparedAgentSpec::new(typed, iterations).with_image_policy(images);
    println!(
        "Fact interval in turns, edited = {}, legacy triple = {}",
        edited.fact_interval(),
        projected.fact_interval()
    );
    assert_eq!(projected.fact_interval(), 1);
    let _builder = ai_agents::AgentBuilder::from_prepared_spec(edited);
    Ok(())
}
