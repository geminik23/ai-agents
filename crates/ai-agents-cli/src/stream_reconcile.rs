use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FinalContent<'a> {
    Unchanged,
    Suffix(&'a str),
    Authoritative(&'a str),
}

pub(crate) fn reconcile_final_content<'a>(
    streamed: &str,
    final_content: &'a str,
) -> FinalContent<'a> {
    if final_content == streamed {
        FinalContent::Unchanged
    } else if let Some(suffix) = final_content.strip_prefix(streamed) {
        FinalContent::Suffix(suffix)
    } else {
        FinalContent::Authoritative(final_content)
    }
}

// A batch can emit every start before any result. Each line must stand on its own.
pub(crate) fn tool_line(id: &str, name: &str, success: Option<bool>) -> String {
    let status = match success {
        Some(true) => "ok",
        Some(false) => "failed",
        None => "requested",
    };
    format!(
        "[Tool: {} ({}) {status}]",
        name.escape_debug(),
        id.escape_debug()
    )
}

pub(crate) fn state_line(from: Option<&str>, to: &str) -> String {
    match from {
        Some(from) => format!("[State: {from} -> {to}]"),
        None => format!("[State: {to}]"),
    }
}

pub(crate) fn unique_tool_names(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = HashSet::new();
    names
        .into_iter()
        .filter(|name| seen.insert(name.clone()))
        .collect()
}

pub(crate) fn unseen_unique_tool_names(
    names: impl IntoIterator<Item = String>,
    observed: &[String],
) -> Vec<String> {
    let mut seen: HashSet<String> = observed.iter().cloned().collect();
    names
        .into_iter()
        .filter(|name| seen.insert(name.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_and_state_lines_do_not_infer_missing_evidence() {
        assert_eq!(
            tool_line("a", "lookup", None),
            "[Tool: lookup (a) requested]"
        );
        assert_eq!(
            tool_line("b", "lookup", Some(false)),
            "[Tool: lookup (b) failed]"
        );
        assert_eq!(
            tool_line("a", "lookup", Some(true)),
            "[Tool: lookup (a) ok]"
        );
        assert!(!tool_line("a\n", "lookup", None).contains('\n'));
        assert_eq!(state_line(None, "new"), "[State: new]");
        assert_eq!(state_line(Some("old"), "new"), "[State: old -> new]");
    }

    #[test]
    fn matching_final_content_is_unchanged() {
        assert_eq!(
            reconcile_final_content("hello", "hello"),
            FinalContent::Unchanged
        );
    }

    #[test]
    fn extending_final_content_returns_only_suffix() {
        assert_eq!(
            reconcile_final_content("hello", "hello world"),
            FinalContent::Suffix(" world")
        );
    }

    #[test]
    fn divergent_final_content_is_authoritative() {
        assert_eq!(
            reconcile_final_content("draft", "final answer"),
            FinalContent::Authoritative("final answer")
        );
    }

    #[test]
    fn empty_stream_treats_final_content_as_suffix() {
        assert_eq!(
            reconcile_final_content("", "complete answer"),
            FinalContent::Suffix("complete answer")
        );
    }

    #[test]
    fn unique_tool_names_preserve_first_seen_order() {
        assert_eq!(
            unique_tool_names(vec![
                "search".to_string(),
                "read".to_string(),
                "search".to_string(),
            ]),
            vec!["search".to_string(), "read".to_string()]
        );
    }

    #[test]
    fn unseen_tool_names_omit_chunk_observations_and_duplicates() {
        assert_eq!(
            unseen_unique_tool_names(
                vec![
                    "search".to_string(),
                    "read".to_string(),
                    "read".to_string(),
                    "write".to_string(),
                ],
                &["search".to_string(), "write".to_string()],
            ),
            vec!["read".to_string()]
        );
    }
}
