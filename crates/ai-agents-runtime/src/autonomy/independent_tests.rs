//! Exercise the actual controller and foreground turn, not a detached mock outcome.
use super::{
    runner_tests::{RecordingProvider, fixture},
    *,
};
use crate::{SharedBudget, SharedBudgetLimits};

// Observe actual entry rather than the earlier queue-to-running transition.
async fn entered(p: &RecordingProvider) {
    p.entered
        .as_ref()
        .unwrap()
        .acquire()
        .await
        .unwrap()
        .forget();
}

// A finished sibling must not wake a selective wait, and capacity must return without a foreground poll.
#[tokio::test]
async fn independent_capacity_and_selective_wait() {
    timeout(Duration::from_secs(10), async {
        let host = host(2, 3);
        let p = [
            RecordingProvider::gated(),
            RecordingProvider::gated(),
            RecordingProvider::gated(),
        ];
        let target = Arc::new(Target::default());
        let first = operation(p[0].clone());
        let a = host.submit("a", first.clone(), target.clone()).unwrap();
        assert!(host.submit("same runtime", first, target.clone()).is_err());
        let b = host
            .submit("b", operation(p[1].clone()), target.clone())
            .unwrap();
        entered(&p[0]).await;
        entered(&p[1]).await;
        let c = host
            .submit("c", operation(p[2].clone()), target.clone())
            .unwrap();
        assert!(
            host.submit(
                "overflow",
                operation(RecordingProvider::gated()),
                target.clone()
            )
            .is_err()
        );
        assert_eq!(host.status(c).unwrap().phase, WorkPhase::Queued);
        assert_eq!(p[2].calls.load(Ordering::SeqCst), 0);
        let mut wait = Box::pin(host.wait(a));
        p[1].release.as_ref().unwrap().add_permits(1);
        tokio::select! {_=&mut wait=>panic!("wrong sibling"),_=entered(&p[2])=>()};
        assert!(host.outcome(b).is_ok());
        assert!(futures::poll!(&mut wait).is_pending());
        drop(wait);
        for index in [0, 2] {
            p[index].release.as_ref().unwrap().add_permits(1);
        }
        for id in [a, c] {
            assert_eq!(
                host.wait(id).await.unwrap().phase,
                WorkPhase::Finished(TaskRunStatus::Completed)
            );
        }
        target.0.fetch_add(1, Ordering::SeqCst);
        assert!(host.outcome(b).is_err());
        assert!(host.shutdown().await.is_empty());
        assert!(
            host.submit("later", operation(RecordingProvider::gated()), target)
                .is_err()
        );
    })
    .await
    .unwrap();
}

// A correction cannot inherit an obsolete approval or automatically start a fresh model call.
#[tokio::test]
async fn independent_correction_requires_explicit_continue() {
    timeout(Duration::from_secs(10), async {
        let host = host(1, 2);
        let p = RecordingProvider::gated();
        let id = host
            .submit("a", operation(p.clone()), Arc::new(Target::default()))
            .unwrap();
        entered(&p).await;
        let old = host.status(id).unwrap();
        host.correct(old, "check seats at 20:00".into()).unwrap();
        assert!(host.status(id).unwrap().correction_pending);
        assert!(host.cancel(old).is_err());
        p.release.as_ref().unwrap().add_permits(1);
        let pause = host.wait(id).await.unwrap();
        assert_eq!(pause.phase, WorkPhase::Paused);
        assert_eq!((pause.objective_revision, pause.attempt), (1, 1));
        assert_eq!(p.calls.load(Ordering::SeqCst), 1);
        let other = host
            .submit(
                "b",
                operation(RecordingProvider::new(&["done"])),
                Arc::new(Target::default()),
            )
            .unwrap();
        assert_eq!(
            host.wait(other).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Completed)
        );
        host.resume(pause, TaskResumeInput::Continue).unwrap();
        assert!(host.resume(pause, TaskResumeInput::Continue).is_err());
        p.release.as_ref().unwrap().add_permits(1);
        assert_eq!(
            host.wait(id).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Completed)
        );
        let WorkOutcome::Task(done) = host.outcome(id).unwrap() else {
            panic!()
        };
        assert_eq!(done.run.objective, "check seats at 20:00");
        assert_eq!(done.run.counters.llm_attempts, 2);
        assert_eq!(host.budget().snapshot().llm_calls, 3);
        assert!(host.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::time::timeout;

#[derive(Default)]
struct Target(AtomicUsize);
impl HostRevisionSource for Target {
    // Replacing a file even with identical bytes advances this host-owned generation.
    fn revision(&self) -> ai_agents_core::Result<String> {
        Ok(self.0.load(Ordering::SeqCst).to_string())
    }
}

// Independent work must use the same live account while no worker writes the foreground history.
fn host(limit: usize, capacity: usize) -> IndependentWorkHost {
    let (chat, _, _) = fixture(RecordingProvider::new(&["first", "second"]), 4);
    IndependentWorkHost::new(
        chat,
        SharedBudget::new(SharedBudgetLimits {
            max_llm_calls: Some(10),
            ..Default::default()
        })
        .unwrap(),
        limit,
        capacity,
    )
    .unwrap()
}

// Bind a fresh, independently owned runtime, not a second handle to the conversation.
fn operation(provider: Arc<RecordingProvider>) -> WorkOperation {
    WorkOperation::Task {
        runner: Arc::new(fixture(provider, 4).1),
        objective: "check seats at 19:00".into(),
    }
}

// The provider must have actually entered before either of the two foreground turns.
#[tokio::test]
async fn independent_two_replies_before_release() {
    timeout(Duration::from_secs(10), async {
        let host = host(1, 2);
        let provider = RecordingProvider::gated();
        let op = operation(provider.clone());
        let target = Arc::new(Target::default());
        let id = host.submit("seat", op.clone(), target.clone()).unwrap();
        provider
            .entered
            .as_ref()
            .unwrap()
            .acquire()
            .await
            .unwrap()
            .forget();
        assert_eq!(id, host.submit("seat", op, target.clone()).unwrap());
        assert!(
            host.submit("seat", operation(RecordingProvider::gated()), target)
                .is_err()
        );
        assert_eq!(host.chat("one").await.unwrap().content, "first");
        assert_eq!(host.chat("two").await.unwrap().content, "second");
        assert_eq!(host.status(id).unwrap().phase, WorkPhase::Running);
        assert_eq!(host.budget().snapshot().llm_calls, 3);
        provider.release.as_ref().unwrap().add_permits(1);
        assert_eq!(
            host.wait(id).await.unwrap().phase,
            WorkPhase::Finished(TaskRunStatus::Completed)
        );
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(matches!(host.outcome(id).unwrap(), WorkOutcome::Task(_)));
        assert!(host.shutdown().await.is_empty());
    })
    .await
    .unwrap();
}
