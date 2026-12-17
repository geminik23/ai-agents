use anyhow::Result;
use example_order_resolution::ledger::Ledger;
use serde_json::{Value, json};
use sqlx::{
    Connection,
    sqlite::{SqliteConnectOptions, SqliteConnection},
};

async fn setup() -> Result<(tempfile::TempDir, Ledger, Ledger, SqliteConnection)> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("orders.sqlite");
    let first = Ledger::init(&path).await?;
    let second = Ledger::open(&path).await?;
    let observer =
        SqliteConnection::connect_with(&SqliteConnectOptions::new().filename(&path)).await?;
    Ok((dir, first, second, observer))
}
fn white(s: &Value) -> &Value {
    &s["catalog"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["sku"] == "white-cup")
        .unwrap()["available"]
}
#[tokio::test]
async fn stale_and_changed_back_stock_never_reserves() -> Result<()> {
    let (_dir, app, other, _) = setup().await?;
    let offer = app.propose("white-cup", "2026-12-11").await?;
    for stock in [1, 2] {
        other.set_stock("white-cup", stock).await?;
        assert!(app.reserve(&offer).await.is_err());
        let s = other.inspect().await?;
        assert_eq!(s["sku"], "blue-cup");
        assert_eq!(white(&s), &json!(stock));
        assert!(s["reservation"].is_null());
    }
    Ok(())
}
#[tokio::test]
async fn superseded_modified_and_foreign_proposals_cannot_change_order() -> Result<()> {
    let (_dir, app, other, _) = setup().await?;
    assert!(app.propose("white-cup", "2026-12-10").await.is_err());
    let old = app.propose("white-cup", "2026-12-11").await?;
    other.set_stock("blue-cup", 2).await?;
    let new = app.propose("blue-cup", "2026-12-11").await?;
    assert!(app.reserve(&old).await.is_err());
    assert!(other.reserve(&new).await.is_err());
    let mut changed = new.clone();
    changed.quantity = 1;
    assert!(app.reserve(&changed).await.is_err());
    assert!(app.inspect().await?["reservation"].is_null());
    app.reserve(&new).await?;
    assert!(app.reserve(&new).await.is_err());
    assert_eq!(other.inspect().await?["reservation"]["quantity"], 2);
    Ok(())
}
#[tokio::test]
async fn writer_race_has_one_winner_and_no_partial_effects() -> Result<()> {
    let (_dir, a, b, mut observer) = setup().await?;
    let x = a.propose("white-cup", "2026-12-11").await?;
    let y = b.propose("white-cup", "2026-12-11").await?;
    let lock = observer.begin_with("BEGIN IMMEDIATE").await?;
    let mut first = Box::pin(a.reserve(&x));
    let mut second = Box::pin(b.reserve(&y));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(futures::poll!(&mut second).is_pending());
    lock.commit().await?;
    let (one, two) = tokio::join!(first, second);
    assert_ne!(one.is_ok(), two.is_ok());
    let s = b.inspect().await?;
    assert_eq!(s["sku"], "white-cup");
    assert_eq!(white(&s), &json!(0));
    assert_eq!(
        s["reservation"]["proposal"],
        if one.is_ok() { x.proposal } else { y.proposal }
    );
    Ok(())
}
#[tokio::test]
async fn failed_last_insert_rolls_back_decrement_and_item_change() -> Result<()> {
    let (_dir, app, other, mut observer) = setup().await?;
    let x = app.propose("white-cup", "2026-12-11").await?;
    sqlx::query("CREATE TRIGGER reject_test BEFORE INSERT ON reservations BEGIN SELECT RAISE(ABORT,'test'); END").execute(&mut observer).await?;
    assert!(app.reserve(&x).await.is_err());
    let s = other.inspect().await?;
    assert_eq!(s["sku"], "blue-cup");
    assert_eq!(white(&s), &json!(2));
    assert!(s["reservation"].is_null());
    Ok(())
}

#[tokio::test]
async fn uncommitted_stock_writer_wins_before_reservation_admission() -> Result<()> {
    let (_dir, app, other, mut conn) = setup().await?;
    let offer = app.propose("white-cup", "2026-12-11").await?;
    let mut writer = conn.begin_with("BEGIN IMMEDIATE").await?;
    sqlx::query("UPDATE stock SET available=1, version=version+1 WHERE sku=?")
        .bind("white-cup")
        .execute(&mut *writer)
        .await?;
    let mut booking = Box::pin(app.reserve(&offer));
    assert!(futures::poll!(&mut booking).is_pending());
    writer.commit().await?;
    assert!(booking.await.is_err());
    let s = other.inspect().await?;
    assert_eq!(s["status"], "open");
    assert_eq!(white(&s), &json!(1));
    assert!(s["reservation"].is_null());
    Ok(())
}
#[tokio::test]
async fn unrelated_sku_change_does_not_invalidate_offer() -> Result<()> {
    let (_dir, app, other, _) = setup().await?;
    let offer = app.propose("white-cup", "2026-12-11").await?;
    other.set_stock("blue-cup", 5).await?;
    app.reserve(&offer).await?;
    let s = other.inspect().await?;
    assert_eq!(s["status"], "reserved");
    assert_eq!(s["catalog"][0]["available"], 5);
    assert_eq!(white(&s), &json!(0));
    Ok(())
}
