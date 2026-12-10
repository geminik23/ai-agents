use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{Row, SqlitePool, sqlite::SqliteConnectOptions};
use std::{path::Path, time::Duration};

const ORDER: &str = "order-1";
const SCHEMA: &str = "CREATE TABLE stock(sku TEXT PRIMARY KEY, available INTEGER NOT NULL CHECK(available>=0), arrival TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 0);
CREATE TABLE orders(id TEXT PRIMARY KEY, sku TEXT NOT NULL REFERENCES stock, qty INTEGER NOT NULL CHECK(qty>0), status TEXT NOT NULL CHECK(status IN ('open','reserved','referred')), version INTEGER NOT NULL);
CREATE TABLE proposals(id INTEGER PRIMARY KEY, session TEXT NOT NULL, order_id TEXT NOT NULL REFERENCES orders, sku TEXT NOT NULL REFERENCES stock, qty INTEGER NOT NULL, arrival TEXT NOT NULL, latest TEXT NOT NULL, stock_v INTEGER NOT NULL, order_v INTEGER NOT NULL);
CREATE TABLE reservations(id INTEGER PRIMARY KEY, proposal INTEGER UNIQUE NOT NULL REFERENCES proposals, order_id TEXT UNIQUE NOT NULL REFERENCES orders);
CREATE TABLE handoffs(id INTEGER PRIMARY KEY, session TEXT NOT NULL, order_id TEXT UNIQUE NOT NULL REFERENCES orders);
INSERT INTO stock(sku,available,arrival) VALUES ('blue-cup',1,'2026-12-11'),('white-cup',2,'2026-12-11');
INSERT INTO orders VALUES ('order-1','blue-cup',2,'open',0);";

#[derive(Clone)]
pub struct Ledger {
    pool: SqlitePool,
    session: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    pub proposal: i64,
    pub order: String,
    pub sku: String,
    pub quantity: i64,
    pub arrival: String,
    pub latest: String,
}

impl Ledger {
    /// Initialization is explicit and refuses to replace an existing database, including one being used by another window.
    pub async fn init(path: &Path) -> Result<Self> {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        let db = Self::open(path).await?;
        let mut tx = db.pool.begin().await?;
        sqlx::raw_sql(SCHEMA).execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(db)
    }
    pub async fn open(path: &Path) -> Result<Self> {
        let opts = SqliteConnectOptions::new()
            .filename(path)
            .foreign_keys(true)
            .busy_timeout(Duration::from_secs(5));
        Ok(Self {
            pool: SqlitePool::connect_with(opts).await?,
            session: uuid::Uuid::new_v4().to_string(),
        })
    }
    /// Operator-only. Even restoring the old quantity invalidates an outstanding proposal.
    pub async fn set_stock(&self, sku: &str, qty: i64) -> Result<()> {
        ensure!(
            qty >= 0
                && sqlx::query("UPDATE stock SET available=?,version=version+1 WHERE sku=?")
                    .bind(qty)
                    .bind(sku)
                    .execute(&self.pool)
                    .await?
                    .rows_affected()
                    == 1,
            "invalid stock update"
        );
        Ok(())
    }
    pub async fn inspect(&self) -> Result<Value> {
        let mut tx = self.pool.begin().await?;
        let o = sqlx::query("SELECT sku,qty,status FROM orders WHERE id=?")
            .bind(ORDER)
            .fetch_one(&mut *tx)
            .await?;
        let stock = sqlx::query("SELECT sku,available,arrival FROM stock ORDER BY sku")
            .fetch_all(&mut *tx)
            .await?
            .iter()
            .map(|row| {
                json!({
                    "sku": row.get::<String,_>("sku"),
                    "available": row.get::<i64,_>("available"),
                    "arrival": row.get::<String,_>("arrival")
                })
            })
            .collect::<Vec<_>>();
        let r = sqlx::query(
            "SELECT r.id,p.id AS proposal,p.sku,p.qty,p.arrival,p.session FROM reservations r
             JOIN proposals p ON p.id=r.proposal AND p.order_id=r.order_id WHERE r.order_id=?",
        )
        .bind(ORDER)
        .fetch_optional(&mut *tx)
        .await?
        .map(|row| {
            json!({
                "id": row.get::<i64,_>("id"),
                "proposal": row.get::<i64,_>("proposal"),
                "sku": row.get::<String,_>("sku"),
                "quantity": row.get::<i64,_>("qty"),
                "arrival": row.get::<String,_>("arrival"),
                "this_task": row.get::<String,_>("session")==self.session
            })
        });
        let h = sqlx::query("SELECT id,session FROM handoffs WHERE order_id=?")
            .bind(ORDER)
            .fetch_optional(&mut *tx)
            .await?
            .map(
                |r| json!({"id":r.get::<i64,_>(0),"this_task":r.get::<String,_>(1)==self.session}),
            );
        tx.commit().await?;
        Ok(
            json!({"order":ORDER,"sku":o.get::<String,_>(0),"quantity":o.get::<i64,_>(1),"status":o.get::<String,_>(2),"catalog":stock,"reservation":r,"handoff":h}),
        )
    }
    pub async fn propose(&self, sku: &str, latest: &str) -> Result<Offer> {
        let date = chrono::NaiveDate::parse_from_str(latest, "%Y-%m-%d")?;
        ensure!(
            date.to_string() == latest && latest.len() == 10,
            "use YYYY-MM-DD"
        );
        const INSERT: &str = "INSERT INTO proposals(session,order_id,sku,qty,arrival,latest,stock_v,order_v)
             SELECT ?,o.id,s.sku,o.qty,s.arrival,?,s.version,o.version FROM orders o JOIN stock s ON s.sku=?
             WHERE o.id=? AND o.status='open' AND s.available>=o.qty AND s.arrival<=? RETURNING id,qty,arrival";
        let r = sqlx::query(INSERT)
            .bind(&self.session)
            .bind(latest)
            .bind(sku)
            .bind(ORDER)
            .bind(latest)
            .fetch_optional(&self.pool)
            .await?
            .ok_or_else(|| {
                anyhow::anyhow!("no matching shipment; inspect current stock or ask for guidance")
            })?;
        Ok(Offer {
            proposal: r.get(0),
            order: ORDER.into(),
            sku: sku.into(),
            quantity: r.get(1),
            arrival: r.get(2),
            latest: latest.into(),
        })
    }
    pub async fn reserve(&self, offer: &Offer) -> Result<()> {
        // Take SQLite's writer reservation before checking any rows. No second writer can change stock between admission and commit.
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        const CHECK: &str = "SELECT count(*) FROM proposals p
             JOIN stock s ON s.sku=p.sku JOIN orders o ON o.id=p.order_id
             WHERE p.session=? AND p.id=? AND p.order_id=? AND p.sku=? AND p.qty=? AND p.arrival=? AND p.latest=?
               AND p.id=(SELECT max(id) FROM proposals WHERE session=p.session AND order_id=p.order_id)
               AND s.version=p.stock_v AND s.available>=p.qty AND s.arrival=p.arrival AND p.arrival<=p.latest
               AND o.status='open' AND o.version=p.order_v AND o.qty=p.qty";
        let valid: i64 = sqlx::query_scalar(CHECK)
            .bind(&self.session)
            .bind(offer.proposal)
            .bind(&offer.order)
            .bind(&offer.sku)
            .bind(offer.quantity)
            .bind(&offer.arrival)
            .bind(&offer.latest)
            .fetch_one(&mut *tx)
            .await?;
        ensure!(
            valid == 1,
            "proposal unavailable or changed; no reservation; obtain a new reviewed proposal"
        );
        sqlx::query("UPDATE stock SET available=available-?,version=version+1 WHERE sku=?")
            .bind(offer.quantity)
            .bind(&offer.sku)
            .execute(&mut *tx)
            .await?;
        sqlx::query("UPDATE orders SET sku=?,status='reserved',version=version+1 WHERE id=?")
            .bind(&offer.sku)
            .bind(&offer.order)
            .execute(&mut *tx)
            .await?;
        sqlx::query("INSERT INTO reservations(proposal,order_id) VALUES (?,?)")
            .bind(offer.proposal)
            .bind(&offer.order)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }
    pub async fn handoff(&self) -> Result<i64> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        ensure!(
            sqlx::query(
                "UPDATE orders SET status='referred',version=version+1 WHERE id=? AND status='open'"
            )
            .bind(ORDER)
            .execute(&mut *tx)
            .await?
            .rows_affected()
                == 1,
            "order already handled"
        );
        let id = sqlx::query("INSERT INTO handoffs(session,order_id) VALUES (?,?)")
            .bind(&self.session)
            .bind(ORDER)
            .execute(&mut *tx)
            .await?
            .last_insert_rowid();
        tx.commit().await?;
        Ok(id)
    }
}
