//! Shared memory — retrieval over the project's **memory index** (the same
//! MiniLM vector store the Memory ▸ Graph / Chat features build).
//!
//! `memory_search` on the memory tool server answers from it alongside the
//! record, so every agent that takes the server reaches the long-term index
//! through one tool (ADR-0010: nothing is pushed per turn any more).
//!
//! Retrieval runs through the fused `MemoryEngine` (HNSW + graph) using the
//! single app-wide MiniLM provider held by [`MemoryRegistry`] — the same
//! instance the indexer, graph, query and chat share, so the model is never
//! re-loaded here. **Strictly best-effort**: a missing model, an unbuilt
//! index, or any error is a silent empty result, and the whole call is
//! time-bounded so it can never stall a tool call.

use std::sync::Arc;
use std::time::Duration;

use tauri::{AppHandle, Manager};

use super::memory_indexer::MemoryRegistry;

/// Hard cap on the whole retrieve (embed + search + corpus read).
const RETRIEVE_TIMEOUT_SECS: u64 = 6;

#[derive(Debug, Clone)]
pub struct RetrievedDoc {
    /// The corpus id of the hit (`shared:<kind>:<entry id>` for a promoted
    /// record entry). Carried so `memory_search` can tell a document that came
    /// from a record entry apart from one that did not.
    pub id: String,
    pub title: String,
    pub source: String,
    pub text: String,
}

/// Retrieve up to `top_k` index docs relevant to `query`, via the fused
/// `MemoryEngine`: HNSW (embedding, primary) + graph (down-weighted),
/// RRF-fused and Jaccard-deduped behind the engine. The memory tool server's
/// `memory_search` is its consumer, so it improves every agent.
///
/// Empty on any failure (no model, no engine, timeout) — callers treat empty as
/// "skip". Time-bounded so it can never stall a tool call.
pub async fn retrieve(
    app: &AppHandle,
    project_path: &str,
    query: &str,
    top_k: usize,
) -> Vec<RetrievedDoc> {
    match tokio::time::timeout(
        Duration::from_secs(RETRIEVE_TIMEOUT_SECS),
        retrieve_engine(app, project_path, query, top_k),
    )
    .await
    {
        Ok(docs) => docs,
        Err(_) => {
            tracing::warn!(target: "atlas::shared_memory", "index retrieval exceeded {RETRIEVE_TIMEOUT_SECS}s; skipping");
            Vec::new()
        }
    }
}

/// Engine-backed retrieval: resolve the project's `MemoryEngine` through the
/// registry, embed+fuse via [`MemoryEngine::retrieve`]
/// using the registry's **shared** provider, and map `atlas_memory::RetrievedDoc`
/// onto the local [`RetrievedDoc`].
async fn retrieve_engine(
    app: &AppHandle,
    project_path: &str,
    query: &str,
    top_k: usize,
) -> Vec<RetrievedDoc> {
    if query.trim().len() < 4 || top_k == 0 {
        return Vec::new();
    }
    let registry = app.state::<Arc<MemoryRegistry>>();
    // Shared on-device provider (loaded once, reused by the indexer). Absent until
    // the MiniLM model is downloaded → nothing to retrieve, skip silently.
    let Some(provider) = registry.provider(app).await else {
        return Vec::new();
    };
    let Ok(engine) = registry.inner().engine_for_async(project_path).await else {
        return Vec::new();
    };
    engine
        .retrieve(query, top_k, &provider)
        .await
        .into_iter()
        .map(|d| RetrievedDoc {
            id: d.id,
            title: d.title,
            source: d.source,
            text: d.text,
        })
        .collect()
}

/// Drop one document from the project's index, now rather than at the next
/// whole-corpus pass.
///
/// `memory_forget` calls this so that `{"forgotten": true}` is true of the
/// index as well as the record. An index pass running meanwhile does not bring
/// the document back (`CorpusIndex::apply`). A failure asks for a reindex: a
/// pass that gathers the corpus again no longer finds the entry.
///
/// Returns whether the document was actually removed.
pub async fn evict_doc(app: &AppHandle, project_path: &str, doc_id: &str) -> bool {
    let registry = app.state::<Arc<MemoryRegistry>>();
    let Ok(engine) = registry.inner().engine_for_async(project_path).await else {
        return false;
    };
    let id = doc_id.to_string();
    let evicted = tokio::task::spawn_blocking(move || engine.evict(&id))
        .await
        .map_err(anyhow::Error::from)
        .and_then(|r| r);
    match evicted {
        Ok(removed) => removed,
        Err(e) => {
            tracing::warn!(target: "atlas::shared_memory", doc_id, "evict failed: {e:#}");
            registry.enqueue_index(project_path);
            false
        }
    }
}
