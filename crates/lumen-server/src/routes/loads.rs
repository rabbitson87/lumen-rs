use atomic_http::external::http::{Request, Response};
use atomic_http::*;

use super::respond;
use crate::engine::EngineHandle;

/// `GET /v1/loads` — pure-JSON serving stats snapshot (WS-F #2).
///
/// Read counters directly from the handle without queuing behind inference.
pub async fn handle(
    _request: Request<ArenaBody>,
    response: Response<ArenaWriter>,
    handle: EngineHandle,
) -> Result<(), SendableError> {
    let snapshot = handle.load_stats().snapshot();
    respond(response, 200, &snapshot).await
}
