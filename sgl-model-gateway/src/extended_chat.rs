//! Chat completion request wrapper that preserves engine-specific fields.
//!
//! `openai-protocol` 1.0.0's `ChatCompletionRequest` does not keep unknown JSON
//! keys. Fields the SGLang Python backend understands (notably `cache_salt`) are
//! therefore dropped when the gateway deserializes and re-serializes a
//! `/v1/chat/completions` body before forwarding it to a worker.
//!
//! This wrapper flattens the typed request together with a catch-all map so
//! those extensions survive the round trip. Newer `openai-protocol` releases
//! provide the same shape natively; keep this local wrapper until the gateway
//! can bump that dependency.

use std::ops::{Deref, DerefMut};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use validator::Validate;

use crate::protocols::{
    chat::ChatCompletionRequest,
    common::GenerationRequest,
    validated::Normalizable,
};

/// Chat completion request that keeps engine-specific top-level fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtendedChatCompletionRequest {
    #[serde(flatten)]
    pub inner: ChatCompletionRequest,

    /// Extension fields not modeled on `ChatCompletionRequest` in the pinned
    /// openai-protocol version (e.g. `cache_salt`, `extra_key`).
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ExtendedChatCompletionRequest {
    /// Build from a typed request with no extra fields.
    pub fn from_inner(inner: ChatCompletionRequest) -> Self {
        Self {
            inner,
            extra: Map::new(),
        }
    }
}

impl From<ChatCompletionRequest> for ExtendedChatCompletionRequest {
    fn from(inner: ChatCompletionRequest) -> Self {
        Self::from_inner(inner)
    }
}

impl Deref for ExtendedChatCompletionRequest {
    type Target = ChatCompletionRequest;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for ExtendedChatCompletionRequest {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl Validate for ExtendedChatCompletionRequest {
    fn validate(&self) -> Result<(), validator::ValidationErrors> {
        self.inner.validate()
    }
}

impl Normalizable for ExtendedChatCompletionRequest {
    fn normalize(&mut self) {
        self.inner.normalize();
    }
}

impl GenerationRequest for ExtendedChatCompletionRequest {
    fn is_stream(&self) -> bool {
        self.inner.is_stream()
    }

    fn get_model(&self) -> Option<&str> {
        self.inner.get_model()
    }

    fn extract_text_for_routing(&self) -> String {
        self.inner.extract_text_for_routing()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn minimal_chat_json() -> Value {
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1
        })
    }

    #[test]
    fn cache_salt_survives_deserialize_serialize_roundtrip() {
        let mut body = minimal_chat_json();
        body["cache_salt"] = json!("tenant-a");

        let parsed: ExtendedChatCompletionRequest =
            serde_json::from_value(body).expect("deserialize extended chat");
        assert_eq!(
            parsed.extra.get("cache_salt").and_then(Value::as_str),
            Some("tenant-a")
        );

        let forwarded = serde_json::to_value(&parsed).expect("serialize extended chat");
        assert_eq!(
            forwarded.get("cache_salt").and_then(Value::as_str),
            Some("tenant-a"),
            "cache_salt must be forwarded to the worker"
        );
        assert_eq!(forwarded["model"], "test-model");
    }

    #[test]
    fn typed_chat_request_drops_cache_salt() {
        // Documents the openai-protocol 1.0.0 failure mode this wrapper fixes.
        let mut body = minimal_chat_json();
        body["cache_salt"] = json!("tenant-a");

        let parsed: ChatCompletionRequest =
            serde_json::from_value(body).expect("deserialize typed chat");
        let forwarded = serde_json::to_value(&parsed).expect("serialize typed chat");
        assert!(
            forwarded.get("cache_salt").is_none(),
            "typed ChatCompletionRequest must drop cache_salt without the wrapper"
        );
    }

    #[test]
    fn extra_key_and_unrelated_extensions_roundtrip() {
        let mut body = minimal_chat_json();
        body["cache_salt"] = json!("ns-1");
        body["extra_key"] = json!("k");
        body["priority"] = json!(10);

        let parsed: ExtendedChatCompletionRequest =
            serde_json::from_value(body).expect("deserialize");
        let forwarded = serde_json::to_value(&parsed).expect("serialize");
        assert_eq!(forwarded["cache_salt"], "ns-1");
        assert_eq!(forwarded["extra_key"], "k");
        assert_eq!(forwarded["priority"], 10);
    }

    #[test]
    fn request_without_extensions_still_validates() {
        let parsed: ExtendedChatCompletionRequest =
            serde_json::from_value(minimal_chat_json()).expect("deserialize");
        parsed.validate().expect("validate");
        assert!(parsed.extra.is_empty());
        let forwarded = serde_json::to_value(&parsed).expect("serialize");
        assert!(forwarded.get("cache_salt").is_none());
    }
}
