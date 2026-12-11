//! OpenAI provider (`openai::provider()`, `openai::builder()`), serving OpenAI Responses
//! (default), Chat Completions, Speech, and Transcription with the bundled models.dev catalog.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::protocols::openai_chat;
use crate::protocols::openai_responses;
#[cfg(feature = "speech")]
use crate::protocols::openai_speech;
#[cfg(feature = "transcription")]
use crate::protocols::openai_transcription;
use crate::provider::{AuthSource, Provider};
use crate::schema::tools::ToolDefinition;
use crate::secret::Secret;

pub use crate::protocols::openai_responses::{
    AllowedTools, ContextManagementEntry, OpenAiResponsesOptions, ReasoningContext, ReasoningMode,
    ServiceTier, StreamOptions, TextVerbosity, Truncation,
};
#[cfg(feature = "speech")]
pub use crate::protocols::openai_speech::OpenAiSpeechOptions;
#[cfg(feature = "transcription")]
pub use crate::protocols::openai_transcription::OpenAiTranscriptionOptions;

/// Default base URL (`https://api.openai.com/v1`).
pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Build the default OpenAI provider reading `OPENAI_API_KEY` lazily on each request.
///
/// Serves OpenAI Responses as the default language API (`provider.model("gpt-5.4")`) and
/// Chat Completions via `provider.model_with("gpt-4.1-mini", ModelDefinition::api("chat-completions"))`.
pub fn provider() -> Provider {
    builder().build()
}

/// Start configuring an OpenAI provider (`organization`, `project`, `query_param`, `base_url`, ...).
pub fn builder() -> OpenAiProviderBuilder {
    OpenAiProviderBuilder::default()
}

/// Builder for configuring OpenAI provider.
#[derive(Debug, Clone, Default)]
pub struct OpenAiProviderBuilder {
    base_url: Option<String>,
    api_key: Option<Secret>,
    organization: Option<String>,
    project: Option<String>,
    headers: Vec<(String, String)>,
    query: Vec<(String, String)>,
}

impl OpenAiProviderBuilder {
    /// Set base URL.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Set API key.
    pub fn api_key(mut self, key: impl Into<Secret>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set organization.
    pub fn organization(mut self, organization: impl Into<String>) -> Self {
        self.organization = Some(organization.into());
        self
    }

    /// Set project.
    pub fn project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Set header.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Set query param.
    pub fn query_param(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.query.push((name.into(), value.into()));
        self
    }

    /// Build.
    pub fn build(self) -> Provider {
        let auth = match self.api_key {
            Some(key) => AuthSource::bearer(key),
            None => AuthSource::bearer_env(["OPENAI_API_KEY"]),
        };
        let mut pb = Provider::builder("openai")
            .base_url(self.base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_owned()))
            .auth(auth)
            .api(openai_responses::api().with(|o| {
                o.native_defaults_fn = Some(Arc::new(
                    crate::protocols::shared::openai_responses_default_options,
                ));
            }))
            .api(openai_chat::api().with(|o| {
                o.native_defaults_fn =
                    Some(Arc::new(crate::protocols::shared::openai_default_options));
                o.capabilities.affinity = Some(true);
            }));

        #[cfg(feature = "speech")]
        {
            pb = pb.api(openai_speech::api());
        }
        #[cfg(feature = "transcription")]
        {
            pb = pb.api(openai_transcription::api());
        }
        #[cfg(feature = "catalog")]
        {
            pb = pb.catalog(crate::catalog::openai().clone());
        }

        if let Some(org) = self.organization {
            pb = pb.header("openai-organization", org);
        }
        if let Some(proj) = self.project {
            pb = pb.header("openai-project", proj);
        }
        for (k, v) in self.headers {
            pb = pb.header(k, v);
        }
        for (k, v) in self.query {
            pb = pb.query_param(k, v);
        }

        pb.build_builtin()
    }
}

/// Attach an `OpenAI-Organization` header to an OpenAI [`Provider`].
pub fn with_organization(provider: Provider, organization: impl Into<String>) -> Provider {
    provider.header("OpenAI-Organization", organization)
}

/// Attach an `OpenAI-Project` header to an OpenAI [`Provider`].
pub fn with_project(provider: Provider, project: impl Into<String>) -> Provider {
    provider.header("OpenAI-Project", project)
}

/// Options for OpenAI's hosted `image_generation` tool in Responses.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageGenerationOptions {
    /// Action.
    pub action: Option<String>,
    /// Background.
    pub background: Option<String>,
    /// Input fidelity.
    pub input_fidelity: Option<String>,
    /// Output compression.
    pub output_compression: Option<u64>,
    /// Output format.
    pub output_format: Option<String>,
    /// Partial images.
    pub partial_images: Option<u64>,
    /// Quality.
    pub quality: Option<String>,
    /// Size.
    pub size: Option<String>,
}

impl ImageGenerationOptions {
    /// Create a new `ImageGenerationOptions`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set action.
    pub fn action(mut self, action: impl Into<String>) -> Self {
        self.action = Some(action.into());
        self
    }

    /// Set background.
    pub fn background(mut self, background: impl Into<String>) -> Self {
        self.background = Some(background.into());
        self
    }

    /// Set input fidelity.
    pub fn input_fidelity(mut self, fidelity: impl Into<String>) -> Self {
        self.input_fidelity = Some(fidelity.into());
        self
    }

    /// Set output compression.
    pub fn output_compression(mut self, compression: u64) -> Self {
        self.output_compression = Some(compression);
        self
    }

    /// Set output format.
    pub fn output_format(mut self, format: impl Into<String>) -> Self {
        self.output_format = Some(format.into());
        self
    }

    /// Set partial images.
    pub fn partial_images(mut self, count: u64) -> Self {
        self.partial_images = Some(count);
        self
    }

    /// Set quality.
    pub fn quality(mut self, quality: impl Into<String>) -> Self {
        self.quality = Some(quality.into());
        self
    }

    /// Set size.
    pub fn size(mut self, size: impl Into<String>) -> Self {
        self.size = Some(size.into());
        self
    }
}

/// Build OpenAI's hosted `image_generation` [`ToolDefinition`] for OpenAI Responses.
pub fn image_generation(options: ImageGenerationOptions) -> ToolDefinition {
    let mut cfg = Map::new();
    cfg.insert("type".into(), Value::String("image_generation".into()));
    if let Some(v) = options.action {
        cfg.insert("action".into(), Value::String(v));
    }
    if let Some(v) = options.background {
        cfg.insert("background".into(), Value::String(v));
    }
    if let Some(v) = options.input_fidelity {
        cfg.insert("input_fidelity".into(), Value::String(v));
    }
    if let Some(v) = options.output_compression {
        cfg.insert("output_compression".into(), Value::Number(v.into()));
    }
    if let Some(v) = options.output_format {
        cfg.insert("output_format".into(), Value::String(v));
    }
    if let Some(v) = options.partial_images {
        cfg.insert("partial_images".into(), Value::Number(v.into()));
    }
    if let Some(v) = options.quality {
        cfg.insert("quality".into(), Value::String(v));
    }
    if let Some(v) = options.size {
        cfg.insert("size".into(), Value::String(v));
    }
    let mut native = Map::new();
    native.insert("openai".into(), Value::Object(cfg));

    let mut schema = Map::with_capacity(3);
    schema.insert("type".into(), Value::String("object".into()));
    schema.insert("properties".into(), Value::Object(Map::new()));
    schema.insert("additionalProperties".into(), Value::Bool(false));

    ToolDefinition::new(
        "image_generation",
        "Generate or edit an image using OpenAI's hosted image generation tool.",
        schema,
    )
    .with_native(native)
}
