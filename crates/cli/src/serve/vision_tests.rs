//! End-to-end `fwe serve` multimodal tests exercising `tiny_glm5_gguf` + `tiny_glm5v_mmproj_gguf`
//! across `/props`, `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`,
//! `/fwe/v1/signals`, SSRF/media validation, and all four prompt-prefix cache tiers (resident slot,
//! sequence checkpoints, RAM `PromptCache`, and disk `PromptCacheDisk` `FWED` v2).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use fwe_core::attention::KvPrecision;
use fwe_formats::mmproj::LoadedGlm5Mmproj;
use fwe_glm5_fixture::mmproj::tiny_glm5v_mmproj_gguf;
use fwe_glm5_fixture::tiny_glm5_gguf;
use fwe_runtime::sampling::SamplingParams;
use serde_json::{Value, json};

use super::http::AuthPolicy;
use super::prompt_cache::PromptCacheLimit;
use super::prompt_cache_disk::{DiskCacheConfig, DiskCacheSettings, PromptCacheDisk};
use super::sched::SlotRun;
use super::signals;
use super::slot::{GenerationRequest, ModelSlot, SlotEngine, SlotSettings, StepStatus};
use super::vision::{
    ImagePayloadRef, ImageSpan, MAX_IMAGES_PER_REQUEST, VisionProcessor, encode_test_base64,
    encode_test_png, resolve_image_token_id, vision_model_weights_identity,
};
use super::{
    DEFAULT_SHUTDOWN_TIMEOUT_MS, DefaultSamplingConfig, ServerConfig, SharedState, ShutdownSignal,
    run_slot_worker, start_http,
};
use crate::chat::{ChatDialect as _, Glm5Next, StreamContentSplitter};
use crate::engine::{EngineLoadOptions, LoadedEngine, ModelCheckpoint, load_engine};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const API_KEY: &str = "vision-test-key";

fn pattern_rgb(width: u32, height: u32, variant: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for y in 0..height {
        for x in 0..width {
            match variant {
                0 => {
                    rgb.push(((x * 9 + y * 3) & 0xFF) as u8);
                    rgb.push(((x * 2 + y * 11) & 0xFF) as u8);
                    rgb.push(40);
                }
                1 => {
                    let checker = (((x / 4) + (y / 4)) & 1) as u8;
                    let hi = if checker == 0 { 240 } else { 15 };
                    let lo = 255 - hi;
                    rgb.push(lo);
                    rgb.push(hi);
                    rgb.push(hi);
                }
                _ => {
                    let band = if y < height / 2 { 220 } else { 30 };
                    rgb.push(band);
                    rgb.push(255 - band);
                    rgb.push(((x * 7) & 0xFF) as u8);
                }
            }
        }
    }
    rgb
}

fn png_b64(width: u32, height: u32, variant: u8) -> Result<String, Box<dyn std::error::Error>> {
    let png = encode_test_png(width, height, &pattern_rgb(width, height, variant));
    Ok(encode_test_base64(&png))
}

fn png_data_url(
    width: u32,
    height: u32,
    variant: u8,
) -> Result<String, Box<dyn std::error::Error>> {
    Ok(format!(
        "data:image/png;base64,{}",
        png_b64(width, height, variant)?
    ))
}

fn http_get(path: &str) -> String {
    format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {API_KEY}\r\nConnection: close\r\n\r\n"
    )
}

fn http_post(path: &str, body: &Value) -> String {
    let bytes = body.to_string();
    format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {API_KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bytes}",
        bytes.len()
    )
}

fn http_post_anthropic(path: &str, body: &Value) -> String {
    let bytes = body.to_string();
    format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: {API_KEY}\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bytes}",
        bytes.len()
    )
}

fn exchange_split(
    addr: SocketAddr,
    request: &str,
) -> Result<(u16, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr)?;
    stream.write_all(request.as_bytes())?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("malformed HTTP response: {raw}"))?;
    let status_line = head.lines().next().ok_or("missing HTTP status line")?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("missing HTTP status code")?
        .parse()?;
    Ok((status, body.to_owned()))
}

struct Glm5ServerOpts {
    with_mmproj: bool,
    image_min_tokens: Option<u32>,
    image_max_tokens: Option<u32>,
    max_seq_len: usize,
    ctx_checkpoints: usize,
    checkpoint_min_step: usize,
    cache_ram: PromptCacheLimit,
    disk_dir: Option<std::path::PathBuf>,
}

impl Default for Glm5ServerOpts {
    fn default() -> Self {
        Self {
            with_mmproj: true,
            image_min_tokens: None,
            image_max_tokens: None,
            max_seq_len: 512,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
            disk_dir: None,
        }
    }
}

struct SharedFixtures {
    _dir: tempfile::TempDir,
    model_path: PathBuf,
    mmproj_path: PathBuf,
    base_weights: String,
}

fn shared_fixtures() -> Result<&'static SharedFixtures, Box<dyn std::error::Error>> {
    static FIXTURES: OnceLock<Result<SharedFixtures, String>> = OnceLock::new();
    let res = FIXTURES.get_or_init(|| {
        let dir = tempfile::tempdir().map_err(|err| err.to_string())?;
        let model_path = dir.path().join("tiny_glm5.gguf");
        let mmproj_path = dir.path().join("tiny_mmproj.gguf");
        std::fs::write(
            &model_path,
            tiny_glm5_gguf().map_err(|err| err.to_string())?,
        )
        .map_err(|err| err.to_string())?;
        std::fs::write(
            &mmproj_path,
            tiny_glm5v_mmproj_gguf().map_err(|err| err.to_string())?,
        )
        .map_err(|err| err.to_string())?;
        let (_, checkpoint) = ModelCheckpoint::open(&model_path).map_err(|err| err.to_string())?;
        let base_weights =
            signals::weights_identity(&checkpoint, 4096).map_err(|err| err.to_string())?;
        Ok(SharedFixtures {
            _dir: dir,
            model_path,
            mmproj_path,
            base_weights,
        })
    });
    match res {
        Ok(fixtures) => Ok(fixtures),
        Err(err) => Err(err.clone().into()),
    }
}

struct RunningGlm5Server {
    addr: SocketAddr,
    shared: Arc<SharedState>,
    base_weights: String,
    active_weights: String,
}

fn start_glm5_server(
    opts: Glm5ServerOpts,
) -> Result<RunningGlm5Server, Box<dyn std::error::Error>> {
    let fixtures = shared_fixtures()?;
    let base_weights = fixtures.base_weights.clone();

    let (ready_tx, ready_rx) =
        std::sync::mpsc::channel::<Result<(SocketAddr, Arc<SharedState>, String), String>>();
    let model_path_worker = fixtures.model_path.clone();
    let mmproj_path_worker = fixtures.mmproj_path.clone();
    let base_weights_worker = base_weights.clone();

    struct WorkerInit {
        slot: ModelSlot,
        shared: Arc<SharedState>,
        jobs: std::sync::mpsc::Receiver<super::InferenceJob>,
        addr: SocketAddr,
        active_weights: String,
    }

    std::thread::spawn(move || {
        let init = || -> Result<WorkerInit, String> {
            let settings = SlotSettings {
                max_seq_len: opts.max_seq_len,
                use_mtp: false,
                spec_ngram: 0,
                spec_draft_max: None,
                ctx_checkpoints: opts.ctx_checkpoints,
                checkpoint_min_step: opts.checkpoint_min_step,
                cache_ram: opts.cache_ram,
            };
            let LoadedEngine {
                tokenizer, engine, ..
            } = load_engine(
                &model_path_worker,
                EngineLoadOptions {
                    threads: 2,
                    max_seq_len: settings.max_seq_len,
                    kv_precision: None,
                    gpu_vram_bytes: 0,
                    gpu_backend: None,
                    glm_prefill_policy: fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
                    initial_slots: 1,
                    fpga_cfg: None,
                    use_speculative: false,
                    accel_qsa: true,
                    mmap_release_after_use: false,
                    expert_store: None,
                    allocator: None,
                },
            )
            .map_err(|err| err.to_string())?;

            let mut active_weights = base_weights_worker;
            let vision = if opts.with_mmproj {
                let text_cfg = engine
                    .glm5_text_config()
                    .ok_or_else(|| "tiny_glm5_gguf must expose glm5 text config".to_owned())?;
                let mmproj =
                    LoadedGlm5Mmproj::open(&mmproj_path_worker).map_err(|err| err.to_string())?;
                mmproj
                    .require_text_compatibility(text_cfg)
                    .map_err(|err| err.to_string())?;
                let active_cfg = mmproj
                    .vision_config()
                    .with_token_budget(opts.image_min_tokens, opts.image_max_tokens)
                    .map_err(|err| err.to_string())?;
                active_weights = vision_model_weights_identity(
                    &active_weights,
                    &mmproj.weights_digest(),
                    &active_cfg,
                );
                Some(Arc::new(VisionProcessor::new(
                    mmproj,
                    active_cfg,
                    text_cfg.hidden(),
                    2,
                )?))
            } else {
                None
            };

            let tok_arc = Arc::new(tokenizer);
            let dialect = Arc::new(Glm5Next);
            let stop_token_ids = dialect.stop_token_ids(&tok_arc, engine.eos_token_id());
            let vocab = engine.vocab_size();
            let mut slot = ModelSlot::new(
                engine,
                settings,
                Arc::clone(&tok_arc),
                vocab,
                stop_token_ids,
                1,
            )?;
            if let Some(disk_dir) = opts.disk_dir {
                let disk = PromptCacheDisk::open(DiskCacheConfig {
                    settings: DiskCacheSettings {
                        dir: disk_dir,
                        limit_bytes: 64 * 1024 * 1024,
                        min_free_pct: 0.0,
                        queue_max: 4,
                        stream_min_bytes: 64 * 1024 * 1024,
                    },
                    key: format!("glm5v-test-{active_weights}"),
                })
                .map_err(|err| err.to_string())?
                .ok_or_else(|| "disk cache directory unexpectedly locked".to_owned())?;
                slot.set_disk_prompt_cache(disk);
            }

            let listener = TcpListener::bind("127.0.0.1:0").map_err(|err| err.to_string())?;
            let addr = listener.local_addr().map_err(|err| err.to_string())?;
            let cfg = ServerConfig {
                model_alias: "glm5v-tiny".to_owned(),
                model_path_label: "tiny_glm5.gguf".to_owned(),
                model_weights: active_weights.clone(),
                order_id: Some("ieee-lane32".to_owned()),
                parallel: 1,
                slots_n_ctx: vec![settings.max_seq_len].into_boxed_slice(),
                ctx_per_slot_configured: false,
                ctx_slot_headroom: settings.max_seq_len,
                slot_reserve: 0,
                slot: settings,
                sched: super::sched::SchedPolicy::default(),
                elastic: super::elastic_kv::ElasticKvPolicy {
                    enabled: false,
                    refuse: false,
                    floor_bytes: 0,
                    stream_max: 0,
                    floor_cells: 0,
                    gen_reserve: 8192,
                    margin: 4096,
                    shrink: 65536,
                },
                default_max_tokens: 16,
                default_sampling: DefaultSamplingConfig::default(),
                auth: AuthPolicy::from_test_key(API_KEY),
                signals_salt: None,
                instance: "0123456789abcdef".to_owned(),
                static_dir: None,
                created_unix: 0,
                endpoint_metrics: false,
                shutdown_timeout: Duration::from_millis(DEFAULT_SHUTDOWN_TIMEOUT_MS),
                shutdown: ShutdownSignal::manual(),
            };
            let (shared, jobs) = start_http(listener, cfg, tok_arc, dialect, vision, None)
                .map_err(|err| err.to_string())?;
            Ok(WorkerInit {
                slot,
                shared,
                jobs,
                addr,
                active_weights,
            })
        };

        match init() {
            Ok(mut init) => {
                let _ = ready_tx.send(Ok((
                    init.addr,
                    Arc::clone(&init.shared),
                    init.active_weights,
                )));
                run_slot_worker(&mut init.slot, &init.shared, init.jobs);
            }
            Err(err) => {
                let _ = ready_tx.send(Err(err));
            }
        }
    });

    let (addr, shared, active_weights) = ready_rx
        .recv()
        .map_err(|err| format!("worker init channel closed: {err}"))??;
    Ok(RunningGlm5Server {
        addr,
        shared,
        base_weights,
        active_weights,
    })
}

struct SseChatOutcome {
    content: String,
    prompt_tokens: Option<u64>,
}

fn parse_chat_sse_content_and_usage(
    raw_sse: &str,
) -> Result<SseChatOutcome, Box<dyn std::error::Error>> {
    let mut content = String::new();
    let mut prompt_tokens = None;
    for line in raw_sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data)?;
        if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(delta);
        }
        if let Some(pt) = chunk["usage"]["prompt_tokens"].as_u64() {
            prompt_tokens = Some(pt);
        }
    }
    Ok(SseChatOutcome {
        content,
        prompt_tokens,
    })
}

#[test]
fn props_weights_identity_and_non_glm5_mmproj_rejection() -> TestResult {
    // 1. Text-only GLM-5 server reports `modalities.vision == false` and preserves `base_weights`.
    let text_srv = start_glm5_server(Glm5ServerOpts {
        with_mmproj: false,
        ..Glm5ServerOpts::default()
    })?;
    let (st_text, body_text) = exchange_split(text_srv.addr, &http_get("/props"))?;
    assert_eq!(st_text, 200, "{body_text}");
    let props_text: Value = serde_json::from_str(&body_text)?;
    assert_eq!(
        props_text["modalities"],
        json!({ "vision": false, "audio": false })
    );
    assert_eq!(props_text["weights"], json!(text_srv.base_weights));

    // 2. Multimodal GLM-5 server reports `modalities.vision == true` and binds mmproj + pixel
    //    budget into a distinct 32-hex-char `weights` digest.
    let vis_srv = start_glm5_server(Glm5ServerOpts::default())?;
    let (st_vis, body_vis) = exchange_split(vis_srv.addr, &http_get("/props"))?;
    assert_eq!(st_vis, 200, "{body_vis}");
    let props_vis: Value = serde_json::from_str(&body_vis)?;
    assert_eq!(
        props_vis["modalities"],
        json!({ "vision": true, "audio": false })
    );
    assert_eq!(props_vis["weights"], json!(vis_srv.active_weights));
    assert_eq!(vis_srv.active_weights.len(), 32);
    assert_ne!(vis_srv.active_weights, vis_srv.base_weights);

    // 3. Changing `--image-max-tokens` changes `weights` so disk caches never collide across
    //    different active pixel budgets.
    let budget_srv = start_glm5_server(Glm5ServerOpts {
        image_min_tokens: Some(4),
        image_max_tokens: Some(64),
        ..Glm5ServerOpts::default()
    })?;
    assert_ne!(budget_srv.active_weights, vis_srv.active_weights);

    // 4. Non-`glm5-next` models cleanly refuse `--mmproj` via `glm5_text_config() == None`.
    let qwen_dir = tempfile::tempdir()?;
    let qwen_shard = crate::qwen4_model::tests::make_synthetic_two_shard_qwen4_with_geometry(
        qwen_dir.path(),
        false,
        16,
        8,
        16,
        256,
    )?;
    let LoadedEngine {
        engine: qwen_eng, ..
    } = load_engine(
        &qwen_shard,
        EngineLoadOptions {
            threads: 1,
            max_seq_len: 128,
            kv_precision: Some(KvPrecision::F32),
            gpu_vram_bytes: 0,
            gpu_backend: None,
            glm_prefill_policy: fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
            initial_slots: 1,
            fpga_cfg: None,
            use_speculative: false,
            accel_qsa: true,
            mmap_release_after_use: false,
            expert_store: None,
            allocator: None,
        },
    )?;
    assert!(
        qwen_eng.glm5_text_config().is_none(),
        "non-glm5 architectures must not expose glm5_text_config"
    );
    let fixtures = shared_fixtures()?;
    let cmd_err = crate::cmd_generate(&[
        qwen_shard.to_str().ok_or("utf8 qwen path")?.to_owned(),
        "--mmproj".to_owned(),
        fixtures
            .mmproj_path
            .to_str()
            .ok_or("utf8 mmproj path")?
            .to_owned(),
        "--prompt".to_owned(),
        "hi".to_owned(),
        "--kv".to_owned(),
        "f32".to_owned(),
        "--max-seq-len".to_owned(),
        "128".to_owned(),
        "--max-tokens".to_owned(),
        "2".to_owned(),
    ]);
    let err_msg = cmd_err
        .err()
        .ok_or("expected non-glm5 generate with --mmproj to fail")?
        .to_string();
    assert!(
        err_msg.contains("glm5-next"),
        "expected glm5-next error, got: {err_msg}"
    );
    Ok(())
}

#[test]
fn openai_chat_completions_multimodal_json_schema_streaming_and_non_streaming() -> TestResult {
    let srv = start_glm5_server(Glm5ServerOpts::default())?;
    let img_url = png_data_url(28, 28, 0)?;

    // Measure text-only baseline prompt token count first.
    let text_only = json!({
        "model": "glm5v-tiny",
        "max_tokens": 2,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "messages": [
            { "role": "user", "content": [{ "type": "text", "text": "Classify." }] }
        ],
    });
    let (st_base, raw_base) =
        exchange_split(srv.addr, &http_post("/v1/chat/completions", &text_only))?;
    assert_eq!(st_base, 200, "{raw_base}");
    let base_json: Value = serde_json::from_str(&raw_base)?;
    let base_prompt_tokens = base_json["usage"]["prompt_tokens"]
        .as_u64()
        .ok_or("base prompt_tokens")?;

    let schema = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "classification",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "label": { "type": "string", "enum": ["cat", "dog"] }
                },
                "required": ["label"],
                "additionalProperties": false
            }
        }
    });

    // Non-streaming OpenAI multimodal + `reasoning_budget_tokens: 0` + `response_format: json_schema`.
    let req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 32,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "response_format": schema,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": img_url, "detail": "auto" } },
                    { "type": "text", "text": "Classify." }
                ]
            }
        ],
        "stream": false,
    });
    let (st, raw) = exchange_split(srv.addr, &http_post("/v1/chat/completions", &req))?;
    assert_eq!(st, 200, "{raw}");
    let parsed: Value = serde_json::from_str(&raw)?;
    let prompt_tokens = parsed["usage"]["prompt_tokens"]
        .as_u64()
        .ok_or("prompt_tokens")?;
    // Image wrapper adds `<|begin_of_image|>`, 16 `<|image|>` tokens, and `<|end_of_image|>`.
    assert!(
        prompt_tokens >= base_prompt_tokens + 16,
        "expanded prompt_tokens ({prompt_tokens}) must exceed text-only ({base_prompt_tokens}) by >= 16"
    );
    let content_non_stream = parsed["choices"][0]["message"]["content"]
        .as_str()
        .ok_or("missing content")?;
    let structured: Value = serde_json::from_str(content_non_stream)?;
    let label = structured["label"].as_str().ok_or("missing label")?;
    assert!(label == "cat" || label == "dog", "{structured}");

    // Streaming SSE of the exact same multimodal JSON-schema request matches bit-for-bit.
    let mut stream_req = req;
    stream_req["stream"] = json!(true);
    stream_req["stream_options"] = json!({ "include_usage": true });
    let (st_s, raw_s) = exchange_split(srv.addr, &http_post("/v1/chat/completions", &stream_req))?;
    assert_eq!(st_s, 200, "{raw_s}");
    let sse_out = parse_chat_sse_content_and_usage(&raw_s)?;
    assert_eq!(sse_out.prompt_tokens, Some(prompt_tokens));
    assert_eq!(sse_out.content, content_non_stream);

    // Also accept `type: "image"` with `{"data": "data:image/png;base64,..."}`.
    let alt_req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "image", "data": img_url },
                    { "type": "text", "text": "Classify." }
                ]
            }
        ],
    });
    let (st_alt, raw_alt) = exchange_split(srv.addr, &http_post("/v1/chat/completions", &alt_req))?;
    assert_eq!(st_alt, 200, "{raw_alt}");
    let parsed_alt: Value = serde_json::from_str(&raw_alt)?;
    assert_eq!(parsed_alt["usage"]["prompt_tokens"], json!(prompt_tokens));
    Ok(())
}

#[test]
fn anthropic_messages_and_count_tokens_multimodal_and_tool_result_image() -> TestResult {
    let srv = start_glm5_server(Glm5ServerOpts::default())?;
    let b64_a = png_b64(28, 28, 0)?;
    let b64_b = png_b64(28, 28, 1)?;
    let vision = srv
        .shared
        .vision
        .as_ref()
        .ok_or("missing vision processor")?;

    let req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 8,
        "thinking": { "type": "disabled" },
        "tools": [
            {
                "name": "capture",
                "description": "Capture an image",
                "input_schema": { "type": "object", "properties": {} }
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": { "type": "base64", "media_type": "image/png", "data": b64_a }
                    },
                    { "type": "text", "text": "Inspect first." }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    { "type": "tool_use", "id": "toolu_1", "name": "capture", "input": {} }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            { "type": "text", "text": "Captured:" },
                            {
                                "type": "image",
                                "source": { "type": "base64", "media_type": "image/png", "data": b64_b }
                            }
                        ]
                    }
                ]
            }
        ]
    });

    // 1. `/v1/messages/count_tokens` uses `plan_only` (zero ViT executions; cache remains empty)
    //    and accounts for both 16-token images (user image + tool_result image).
    let (st_cnt, raw_cnt) = exchange_split(
        srv.addr,
        &http_post_anthropic("/v1/messages/count_tokens", &req),
    )?;
    assert_eq!(st_cnt, 200, "{raw_cnt}");
    let cnt_json: Value = serde_json::from_str(&raw_cnt)?;
    let counted_tokens = cnt_json["input_tokens"].as_u64().ok_or("input_tokens")?;
    assert!(
        counted_tokens >= 36,
        "two 16-token images + tool wrapper must count >= 36 tokens, got {counted_tokens}"
    );
    assert_eq!(
        vision.cache_len_for_test(),
        0,
        "count_tokens must plan canvas without running ViT or populating the embedding cache"
    );

    // 2. `/v1/messages` runs ViT on both images and reports exact matching total input tokens.
    let (st_msg, raw_msg) = exchange_split(srv.addr, &http_post_anthropic("/v1/messages", &req))?;
    assert_eq!(st_msg, 200, "{raw_msg}");
    let msg_json: Value = serde_json::from_str(&raw_msg)?;
    let usage = &msg_json["usage"];
    let total_input = usage["input_tokens"].as_u64().unwrap_or(0)
        + usage["cache_read_input_tokens"].as_u64().unwrap_or(0)
        + usage["cache_creation_input_tokens"].as_u64().unwrap_or(0);
    assert_eq!(
        total_input, counted_tokens,
        "/v1/messages usage ({usage}) must match /v1/messages/count_tokens ({counted_tokens})"
    );
    assert_eq!(
        vision.cache_len_for_test(),
        2,
        "both distinct images must now be cached in VisionProcessor"
    );
    Ok(())
}

#[test]
fn multimodal_validation_and_ssrf_rejections() -> TestResult {
    let b64_a = png_b64(28, 28, 0)?;
    let data_url_a = format!("data:image/png;base64,{b64_a}");

    // 1. Text-only server rejects images across OpenAI, Anthropic `/v1/messages`, and `count_tokens`.
    let text_srv = start_glm5_server(Glm5ServerOpts {
        with_mmproj: false,
        ..Glm5ServerOpts::default()
    })?;
    let oai_img = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": data_url_a } },
                { "type": "text", "text": "hi" }
            ]
        }]
    });
    let (st, raw) = exchange_split(text_srv.addr, &http_post("/v1/chat/completions", &oai_img))?;
    assert_eq!(st, 400, "{raw}");
    assert!(raw.contains("--mmproj"), "{raw}");

    let anth_img = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64_a } },
                { "type": "text", "text": "hi" }
            ]
        }]
    });
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (st, raw) = exchange_split(text_srv.addr, &http_post_anthropic(path, &anth_img))?;
        assert_eq!(st, 400, "{path}: {raw}");
        assert!(raw.contains("--mmproj"), "{path}: {raw}");
    }

    // 2. Vision-enabled server enforces SSRF-free data URLs, rejects unsupported media blocks,
    //    and rejects invalid image payloads with HTTP 400 (never 500).
    let vis_srv = start_glm5_server(Glm5ServerOpts::default())?;
    for bad_url in [
        "https://example.com/a.png",
        "http://127.0.0.1/a.png",
        "file:///etc/passwd",
    ] {
        let req = json!({
            "model": "glm5v-tiny",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": bad_url } }]
            }]
        });
        let (st, raw) = exchange_split(vis_srv.addr, &http_post("/v1/chat/completions", &req))?;
        assert_eq!(st, 400, "URL {bad_url} must be rejected with 400: {raw}");
    }

    let anth_url_req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{
            "role": "user",
            "content": [{ "type": "image", "source": { "type": "url", "url": "https://example.com/a.png" } }]
        }]
    });
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (st, raw) = exchange_split(vis_srv.addr, &http_post_anthropic(path, &anth_url_req))?;
        assert_eq!(st, 400, "{path}: {raw}");
    }

    for media_type in [
        "video",
        "video_url",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
        "input_image",
    ] {
        let req = json!({
            "model": "glm5v-tiny",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [{ "type": media_type }]
            }]
        });
        let (st, raw) = exchange_split(vis_srv.addr, &http_post("/v1/chat/completions", &req))?;
        assert_eq!(st, 400, "media type `{media_type}` must return 400: {raw}");
    }

    for bad_role_req in [
        json!({
            "model": "glm5v-tiny",
            "max_tokens": 4,
            "system": [{ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64_a } }],
            "messages": [{ "role": "user", "content": "hi" }]
        }),
        json!({
            "model": "glm5v-tiny",
            "max_tokens": 4,
            "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": [{ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64_a } }] },
                { "role": "user", "content": "next" }
            ]
        }),
        json!({
            "model": "glm5v-tiny",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [{ "type": "document", "source": { "type": "base64", "media_type": "application/pdf", "data": "AAAA" } }]
            }]
        }),
    ] {
        let (st, raw) = exchange_split(
            vis_srv.addr,
            &http_post_anthropic("/v1/messages", &bad_role_req),
        )?;
        assert_eq!(st, 400, "{raw}");
    }

    let corrupt_img = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{
            "role": "user",
            "content": [{ "type": "image_url", "image_url": { "url": "data:image/png;base64,bm90LWEtcG5n" } }]
        }]
    });
    let (st_corrupt, raw_corrupt) = exchange_split(
        vis_srv.addr,
        &http_post("/v1/chat/completions", &corrupt_img),
    )?;
    assert_eq!(
        st_corrupt, 400,
        "corrupt image must return 400: {raw_corrupt}"
    );
    Ok(())
}

#[test]
fn multimodal_prefix_cache_same_image_and_multi_image_skip_cached_tokens() -> TestResult {
    let url_a = png_data_url(28, 28, 0)?;
    let url_b = png_data_url(28, 28, 1)?;
    // Constrain Turn 1 to exact `</think>OK` (characters outside `tiny_glm5_gguf`'s BPE merge
    // alphabet `etaoinshrdlucmfw`, with no optional whitespace that `chat_glm` would trim) so
    // sampled tokens round-trip 1-for-1 through follow-up chat rendering and `/fwe/v1/signals`.
    let exact_reply_grammar = concat!("root ::= \"</", "think", ">OK\"");

    // 1. Same-image follow-up reuses the full Turn 1 prefix (including Image A's 16 tokens),
    //    matches a cold Turn 2 run bit-for-bit, and publishes a valid `/fwe/v1/signals` chain.
    let warm_srv = start_glm5_server(Glm5ServerOpts::default())?;
    let turn1_req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 24,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": { "clear_thinking": false },
        "grammar": exact_reply_grammar,
        "messages": [
            { "role": "system", "content": "Be brief." },
            {
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": url_a } },
                    { "type": "text", "text": "What is in this image?" }
                ]
            }
        ],
    });
    let (st1, raw1) = exchange_split(
        warm_srv.addr,
        &http_post("/v1/chat/completions", &turn1_req),
    )?;
    assert_eq!(st1, 200, "{raw1}");
    let r1: Value = serde_json::from_str(&raw1)?;
    let t1_prompt_n = r1["usage"]["prompt_tokens"].as_u64().ok_or("t1 prompt_n")?;
    let t1_reply = r1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    assert_eq!(t1_reply, "OK", "unexpected Turn 1 reply: {r1}");

    // Check `/fwe/v1/signals` publishes a valid non-null prefix chain for the multimodal turn.
    let (st_sig, raw_sig) = exchange_split(warm_srv.addr, &http_get("/fwe/v1/signals"))?;
    assert_eq!(st_sig, 200, "{raw_sig}");
    let sig: Value = serde_json::from_str(&raw_sig)?;
    assert_eq!(sig["schema_version"], json!(5));
    assert_eq!(sig["model"]["weights"], json!(warm_srv.active_weights));
    assert!(
        sig["slots"][0]["prefix"].is_object(),
        "multimodal conversation must publish prefix chain (r1={r1}): {sig}"
    );
    assert!(
        sig["slots"][0]["cached_tokens"].as_u64().unwrap_or(0) >= t1_prompt_n,
        "signals cached_tokens must include expanded image tokens: {sig}"
    );

    let turn2_same_req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 8,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": { "clear_thinking": false },
        "messages": [
            { "role": "system", "content": "Be brief." },
            {
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": url_a } },
                    { "type": "text", "text": "What is in this image?" }
                ]
            },
            { "role": "assistant", "content": t1_reply },
            { "role": "user", "content": "Tell me more." }
        ],
    });
    let (st2, raw2) = exchange_split(
        warm_srv.addr,
        &http_post("/v1/chat/completions", &turn2_same_req),
    )?;
    assert_eq!(st2, 200, "{raw2}");
    let r2: Value = serde_json::from_str(&raw2)?;
    let cache_n_same = r2["timings"]["cache_n"].as_u64().ok_or("cache_n")?;
    assert!(
        cache_n_same >= t1_prompt_n,
        "same-image follow-up must reuse full Turn 1 prefix ({t1_prompt_n}), got cache_n={cache_n_same}"
    );

    let cold_same_srv = start_glm5_server(Glm5ServerOpts::default())?;
    let (st2_cold, raw2_cold) = exchange_split(
        cold_same_srv.addr,
        &http_post("/v1/chat/completions", &turn2_same_req),
    )?;
    assert_eq!(st2_cold, 200, "{raw2_cold}");
    let r2_cold: Value = serde_json::from_str(&raw2_cold)?;
    assert_eq!(r2_cold["timings"]["cache_n"], json!(0));
    assert_eq!(
        r2["choices"][0]["message"]["content"], r2_cold["choices"][0]["message"]["content"],
        "warm same-image follow-up must match cold run bit-for-bit"
    );

    // 2. Multi-image follow-up (`skip_cached_tokens` proof): Turn 1 sends Image A; Turn 2
    //    re-sends Image A (cached!) plus new Image B -> `cache_n >= m1_prompt_n` skips Image A's
    //    16 rows and scatters Image B's 16 rows, matching a cold `[Image A, Image B]` run.
    let multi_warm = start_glm5_server(Glm5ServerOpts::default())?;
    let m1_req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 24,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": { "clear_thinking": false },
        "grammar": exact_reply_grammar,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": url_a } },
                    { "type": "text", "text": "First." }
                ]
            }
        ],
    });
    let (sm1, raw_m1) =
        exchange_split(multi_warm.addr, &http_post("/v1/chat/completions", &m1_req))?;
    assert_eq!(sm1, 200, "{raw_m1}");
    let m1: Value = serde_json::from_str(&raw_m1)?;
    let m1_prompt_n = m1["usage"]["prompt_tokens"].as_u64().ok_or("m1 prompt_n")?;
    let m1_reply = m1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();

    let m2_req = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": { "clear_thinking": false },
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": url_a } },
                    { "type": "text", "text": "First." }
                ]
            },
            { "role": "assistant", "content": m1_reply },
            {
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": url_b } },
                    { "type": "text", "text": "Second." }
                ]
            }
        ],
    });
    let (sm2, raw_m2) =
        exchange_split(multi_warm.addr, &http_post("/v1/chat/completions", &m2_req))?;
    assert_eq!(sm2, 200, "{raw_m2}");
    let m2: Value = serde_json::from_str(&raw_m2)?;
    let cache_n_multi = m2["timings"]["cache_n"].as_u64().ok_or("multi cache_n")?;
    assert!(
        cache_n_multi >= m1_prompt_n,
        "multi-image follow-up must reuse Turn 1 including Image A ({m1_prompt_n}), got {cache_n_multi}"
    );

    let multi_cold = start_glm5_server(Glm5ServerOpts::default())?;
    let (sm2_cold, raw_m2_cold) =
        exchange_split(multi_cold.addr, &http_post("/v1/chat/completions", &m2_req))?;
    assert_eq!(sm2_cold, 200, "{raw_m2_cold}");
    let m2_cold: Value = serde_json::from_str(&raw_m2_cold)?;
    assert_eq!(m2_cold["timings"]["cache_n"], json!(0));
    assert_eq!(
        m2["choices"][0]["message"]["content"], m2_cold["choices"][0]["message"]["content"],
        "warm multi-image follow-up via skip_cached_tokens must match cold run bit-for-bit"
    );

    // Contrast against a cold `[Image A, Image A]` run to confirm Turn 2 actually scattered
    // Image B's rows rather than re-reading Image A's rows.
    let mut m2_aa_req = m2_req;
    m2_aa_req["messages"][2]["content"][0]["image_url"]["url"] = json!(url_a);
    let multi_cold_aa = start_glm5_server(Glm5ServerOpts::default())?;
    let (sm2_aa, raw_m2_aa) = exchange_split(
        multi_cold_aa.addr,
        &http_post("/v1/chat/completions", &m2_aa_req),
    )?;
    assert_eq!(sm2_aa, 200, "{raw_m2_aa}");
    let m2_aa: Value = serde_json::from_str(&raw_m2_aa)?;
    assert_ne!(
        m2["choices"][0]["message"]["content"], m2_aa["choices"][0]["message"]["content"],
        "Turn 2 with Image B must diverge from Turn 2 with Image A"
    );
    Ok(())
}

/// Runs one `GenerationRequest` on a `ModelSlot` directly and returns `(cache_n, committed_tokens)`.
fn run_slot_once(
    slot: &mut ModelSlot,
    req: GenerationRequest,
) -> Result<(usize, Vec<u32>), Box<dyn std::error::Error>> {
    let prompt_len = req.prompt_tokens.len();
    let adm = slot.admit(req, None)?;
    let cancel = AtomicBool::new(false);
    let mut finished = false;
    while matches!(
        slot.slot_infos()[adm.seq].run,
        SlotRun::PromptQueued | SlotRun::PromptRunning
    ) {
        let (step, _) = slot.step_prefill(adm.seq, &cancel, &mut |_| {})?;
        if step == StepStatus::Finished {
            finished = true;
            break;
        }
    }
    let outcome = if finished {
        slot.retire(adm.seq)?
    } else {
        loop {
            let mut results = slot.step_decode_batch(
                &[super::slot::DecodeTask {
                    seq: adm.seq,
                    cancel: &cancel,
                }],
                &mut |_, _| {},
            );
            let (_, status) = results.pop().ok_or("missing decode result")?;
            if status? == StepStatus::Finished {
                break slot.retire(adm.seq)?;
            }
        }
    };
    let committed = slot
        .committed_tokens(adm.seq)
        .ok_or("missing committed tokens")?
        .to_vec();
    assert!(committed.len() >= prompt_len);
    Ok((outcome.timings.cache_n, committed))
}

fn build_direct_slot(
    model_path: &Path,
    settings: SlotSettings,
    disk_dir: Option<&Path>,
) -> Result<(ModelSlot, Arc<fwe_formats::tokenizer::BpeTokenizer>, usize), Box<dyn std::error::Error>>
{
    let LoadedEngine {
        tokenizer, engine, ..
    } = load_engine(
        model_path,
        EngineLoadOptions {
            threads: 2,
            max_seq_len: settings.max_seq_len,
            kv_precision: None,
            gpu_vram_bytes: 0,
            gpu_backend: None,
            glm_prefill_policy: fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
            initial_slots: 1,
            fpga_cfg: None,
            use_speculative: false,
            accel_qsa: true,
            mmap_release_after_use: false,
            expert_store: None,
            allocator: None,
        },
    )?;
    let hidden = engine
        .glm5_text_config()
        .ok_or("glm5 text config")?
        .hidden();
    let tok = Arc::new(tokenizer);
    let vocab = engine.vocab_size();
    let mut slot = ModelSlot::new(engine, settings, Arc::clone(&tok), vocab, Vec::new(), 1)?;
    if let Some(dir) = disk_dir {
        let disk = PromptCacheDisk::open(DiskCacheConfig {
            settings: DiskCacheSettings {
                dir: dir.to_path_buf(),
                limit_bytes: 64 * 1024 * 1024,
                min_free_pct: 0.0,
                queue_max: 4,
                stream_min_bytes: 64 * 1024 * 1024,
            },
            key: "glm5v-direct-cache-test".to_owned(),
        })?
        .ok_or("disk cache locked")?;
        slot.set_disk_prompt_cache(disk);
    }
    Ok((slot, tok, hidden))
}

#[test]
fn multimodal_distinct_same_dimension_images_never_collide_across_all_four_cache_tiers()
-> TestResult {
    let fixtures = shared_fixtures()?;
    let model_path = &fixtures.model_path;
    let mmproj_path = &fixtures.mmproj_path;

    let mmproj = LoadedGlm5Mmproj::open(mmproj_path)?;
    let active_cfg = mmproj.vision_config().clone();

    let (mut cold_a_slot, tok, hidden) = build_direct_slot(
        model_path,
        SlotSettings {
            max_seq_len: 256,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
        },
        None,
    )?;
    let vision = VisionProcessor::new(mmproj, active_cfg, hidden, 2)?;
    let img_tok_id = resolve_image_token_id(&tok);

    let url_a = png_data_url(28, 28, 0)?;
    let url_b = png_data_url(28, 28, 1)?;
    let prep_a = vision.encode_images(&[ImagePayloadRef::DataUrl(&url_a)])?;
    let prep_b = vision.encode_images(&[ImagePayloadRef::DataUrl(&url_b)])?;
    assert_eq!(prep_a.plans[0].n_output_tokens, 16);
    assert_eq!(prep_b.plans[0].n_output_tokens, 16);
    assert_ne!(prep_a.plans[0].digest, prep_b.plans[0].digest);

    // Build identical `u32` token sequences:
    // `[shared_prefix (20 tokens), 16 * img_tok_id, suffix (6 tokens)]`.
    // `image_span_start = 20`, so a pre-image checkpoint can land <= 20 while post-image
    // state and checkpoints land >= 36.
    let shared_prefix: Vec<u32> = (10..30).collect();
    let image_span_start = shared_prefix.len();
    let image_len = prep_a.plans[0].n_output_tokens;
    let suffix: Vec<u32> = vec![40, 41, 42, 43, 44, 45];
    let mut base_tokens = shared_prefix.clone();
    base_tokens.extend(std::iter::repeat_n(img_tok_id, image_len));
    base_tokens.extend_from_slice(&suffix);

    let span_a = vec![ImageSpan {
        start: image_span_start,
        len: image_len,
        digest: prep_a.plans[0].digest,
    }];
    let span_b = vec![ImageSpan {
        start: image_span_start,
        len: image_len,
        digest: prep_b.plans[0].digest,
    }];

    let make_req = |tokens: Vec<u32>,
                    spans: Vec<ImageSpan>,
                    emb: Arc<[f32]>,
                    max_tokens: usize|
     -> GenerationRequest {
        GenerationRequest {
            prompt_tokens: tokens,
            image_spans: spans,
            image_embeddings: Some((emb, hidden, img_tok_id)),
            max_tokens,
            requested_max_tokens: Some(max_tokens),
            sampling: SamplingParams::default(),
            splitter: StreamContentSplitter::stop_only(Vec::new()),
            grammar: None,
            grammar_trigger: None,
            logit_bias: Vec::new(),
            reasoning_budget: None,
        }
    };
    let make_unrelated = |seed: u32| -> GenerationRequest {
        GenerationRequest {
            prompt_tokens: (seed..seed + 12).collect(),
            image_spans: Vec::new(),
            image_embeddings: None,
            max_tokens: 4,
            requested_max_tokens: Some(4),
            sampling: SamplingParams::default(),
            splitter: StreamContentSplitter::stop_only(Vec::new()),
            grammar: None,
            grammar_trigger: None,
            logit_bias: Vec::new(),
            reasoning_budget: None,
        }
    };

    // Cold references for Image A and Image B (16 greedy generated tokens each).
    let (cold_a_cn, cold_a_committed) = run_slot_once(
        &mut cold_a_slot,
        make_req(
            base_tokens.clone(),
            span_a.clone(),
            Arc::clone(&prep_a.embeddings),
            16,
        ),
    )?;
    assert_eq!(cold_a_cn, 0);
    let (mut cold_b_slot, _, _) = build_direct_slot(
        model_path,
        SlotSettings {
            max_seq_len: 256,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
        },
        None,
    )?;
    let (cold_b_cn, cold_b_committed) = run_slot_once(
        &mut cold_b_slot,
        make_req(
            base_tokens.clone(),
            span_b.clone(),
            Arc::clone(&prep_b.embeddings),
            16,
        ),
    )?;
    assert_eq!(cold_b_cn, 0);
    assert_ne!(
        &cold_a_committed[base_tokens.len()..],
        &cold_b_committed[base_tokens.len()..],
        "distinct 28x28 images must generate distinct token trajectories"
    );

    // Follow-up prompt continuing Image A with one extra token (so resident/RAM/disk reuse
    // can reuse the full Image A entry cleanly).
    let mut follow_a_tokens = cold_a_committed.clone();
    follow_a_tokens.push(55);
    let (mut cold_follow_a_slot, _, _) = build_direct_slot(
        model_path,
        SlotSettings {
            max_seq_len: 256,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
        },
        None,
    )?;
    let (_, cold_follow_a_committed) = run_slot_once(
        &mut cold_follow_a_slot,
        make_req(
            follow_a_tokens.clone(),
            span_a.clone(),
            Arc::clone(&prep_a.embeddings),
            6,
        ),
    )?;

    // Tier 1: Resident slot reuse (no checkpoints, no RAM/disk cache).
    // Image A sits resident; Image B has byte-identical `u32` tokens, so cache_n MUST be 0
    // and generated tokens MUST match cold Image B bit-for-bit.
    {
        let (mut slot, _, _) = build_direct_slot(
            model_path,
            SlotSettings {
                max_seq_len: 256,
                use_mtp: false,
                spec_ngram: 0,
                spec_draft_max: None,
                ctx_checkpoints: 0,
                checkpoint_min_step: 0,
                cache_ram: PromptCacheLimit::Disabled,
            },
            None,
        )?;
        let _ = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                16,
            ),
        )?;
        let (b_cn, b_committed) = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_b.clone(),
                Arc::clone(&prep_b.embeddings),
                16,
            ),
        )?;
        assert_eq!(
            b_cn, 0,
            "Tier 1 resident slot must never reuse past a mismatched image"
        );
        assert_eq!(b_committed, cold_b_committed);
    }

    // Tier 2: Sequence checkpoint ring (`ctx_checkpoints = 4`, `checkpoint_min_step = 4`).
    // Turn 1 pre-warms `[shared_prefix]` (capturing a pre-image checkpoint <= `image_span_start`),
    // Turn 2 extends with Image A (capturing a post-image checkpoint at `base_tokens.len()`),
    // Turn 3 sends Image B (same `u32` tokens!): must reuse AT MOST `image_span_start` (never
    // Image A's post-image checkpoint!) and produce exact cold Image B tokens.
    {
        let (mut slot, _, _) = build_direct_slot(
            model_path,
            SlotSettings {
                max_seq_len: 256,
                use_mtp: false,
                spec_ngram: 0,
                spec_draft_max: None,
                ctx_checkpoints: 4,
                checkpoint_min_step: 4,
                cache_ram: PromptCacheLimit::Disabled,
            },
            None,
        )?;
        let _ = run_slot_once(
            &mut slot,
            GenerationRequest {
                prompt_tokens: shared_prefix.clone(),
                image_spans: Vec::new(),
                image_embeddings: None,
                max_tokens: 1,
                requested_max_tokens: Some(1),
                sampling: SamplingParams::default(),
                splitter: StreamContentSplitter::stop_only(Vec::new()),
                grammar: None,
                grammar_trigger: None,
                logit_bias: Vec::new(),
                reasoning_budget: None,
            },
        )?;
        let _ = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                16,
            ),
        )?;
        let (b_cn, b_committed) = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_b.clone(),
                Arc::clone(&prep_b.embeddings),
                16,
            ),
        )?;
        assert!(
            b_cn <= image_span_start,
            "Tier 2 checkpoint reuse ({b_cn}) must never cross mismatched image_span_start ({image_span_start})"
        );
        assert_eq!(b_committed, cold_b_committed);
    }

    // Tier 3: RAM `PromptCache` (`cache_ram = Unlimited`, `ctx_checkpoints = 0`).
    // Image A runs -> unrelated prompt parks Image A in RAM -> Image B runs (must NOT hit
    // parked Image A: `cache_n == 0` and exact cold Image B!) -> follow-up Image A runs (hits
    // parked Image A in RAM with `cache_n == cold_a_committed.len()` and exact cold parity!).
    {
        let (mut slot, _, _) = build_direct_slot(
            model_path,
            SlotSettings {
                max_seq_len: 256,
                use_mtp: false,
                spec_ngram: 0,
                spec_draft_max: None,
                ctx_checkpoints: 0,
                checkpoint_min_step: 0,
                cache_ram: PromptCacheLimit::Unlimited,
            },
            None,
        )?;
        let _ = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                16,
            ),
        )?;
        let _ = run_slot_once(&mut slot, make_unrelated(120))?;
        let (b_cn, b_committed) = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_b.clone(),
                Arc::clone(&prep_b.embeddings),
                16,
            ),
        )?;
        assert_eq!(
            b_cn, 0,
            "Tier 3 RAM cache must never restore mismatched Image A for Image B"
        );
        assert_eq!(b_committed, cold_b_committed);

        let (a_follow_cn, a_follow_committed) = run_slot_once(
            &mut slot,
            make_req(
                follow_a_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                6,
            ),
        )?;
        assert_eq!(
            a_follow_cn,
            cold_a_committed.len(),
            "Tier 3 RAM cache must still restore parked Image A cleanly"
        );
        assert_eq!(a_follow_committed, cold_follow_a_committed);
    }

    // Tier 4: Disk `PromptCacheDisk` `FWED` v2 (`cache_ram = Disabled`, disk cache enabled).
    // Image A runs -> unrelated prompt spills Image A to disk -> `drain` -> Image B runs
    // (must NOT restore mismatched Image A from disk: `cache_n == 0` and exact cold Image B!)
    // -> follow-up Image A runs (restores Image A from disk `FWED` v2 with exact cold parity!).
    {
        let disk_dir = tempfile::tempdir()?;
        let (mut slot, _, _) = build_direct_slot(
            model_path,
            SlotSettings {
                max_seq_len: 256,
                use_mtp: false,
                spec_ngram: 0,
                spec_draft_max: None,
                ctx_checkpoints: 0,
                checkpoint_min_step: 0,
                cache_ram: PromptCacheLimit::Disabled,
            },
            Some(disk_dir.path()),
        )?;
        let _ = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                16,
            ),
        )?;
        let _ = run_slot_once(&mut slot, make_unrelated(160))?;
        slot.drain_disk_prompt_cache_for_test();
        assert!(
            slot.disk_entry_count_for_test() >= 1,
            "Image A must be persisted on disk"
        );

        let (b_cn, b_committed) = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_b.clone(),
                Arc::clone(&prep_b.embeddings),
                16,
            ),
        )?;
        assert_eq!(
            b_cn, 0,
            "Tier 4 disk FWED v2 cache must never restore Image A for Image B"
        );
        assert_eq!(b_committed, cold_b_committed);

        let (a_follow_cn, a_follow_committed) = run_slot_once(
            &mut slot,
            make_req(
                follow_a_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                6,
            ),
        )?;
        assert_eq!(
            a_follow_cn,
            cold_a_committed.len(),
            "Tier 4 disk FWED v2 cache must restore Image A cleanly with full prefix reuse"
        );
        assert_eq!(a_follow_committed, cold_follow_a_committed);
    }

    Ok(())
}

#[test]
fn pre_vit_context_gate_image_cap_post_prefill_drop_and_cursor_exhaustion() -> TestResult {
    let url_a = png_data_url(28, 28, 0)?;
    let b64_a = png_b64(28, 28, 0)?;

    // 1. Expanded prompt exceeding `max_seq_len` returns 400 on both OpenAI and Anthropic
    //    endpoints with zero ViT passes and zero LRU cache entries inserted.
    let small_ctx_srv = start_glm5_server(Glm5ServerOpts {
        max_seq_len: 48,
        ..Glm5ServerOpts::default()
    })?;
    let small_vision = small_ctx_srv
        .shared
        .vision
        .as_ref()
        .ok_or("missing vision processor")?;

    let oai_over_ctx = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": url_a } },
                { "type": "image_url", "image_url": { "url": url_a } },
                { "type": "image_url", "image_url": { "url": url_a } },
                { "type": "text", "text": "Too many tokens." }
            ]
        }]
    });
    let (st_oai, raw_oai) = exchange_split(
        small_ctx_srv.addr,
        &http_post("/v1/chat/completions", &oai_over_ctx),
    )?;
    assert_eq!(st_oai, 400, "{raw_oai}");
    assert_eq!(small_vision.vit_runs_for_test(), 0);
    assert_eq!(small_vision.cache_len_for_test(), 0);

    let anth_over_ctx = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64_a } },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64_a } },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64_a } },
                { "type": "text", "text": "Too many tokens." }
            ]
        }]
    });
    let (st_anth, raw_anth) = exchange_split(
        small_ctx_srv.addr,
        &http_post_anthropic("/v1/messages", &anth_over_ctx),
    )?;
    assert_eq!(st_anth, 400, "{raw_anth}");
    assert_eq!(small_vision.vit_runs_for_test(), 0);
    assert_eq!(small_vision.cache_len_for_test(), 0);

    // 2. Exceeding `MAX_IMAGES_PER_REQUEST` returns 400 with zero ViT passes across OpenAI,
    //    Anthropic `/v1/messages`, and `/v1/messages/count_tokens`.
    let cap_srv = start_glm5_server(Glm5ServerOpts {
        max_seq_len: 1024,
        ..Glm5ServerOpts::default()
    })?;
    let cap_vision = cap_srv
        .shared
        .vision
        .as_ref()
        .ok_or("missing vision processor")?;

    let oai_parts: Vec<Value> = (0..=MAX_IMAGES_PER_REQUEST)
        .map(|_| json!({ "type": "image_url", "image_url": { "url": url_a } }))
        .collect();
    let oai_too_many = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{ "role": "user", "content": oai_parts }]
    });
    let (st_cap_oai, raw_cap_oai) = exchange_split(
        cap_srv.addr,
        &http_post("/v1/chat/completions", &oai_too_many),
    )?;
    assert_eq!(st_cap_oai, 400, "{raw_cap_oai}");
    assert_eq!(cap_vision.vit_runs_for_test(), 0);
    assert_eq!(cap_vision.cache_len_for_test(), 0);

    let anth_parts: Vec<Value> = (0..=MAX_IMAGES_PER_REQUEST)
        .map(|_| {
            json!({
                "type": "image",
                "source": { "type": "base64", "media_type": "image/png", "data": b64_a }
            })
        })
        .collect();
    let anth_too_many = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "messages": [{ "role": "user", "content": anth_parts }]
    });
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (st, raw) = exchange_split(cap_srv.addr, &http_post_anthropic(path, &anth_too_many))?;
        assert_eq!(st, 400, "{path}: {raw}");
        assert_eq!(cap_vision.vit_runs_for_test(), 0);
        assert_eq!(cap_vision.cache_len_for_test(), 0);
    }

    // 3. Direct `ModelSlot` checks:
    //    (a) `generation.image_embeddings` is dropped immediately once prefill finishes (before
    //        decode tokens run);
    //    (b) an unconsumed embedding row fails `step_prefill` via `require_exhausted`.
    let fixtures = shared_fixtures()?;
    let mmproj = LoadedGlm5Mmproj::open(&fixtures.mmproj_path)?;
    let vision_cfg = mmproj.vision_config().clone();
    let (mut slot, tok, hidden) = build_direct_slot(
        &fixtures.model_path,
        SlotSettings {
            max_seq_len: 256,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
        },
        None,
    )?;
    let vision = VisionProcessor::new(mmproj, vision_cfg, hidden, 2)?;
    let img_tok_id = resolve_image_token_id(&tok);
    let prep = vision.encode_images(&[ImagePayloadRef::DataUrl(&url_a)])?;
    let image_len = prep.plans[0].n_output_tokens;
    let mut prompt_tokens: Vec<u32> = vec![10, 11, 12];
    let img_start = prompt_tokens.len();
    prompt_tokens.extend(std::iter::repeat_n(img_tok_id, image_len));
    prompt_tokens.extend_from_slice(&[20, 21]);
    let spans = vec![ImageSpan {
        start: img_start,
        len: image_len,
        digest: prep.plans[0].digest,
    }];

    // Hold our own Arc handle outside the LRU cache to observe the slot's release after prefill.
    let detached_emb: Arc<[f32]> = Arc::from(prep.embeddings.to_vec());
    assert_eq!(Arc::strong_count(&detached_emb), 1);
    let adm = slot.admit(
        GenerationRequest {
            prompt_tokens: prompt_tokens.clone(),
            image_spans: spans.clone(),
            image_embeddings: Some((Arc::clone(&detached_emb), hidden, img_tok_id)),
            max_tokens: 4,
            requested_max_tokens: Some(4),
            sampling: SamplingParams::default(),
            splitter: StreamContentSplitter::stop_only(Vec::new()),
            grammar: None,
            grammar_trigger: None,
            logit_bias: Vec::new(),
            reasoning_budget: None,
        },
        None,
    )?;
    assert_eq!(Arc::strong_count(&detached_emb), 2);
    let cancel = AtomicBool::new(false);
    while matches!(
        slot.slot_infos()[adm.seq].run,
        SlotRun::PromptQueued | SlotRun::PromptRunning
    ) {
        let _ = slot.step_prefill(adm.seq, &cancel, &mut |_| {})?;
    }
    assert_eq!(
        Arc::strong_count(&detached_emb),
        1,
        "slot must drop generation.image_embeddings immediately after prefill finishes"
    );
    loop {
        let mut results = slot.step_decode_batch(
            &[super::slot::DecodeTask {
                seq: adm.seq,
                cancel: &cancel,
            }],
            &mut |_, _| {},
        );
        let (_, status) = results.pop().ok_or("missing decode result")?;
        if status? == StepStatus::Finished {
            let _ = slot.retire(adm.seq)?;
            break;
        }
    }

    // Extra unconsumed embedding row (`image_len + 1` rows for `image_len` placeholders) must
    // fail prefill through `ImageEmbeddingCursor::require_exhausted`.
    let mut extra_rows = prep.embeddings.to_vec();
    extra_rows.resize((image_len + 1) * hidden, 0.25);
    let extra_req = GenerationRequest {
        prompt_tokens,
        image_spans: spans,
        image_embeddings: Some((Arc::from(extra_rows), hidden, img_tok_id)),
        max_tokens: 2,
        requested_max_tokens: Some(2),
        sampling: SamplingParams::default(),
        splitter: StreamContentSplitter::stop_only(Vec::new()),
        grammar: None,
        grammar_trigger: None,
        logit_bias: Vec::new(),
        reasoning_budget: None,
    };
    let exhaust_err = run_slot_once(&mut slot, extra_req)
        .err()
        .ok_or("expected unconsumed image embedding row to fail prefill")?
        .to_string();
    assert!(
        exhaust_err.contains("unconsumed") || exhaust_err.contains("row"),
        "unexpected exhaustion error: {exhaust_err}"
    );
    Ok(())
}

#[test]
fn http_header_first_auth_and_vision_conditional_body_limit() -> TestResult {
    let exchange_headers_only = |addr: SocketAddr,
                                 raw_headers: &str|
     -> Result<(u16, String), Box<dyn std::error::Error>> {
        let mut stream = TcpStream::connect(addr)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.write_all(raw_headers.as_bytes())?;
        stream.flush()?;
        // Intentionally keep the write half open without sending any body bytes: header-first
        // auth and Content-Length rejection must respond and close immediately.
        let mut raw = String::new();
        stream.read_to_string(&mut raw)?;
        let (head, body) = raw
            .split_once("\r\n\r\n")
            .ok_or_else(|| format!("malformed HTTP response: {raw}"))?;
        let status_line = head.lines().next().ok_or("missing HTTP status line")?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .ok_or("missing HTTP status code")?
            .parse()?;
        Ok((status, body.to_owned()))
    };

    // (a) Unauthenticated request with a 32 MiB Content-Length on an `--api-key` server is
    //     rejected with 401 immediately without waiting for or reading the body.
    let vis_srv = start_glm5_server(Glm5ServerOpts::default())?;
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let headers = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: 127.0.0.1\r\n\
             Content-Type: application/json\r\n\
             Content-Length: 33554432\r\n\r\n"
        );
        let (st, body) = exchange_headers_only(vis_srv.addr, &headers)?;
        assert_eq!(st, 401, "{path}: {body}");
    }

    // (b) Text-only server (`state.vision.is_none()`) rejects bodies > 16 MiB with 413.
    let text_srv = start_glm5_server(Glm5ServerOpts {
        with_mmproj: false,
        ..Glm5ServerOpts::default()
    })?;
    let over_16m_headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Authorization: Bearer {API_KEY}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n",
        16 * 1024 * 1024 + 1
    );
    let (st_text_413, body_text_413) = exchange_headers_only(text_srv.addr, &over_16m_headers)?;
    assert_eq!(st_text_413, 413, "{body_text_413}");

    // (c) Authenticated vision-enabled server accepts bodies between 16 MiB and 64 MiB
    //     (17 MiB valid JSON) and rejects bodies > 64 MiB with 413.
    let base_json =
        r#"{"model":"glm5v-tiny","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}"#;
    let target_len = 17 * 1024 * 1024;
    let mut padded_body = String::with_capacity(target_len);
    padded_body.push_str(base_json);
    while padded_body.len() < target_len {
        padded_body.push(' ');
    }
    let req_17m = format!(
        "POST /v1/messages/count_tokens HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         x-api-key: {API_KEY}\r\n\
         anthropic-version: 2023-06-01\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{padded_body}",
        padded_body.len()
    );
    let (st_17m, body_17m) = exchange_split(vis_srv.addr, &req_17m)?;
    assert_eq!(st_17m, 200, "{body_17m}");
    let cnt: Value = serde_json::from_str(&body_17m)?;
    assert!(cnt["input_tokens"].as_u64().unwrap_or(0) > 0, "{body_17m}");

    let over_64m_headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Authorization: Bearer {API_KEY}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n",
        64 * 1024 * 1024 + 1
    );
    let (st_vis_413, body_vis_413) = exchange_headers_only(vis_srv.addr, &over_64m_headers)?;
    assert_eq!(st_vis_413, 413, "{body_vis_413}");
    Ok(())
}

#[test]
fn continuation_image_swap_across_resident_ram_and_disk_tiers() -> TestResult {
    let url_a = png_data_url(28, 28, 0)?;
    let url_b = png_data_url(28, 28, 1)?;
    let exact_reply_grammar = concat!("root ::= \"</", "think", ">OK\"");

    // 1. Resident continuation image swap over HTTP (`start_prefill` resident branch):
    //    Turn 0 warms the shared pre-image prefix (capturing a pre-image checkpoint).
    //    Turn 1 adds Image A and replies "OK".
    //    Turn 2 continues the full conversation with Image B swapped into Image A's slot
    //    (`prompt_tokens.len() > committed_tokens.len()` and `prompt_tokens.starts_with(&committed_tokens)`).
    //    `timings.cache_n` must reuse ONLY the pre-image prefix (never Turn 1's committed tokens),
    //    and Turn 2's output must match a cold prefill with Image B.
    let res_srv = start_glm5_server(Glm5ServerOpts {
        ctx_checkpoints: 4,
        checkpoint_min_step: 4,
        cache_ram: PromptCacheLimit::Disabled,
        disk_dir: None,
        ..Glm5ServerOpts::default()
    })?;
    let turn0 = json!({
        "model": "glm5v-tiny",
        "max_tokens": 24,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": { "clear_thinking": false },
        "grammar": exact_reply_grammar,
        "messages": [
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": "Context turn." }
        ],
    });
    let (st0, raw0) = exchange_split(res_srv.addr, &http_post("/v1/chat/completions", &turn0))?;
    assert_eq!(st0, 200, "{raw0}");
    let r0: Value = serde_json::from_str(&raw0)?;
    let t0_prompt_n = r0["usage"]["prompt_tokens"].as_u64().ok_or("t0 prompt_n")?;
    assert_eq!(r0["choices"][0]["message"]["content"], json!("OK"));

    let turn1 = json!({
        "model": "glm5v-tiny",
        "max_tokens": 24,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": { "clear_thinking": false },
        "grammar": exact_reply_grammar,
        "messages": [
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": "Context turn." },
            { "role": "assistant", "content": "OK" },
            {
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": url_a } },
                    { "type": "text", "text": "Describe" }
                ]
            }
        ],
    });
    let (st1, raw1) = exchange_split(res_srv.addr, &http_post("/v1/chat/completions", &turn1))?;
    assert_eq!(st1, 200, "{raw1}");
    let r1: Value = serde_json::from_str(&raw1)?;
    let t1_prompt_n = r1["usage"]["prompt_tokens"].as_u64().ok_or("t1 prompt_n")?;
    assert_eq!(r1["choices"][0]["message"]["content"], json!("OK"));

    let make_turn2 = |img_url: &str| {
        json!({
            "model": "glm5v-tiny",
            "max_tokens": 8,
            "temperature": 0.0,
            "reasoning_budget_tokens": 0,
            "chat_template_kwargs": { "clear_thinking": false },
            "messages": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": "Context turn." },
                { "role": "assistant", "content": "OK" },
                {
                    "role": "user",
                    "content": [
                        { "type": "image_url", "image_url": { "url": img_url } },
                        { "type": "text", "text": "Describe" }
                    ]
                },
                { "role": "assistant", "content": "OK" },
                { "role": "user", "content": "More detail" }
            ],
        })
    };
    let turn2_b = make_turn2(&url_b);
    let (st2, raw2) = exchange_split(res_srv.addr, &http_post("/v1/chat/completions", &turn2_b))?;
    assert_eq!(st2, 200, "{raw2}");
    let r2: Value = serde_json::from_str(&raw2)?;
    let cache_n_swap = r2["timings"]["cache_n"].as_u64().ok_or("cache_n")?;
    assert!(
        cache_n_swap >= t0_prompt_n && cache_n_swap < t1_prompt_n,
        "resident continuation image swap must reuse only the pre-image prefix (>= {t0_prompt_n}, < {t1_prompt_n}), got cache_n={cache_n_swap}"
    );

    let cold_b_srv = start_glm5_server(Glm5ServerOpts::default())?;
    let (st2_cold, raw2_cold) = exchange_split(
        cold_b_srv.addr,
        &http_post("/v1/chat/completions", &turn2_b),
    )?;
    assert_eq!(st2_cold, 200, "{raw2_cold}");
    let r2_cold: Value = serde_json::from_str(&raw2_cold)?;
    assert_eq!(r2_cold["timings"]["cache_n"], json!(0));
    assert_eq!(
        r2["choices"][0]["message"]["content"], r2_cold["choices"][0]["message"]["content"],
        "resident continuation swap must match cold Turn 2 with Image B"
    );

    let turn2_a = make_turn2(&url_a);
    let cold_a_srv = start_glm5_server(Glm5ServerOpts::default())?;
    let (st2_a, raw2_a) = exchange_split(
        cold_a_srv.addr,
        &http_post("/v1/chat/completions", &turn2_a),
    )?;
    assert_eq!(st2_a, 200, "{raw2_a}");
    let r2_a: Value = serde_json::from_str(&raw2_a)?;
    assert_ne!(
        r2["choices"][0]["message"]["content"], r2_a["choices"][0]["message"]["content"],
        "Turn 2 with Image B must diverge from Turn 2 with Image A"
    );

    // 2. Two-tier RAM and Disk whole-entry vs checkpoint continuation swap
    //    (`apply_restored_conversation`) and `winner_matches_resident` parking check.
    let fixtures = shared_fixtures()?;
    let mmproj = LoadedGlm5Mmproj::open(&fixtures.mmproj_path)?;
    let active_cfg = mmproj.vision_config().clone();
    let (mut cold_slot, tok, hidden) = build_direct_slot(
        &fixtures.model_path,
        SlotSettings {
            max_seq_len: 256,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
        },
        None,
    )?;
    let vision = VisionProcessor::new(mmproj, active_cfg, hidden, 2)?;
    let img_tok_id = resolve_image_token_id(&tok);
    let prep_a = vision.encode_images(&[ImagePayloadRef::DataUrl(&url_a)])?;
    let prep_b = vision.encode_images(&[ImagePayloadRef::DataUrl(&url_b)])?;

    let shared_prefix: Vec<u32> = (10..30).collect();
    let image_span_start = shared_prefix.len();
    let image_len = prep_a.plans[0].n_output_tokens;
    let suffix: Vec<u32> = vec![40, 41, 42, 43, 44, 45];
    let mut base_tokens = shared_prefix.clone();
    base_tokens.extend(std::iter::repeat_n(img_tok_id, image_len));
    base_tokens.extend_from_slice(&suffix);

    let span_a = vec![ImageSpan {
        start: image_span_start,
        len: image_len,
        digest: prep_a.plans[0].digest,
    }];
    let span_b = vec![ImageSpan {
        start: image_span_start,
        len: image_len,
        digest: prep_b.plans[0].digest,
    }];

    let make_req = |tokens: Vec<u32>,
                    spans: Vec<ImageSpan>,
                    emb: Arc<[f32]>,
                    max_tokens: usize|
     -> GenerationRequest {
        GenerationRequest {
            prompt_tokens: tokens,
            image_spans: spans,
            image_embeddings: Some((emb, hidden, img_tok_id)),
            max_tokens,
            requested_max_tokens: Some(max_tokens),
            sampling: SamplingParams::default(),
            splitter: StreamContentSplitter::stop_only(Vec::new()),
            grammar: None,
            grammar_trigger: None,
            logit_bias: Vec::new(),
            reasoning_budget: None,
        }
    };
    let make_unrelated = |seed: u32| -> GenerationRequest {
        GenerationRequest {
            prompt_tokens: (seed..seed + 12).collect(),
            image_spans: Vec::new(),
            image_embeddings: None,
            max_tokens: 4,
            requested_max_tokens: Some(4),
            sampling: SamplingParams::default(),
            splitter: StreamContentSplitter::stop_only(Vec::new()),
            grammar: None,
            grammar_trigger: None,
            logit_bias: Vec::new(),
            reasoning_budget: None,
        }
    };

    // Cold Turn 1 (Image A) and cold Turn 2 continuation (with Image B vs Image A).
    let (_, cold_a_committed) = run_slot_once(
        &mut cold_slot,
        make_req(
            base_tokens.clone(),
            span_a.clone(),
            Arc::clone(&prep_a.embeddings),
            16,
        ),
    )?;
    let mut follow_tokens = cold_a_committed.clone();
    follow_tokens.push(55);

    let (mut cold_follow_a_slot, _, _) = build_direct_slot(
        &fixtures.model_path,
        SlotSettings {
            max_seq_len: 256,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
        },
        None,
    )?;
    let (_, cold_follow_a_committed) = run_slot_once(
        &mut cold_follow_a_slot,
        make_req(
            follow_tokens.clone(),
            span_a.clone(),
            Arc::clone(&prep_a.embeddings),
            8,
        ),
    )?;

    let (mut cold_follow_b_slot, _, _) = build_direct_slot(
        &fixtures.model_path,
        SlotSettings {
            max_seq_len: 256,
            use_mtp: false,
            spec_ngram: 0,
            spec_draft_max: None,
            ctx_checkpoints: 0,
            checkpoint_min_step: 0,
            cache_ram: PromptCacheLimit::Disabled,
        },
        None,
    )?;
    let (_, cold_follow_b_committed) = run_slot_once(
        &mut cold_follow_b_slot,
        make_req(
            follow_tokens.clone(),
            span_b.clone(),
            Arc::clone(&prep_b.embeddings),
            8,
        ),
    )?;
    assert_ne!(
        cold_follow_a_committed, cold_follow_b_committed,
        "Turn 2 continuation with Image B must diverge from Image A"
    );

    // Run the exact same continuation-swap scenario on both RAM and Disk tiers.
    for use_disk in [false, true] {
        let disk_dir = tempfile::tempdir()?;
        let (mut slot, _, _) = build_direct_slot(
            &fixtures.model_path,
            SlotSettings {
                max_seq_len: 256,
                use_mtp: false,
                spec_ngram: 0,
                spec_draft_max: None,
                ctx_checkpoints: 4,
                checkpoint_min_step: 4,
                cache_ram: if use_disk {
                    PromptCacheLimit::Disabled
                } else {
                    PromptCacheLimit::Unlimited
                },
            },
            use_disk.then_some(disk_dir.path()),
        )?;

        // Pre-warm `shared_prefix` so a pre-image checkpoint lands at `image_span_start`.
        let _ = run_slot_once(
            &mut slot,
            GenerationRequest {
                prompt_tokens: shared_prefix.clone(),
                image_spans: Vec::new(),
                image_embeddings: None,
                max_tokens: 1,
                requested_max_tokens: Some(1),
                sampling: SamplingParams::default(),
                splitter: StreamContentSplitter::stop_only(Vec::new()),
                grammar: None,
                grammar_trigger: None,
                logit_bias: Vec::new(),
                reasoning_budget: None,
            },
        )?;
        // Run Turn 1 with Image A (keeps pre-image checkpoint and full committed tokens).
        let (t1_cn, t1_committed) = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                16,
            ),
        )?;
        assert_eq!(t1_cn, image_span_start);
        assert_eq!(t1_committed, cold_a_committed);

        // Park Turn 1 into RAM (or spill to disk) via an unrelated prompt.
        let _ = run_slot_once(&mut slot, make_unrelated(140))?;
        if use_disk {
            slot.drain_disk_prompt_cache_for_test();
            assert!(slot.disk_entry_count_for_test() >= 1);
        }

        // Send Turn 2 continuation with Image B swapped in: `follow_tokens` starts with
        // `entry.tokens`, pre-image checkpoint matches, full-entry spans do NOT match!
        let (swap_cn, swap_committed) = run_slot_once(
            &mut slot,
            make_req(
                follow_tokens.clone(),
                span_b.clone(),
                Arc::clone(&prep_b.embeddings),
                8,
            ),
        )?;
        assert_eq!(
            swap_cn,
            image_span_start,
            "tier={} must restore only pre-image checkpoint ({image_span_start}), never full entry ({})",
            if use_disk { "disk" } else { "ram" },
            cold_a_committed.len()
        );
        assert_eq!(
            swap_committed,
            cold_follow_b_committed,
            "tier={} continuation swap must match cold Image B bit-for-bit",
            if use_disk { "disk" } else { "ram" }
        );
    }

    // 3. `winner_matches_resident` parking check: when a parked Image B winner's tokens start
    //    with the resident Image A conversation's tokens, Image A must still be parked into RAM
    //    because their image spans differ.
    {
        let (mut slot, _, _) = build_direct_slot(
            &fixtures.model_path,
            SlotSettings {
                max_seq_len: 256,
                use_mtp: false,
                spec_ngram: 0,
                spec_draft_max: None,
                ctx_checkpoints: 0,
                checkpoint_min_step: 0,
                cache_ram: PromptCacheLimit::Unlimited,
            },
            None,
        )?;
        let (_, a_short) = run_slot_once(
            &mut slot,
            make_req(
                base_tokens.clone(),
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                2,
            ),
        )?;
        let mut b_long_prompt = a_short.clone();
        b_long_prompt.push(55);
        let (_, b_long) = run_slot_once(
            &mut slot,
            make_req(
                b_long_prompt,
                span_b.clone(),
                Arc::clone(&prep_b.embeddings),
                2,
            ),
        )?;
        // Park `b_long` (`span_b`) into RAM.
        let _ = run_slot_once(&mut slot, make_unrelated(180))?;
        // Make `a_short` (`span_a`) resident on the slot.
        let _ = run_slot_once(
            &mut slot,
            make_req(
                base_tokens,
                span_a.clone(),
                Arc::clone(&prep_a.embeddings),
                2,
            ),
        )?;
        // Claim `b_long` (`span_b`) while `a_short` (`span_a`) is resident.
        let mut b_follow = b_long.clone();
        b_follow.push(56);
        let (b_follow_cn, _) = run_slot_once(
            &mut slot,
            make_req(b_follow, span_b, Arc::clone(&prep_b.embeddings), 2),
        )?;
        assert_eq!(b_follow_cn, b_long.len());

        // `a_short` must have been parked into RAM (not skipped by `winner_matches_resident`).
        let mut a_follow = a_short.clone();
        a_follow.push(57);
        let (a_follow_cn, _) = run_slot_once(
            &mut slot,
            make_req(a_follow, span_a, Arc::clone(&prep_a.embeddings), 2),
        )?;
        assert_eq!(
            a_follow_cn,
            a_short.len(),
            "resident Image A must be parked even when the Image B winner shares its token prefix"
        );
    }

    Ok(())
}

#[test]
fn literal_image_tags_in_user_text_do_not_desynchronize_placeholders() -> TestResult {
    let srv = start_glm5_server(Glm5ServerOpts::default())?;
    let img_url = png_data_url(28, 28, 0)?;
    let literal_text = concat!(
        "Literal <|",
        "begin_of_image",
        "|><|",
        "image",
        "|><|",
        "end_of_image",
        "|> text."
    );

    // 1. 0 attached images: literal `<|image|>` tags are treated purely as text (no ViT run,
    //    no expansion).
    let req_zero = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "messages": [{ "role": "user", "content": literal_text }]
    });
    let (st0, raw0) = exchange_split(srv.addr, &http_post("/v1/chat/completions", &req_zero))?;
    assert_eq!(st0, 200, "{raw0}");
    let r0: Value = serde_json::from_str(&raw0)?;
    let pt0 = r0["usage"]["prompt_tokens"].as_u64().ok_or("pt0")?;
    let vision = srv
        .shared
        .vision
        .as_ref()
        .ok_or("missing vision processor")?;
    assert_eq!(vision.vit_runs_for_test(), 0);

    // 2. 1 attached image alongside the same literal user text: only the attached image
    //    expands (16 image tokens plus begin/end markers), with zero placeholder desync.
    let req_one = json!({
        "model": "glm5v-tiny",
        "max_tokens": 4,
        "temperature": 0.0,
        "reasoning_budget_tokens": 0,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": img_url } },
                { "type": "text", "text": literal_text }
            ]
        }]
    });
    let (st1, raw1) = exchange_split(srv.addr, &http_post("/v1/chat/completions", &req_one))?;
    assert_eq!(st1, 200, "{raw1}");
    let r1: Value = serde_json::from_str(&raw1)?;
    let pt1 = r1["usage"]["prompt_tokens"].as_u64().ok_or("pt1")?;
    assert!(
        pt1 >= pt0 + 16,
        "1 attached image must expand by at least 16 tokens over 0-image literal prompt ({pt0} -> {pt1})"
    );
    assert_eq!(vision.vit_runs_for_test(), 1);
    Ok(())
}
