use crate::{
    chat::{Message, Stopper, optional_text},
    engine::{Ask, Engine, Run, Stats},
    sampling::Sampling,
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::{StatusCode, header},
    response::{
        Html, IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::SystemTime,
};
use tokio::sync::{Mutex, mpsc};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
struct App {
    engine: Arc<Mutex<Engine>>,
    info: Value,
}
#[derive(Deserialize)]
struct Request {
    model: Option<String>,
    messages: Vec<Message>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default, deserialize_with = "optional_text")]
    system: Option<String>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    /// OpenAI accepts one string or a list. Anthropic uses `stop_sequences`.
    #[serde(alias = "stop_sequences")]
    stop: Option<OneOrMany>,
    tools: Option<Value>,
    response_format: Option<Value>,
    chat_template_kwargs: Option<TemplateOptions>,
    n: Option<u32>,
    #[serde(default)]
    silex_metrics: bool,
    stream_options: Option<Value>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize)]
struct TemplateOptions {
    enable_thinking: Option<bool>,
}
impl Request {
    /// Reject what would silently change the meaning of a reply.
    fn unsupported(&self) -> Option<&'static str> {
        let empty = |v: &Value| v.is_null() || v.as_array().is_some_and(Vec::is_empty);
        if self.tools.as_ref().is_some_and(|v| !empty(v)) {
            Some("tools are not supported")
        } else if self.n.unwrap_or(1) != 1 {
            Some("only n 1 is supported")
        } else if self
            .response_format
            .as_ref()
            .is_some_and(|f| !f.is_null() && f["type"] != "text")
        {
            Some("only the text response format is supported")
        } else {
            None
        }
    }
    fn ask(&mut self) -> anyhow::Result<Ask> {
        let stops = match self.stop.take() {
            None => vec![],
            Some(OneOrMany::One(stop)) => vec![stop],
            Some(OneOrMany::Many(stops)) => stops,
        };
        Ok(Ask {
            cap: self
                .max_completion_tokens
                .or(self.max_tokens)
                .unwrap_or(256),
            cache: true,
            // Greedy unless the client asks for randomness.
            sampling: Sampling::new(
                self.temperature.unwrap_or(0.),
                self.top_p.unwrap_or(1.),
                self.seed,
            )?,
            stops: Stopper::new(stops)?,
        })
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Format {
    OpenAi,
    Anthropic,
}
struct Reply {
    format: Format,
    id: String,
    model: String,
    time: u64,
}
impl Reply {
    fn new(model: String, format: Format) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let prefix = if format == Format::OpenAi {
            "chatcmpl"
        } else {
            "msg"
        };
        let id = format!("{prefix}-{time}-{}", NEXT.fetch_add(1, Ordering::Relaxed));
        Self {
            format,
            id,
            model,
            time,
        }
    }
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id":self.id,"model":self.model,"created":self.time,"object":"chat.completion.chunk",
            "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
    }
    fn message(&self, text: Value, input: usize, done: Option<&Stats>) -> Value {
        json!({"id":self.id,"model":self.model,"type":"message","role":"assistant","content":text,
            "stop_reason":done.map(anthropic_reason),"stop_sequence":done.and_then(|s|s.stop_sequence.as_ref()),
            "usage":{"input_tokens":input,"output_tokens":done.map_or(0,|s|s.completion_tokens)}})
    }
    fn full(&self, result: Run) -> Value {
        let s = &result.stats;
        if self.format == Format::Anthropic {
            self.message(
                json!([{"type":"text","text":result.text}]),
                s.prompt_tokens,
                Some(s),
            )
        } else {
            json!({"id":self.id,"object":"chat.completion","created":self.time,"model":self.model,
                "choices":[{"index":0,"message":{"role":"assistant","content":result.text},"finish_reason":openai_reason(s)}],
                "usage":usage(s.prompt_tokens,s.completion_tokens)})
        }
    }
}
fn usage(n: usize, m: usize) -> Value {
    json!({"prompt_tokens":n,"completion_tokens":m,"total_tokens":n+m})
}
fn openai_reason(s: &Stats) -> &'static str {
    match s.finish_reason {
        "length" => "length",
        _ => "stop",
    }
}
fn anthropic_reason(s: &Stats) -> &'static str {
    match s.finish_reason {
        "stop" => "end_turn",
        "stop_sequence" => "stop_sequence",
        _ => "max_tokens",
    }
}
fn problem(code: StatusCode, message: &str) -> Response {
    (
        code,
        Json(json!({"error":{"message":message,"type":"invalid_request_error"}})),
    )
        .into_response()
}
type Sender = mpsc::Sender<Result<Event, Infallible>>;
fn send(tx: &Sender, name: &str, data: Value) -> bool {
    let mut event = Event::default().data(data.to_string());
    if !name.is_empty() {
        event = event.event(name);
    }
    tx.blocking_send(Ok(event)).is_ok()
}
fn stream(tx: Sender, e: &mut Engine, reply: Reply, ids: Vec<u32>, ask: Ask, req: Request) {
    let anthropic = reply.format == Format::Anthropic;
    if anthropic {
        send(
            &tx,
            "message_start",
            json!({"type":"message_start","message":reply.message(json!([]),ids.len(),None)}),
        );
        send(
            &tx,
            "content_block_start",
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        );
    } else {
        send(
            &tx,
            "",
            reply.chunk(json!({"role":"assistant","content":""}), None),
        );
    }
    let out=e.run(&ids,ask,|piece,s|{
        if tx.is_closed(){return false;}
        if piece.is_empty(){return true;}
        if anthropic{
            send(&tx,"content_block_delta",json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":piece}}))
        }else{
            let mut chunk=reply.chunk(json!({"content":piece}),None);
            if req.silex_metrics{chunk["silex"]=json!(s);}
            send(&tx,"",chunk)
        }
    });
    let s = match out {
        Ok(r) => r.stats,
        Err(e) => {
            send(
                &tx,
                "error",
                json!({"type":"error","error":{"type":"api_error","message":e.to_string()}}),
            );
            return;
        }
    };
    if anthropic {
        send(
            &tx,
            "content_block_stop",
            json!({"type":"content_block_stop","index":0}),
        );
        send(
            &tx,
            "message_delta",
            json!({"type":"message_delta","delta":{"stop_reason":anthropic_reason(&s),"stop_sequence":s.stop_sequence},"usage":{"output_tokens":s.completion_tokens}}),
        );
        send(&tx, "message_stop", json!({"type":"message_stop"}));
    } else {
        let mut last = reply.chunk(json!({}), Some(openai_reason(&s)));
        if req.silex_metrics {
            last["silex"] = json!(s);
        }
        send(&tx, "", last);
        if req
            .stream_options
            .is_some_and(|o| o["include_usage"] == true)
        {
            let mut chunk = reply.chunk(json!({}), None);
            chunk["choices"] = json!([]);
            chunk["usage"] = usage(s.prompt_tokens, s.completion_tokens);
            send(&tx, "", chunk);
        }
        let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
    }
}
async fn generate(
    app: App,
    body: Result<Json<Request>, JsonRejection>,
    format: Format,
) -> Response {
    let bad = |s: &str| problem(StatusCode::BAD_REQUEST, s);
    let mut request = match body {
        Ok(Json(request)) => request,
        Err(e) => return problem(e.status(), &e.body_text()),
    };
    if let Some(reason) = request.unsupported() {
        return bad(reason);
    }
    let ask = match request.ask() {
        Ok(ask) => ask,
        Err(e) => return bad(&e.to_string()),
    };
    let Ok(engine) = app.engine.try_lock_owned() else {
        return problem(
            StatusCode::TOO_MANY_REQUESTS,
            "one active request at a time",
        );
    };
    if request
        .model
        .as_ref()
        .is_some_and(|v| v != "silex" && v != &engine.name)
    {
        return problem(StatusCode::NOT_FOUND, "unknown model, see /v1/models");
    }
    if let Some(system) = request.system.take() {
        request.messages.insert(
            0,
            Message {
                role: "system".into(),
                content: system,
            },
        );
    }
    let cap = ask.cap;
    let thinking = request
        .chat_template_kwargs
        .as_ref()
        .and_then(|o| o.enable_thinking);
    let messages = std::mem::take(&mut request.messages);
    let prepared = tokio::task::spawn_blocking(move || {
        let ids = engine.chat(&messages, thinking);
        (engine, ids)
    })
    .await;
    let (mut engine, ids) = match prepared {
        Ok((engine, Ok(ids))) => (engine, ids),
        Ok((_, Err(e))) => return bad(&e.to_string()),
        Err(_) => return problem(StatusCode::INTERNAL_SERVER_ERROR, "tokenizer failed"),
    };
    if cap == 0 || cap > engine.session.context || ids.len() > engine.session.context - cap {
        return bad(&format!(
            "{} prompt tokens + {cap} requested, context limit {}",
            ids.len(),
            engine.session.context
        ));
    }
    let reply = Reply::new(engine.name.clone(), format);
    if request.stream {
        let (tx, rx) = mpsc::channel(32);
        tokio::task::spawn_blocking(move || stream(tx, &mut engine, reply, ids, ask, request));
        return Sse::new(ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    match tokio::task::spawn_blocking(move || engine.run(&ids, ask, |_, _| true)).await {
        Ok(Ok(out)) => Json(reply.full(out)).into_response(),
        Ok(Err(e)) => problem(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        Err(_) => problem(StatusCode::INTERNAL_SERVER_ERROR, "generation failed"),
    }
}
// Keep browser traffic tied to loopback, including on machines using a DNS proxy.
async fn loopback(request: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let headers = request.headers();
    let host = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    let domain = host.split(':').next().unwrap_or_default();
    let foreign_origin = headers
        .get(header::ORIGIN)
        .is_some_and(|o| o.to_str().ok() != Some(&format!("http://{host}")));
    if !matches!(domain, "127.0.0.1" | "localhost") || foreign_origin {
        return problem(
            StatusCode::FORBIDDEN,
            "only local, same-origin requests are accepted",
        );
    }
    let mut response = next.run(request).await;
    for (name, value) in [
        (
            header::CONTENT_SECURITY_POLICY,
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'",
        ),
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (
            header::HeaderName::from_static("cross-origin-resource-policy"),
            "same-origin",
        ),
    ] {
        response
            .headers_mut()
            .insert(name, header::HeaderValue::from_static(value));
    }
    response
}
pub async fn serve(engine: Engine, port: u16, open: bool) -> anyhow::Result<()> {
    let state = App {
        info: engine.info(),
        engine: Arc::new(Mutex::new(engine)),
    };
    let app = Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../web/index.html")) }),
        )
        .route(
            "/chat.css",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/css")],
                    include_str!("../web/chat.css"),
                )
            }),
        )
        .route(
            "/chat.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript")],
                    include_str!("../web/chat.js"),
                )
            }),
        )
        .route(
            "/type.woff2",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "font/woff2")],
                    &include_bytes!("../web/space-grotesk.woff2")[..],
                )
            }),
        )
        .route(
            "/health",
            get(|State(app): State<App>| async move { Json(app.info) }),
        )
        .route(
            "/v1/models",
            get(|State(app): State<App>| async move {
                let model =
                    json!({"id":app.info["model"],"object":"model","created":0,"owned_by":"local"});
                Json(json!({"object":"list","data":[model]}))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|State(app), body| generate(app, body, Format::OpenAi)),
        )
        .route(
            "/v1/messages",
            post(|State(app), body| generate(app, body, Format::Anthropic)),
        )
        .layer(DefaultBodyLimit::max(256 * 1024))
        .layer(axum::middleware::from_fn(loopback))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    let url = format!("http://{}", listener.local_addr()?);
    eprintln!("Silex · {url}");
    if open {
        let mut browser = if cfg!(target_os = "macos") {
            std::process::Command::new("open")
        } else if cfg!(target_os = "windows") {
            std::process::Command::new("explorer.exe")
        } else {
            std::process::Command::new("xdg-open")
        };
        browser.arg(&url);
        std::thread::spawn(move || {
            let _ = browser.status();
        });
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
