use crate::engine::{Engine, Message, Run, chat};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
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
    system: Option<String>,
    temperature: Option<f32>,
    tools: Option<Value>,
    n: Option<u32>,
    #[serde(default)]
    silex_metrics: bool,
    stream_options: Option<Value>,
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
    fn message(&self, text: Value, reason: Option<&str>, input: usize, output: usize) -> Value {
        json!({"id":self.id,"model":self.model,"type":"message","role":"assistant","content":text,
            "stop_reason":reason,"stop_sequence":null,"usage":{"input_tokens":input,"output_tokens":output}})
    }
    fn full(&self, result: Run) -> Value {
        let s = &result.stats;
        if self.format == Format::Anthropic {
            self.message(
                json!([{"type":"text","text":result.text}]),
                Some(anthropic_reason(s.finish_reason)),
                s.prompt_tokens,
                s.completion_tokens,
            )
        } else {
            json!({"id":self.id,"object":"chat.completion","created":self.time,"model":self.model,
                "choices":[{"index":0,"message":{"role":"assistant","content":result.text},"finish_reason":s.finish_reason}],
                "usage":usage(s.prompt_tokens,s.completion_tokens)})
        }
    }
}
fn usage(n: usize, m: usize) -> Value {
    json!({"prompt_tokens":n,"completion_tokens":m,"total_tokens":n+m})
}
fn anthropic_reason(s: &str) -> &'static str {
    if s == "stop" {
        "end_turn"
    } else {
        "max_tokens"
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
fn stream(tx: Sender, e: &mut Engine, reply: Reply, ids: Vec<u32>, cap: usize, req: Request) {
    let anthropic = reply.format == Format::Anthropic;
    if anthropic {
        send(
            &tx,
            "message_start",
            json!({"type":"message_start","message":reply.message(json!([]),None,ids.len(),0)}),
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
    let out=e.run(&ids,cap,true,|piece,s|{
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
            json!({"type":"message_delta","delta":{"stop_reason":anthropic_reason(s.finish_reason),"stop_sequence":null},"usage":{"output_tokens":s.completion_tokens}}),
        );
        send(&tx, "message_stop", json!({"type":"message_stop"}));
    } else {
        let mut last = reply.chunk(json!({}), Some(s.finish_reason));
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
async fn generate(app: App, mut request: Request, format: Format) -> Response {
    let bad = |s: &str| problem(StatusCode::BAD_REQUEST, s);
    let Ok(engine) = app.engine.try_lock_owned() else {
        return problem(
            StatusCode::TOO_MANY_REQUESTS,
            "one active request at a time",
        );
    };
    if request.temperature.is_some_and(|t| t != 0.)
        || request.tools.is_some()
        || request.n.unwrap_or(1) != 1
    {
        return bad("only greedy text generation is supported (temperature 0, n 1, no tools)");
    }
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
    let cap = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(256);
    let messages = std::mem::take(&mut request.messages);
    let prepared = tokio::task::spawn_blocking(move || {
        let ids = chat(&messages).and_then(|p| engine.encode(&p));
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
        tokio::task::spawn_blocking(move || stream(tx, &mut engine, reply, ids, cap, request));
        return Sse::new(ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    match tokio::task::spawn_blocking(move || engine.run(&ids, cap, true, |_, _| true)).await {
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
    response.headers_mut().insert(
        header::CONTENT_SECURITY_POLICY,
        "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
            .parse()
            .unwrap(),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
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
            post(|State(app), Json(req)| generate(app, req, Format::OpenAi)),
        )
        .route(
            "/v1/messages",
            post(|State(app), Json(req)| generate(app, req, Format::Anthropic)),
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
