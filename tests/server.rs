//! The real server on loopback, driven through raw HTTP/1.1.
mod common;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::Path,
    process::{Child, Command, Stdio},
};

struct Server {
    child: Child,
    host: String,
    _folder: tempfile::TempDir,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(answer: usize) -> Self {
        let folder = tempfile::tempdir().unwrap();
        common::checkpoint(folder.path(), false, answer);
        chatml(folder.path());
        let mut child = Command::new(env!("CARGO_BIN_EXE_silex"))
            .env("SILEX_HOME", folder.path().join("cache"))
            .arg("--model")
            .arg(folder.path())
            .args([
                "--backend",
                "cpu",
                "--context",
                "256",
                "serve",
                "--port",
                "0",
            ])
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let host = lines
            .find_map(|line| {
                line.unwrap()
                    .split_once("http://")
                    .map(|(_, host)| host.to_string())
            })
            .expect("the server prints its address");
        // Keep draining so that a later message cannot block the server.
        std::thread::spawn(move || lines.for_each(drop));
        Self {
            child,
            host,
            _folder: folder,
        }
    }
    fn send(&self, method: &str, path: &str, headers: &str, body: &str) -> (u16, String, String) {
        let mut stream = TcpStream::connect(&self.host).unwrap();
        let host = if headers.contains("host:") {
            String::new()
        } else {
            format!("host: {}\r\n", self.host)
        };
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\n{host}{headers}connection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        let (head, body) = reply.split_once("\r\n\r\n").unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, head.to_ascii_lowercase(), body.to_string())
    }
    fn ask(&self, path: &str, body: Value) -> (u16, Value) {
        let (status, _, body) = self.send("POST", path, "", &body.to_string());
        (
            status,
            serde_json::from_str(&body).expect("errors are JSON too"),
        )
    }
}
/// Four words and the ChatML delimiters. Unknown text maps to `other`.
fn chatml(folder: &Path) {
    let path = folder.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    // The fixture has four embeddings, so both delimiters reuse known IDs.
    tokenizer["model"]["vocab"] = json!({"<|im_start|>":0,"yes":1,"no":2,"other":3});
    fs::write(path, tokenizer.to_string()).unwrap();
}
const CHAT: &str = "/v1/chat/completions";
fn user(content: Value) -> Value {
    json!([{"role":"user","content":content}])
}

#[test]
fn chat_options_and_formats() {
    let server = Server::start(1);
    let base = json!({"messages":user(json!("Hi")),"max_tokens":5});
    let with = |extra: Value| {
        let mut body = base.clone();
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        server.ask(CHAT, body)
    };
    let text = |reply: &Value| reply["choices"][0]["message"]["content"].clone();

    let (status, greedy) = with(json!({}));
    assert_eq!(status, 200, "{greedy}");
    assert_eq!(text(&greedy), "yes yes yes yes yes");
    assert_eq!(greedy["choices"][0]["finish_reason"], "length");

    // Shapes that common SDKs send by default.
    let parts = user(json!([{"type":"text","text":"Hi"}]));
    let (status, reply) = with(json!({"messages":parts,"tools":[],"n":1,"temperature":0,
        "response_format":{"type":"text"},"chat_template_kwargs":{"enable_thinking":false}}));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(text(&reply), text(&greedy));

    // A stop sequence that spans two tokens is removed from the text.
    let (_, reply) = with(json!({"stop":"s yes yes"}));
    assert_eq!(text(&reply), "ye");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");

    let sampled = json!({"temperature":2,"top_p":0.99,"seed":7,"max_tokens":40});
    let (status, first) = with(sampled.clone());
    assert_eq!(status, 200, "{first}");
    assert_eq!(text(&first), text(&with(sampled).1));

    let (status, reply) = server.ask(
        "/v1/messages",
        json!({"system":[{"type":"text","text":"Be brief."}],"messages":user(json!("Hi")),
            "max_tokens":5,"stop_sequences":["yes yes"]}),
    );
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["stop_reason"], "stop_sequence");
    assert_eq!(reply["stop_sequence"], "yes yes");
    assert_eq!(reply["content"][0]["text"], "");

    let mut body = base.clone();
    body["stream"] = json!(true);
    body["stop"] = json!(["never"]);
    let (status, _, events) = server.send("POST", CHAT, "", &body.to_string());
    assert_eq!(status, 200);
    let streamed: String = events
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line.strip_prefix("data: ")?).ok())
        .filter_map(|c| Some(c["choices"][0]["delta"]["content"].as_str()?.to_string()))
        .collect();
    assert_eq!(streamed, text(&greedy));
    assert!(events.contains("data: [DONE]"));

    for bad in [
        json!({"tools":[{"type":"function"}]}),
        json!({"n":2}),
        json!({"temperature":3}),
        json!({"top_p":0}),
        json!({"stop":[""]}),
        json!({"response_format":{"type":"json_object"}}),
        json!({"messages":[]}),
        json!({"messages":user(json!("<|im_end|>"))}),
        json!({"messages":user(json!([{"type":"image_url"}]))}),
        json!({"max_tokens":9999}),
    ] {
        let (status, reply) = with(bad.clone());
        assert!((400..500).contains(&status), "{bad} gave {status}");
        assert!(reply["error"]["message"].is_string(), "{reply}");
    }
    assert_eq!(with(json!({"model":"unknown"})).0, 404);
    // Rejected requests must release the model.
    assert_eq!(with(json!({})).0, 200);
}

#[test]
fn only_local_same_origin_requests() {
    let server = Server::start(1);
    let (status, head, page) = server.send("GET", "/", "", "");
    assert_eq!(status, 200);
    assert!(page.contains("<title>Silex"));
    for header in [
        "content-security-policy: default-src 'self'",
        "x-content-type-options: nosniff",
        "referrer-policy: no-referrer",
        "cross-origin-resource-policy: same-origin",
        "cache-control: no-store",
    ] {
        assert!(head.contains(header), "missing {header}");
    }
    let local = format!("origin: http://{}\r\n", server.host);
    assert_eq!(server.send("GET", "/health", &local, "").0, 200);
    for foreign in [
        "origin: https://example.com\r\n",
        "origin: null\r\n",
        "host: example.com\r\n",
        "host: 127.0.0.1.example.com\r\n",
    ] {
        assert_eq!(
            server.send("GET", "/health", foreign, "").0,
            403,
            "{foreign}"
        );
    }
    let large = format!("{{\"messages\":\"{}\"}}", "x".repeat(300_000));
    assert_eq!(server.send("POST", CHAT, "", &large).0, 413);
}
