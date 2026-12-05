//! The built-in chat: a streamed request to the local server, passed on to the window as events.
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tauri::Emitter;

use crate::state::Shared;

#[derive(Serialize, Clone)]
struct ChatEvent<'a> {
    id: &'a str,
    kind: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens: Option<u64>,
    #[serde(rename = "tokensPerS", skip_serializing_if = "Option::is_none")]
    tokens_per_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stopped: Option<bool>,
}

fn event<'a>(id: &'a str, kind: &'a str) -> ChatEvent<'a> {
    ChatEvent { id, kind, text: None, message: None, tokens: None, tokens_per_s: None, stopped: None }
}

pub async fn send(ctx: Shared, id: String, messages: Value) {
    let cancel = Arc::new(AtomicBool::new(false));
    ctx.chats.lock().unwrap().insert(id.clone(), cancel.clone());
    let r = run(&ctx, &id, messages, &cancel).await;
    ctx.chats.lock().unwrap().remove(&id);
    if let Err(msg) = r {
        let _ = ctx.app.emit("chat", ChatEvent { message: Some(msg), ..event(&id, "error") });
    }
}

pub fn stop(ctx: &Shared, id: &str) {
    if let Some(c) = ctx.chats.lock().unwrap().get(id) {
        c.store(true, Ordering::Relaxed);
    }
}

async fn run(ctx: &Shared, id: &str, messages: Value, cancel: &AtomicBool) -> Result<(), String> {
    let (status, port) = {
        let m = ctx.model.lock().unwrap();
        (m.state.status.clone(), m.state.port)
    };
    if status != "ready" {
        return Err("The model isn't loaded.".into());
    }
    let s = ctx.settings.lock().unwrap().clone();
    let mut body = json!({
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": s.temperature,
        "top_p": s.top_p,
        "top_k": s.top_k,
    });
    if s.thinking == "off" {
        body["chat_template_kwargs"] = json!({ "enable_thinking": false });
    } else {
        body["reasoning_effort"] = json!(s.thinking);
    }
    let resp = crate::model::authed(ctx, ctx.http.post(format!("http://127.0.0.1:{port}/v1/chat/completions")))
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("The model didn't answer: {e}"))?;
    if !resp.status().is_success() {
        let text = resp.text().await.unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
            .unwrap_or(text);
        return Err(msg);
    }

    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let (mut tokens, mut tps) = (0u64, None::<f64>);
    let mut first: Option<Instant> = None;
    let mut stopped = false;
    'read: while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            stopped = true;
            break;
        }
        buf.extend_from_slice(&chunk.map_err(|e| format!("The connection to the model broke: {e}"))?);
        while let Some(nl) = buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:") else { continue };
            let data = data.trim();
            if data == "[DONE]" {
                break 'read;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(msg) = v["error"]["message"].as_str() {
                return Err(msg.to_string());
            }
            let delta = &v["choices"][0]["delta"];
            for (key, kind) in [("reasoning_content", "thinking"), ("content", "text")] {
                if let Some(t) = delta[key].as_str() {
                    if !t.is_empty() {
                        first.get_or_insert_with(Instant::now);
                        let _ = ctx.app.emit("chat", ChatEvent { text: Some(t), ..event(id, kind) });
                    }
                }
            }
            if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
                tokens = n;
            }
            if let Some(t) = v["timings"]["predicted_per_second"].as_f64() {
                tps = Some(t);
            }
        }
    }
    drop(stream); // a stopped answer: closing the connection is what tells the server
    if tps.is_none() {
        if let Some(f) = first {
            let dt = f.elapsed().as_secs_f64();
            if tokens > 1 && dt > 0.2 {
                tps = Some(tokens as f64 / dt);
            }
        }
    }
    if let Some(t) = tps {
        *ctx.last_tps.lock().unwrap() = Some(t);
    }
    let _ = ctx.app.emit(
        "chat",
        ChatEvent { tokens: Some(tokens), tokens_per_s: tps, stopped: Some(stopped), ..event(id, "done") },
    );
    Ok(())
}
