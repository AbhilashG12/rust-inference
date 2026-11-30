use crate::embedder::EmbedderEngine;
use crate::rag::{DocumentStore, VectorStore};
use crate::session::AgentSession;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tensor::sampler::GenerationConfig;

#[derive(Debug, Deserialize)]
#[serde(tag = "tool", rename_all = "snake_case")]
pub enum AgentToolCall {
    ReadFile {
        path: String,
        #[serde(default = "default_start_line")]
        start_line: usize,
        #[serde(default = "default_end_line")]
        end_line: Option<usize>,
    },
    EditFile {
        path: String,
        old_str: String,
        new_str: String,
    },
    RunCommand {
        cmd: String,
        #[serde(default = "default_timeout_secs")]
        timeout_secs: u64,
    },
    SearchCodebase {
        query: String,
        #[serde(default = "default_top_k")]
        top_k: usize,
    },
    FinalAnswer {
        message: String,
    },
}

fn default_start_line() -> usize {
    1
}
fn default_end_line() -> Option<usize> {
    Some(195)
}
fn default_timeout_secs() -> u64 {
    30
}
fn default_top_k() -> usize {
    4
}

pub const AGENT_SYSTEM_PROMPT: &str = r#"<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a Rust coding agent on Windows PowerShell. Output ONLY ONE JSON object with "tool" set to one of:
{"tool":"read_file","path":"crates/model/src/session.rs","start_line":1,"end_line":195}
{"tool":"edit_file","path":"crates/model/src/session.rs","old_str":"...","new_str":"..."}
{"tool":"run_command","cmd":"Get-ChildItem crates","timeout_secs":30}
{"tool":"search_codebase","query":"run_prefill_delta","top_k":4}
{"tool":"final_answer","message":"..."}

Workspace layout: crates/tensor/src/, crates/model/src/, crates/cli/src/.
Inspect files with read_file first, then return final_answer grounded strictly in the code read.<|eot_id|>
"#;

fn clean_raw_output(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    for prefix in [
        "Here is the JSON output:",
        "Here is the JSON:",
        "Here is the tool call:",
        "```json",
        "```",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim().to_string();
        }
    }
    if let Some(rest) = s.strip_suffix("```") {
        s = rest.trim().to_string();
    }
    s
}

fn extract_balanced_json(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for (offset, ch) in s[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(&s[start..start + offset + ch.len_utf8()]);
            }
        }
    }
    None
}

fn normalize_value_to_tool(val: &Value, read_done: bool) -> Option<AgentToolCall> {
    if let Ok(call) = serde_json::from_value::<AgentToolCall>(val.clone()) {
        return Some(call);
    }

    let obj = val.as_object()?;
    let inner = obj
        .get("result")
        .and_then(|v| v.as_object())
        .or_else(|| obj.get("arguments").and_then(|v| v.as_object()))
        .unwrap_or(obj);

    let tool_name = obj
        .get("tool")
        .or_else(|| obj.get("name"))
        .or_else(|| obj.get("action"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    if matches!(tool_name, "final_answer" | "answer" | "respond" | "done") {
        if let Some(msg) = inner
            .get("message")
            .or_else(|| inner.get("answer"))
            .or_else(|| inner.get("text"))
            .or_else(|| inner.get("output"))
            .and_then(|v| v.as_str())
        {
            return Some(AgentToolCall::FinalAnswer {
                message: msg.to_string(),
            });
        }
    }

    if read_done {
        for key in ["message", "output", "summary", "explanation", "answer", "text"] {
            if let Some(s) = obj
                .get(key)
                .or_else(|| inner.get(key))
                .and_then(|v| v.as_str())
            {
                let trimmed = s.trim();
                if trimmed.len() >= 20 {
                    return Some(AgentToolCall::FinalAnswer {
                        message: trimmed.to_string(),
                    });
                }
            }
        }
    }

    if let Some(cmd_raw) = inner
        .get("cmd")
        .or_else(|| inner.get("command"))
        .and_then(|v| v.as_str())
    {
        let cmd_trimmed = cmd_raw.trim();
        if let Some(rest) = cmd_trimmed.strip_prefix("cat ") {
            let path = rest.trim().trim_matches('"').trim_matches('\'').to_string();
            if !path.is_empty() {
                return Some(AgentToolCall::ReadFile {
                    path,
                    start_line: 1,
                    end_line: Some(195),
                });
            }
        }
        return Some(AgentToolCall::RunCommand {
            cmd: cmd_trimmed.to_string(),
            timeout_secs: inner
                .get("timeout_secs")
                .and_then(|v| v.as_u64())
                .unwrap_or(30),
        });
    }

    if let Some(path) = inner
        .get("path")
        .or_else(|| inner.get("file"))
        .or_else(|| inner.get("filepath"))
        .and_then(|v| v.as_str())
    {
        return Some(AgentToolCall::ReadFile {
            path: path.to_string(),
            start_line: inner
                .get("start_line")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as usize,
            end_line: inner
                .get("end_line")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize),
        });
    }

    if let Some(query) = inner
        .get("query")
        .or_else(|| inner.get("q"))
        .and_then(|v| v.as_str())
    {
        return Some(AgentToolCall::SearchCodebase {
            query: query.to_string(),
            top_k: inner
                .get("top_k")
                .and_then(|v| v.as_u64())
                .unwrap_or(4) as usize,
        });
    }

    None
}

fn parse_tool_call(raw: &str, read_done: bool) -> Result<AgentToolCall, String> {
    let cleaned = clean_raw_output(raw);
    if let Ok(call) = serde_json::from_str::<AgentToolCall>(&cleaned) {
        return Ok(call);
    }

    if let Some(json_str) = extract_balanced_json(&cleaned) {
        if let Ok(val) = serde_json::from_str::<Value>(json_str) {
            if let Some(call) = normalize_value_to_tool(&val, read_done) {
                return Ok(call);
            }
        }
    }

    Err(format!(
        "unmapped tool output: {}",
        cleaned.chars().take(120).collect::<String>()
    ))
}

fn extract_task_file_path(user_task: &str) -> Option<String> {
    for token in user_task.split_whitespace() {
        let cleaned = token.trim_matches(|c: char| {
            matches!(c, '"' | '\'' | ',' | '.' | '(' | ')' | '`')
        });
        if (cleaned.starts_with("crates/") || cleaned.ends_with(".rs"))
            && Path::new(cleaned).exists()
        {
            return Some(cleaned.to_string());
        }
    }
    None
}

fn is_json_like(s: &str) -> bool {
    let t = s.trim();
    t.starts_with('{') || t.starts_with('[') || t.contains("\"tool\"") || t.contains("\"result\"")
}

pub fn execute_tool(
    call: &AgentToolCall,
    doc_store: &DocumentStore,
    vec_store: &VectorStore,
    embed_engine: &EmbedderEngine,
) -> String {
    match call {
        AgentToolCall::ReadFile {
            path,
            start_line,
            end_line,
        } => match fs::read_to_string(path) {
            Ok(content) => {
                let lines: Vec<&str> = content.lines().collect();
                let start = (*start_line).max(1).saturating_sub(1).min(lines.len());
                let end = end_line.unwrap_or(start + 130).min(lines.len()).max(start);
                let capped_end = end.min(start + 130);

                let mut out = String::new();
                for (idx, line) in lines[start..capped_end].iter().enumerate() {
                    let formatted = format!("{}: {}\n", start + idx + 1, line);
                    if out.len() + formatted.len() > 2400 {
                        break;
                    }
                    out.push_str(&formatted);
                }
                if out.is_empty() {
                    "(empty range)".to_string()
                } else {
                    out
                }
            }
            Err(e) => format!("ERROR: {}", e),
        },

        AgentToolCall::EditFile {
            path,
            old_str,
            new_str,
        } => match fs::read_to_string(path) {
            Ok(content) => {
                let matches = content.matches(old_str.as_str()).count();
                if matches == 0 {
                    return format!("ERROR: old_str not found in {}", path);
                }
                if matches > 1 {
                    return format!("ERROR: old_str matched {} times in {}", matches, path);
                }
                let updated = content.replacen(old_str.as_str(), new_str.as_str(), 1);
                match fs::write(path, updated) {
                    Ok(_) => format!("Updated {}", path),
                    Err(e) => format!("ERROR: {}", e),
                }
            }
            Err(e) => format!("ERROR: {}", e),
        },

        AgentToolCall::RunCommand { cmd, timeout_secs } => {
            print!("\n  Run `{}`? [y/N]: ", cmd);
            io::stdout().flush().unwrap();
            let mut answer = String::new();
            if io::stdin().read_line(&mut answer).is_err()
                || !answer.trim().eq_ignore_ascii_case("y")
            {
                return "Skipped by user.".to_string();
            }

            #[cfg(target_os = "windows")]
            let mut child = match Command::new("powershell")
                .args(["-NoProfile", "-Command", cmd])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) => return format!("ERROR: {}", e),
            };

            #[cfg(not(target_os = "windows"))]
            let mut child = match Command::new("sh")
                .args(["-c", cmd])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) => return format!("ERROR: {}", e),
            };

            let deadline = Instant::now() + Duration::from_secs((*timeout_secs).max(1));
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => match child.wait_with_output() {
                        Ok(output) => {
                            let stdout = String::from_utf8_lossy(&output.stdout);
                            let stderr = String::from_utf8_lossy(&output.stderr);
                            return format!(
                                "exit={}\n{}\n{}",
                                output.status.code().unwrap_or(-1),
                                stdout.chars().take(600).collect::<String>(),
                                stderr.chars().take(400).collect::<String>(),
                            );
                        }
                        Err(e) => return format!("ERROR: {}", e),
                    },
                    Ok(None) => {
                        if Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            return format!("Timed out after {}s.", timeout_secs);
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    Err(e) => return format!("ERROR: {}", e),
                }
            }
        }

        AgentToolCall::SearchCodebase { query, top_k } => {
            let hits = vec_store.search(query, doc_store, embed_engine, (*top_k).max(1), 0.15);
            if hits.is_empty() {
                return "No matches.".to_string();
            }
            let mut out = String::new();
            for (rank, &(idx, score)) in hits.iter().enumerate() {
                let ch = &doc_store.chunks[idx];
                let snippet: String = ch.text.trim().chars().take(200).collect();
                out.push_str(&format!(
                    "{}. {} ({:.2}): {}\n",
                    rank + 1,
                    ch.source_file,
                    score,
                    snippet
                ));
                if out.len() > 600 {
                    break;
                }
            }
            out
        }

        AgentToolCall::FinalAnswer { message } => message.clone(),
    }
}

pub fn run_agent_loop(
    session: &mut AgentSession<'_>,
    user_task: &str,
    max_steps: usize,
    doc_store: &DocumentStore,
    vec_store: &VectorStore,
    embed_engine: &EmbedderEngine,
) {
    let mut cfg = GenerationConfig::default();
    cfg.temperature = 0.0;
    cfg.max_tokens = 256;

    session.append_text(&format!(
        "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        user_task
    ));

    println!("\n> {}\n", user_task);

    let mut read_done = false;
    let mut asked_plain_summary = false;
    let target_file = extract_task_file_path(user_task);

    for _step in 1..=max_steps {
        print!("  thinking...");
        io::stdout().flush().unwrap();

        let use_json_constraint = !read_done;
        let (mut raw_json, _stats) = session.generate_turn(&cfg, use_json_constraint, |_| true);
        if raw_json.trim().is_empty() && use_json_constraint {
            let (retry_json, _) = session.generate_turn(&cfg, false, |_| true);
            raw_json = retry_json;
        }
        session.append_text("<|eot_id|>");

        print!("\r\x1b[2K");
        io::stdout().flush().unwrap();

        match parse_tool_call(&raw_json, read_done) {
            Ok(AgentToolCall::FinalAnswer { message }) => {
                println!("{}\n", clean_raw_output(&message));
                return;
            }
            Ok(tool_call @ AgentToolCall::ReadFile { .. }) => {
                if let AgentToolCall::ReadFile {
                    ref path,
                    start_line,
                    end_line,
                } = tool_call
                {
                    let end_str = end_line.map_or("end".to_string(), |e| e.to_string());
                    println!("• Read {} ({}..{})", path, start_line, end_str);
                }
                read_done = true;
                let obs = execute_tool(&tool_call, doc_store, vec_store, embed_engine);
                let compact: String = obs.chars().take(1200).collect();
                session.append_text(&format!(
                    "<|start_header_id|>user<|end_header_id|>\n\n{}\nWrite a concise plain-text explanation of how this file works.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                    compact
                ));
            }
            Ok(tool_call @ AgentToolCall::SearchCodebase { .. }) => {
                if let AgentToolCall::SearchCodebase { ref query, .. } = tool_call {
                    println!("• Search \"{}\"", query);
                }
                let obs = execute_tool(&tool_call, doc_store, vec_store, embed_engine);
                let compact: String = obs.chars().take(600).collect();
                session.append_text(&format!(
                    "<|start_header_id|>user<|end_header_id|>\n\n{}\nCall read_file or give a plain-text answer.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                    compact
                ));
            }
            Ok(tool_call @ AgentToolCall::RunCommand { .. }) => {
                if let AgentToolCall::RunCommand { ref cmd, .. } = tool_call {
                    println!("• Run `{}`", cmd);
                }
                let obs = execute_tool(&tool_call, doc_store, vec_store, embed_engine);
                let compact: String = obs.chars().take(600).collect();
                session.append_text(&format!(
                    "<|start_header_id|>user<|end_header_id|>\n\n{}\nGive a concise plain-text answer.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                    compact
                ));
            }
            Ok(tool_call) => {
                println!("• Edit");
                let obs = execute_tool(&tool_call, doc_store, vec_store, embed_engine);
                session.append_text(&format!(
                    "<|start_header_id|>user<|end_header_id|>\n\n{}\nGive a concise plain-text answer.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                    obs
                ));
            }
            Err(_) => {
                let cleaned = clean_raw_output(&raw_json);
                if !read_done {
                    if let Some(ref path) = target_file {
                        let fallback_call = AgentToolCall::ReadFile {
                            path: path.clone(),
                            start_line: 70,
                            end_line: Some(195),
                        };
                        println!("• Read {} (70..195)", path);
                        read_done = true;
                        let obs = execute_tool(&fallback_call, doc_store, vec_store, embed_engine);
                        let compact: String = obs.chars().take(1200).collect();
                        session.append_text(&format!(
                            "<|start_header_id|>user<|end_header_id|>\n\n{}\nWrite a concise plain-text explanation of how this file works.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                            compact
                        ));
                        continue;
                    }
                } else if !cleaned.is_empty() && !is_json_like(&cleaned) {
                    println!("{}\n", cleaned);
                    return;
                } else if !asked_plain_summary {
                    asked_plain_summary = true;
                    session.append_text(
                        "<|start_header_id|>user<|end_header_id|>\n\nDo not output JSON. Explain in plain English how the code above works.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                    );
                    continue;
                } else if !cleaned.is_empty() {
                    println!("{}\n", cleaned);
                    return;
                }

                session.append_text(
                    "<|start_header_id|>user<|end_header_id|>\n\nReply with a plain-text summary.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                );
            }
        }
    }
}
