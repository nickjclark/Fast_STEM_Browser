//! The messages (docs/n2v_plan.md, "Messages"): one line of JSON each over standard input and output; a
//! message with "bytes": n is followed straight after its line by n bytes (little-endian float32 for pixels).

use std::io::{BufRead, BufReader, Read, Write};
use std::sync::mpsc::{Receiver, channel};

use serde_json::Value;

pub struct Cmd {
    pub v: Value,
    pub data: Vec<u8>,
}

impl Cmd {
    pub fn name(&self) -> &str {
        self.v.get("cmd").and_then(|c| c.as_str()).unwrap_or("")
    }
}

pub enum Input {
    Cmd(Cmd),
    /// A line that isn't a command, with the reason.
    Bad(String),
    /// Standard input closed: the viewer has gone.
    End,
}

/// Bytes following a command's line: "bytes" where given, else the pixels of the frames (train) or of the image
/// (denoise).
fn data_len(v: &Value) -> Result<usize, String> {
    if let Some(n) = v.get("bytes") {
        return n.as_u64().map(|n| n as usize).ok_or_else(|| "bytes must be a whole number".into());
    }
    let px = |f: &Value| -> Option<usize> { Some(f.get("h")?.as_u64()? as usize * f.get("w")?.as_u64()? as usize) };
    match v.get("cmd").and_then(|c| c.as_str()) {
        Some("train") => {
            let frames = v.get("frames").and_then(|f| f.as_array()).ok_or("train: no frames")?;
            frames.iter().map(|f| px(f).map(|n| n * 4).ok_or_else(|| "train: each frame needs h and w".to_string())).sum()
        }
        Some("denoise") => px(v).map(|n| n * 4).ok_or_else(|| "denoise: needs h and w".into()),
        _ => Ok(0),
    }
}

/// Reads standard input on its own thread, so that stop and region are seen while training runs.
pub fn spawn_reader() -> Receiver<Input> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut r = BufReader::with_capacity(1 << 20, std::io::stdin().lock());
        let mut line = String::new();
        loop {
            line.clear();
            match r.read_line(&mut line) {
                Ok(0) | Err(_) => { let _ = tx.send(Input::End); return; }
                Ok(_) => {}
            }
            if line.trim().is_empty() { continue; }
            let v: Value = match serde_json::from_str(line.trim()) {
                Ok(v) => v,
                Err(e) => { let _ = tx.send(Input::Bad(format!("not a command ({e}): {}", line.trim()))); continue; }
            };
            let n = match data_len(&v) {
                Ok(n) => n,
                Err(e) => { let _ = tx.send(Input::Bad(e)); continue; }
            };
            let mut data = vec![0u8; n];
            if r.read_exact(&mut data).is_err() { let _ = tx.send(Input::End); return; }
            if tx.send(Input::Cmd(Cmd { v, data })).is_err() { return; }
        }
    });
    rx
}

pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Standard output. Each message is flushed at once. If the viewer has gone the program ends.
pub struct Out {
    w: std::io::BufWriter<std::io::Stdout>,
}

impl Out {
    pub fn new() -> Self {
        Self { w: std::io::BufWriter::with_capacity(1 << 20, std::io::stdout()) }
    }

    fn finish(&mut self, r: std::io::Result<()>) {
        if r.and_then(|_| self.w.flush()).is_err() {
            eprintln!("standard output closed: ending");
            std::process::exit(0);
        }
    }

    pub fn send(&mut self, v: Value) {
        let r = writeln!(self.w, "{v}");
        self.finish(r);
    }

    /// A message followed by bytes; "bytes" is added to it.
    pub fn send_bytes(&mut self, mut v: Value, data: &[u8]) {
        v["bytes"] = data.len().into();
        let r = writeln!(self.w, "{v}").and_then(|_| self.w.write_all(data));
        self.finish(r);
    }

    pub fn send_f32(&mut self, v: Value, data: &[f32]) {
        let mut b = Vec::with_capacity(data.len() * 4);
        for x in data { b.extend_from_slice(&x.to_le_bytes()); }
        self.send_bytes(v, &b);
    }

    pub fn error(&mut self, text: impl Into<String>) {
        let t = text.into();
        eprintln!("error: {t}");
        self.send(serde_json::json!({"msg": "error", "text": t}));
    }

    /// An error answering a request that carried a number ("id"), with that number.
    pub fn error_for(&mut self, id: Option<&Value>, text: impl Into<String>) {
        let Some(id) = id else { return self.error(text) };
        let t = text.into();
        eprintln!("error: {t}");
        self.send(serde_json::json!({"msg": "error", "text": t, "id": id}));
    }

    pub fn note(&mut self, text: impl Into<String>) {
        let t = text.into();
        eprintln!("note: {t}");
        self.send(serde_json::json!({"msg": "note", "text": t}));
    }
}
