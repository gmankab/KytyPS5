//! Local client/server transport: JSON lines over a Unix socket or loopback TCP.

use crate::server::Server;
use crate::{Error, Result};
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;

/// Where the server listens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// Unix domain socket (Unix only).
    Unix(PathBuf),
    /// TCP, normally `127.0.0.1:<port>` (portable fallback).
    Tcp(String),
}

/// Default TCP port of the fallback transport.
pub const DEFAULT_TCP: &str = "127.0.0.1:47811";

impl Endpoint {
    /// `unix:<path>`, `tcp:<addr>`, or a bare path (Unix socket).
    pub fn parse(s: &str) -> Self {
        if let Some(p) = s.strip_prefix("unix:") {
            Self::Unix(p.into())
        } else if let Some(a) = s.strip_prefix("tcp:") {
            Self::Tcp(a.into())
        } else {
            Self::Unix(s.into())
        }
    }

    /// `$PSVI_REPLAYD_SOCKET`, else `$XDG_RUNTIME_DIR/psvi-replayd.sock`, else a socket in the
    /// temp dir; on non-Unix systems TCP loopback.
    pub fn default_endpoint() -> Self {
        if let Ok(s) = std::env::var("PSVI_REPLAYD_SOCKET") {
            return Self::parse(&s);
        }
        if cfg!(unix) {
            let dir = std::env::var_os("XDG_RUNTIME_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            Self::Unix(dir.join("psvi-replayd.sock"))
        } else {
            Self::Tcp(DEFAULT_TCP.into())
        }
    }
}

impl std::fmt::Display for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unix(p) => write!(f, "unix:{}", p.display()),
            Self::Tcp(a) => write!(f, "tcp:{a}"),
        }
    }
}

trait Stream: std::io::Read + Write {}
impl<T: std::io::Read + Write> Stream for T {}

/// Serves one connection: requests until EOF. Returns true on a shutdown request.
fn serve_conn(s: Box<dyn Stream>, server: &mut Server, log: &mut dyn FnMut(&str)) -> bool {
    let mut r = BufReader::new(s);
    let mut line = String::new();
    loop {
        line.clear();
        match r.read_line(&mut line) {
            Ok(0) | Err(_) => return false,
            Ok(_) => {}
        }
        let (resp, shutdown) = server.handle_line(line.trim());
        if let Some(e) = resp.get("error") {
            log(&format!("request failed: {e}"));
        }
        let mut out = serde_json::to_vec(&resp).unwrap_or_default();
        out.push(b'\n');
        if r.get_mut()
            .write_all(&out)
            .and_then(|_| r.get_mut().flush())
            .is_err()
        {
            return false;
        }
        if shutdown {
            return true;
        }
    }
}

/// Listens on `ep` and serves connections one at a time until a shutdown request.
pub fn serve(ep: &Endpoint, server: &mut Server, mut log: impl FnMut(&str)) -> Result<()> {
    match ep {
        #[cfg(unix)]
        Endpoint::Unix(path) => {
            use std::os::unix::net::UnixListener;
            // A stale socket from a dead server blocks bind; a live one answers connect.
            if path.exists() {
                if std::os::unix::net::UnixStream::connect(path).is_ok() {
                    return Err(Error::Transport(format!(
                        "a server is already listening on {}",
                        path.display()
                    )));
                }
                let _ = std::fs::remove_file(path);
            }
            let l = UnixListener::bind(path).map_err(|e| Error::Io(path.clone(), e))?;
            log(&format!("listening on {ep}"));
            for s in l.incoming() {
                let Ok(s) = s else { continue };
                if serve_conn(Box::new(s), server, &mut log) {
                    break;
                }
            }
            let _ = std::fs::remove_file(path);
            Ok(())
        }
        #[cfg(not(unix))]
        Endpoint::Unix(_) => Err(Error::Transport(
            "Unix sockets need a Unix system; use tcp:127.0.0.1:<port>".into(),
        )),
        Endpoint::Tcp(addr) => {
            let l = std::net::TcpListener::bind(addr)
                .map_err(|e| Error::Transport(format!("bind {addr}: {e}")))?;
            log(&format!("listening on {ep}"));
            for s in l.incoming() {
                let Ok(s) = s else { continue };
                let local = s.peer_addr().map(|a| a.ip().is_loopback()).unwrap_or(false);
                if !local {
                    continue;
                }
                if serve_conn(Box::new(s), server, &mut log) {
                    break;
                }
            }
            Ok(())
        }
    }
}

/// Sends one request and waits for its response.
pub fn request(ep: &Endpoint, req: &Value) -> Result<Value> {
    let s: Box<dyn Stream> = match ep {
        #[cfg(unix)]
        Endpoint::Unix(p) => Box::new(std::os::unix::net::UnixStream::connect(p).map_err(|e| {
            Error::Transport(format!(
                "connect {} ({e}); is psvi-replayd running?",
                p.display()
            ))
        })?),
        #[cfg(not(unix))]
        Endpoint::Unix(_) => {
            return Err(Error::Transport("Unix sockets need a Unix system".into()));
        }
        Endpoint::Tcp(a) => Box::new({
            let t = std::net::TcpStream::connect(a)
                .map_err(|e| Error::Transport(format!("connect {a}: {e}")))?;
            // Connecting to a loopback port nobody listens on can connect the socket to
            // itself (TCP simultaneous open when the ephemeral source port equals the
            // target), which would also keep the server from binding: refuse it.
            if t.local_addr().ok() == t.peer_addr().ok() {
                return Err(Error::Transport(format!(
                    "connect {a}: connected to itself (no server listening)"
                )));
            }
            t
        }),
    };
    let mut r = BufReader::new(s);
    let mut line = serde_json::to_vec(req).map_err(|e| Error::Transport(e.to_string()))?;
    line.push(b'\n');
    r.get_mut()
        .write_all(&line)
        .map_err(|e| Error::Transport(e.to_string()))?;
    r.get_mut()
        .flush()
        .map_err(|e| Error::Transport(e.to_string()))?;
    let mut resp = String::new();
    r.read_line(&mut resp)
        .map_err(|e| Error::Transport(e.to_string()))?;
    serde_json::from_str(&resp).map_err(|e| Error::Transport(format!("bad response: {e}")))
}
