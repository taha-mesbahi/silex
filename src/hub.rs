use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{IsTerminal, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use ureq::tls::{TlsConfig, TlsProvider};

const CONNECT: Duration = Duration::from_secs(20);
const STALL: Duration = Duration::from_secs(60);
const PAUSE: Duration = Duration::from_secs(1);
const ATTEMPTS: u32 = 5;
const RESERVE: u64 = 1 << 30;

pub fn home() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("SILEX_HOME") {
        return Ok(path.into());
    }
    Ok(dirs::cache_dir()
        .context("set SILEX_HOME to a writable folder")?
        .join("silex"))
}
#[derive(serde::Deserialize)]
pub struct Preset {
    repo: String,
    rev: String,
    files: std::collections::BTreeMap<String, String>,
    pub shard_bytes: usize,
    pub kv_stride: usize,
    pub max_context: usize,
}
pub fn catalog() -> &'static std::collections::BTreeMap<String, Preset> {
    static ALL: std::sync::OnceLock<std::collections::BTreeMap<String, Preset>> =
        std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        serde_json::from_str(include_str!("presets.json")).expect("built-in preset manifest")
    })
}
fn preset(id: &str) -> Option<&'static Preset> {
    catalog().get(id)
}
pub fn resolve(id: &str) -> Result<PathBuf> {
    if let Some(spec) = preset(id) {
        let path = home()?.join("models").join(id);
        ensure!(
            spec.files.keys().all(|f| path.join(f).is_file()),
            "run silex pull {id} first"
        );
        return Ok(path);
    }
    ensure!(
        Path::new(id).is_dir(),
        "use a preset listed by silex fit or a local checkpoint directory"
    );
    Ok(id.into())
}
pub fn label(id: &str) -> String {
    preset(id)
        .map(|p| p.repo.split('/').next_back().unwrap().to_string())
        .unwrap_or_else(|| {
            Path::new(id)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        })
}
pub fn pull(id: &str) -> Result<()> {
    let Some(p) = preset(id) else {
        bail!("run silex fit to list available downloads")
    };
    let root = home()?.join("models").join(id);
    std::fs::create_dir_all(&root)?;
    let agent = agent(true);
    for (name, expected) in &p.files {
        let url = format!("https://huggingface.co/{}/resolve/{}/{name}", p.repo, p.rev);
        fetch(&agent, &url, &root, name, expected).with_context(|| format!("download {name}"))?;
    }
    eprintln!("Verified {} at {}", p.repo, root.display());
    Ok(())
}
fn agent(https_only: bool) -> ureq::Agent {
    ureq::config::Config::builder()
        .https_only(https_only)
        .timeout_resolve(Some(CONNECT))
        .timeout_connect(Some(CONNECT))
        .timeout_recv_response(Some(STALL))
        .timeout_per_read(Some(STALL))
        .tls_config(
            TlsConfig::builder()
                .provider(TlsProvider::NativeTls)
                .build(),
        )
        .build()
        .new_agent()
}
fn hash(file: &mut File) -> Result<Sha256> {
    let mut digest = Sha256::new();
    std::io::copy(file, &mut digest)?;
    Ok(digest)
}
/// Download one file. An interrupted transfer continues where it stopped, and
/// the final name appears only after the SHA-256 check.
fn fetch(agent: &ureq::Agent, url: &str, root: &Path, name: &str, expected: &str) -> Result<()> {
    let path = root.join(name);
    if path.is_file() && format!("{:x}", hash(&mut File::open(&path)?)?.finalize()) == expected {
        return Ok(());
    }
    let partial = root.join(format!(".{name}.part"));
    let mut file = File::options()
        .create(true)
        .read(true)
        .append(true)
        .open(&partial)?;
    ensure!(
        file.try_lock().is_ok(),
        "another silex process is downloading this file"
    );
    let mut digest = hash(&mut file)?;
    let mut failures = 0;
    loop {
        let before = file.metadata()?.len();
        match transfer(agent, url, name, &mut file, &mut digest) {
            Ok(()) => break,
            Err(e) => {
                // Only attempts without progress count.
                failures = if file.metadata()?.len() > before {
                    0
                } else {
                    failures + 1
                };
                if failures == ATTEMPTS || e.is::<Fatal>() {
                    return Err(e.context("run the same command again to resume"));
                }
                eprintln!("\nConnection lost ({e}). Resuming {name}");
                std::thread::sleep(PAUSE * failures);
            }
        }
    }
    file.sync_all()?;
    if format!("{:x}", digest.finalize()) != expected {
        std::fs::remove_file(&partial)?;
        bail!("SHA-256 mismatch, the partial file was removed");
    }
    std::fs::rename(partial, path)?;
    Ok(())
}
/// Retrying cannot help.
#[derive(Debug)]
struct Fatal(String);
impl std::fmt::Display for Fatal {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Fatal {}

fn transfer(
    agent: &ureq::Agent,
    url: &str,
    name: &str,
    file: &mut File,
    digest: &mut Sha256,
) -> Result<()> {
    let mut done = file.metadata()?.len();
    let mut request = agent.get(url);
    if done > 0 {
        request = request.header("range", format!("bytes={done}-"));
    }
    let mut response = match request.call() {
        // The partial file already holds every byte.
        Err(ureq::Error::StatusCode(416)) => return Ok(()),
        Err(ureq::Error::StatusCode(code)) if (400..500).contains(&code) && code != 429 => {
            return Err(Fatal(format!("the server replied {code}")).into());
        }
        other => other?,
    };
    let resumed = response.status() == 206
        && response
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with(&format!("bytes {done}-")));
    if !resumed {
        // The server sent the whole file again.
        file.set_len(0)?;
        *digest = Sha256::new();
        done = 0;
    }
    let left = response.body().content_length();
    if let (Some(left), Some(free)) = (left, free_bytes(file)) {
        // Leave room for the system and the prefix cache.
        let need = left + RESERVE;
        if need > free {
            let gib = |n: u64| n as f64 / 1073741824.;
            return Err(Fatal(format!(
                "{:.1} GiB needed, {:.1} GiB free",
                gib(need),
                gib(free)
            ))
            .into());
        }
    }
    let mut progress = Progress::new(name, done, left.map(|n| n + done));
    let mut reader = response.body_mut().as_reader();
    let mut buf = vec![0; 256 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        digest.update(&buf[..n]);
        progress.add(n as u64);
    }
    progress.end();
    ensure!(
        progress.total.is_none_or(|total| progress.done == total),
        "the server closed the connection early"
    );
    Ok(())
}
#[cfg(unix)]
fn free_bytes(file: &File) -> Option<u64> {
    use std::os::fd::AsRawFd;
    let mut info = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // The descriptor is open, and `info` is read only after a successful call.
    let info = unsafe {
        if libc::fstatvfs(file.as_raw_fd(), info.as_mut_ptr()) != 0 {
            return None;
        }
        info.assume_init()
    };
    #[allow(clippy::useless_conversion, clippy::unnecessary_cast)]
    Some(u64::from(info.f_bavail) * info.f_frsize as u64)
}
#[cfg(not(unix))]
fn free_bytes(_: &File) -> Option<u64> {
    None
}
/// One line that rewrites itself in a terminal, or a single line in a log.
struct Progress<'a> {
    name: &'a str,
    done: u64,
    from: u64,
    total: Option<u64>,
    start: Instant,
    shown: Instant,
    live: bool,
}
impl<'a> Progress<'a> {
    fn new(name: &'a str, done: u64, total: Option<u64>) -> Self {
        let live = std::io::stderr().is_terminal();
        if !live {
            eprintln!("Downloading {name}");
        }
        let start = Instant::now();
        Self {
            name,
            done,
            from: done,
            total,
            start,
            shown: start,
            live,
        }
    }
    fn add(&mut self, bytes: u64) {
        self.done += bytes;
        if self.live && self.shown.elapsed() > Duration::from_millis(250) {
            self.shown = Instant::now();
            self.draw();
        }
    }
    fn draw(&self) {
        let mib = |n: u64| n as f64 / 1048576.;
        let rate = mib(self.done - self.from) / self.start.elapsed().as_secs_f64().max(1e-3);
        let share = self
            .total
            .filter(|&t| t > 0)
            .map_or(String::new(), |t| format!("{:3}% ", self.done * 100 / t));
        // Clear to the end of the line in case the new text is shorter.
        eprint!(
            "\r{} {share}{:.0} MiB · {rate:.0} MiB/s\x1b[K",
            self.name,
            mib(self.done)
        );
    }
    fn end(&self) {
        if self.live {
            self.draw();
            eprintln!();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader},
        net::TcpListener,
        sync::mpsc,
    };

    /// Loopback server. `cut` closes the first reply after that many bytes.
    fn serve(data: Vec<u8>, cut: Option<usize>, ranges: bool) -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for (i, stream) in listener.incoming().enumerate() {
                let mut stream = stream.unwrap();
                let mut range = String::new();
                for line in BufReader::new(stream.try_clone().unwrap()).lines() {
                    let line = line.unwrap().to_ascii_lowercase();
                    if line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.strip_prefix("range: bytes=") {
                        range = value.to_string();
                    }
                }
                let from = range
                    .trim_end_matches('-')
                    .parse::<usize>()
                    .ok()
                    .filter(|_| ranges)
                    .unwrap_or(0);
                let body = &data[from..];
                let status = if from > 0 {
                    format!(
                        "206 Partial Content\r\ncontent-range: bytes {from}-{}/{}",
                        data.len() - 1,
                        data.len()
                    )
                } else {
                    "200 OK".into()
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let end = cut.filter(|_| i == 0).unwrap_or(body.len());
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body[..end]);
                if tx.send(range).is_err() {
                    break;
                }
            }
        });
        (url, rx)
    }
    fn sample() -> (Vec<u8>, String) {
        let data: Vec<u8> = (0..600_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let sum = format!("{:x}", Sha256::digest(&data));
        (data, sum)
    }

    #[test]
    fn resume_after_a_lost_connection() -> Result<()> {
        let (data, sum) = sample();
        for ranges in [true, false] {
            let dir = tempfile::tempdir()?;
            let (url, seen) = serve(data.clone(), Some(300_000), ranges);
            fetch(&agent(false), &url, dir.path(), "file", &sum)?;
            assert_eq!(std::fs::read(dir.path().join("file"))?, data);
            assert_eq!(seen.recv()?, "");
            assert_eq!(seen.recv()?, "300000-");
            assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
            // A verified file needs no request.
            fetch(&agent(false), &url, dir.path(), "file", &sum)?;
            assert!(seen.try_recv().is_err());
        }
        Ok(())
    }
    #[test]
    fn reject_wrong_content_and_plain_http() -> Result<()> {
        let (data, sum) = sample();
        let dir = tempfile::tempdir()?;
        let (url, _seen) = serve(data, None, true);
        let bad = fetch(&agent(false), &url, dir.path(), "file", &"0".repeat(64));
        assert!(bad.unwrap_err().to_string().contains("SHA-256"));
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 0);
        let plain = transfer(
            &agent(true),
            &url,
            "file",
            &mut tempfile::tempfile()?,
            &mut Sha256::new(),
        );
        assert!(plain.is_err(), "plain HTTP must be refused for {sum}");
        Ok(())
    }
}
