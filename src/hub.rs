use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use ureq::tls::{TlsConfig, TlsProvider};

pub fn home() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("SILEX_HOME") {
        return Ok(path.into());
    }
    Ok(dirs::cache_dir()
        .context("set SILEX_HOME to a writable folder")?
        .join("silex"))
}
struct Preset {
    repo: &'static str,
    rev: &'static str,
    hashes: [&'static str; 3],
}
fn preset(id: &str) -> Option<Preset> {
    match id {
        "smol" => Some(Preset {
            repo: "HuggingFaceTB/SmolLM2-135M-Instruct",
            rev: "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            hashes: [
                "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
                "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
                "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
            ],
        }),
        "qwen" => Some(Preset {
            repo: "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            rev: "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
            hashes: [
                "b045e57ea90b8f1b35f89f954b176a5c1faa02bd0af2c89bcec191239d66cef4",
                "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf",
                "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153",
            ],
        }),
        "qwen3" => Some(Preset {
            repo: "mlx-community/Qwen3-4B-Instruct-2507-4bit",
            rev: "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
            hashes: [
                "574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849",
                "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
                "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f",
            ],
        }),
        _ => None,
    }
}
pub fn resolve(id: &str) -> Result<PathBuf> {
    if preset(id).is_some() {
        let path = home()?.join("models").join(id);
        ensure!(
            path.join("model.safetensors").exists(),
            "run silex pull {id} first"
        );
        return Ok(path);
    }
    ensure!(
        Path::new(id).is_dir(),
        "use smol, qwen, qwen3, or a local checkpoint directory"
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
        bail!("available downloads: smol, qwen, qwen3")
    };
    let root = home()?.join("models").join(id);
    std::fs::create_dir_all(&root)?;
    let agent = ureq::config::Config::builder()
        .tls_config(
            TlsConfig::builder()
                .provider(TlsProvider::NativeTls)
                .build(),
        )
        .build()
        .new_agent();
    for (name, expected) in ["config.json", "tokenizer.json", "model.safetensors"]
        .into_iter()
        .zip(p.hashes)
    {
        let path = root.join(name);
        let mut digest = Sha256::new();
        if path.is_file() {
            std::io::copy(&mut File::open(&path)?, &mut digest)?;
            if format!("{:x}", digest.finalize_reset()) == expected {
                continue;
            }
        }
        let url = format!("https://huggingface.co/{}/resolve/{}/{name}", p.repo, p.rev);
        eprintln!("Downloading {} / {name}", p.repo);
        let mut response = agent.get(&url).call()?;
        let mut reader = response.body_mut().as_reader();
        let mut temp = tempfile::NamedTempFile::new_in(&root)?;
        let mut buf = vec![0; 256 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            digest.update(&buf[..n]);
            temp.write_all(&buf[..n])?;
        }
        ensure!(
            format!("{:x}", digest.finalize()) == expected,
            "SHA-256 mismatch for {name}"
        );
        temp.persist(path)?;
    }
    eprintln!("Verified {} at {}", p.repo, root.display());
    Ok(())
}
