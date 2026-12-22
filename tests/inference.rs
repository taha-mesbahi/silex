//! Offline end-to-end fixtures with dense, sparse and sharded Qwen3 weights.
mod common;
use common::{checkpoint, fixture};
use serde_json::{Value, json};
use std::{path::Path, process::Command};

fn run(folder: &Path, flags: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_silex"))
        .env("SILEX_HOME", folder.join("cache"))
        .arg("--model")
        .arg(folder)
        .args([
            "--backend",
            "cpu",
            "run",
            "--max-tokens",
            "11",
            "--json",
            "--raw",
        ])
        .args(flags)
        .arg("hello ".repeat(35))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn rejection_overwrites_uncommitted_kv() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path();
    checkpoint(path, false, 1);
    let plain = run(path, &["--speculate", "0"]);
    let draft = path.join("draft");
    checkpoint(&draft, false, 2);
    let rejected = run(path, &["--draft", draft.to_str().unwrap()]);
    assert_eq!(rejected["ids"], plain["ids"]);
    assert_eq!(rejected["metrics"]["accepted"], 0);
    assert!(rejected["metrics"]["proposed"].as_u64().unwrap() > 0);
    assert_eq!(rejected["metrics"]["cache"]["disk"], 34);
    let accepted = run(path, &["--draft", path.to_str().unwrap()]);
    assert_eq!(plain["ids"], accepted["ids"]);
    assert!(accepted["metrics"]["accepted"].as_u64().unwrap() > 0);
    assert!(accepted["metrics"]["decode_passes"].as_u64().unwrap() < 10);
}

#[test]
fn routed_experts_and_lookup_are_deterministic() {
    let tmp = tempfile::tempdir().unwrap();
    checkpoint(tmp.path(), true, 1);
    let plain = run(tmp.path(), &["--speculate", "0"]);
    let speculative = run(tmp.path(), &["--speculate", "4"]);
    assert_eq!(speculative["ids"], json!([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]));
    assert_eq!(plain["ids"], speculative["ids"]);
    assert!(speculative["metrics"]["accepted"].as_u64().unwrap() > 0);
}

#[test]
fn memory_plan_rejects_impossible_budget_and_caps_prefix_ram() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    checkpoint(dir, false, 1);
    let command = |budget: &str, action: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_silex"))
            .env("SILEX_HOME", dir.join("cache"))
            .arg("--model")
            .arg(dir)
            .args(["--backend", "cpu", "--memory-mib", budget])
            .args(action)
            .output()
            .unwrap()
    };
    let plan = command("1", &["fit", "--json"]);
    assert!(plan.status.success());
    let json: Value = serde_json::from_slice(&plan.stdout).unwrap();
    assert_eq!(json["models"][0]["memory"]["mode"], "blocked");
    let run = command("1", &["run", "--raw", "hello"]);
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("model does not fit"));
    assert!(!dir.join("cache").exists());
    let plan = command("160", &["fit", "--json"]);
    let json: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let mem = &json["models"][0]["memory"];
    assert_eq!(mem["mode"], "resident");
    assert_eq!(mem["estimated_bytes"], 160 * 1024 * 1024);
    assert!(mem["prefix_ram_bytes"].as_u64().unwrap() < 64 * 1024 * 1024);
}

#[test]
fn exact_replay_requires_an_enabled_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    checkpoint(dir, false, 1);
    let mut ids = None;
    for (reuse, ram, hit) in [(true, "1", true), (false, "1", false), (true, "0", false)] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_silex"));
        cmd.env("SILEX_HOME", dir.join("cache"))
            .arg("--model")
            .arg(dir)
            .args([
                "--backend",
                "cpu",
                "bench",
                "hello hello",
                "--raw",
                "--max-tokens",
                "8",
                "--speculate",
                "0",
                "--ram-mib",
                ram,
                "--disk-mib",
                "0",
                "--runs",
                "2",
            ]);
        if reuse {
            cmd.arg("--reuse");
        }
        let result = cmd.output().unwrap();
        assert!(result.status.success());
        for line in String::from_utf8(result.stdout).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            assert_eq!(row["metrics"]["first_token_reused"], hit);
            assert_eq!(row["metrics"]["cache"]["ram"], if hit { 2 } else { 0 });
            assert_eq!(ids.get_or_insert(row["ids"].clone()), &row["ids"]);
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_experts_run_with_real_routing_and_match_cpu_fixture() {
    if metal::Device::system_default().is_none() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    checkpoint(dir, true, 1);
    let result = Command::new(env!("CARGO_BIN_EXE_silex"))
        .env("SILEX_HOME", dir.join("cache"))
        .arg("--model")
        .arg(dir)
        .args([
            "--backend",
            "metal",
            "run",
            "--raw",
            "--speculate",
            "0",
            "--max-tokens",
            "11",
            "--json",
            "hello",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let row: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(row["engine"]["memory"]["expert_slots_per_layer"], 3);
    assert_eq!(
        row["engine"]["matrix_bytes"],
        row["engine"]["memory"]["weights_bytes"]
    );
    assert_eq!(
        row["engine"]["q4"].as_u64().unwrap() + row["engine"]["q8"].as_u64().unwrap(),
        28
    );
    assert_eq!(row["ids"], run(dir, &["--speculate", "0"])["ids"]);
}

#[cfg(target_os = "macos")]
#[test]
fn sharded_metal_plans_keep_the_same_greedy_tokens() {
    if metal::Device::system_default().is_none() {
        return;
    }
    for (moe, budget, mode) in [(false, "130", "streamed"), (true, "133", "expert-cache")] {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        fixture(dir, moe, 2, true);
        let sample = |mib: &str| {
            let output = Command::new(env!("CARGO_BIN_EXE_silex"))
                .env("SILEX_HOME", dir.join("cache"))
                .arg("--model")
                .arg(dir)
                .args([
                    "--backend",
                    "metal",
                    "--context",
                    "128",
                    "--memory-mib",
                    mib,
                    "--ram-mib",
                    "0",
                    "--disk-mib",
                    "0",
                    "--precision",
                    "q4",
                    "run",
                    "--raw",
                    "--speculate",
                    "0",
                    "--max-tokens",
                    "8",
                    "--json",
                ])
                .arg("hello ".repeat(69))
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            serde_json::from_slice::<Value>(&output.stdout).unwrap()
        };
        let resident = sample("160");
        let limited = sample(budget);
        assert_eq!(resident["engine"]["memory"]["mode"], "resident");
        assert_eq!(limited["engine"]["memory"]["mode"], mode);
        assert_eq!(resident["ids"], json!([2, 2, 2, 2, 2, 2, 2, 2]));
        assert_eq!(resident["ids"], limited["ids"]);
        if moe {
            let counts = &limited["engine"]["expert_cache"];
            assert!(counts["uploads"].as_u64().unwrap() > 0);
            assert!(counts["selections"].as_u64().unwrap() > counts["uploads"].as_u64().unwrap());
        } else {
            assert!(
                limited["engine"]["memory"]["streamed_layers"]
                    .as_u64()
                    .unwrap()
                    > 2
            );
        }
    }
}
