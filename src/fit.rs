//! `silex fit`: memory estimates before a download or a load.
use crate::{
    Cli, hub,
    memory::{Budget, MIB, Plan},
    model::Model,
};
use anyhow::{Result, ensure};
use serde_json::json;

pub fn report(cli: &Cli, id: Option<&str>, json: bool) -> Result<()> {
    ensure!(cli.draft.is_none(), "fit estimates one model at a time");
    ensure!(
        (1..=131072).contains(&cli.context),
        "invalid context length"
    );
    ensure!(
        id.is_none() || cli.model.is_none(),
        "use either a model name or --model"
    );
    let budget = Budget::detect(cli.memory_mib)?;
    let target = id.or(cli.model.as_deref());
    let names = if let Some(n) = target {
        vec![n.to_owned()]
    } else {
        hub::catalog().keys().cloned().collect()
    };
    let mut rows = vec![];
    for name in names {
        let entry = match hub::resolve(&name) {
            Ok(dir) => {
                let m = Model::prepare(&dir, cli.precision, false)?;
                let plan = Plan::new(
                    &m,
                    cli.context,
                    budget.budget_bytes,
                    cli.ram_mib.saturating_mul(MIB),
                    cli.backend.metal(&m),
                )?;
                json!({"model":name,"installed":true,"memory":plan})
            }
            Err(e) => {
                let Some(spec) = hub::catalog().get(&name) else {
                    return Err(e);
                };
                let kv = spec.kv_stride * spec.max_context.min(cli.context);
                json!({"model":name,"installed":false,"shard_bytes":spec.shard_bytes,"kv_bytes":kv,
                   "rough_resident_bytes":spec.shard_bytes+kv+256*MIB+cli.ram_mib.saturating_mul(MIB).min(budget.budget_bytes)})
            }
        };
        rows.push(entry);
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"system":budget,"models":rows}))?
        );
    } else {
        println!(
            "Silex · {:.1} GiB physical · {:.1} GiB budget · {} tokens",
            budget.physical_bytes as f64 / 1073741824.,
            budget.budget_bytes as f64 / 1073741824.,
            cli.context
        );
        println!(
            "{:<24} {:>12} {:>12}  PLAN",
            "MODEL", "WEIGHTS MiB", "WORK MiB"
        );
        for entry in rows {
            let p = &entry["memory"];
            let size = |n: &serde_json::Value| n.as_u64().unwrap_or(0).div_ceil(MIB as u64);
            if p.is_null() {
                println!(
                    "{:<24} {:>12} {:>12}  download · rough estimate",
                    entry["model"].as_str().unwrap(),
                    size(&entry["shard_bytes"]),
                    size(&entry["rough_resident_bytes"])
                );
            } else {
                println!(
                    "{:<24} {:>12} {:>12}  {} · max context {}",
                    entry["model"].as_str().unwrap(),
                    size(&p["weights_bytes"]),
                    size(&p["estimated_bytes"]),
                    p["mode"].as_str().unwrap(),
                    p["max_context"]
                );
            }
        }
    }
    Ok(())
}
