//! Optional per-op GPU profiling (env SV_PROF=1): submits after each marked op.

use crate::ops::Ops;
use std::cell::RefCell;
use std::time::Instant;

struct Prof {
    on: bool,
    last: Instant,
    acc: Vec<(&'static str, f64, u32)>,
}

thread_local! {
    static PROF: RefCell<Prof> = RefCell::new(Prof {
        on: std::env::var("SV_PROF")
            .or_else(|_| std::env::var("SV_VPROF"))
            .map(|v| v != "0")
            .unwrap_or(false),
        last: Instant::now(),
        acc: Vec::new(),
    });
}

pub fn begin() -> Result<(), String> {
    PROF.with(|p| {
        let mut p = p.borrow_mut();
        p.acc.clear();
        p.last = Instant::now();
        Ok(())
    })
}

pub fn mark(ops: &Ops, label: &'static str) -> Result<(), String> {
    PROF.with(|p| {
        let mut p = p.borrow_mut();
        if !p.on {
            return Ok(());
        }
        ops.submit()?;
        let now = Instant::now();
        let dt = (now - p.last).as_secs_f64();
        p.last = now;
        if let Some(e) = p.acc.iter_mut().find(|e| e.0 == label) {
            e.1 += dt;
            e.2 += 1;
        } else {
            p.acc.push((label, dt, 1));
        }
        Ok(())
    })
}

pub fn end(tag: &str) {
    PROF.with(|p| {
        let mut p = p.borrow_mut();
        if !p.on {
            return;
        }
        let mut rows: Vec<_> = p.acc.clone();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let tot: f64 = rows.iter().map(|e| e.1).sum();
        eprintln!("[vprof {tag}] sum {tot:.3}s");
        for (k, t, n) in rows {
            eprintln!("  {k:12} {t:8.3}s x{n} ({:.3}ms)", t * 1000.0 / n as f64);
        }
        p.acc.clear();
        p.last = Instant::now();
    });
}
