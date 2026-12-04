//! Latency, throughput and peak memory on made-up sample text.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use argot_embed::{Embedder, InputType};

const SAMPLES: [&str; 12] = [
    "How do I change the mobile number linked to my account?",
    "late payment charges on credit card",
    "What is the minimum balance for a savings account?",
    "Can I close a fixed deposit before maturity and what penalty applies?",
    "annual fee waiver",
    "How long does it take to dispute a card transaction that I did not make?",
    "documents needed for a home loan application",
    "reset netbanking password",
    "Is there a limit on free cash withdrawals from other banks' machines each month?",
    "How is interest calculated on the outstanding balance of a personal loan?",
    "block a lost debit card",
    "What happens to my insurance cover if I miss a premium payment?",
];

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Highest resident memory of this process, where the operating system reports it.
fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

pub fn run(embedder: &Embedder, sessions: usize, requests: usize) -> Result<(), String> {
    let requests = requests.max(1);
    let one = |i: usize| -> Result<f64, String> {
        let started = Instant::now();
        embedder
            .embed(&[SAMPLES[i % SAMPLES.len()]], InputType::Query, None)
            .map_err(|e| e.to_string())?;
        Ok(started.elapsed().as_secs_f64() * 1000.0)
    };
    for i in 0..SAMPLES.len() {
        one(i)?;
    }

    let mut ms = (0..requests).map(one).collect::<Result<Vec<_>, _>>()?;
    ms.sort_by(f64::total_cmp);
    println!(
        "one request at a time: p50 {:.1} ms, p90 {:.1} ms (n={requests})",
        percentile(&ms, 0.5),
        percentile(&ms, 0.9)
    );

    let next = AtomicUsize::new(0);
    let started = Instant::now();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..sessions)
            .map(|_| {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= requests {
                        return Ok::<(), String>(());
                    }
                    one(i)?;
                })
            })
            .collect();
        workers
            .into_iter()
            .try_for_each(|w| w.join().map_err(|_| "worker panicked".to_string())?)
    })?;
    println!(
        "{sessions} at once: {:.1} requests/s",
        requests as f64 / started.elapsed().as_secs_f64()
    );

    // documents at the token limit: what indexing costs, and where memory peaks
    let long = SAMPLES.join(" ").repeat(3);
    let documents = (requests / 10).max(5);
    let mut ms = Vec::with_capacity(documents);
    let mut tokens = 0;
    for _ in 0..documents {
        let started = Instant::now();
        let out = embedder
            .embed(&[long.as_str()], InputType::Document, None)
            .map_err(|e| e.to_string())?;
        ms.push(started.elapsed().as_secs_f64() * 1000.0);
        tokens = out[0].tokens;
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "{tokens}-token document: p50 {:.0} ms (n={documents})",
        percentile(&ms, 0.5)
    );

    match peak_rss_mb() {
        Some(mb) => println!("peak memory: {mb:.0} MB"),
        None => println!("peak memory: not reported here (on macOS use /usr/bin/time -l)"),
    }
    Ok(())
}
