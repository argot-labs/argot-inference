//! Counters for `GET /metrics`, in the Prometheus text format. No request text goes in here.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// Upper bounds, in seconds, of the duration histogram.
const BUCKETS: [f64; 11] = [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

#[derive(Default)]
struct Histogram {
    counts: [u64; BUCKETS.len()],
    count: u64,
    sum: f64,
}

#[derive(Default)]
pub struct Metrics {
    requests: Mutex<BTreeMap<(&'static str, u16), u64>>,
    durations: Mutex<Histogram>,
    pub inputs: AtomicU64,
    pub tokens: AtomicU64,
    pub in_progress: AtomicI64,
    pub connections: AtomicI64,
}

/// Adds one to a gauge and takes it off again on drop, also when a request is abandoned.
pub struct Held<'a>(&'a AtomicI64);

impl<'a> Held<'a> {
    pub fn new(gauge: &'a AtomicI64) -> Self {
        gauge.fetch_add(1, Relaxed);
        Held(gauge)
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

impl Metrics {
    pub fn answered(&self, route: &'static str, status: u16) {
        let mut requests = self.requests.lock().unwrap_or_else(PoisonError::into_inner);
        *requests.entry((route, status)).or_default() += 1;
    }

    pub fn took(&self, duration: Duration) {
        let seconds = duration.as_secs_f64();
        let mut h = self
            .durations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (count, bound) in h.counts.iter_mut().zip(BUCKETS) {
            if seconds <= bound {
                *count += 1;
            }
        }
        h.count += 1;
        h.sum += seconds;
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        // writing to a String cannot fail
        let mut line = |text: std::fmt::Arguments<'_>| {
            let _ = writeln!(out, "{text}");
        };
        line(format_args!("# TYPE argot_build_info gauge"));
        line(format_args!(
            "argot_build_info{{version=\"{}\"}} 1",
            env!("CARGO_PKG_VERSION")
        ));
        line(format_args!("# TYPE argot_http_requests_total counter"));
        for ((route, status), n) in self
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            line(format_args!(
                "argot_http_requests_total{{route=\"{route}\",status=\"{status}\"}} {n}"
            ));
        }
        line(format_args!(
            "# TYPE argot_embeddings_duration_seconds histogram"
        ));
        {
            let h = self
                .durations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for (count, bound) in h.counts.iter().zip(BUCKETS) {
                line(format_args!(
                    "argot_embeddings_duration_seconds_bucket{{le=\"{bound}\"}} {count}"
                ));
            }
            line(format_args!(
                "argot_embeddings_duration_seconds_bucket{{le=\"+Inf\"}} {}",
                h.count
            ));
            line(format_args!(
                "argot_embeddings_duration_seconds_sum {}",
                h.sum
            ));
            line(format_args!(
                "argot_embeddings_duration_seconds_count {}",
                h.count
            ));
        }
        for (name, kind, value) in [
            (
                "argot_inputs_total",
                "counter",
                self.inputs.load(Relaxed) as i64,
            ),
            (
                "argot_tokens_total",
                "counter",
                self.tokens.load(Relaxed) as i64,
            ),
            (
                "argot_requests_in_progress",
                "gauge",
                self.in_progress.load(Relaxed),
            ),
            (
                "argot_connections_open",
                "gauge",
                self.connections.load(Relaxed),
            ),
        ] {
            line(format_args!("# TYPE {name} {kind}"));
            line(format_args!("{name} {value}"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_buckets_are_cumulative() {
        let m = Metrics::default();
        m.took(Duration::from_millis(30));
        m.took(Duration::from_secs(120));
        let text = m.render();
        assert!(text.contains("_bucket{le=\"0.025\"} 0\n"));
        assert!(text.contains("_bucket{le=\"0.05\"} 1\n"));
        assert!(text.contains("_bucket{le=\"60\"} 1\n"));
        assert!(text.contains("_bucket{le=\"+Inf\"} 2\n"));
        assert!(text.contains("_count 2\n"));
    }

    #[test]
    fn gauges_come_back_down() {
        let m = Metrics::default();
        let held = Held::new(&m.in_progress);
        assert!(m.render().contains("argot_requests_in_progress 1\n"));
        drop(held);
        assert!(m.render().contains("argot_requests_in_progress 0\n"));
    }
}
