use jinnxd_local::{CacheDiagnostics, ObjectId};
use std::{
    fmt::Write,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const RETAINED_SESSIONS: usize = 32;

pub(crate) struct Reports(PathBuf);

#[derive(serde::Deserialize, serde::Serialize)]
struct ReceivedReport {
    received_at: u64,
    report: CacheDiagnostics,
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

impl Reports {
    pub(crate) fn new(root: &Path) -> Self {
        Self(root.join("cache-diagnostics"))
    }

    pub(crate) fn record(&self, release: &ObjectId, report: CacheDiagnostics) -> io::Result<()> {
        fs::create_dir_all(&self.0)?;
        let path = self.path(release);
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path.with_extension("lock"))?;
        lock.lock()?;
        let mut reports = self.read(release)?;
        if reports
            .iter()
            .any(|previous| previous.report.session == report.session)
        {
            return Ok(());
        }
        reports.push(ReceivedReport {
            received_at: unix_seconds(),
            report,
        });
        let trim = reports.len().saturating_sub(RETAINED_SESSIONS);
        jinnxd_catalog::write_file_atomically(
            &path,
            &serde_json::to_vec(&reports[trim..]).map_err(io::Error::other)?,
        )
    }

    fn path(&self, release: &ObjectId) -> PathBuf {
        self.0.join(format!("{release}.json"))
    }

    fn read(&self, release: &ObjectId) -> io::Result<Vec<ReceivedReport>> {
        match File::open(self.path(release)) {
            Ok(file) => serde_json::from_reader(file).map_err(io::Error::other),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn write_history(&self, html: &mut String, release: &ObjectId) -> io::Result<()> {
        let reports = self.read(release)?;
        html.push_str("<section><h2>Cache diagnostics</h2>");
        if reports.is_empty() {
            html.push_str("<p>Reports appear here after a paired client finishes playing this release and syncs.</p>");
        }
        let now = unix_seconds();
        for report in reports.iter().rev() {
            let age_minutes = now.saturating_sub(report.received_at) / 60;
            write!(html, "<details class=\"save-owner\"><summary>Play session · received {age_minutes} min ago</summary>")
                .expect("writing to a String cannot fail");
            write_report(html, &report.report);
            html.push_str("</details>");
        }
        html.push_str("</section>");
        Ok(())
    }
}

fn write_report(html: &mut String, report: &CacheDiagnostics) {
    if let Some(cpu) = &report.cpu {
        let elapsed_ms = cpu.demand_acquisition_ns as f64 / 1_000_000.0;
        write!(
            html,
            "<h3>CPU cache</h3><dl class=\"metadata\">\
            <dt>Target ID</dt><dd><code>{}</code></dd>\
            <dt>Disk restores</dt><dd>{}</dd>\
            <dt>Stale cache entries</dt><dd>{}</dd>\
            <dt>Demand misses</dt><dd>{}</dd>\
            <dt>Demand compilations</dt><dd>{}</dd>\
            <dt>Time resolving demand misses</dt><dd>{elapsed_ms:.1} ms</dd>\
            <dt>Startup compilations</dt><dd>{}</dd>\
            <dt>Lookahead compilations</dt><dd>{}</dd>\
            <dt>Tier promotions</dt><dd>{}</dd></dl>",
            cpu.target,
            cpu.restored,
            cpu.stale,
            cpu.demand_misses,
            cpu.demand_compiles,
            cpu.startup_compiles,
            cpu.lookahead_compiles,
            cpu.tier_promotions,
        )
        .expect("writing to a String cannot fail");
    }
    if let Some(shaders) = &report.shaders {
        write!(
            html,
            "<h3>Shader cache</h3><dl class=\"metadata\">\
            <dt>Translation target ID</dt><dd><code>{}</code></dd>\
            <dt>Translation hits</dt><dd>{}</dd>\
            <dt>Translation misses</dt><dd>{}</dd>\
            <dt>Binary target ID</dt><dd><code>{}</code></dd>\
            <dt>Native binary records read</dt><dd>{}</dd>\
            <dt>Native binary misses</dt><dd>{}</dd>\
            <dt>Native binaries rejected by the driver</dt><dd>{}</dd></dl>",
            shaders.translation_target,
            shaders.translation_hits,
            shaders.translation_misses,
            shaders.binary_target,
            shaders.binary_reads,
            shaders.binary_misses,
            shaders.binary_rejections,
        )
        .expect("writing to a String cannot fail");
        if let Some(lookups) = &shaders.static_lookups {
            write!(
                html,
                "<h4>Static shader lookups</h4><dl class=\"metadata\">\
                <dt>Prepared programs used</dt><dd>{}</dd>\
                <dt>No usable prepared program</dt><dd>{}</dd>",
                lookups.served, lookups.not_prepared,
            )
            .expect("writing to a String cannot fail");
            // Only older clients count compute lookups apart; current ones
            // count them in the other rows and report zero.
            if lookups.compute != 0 {
                write!(html, "<dt>Compute</dt><dd>{}</dd>", lookups.compute)
                    .expect("writing to a String cannot fail");
            }
            write!(
                html,
                "<dt>Other stage combinations</dt><dd>{}</dd>\
                <dt>Graphics state mismatch</dt><dd>{}</dd>\
                <dt>Resource mismatch</dt><dd>{}</dd></dl>",
                lookups.other_stages, lookups.state, lookups.resources,
            )
            .expect("writing to a String cannot fail");
        }
    }
}
