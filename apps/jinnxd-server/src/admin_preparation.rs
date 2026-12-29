use crate::{
    html::escape,
    jobs::{Jobs, Phase},
};
use jinnxd_local::{CacheTarget, ObjectId};
use std::{fmt::Write, io};

pub(super) fn write_controls(html: &mut String, release: &ObjectId, jobs: &Jobs) -> io::Result<()> {
    write!(
        html,
        "<section id=\"preparation\"><div class=\"section-head\"><h2>Cache preparation</h2>\
         <a href=\"/library/{release}#preparation\">Refresh status</a></div>\
         <form class=\"preparation-form\" method=\"post\" action=\"/library/{release}/preparation\">\
         <label for=\"cache-target\">Cache target JSON</label>\
         <textarea id=\"cache-target\" name=\"target\" rows=\"4\" required></textarea>\
         <button class=\"primary\" type=\"submit\">Queue preparation</button></form>"
    )
    .expect("writing to a String cannot fail");
    for (id, job) in jobs.list()? {
        if &job.specification.release != release {
            continue;
        }
        let target = match job.specification.target {
            CacheTarget::Cpu { .. } => "CPU cache",
            CacheTarget::Shader { .. } => "Shader cache",
            CacheTarget::ShaderScan { .. } => "Shader scan",
            CacheTarget::ShaderTranslation { .. } => "Shader translations",
            CacheTarget::CpuProfile { .. } => "CPU profile",
            CacheTarget::ShaderCapture { .. } => "Shader capture",
        };
        let class = match &job.phase {
            Phase::Ready => "ready",
            Phase::Failed(_) => "error",
            _ => "",
        };
        let phase = job.phase.label();
        write!(
            html,
            "<div class=\"job\"><strong>{target}</strong><code>{id}</code>\
             <span class=\"{class}\">{phase}</span>"
        )
        .expect("writing to a String cannot fail");
        if let Phase::Failed(reason) = &job.phase {
            html.push_str("<p>");
            escape(html, reason);
            html.push_str("</p>");
        }
        html.push_str("</div>");
    }
    html.push_str("</section>");
    Ok(())
}
