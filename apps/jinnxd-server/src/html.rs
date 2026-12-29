use axum::{
    http::header,
    response::{Html, IntoResponse, Response},
};
use std::fmt::Write;

pub(super) enum Page {
    Library,
    Pairing,
}

pub(super) fn document(page: Page) -> String {
    let selected = r#" aria-current="page""#;
    let (library, pairing) = match page {
        Page::Library => (selected, ""),
        Page::Pairing => ("", selected),
    };
    let mut html = String::from(include_str!("admin_page.html"));
    write!(
        html,
        "<header class=\"topbar\"><a class=\"brand\" href=\"/library\">jinnxd</a>\
         <nav aria-label=\"Server\"><a href=\"/library\"{library}>Library</a>\
         <a href=\"/pairing\"{pairing}>Pairing</a></nav></header><main>",
    )
    .expect("writing to a String cannot fail");
    html
}

pub(super) fn response(mut html: String) -> Response {
    html.push_str("</main></body></html>");
    (
        [
            (header::CACHE_CONTROL, "no-store"),
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'",
            ),
        ],
        Html(html),
    )
        .into_response()
}

pub(super) fn escape(html: &mut String, text: &str) {
    for character in text.chars() {
        match character {
            '&' => html.push_str("&amp;"),
            '<' => html.push_str("&lt;"),
            '>' => html.push_str("&gt;"),
            '"' => html.push_str("&quot;"),
            '\'' => html.push_str("&#39;"),
            other => html.push(other),
        }
    }
}
