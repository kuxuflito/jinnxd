//! HTTP agents for host requests: the controller database, Amiibo downloads and
//! UPnP. Certificates are checked against the operating system's trust store
//! through rustls with the ring provider, and the proxy comes from the
//! environment for the request's scheme.
use ureq::{
    Proxy,
    config::ConfigBuilder,
    tls::{RootCerts, TlsConfig},
    typestate::AgentScope,
};
use url::Url;

/// Agent settings for requests to `url`; callers add their redirect, status
/// and timeout policy and build the agent.
pub fn agent_config(url: &Url) -> ConfigBuilder<AgentScope> {
    let proxy = proxy_address(url, |name| std::env::var(name).ok())
        .and_then(|address| Proxy::new(address.as_str()).ok());
    ureq::Agent::config_builder()
        .tls_config(
            TlsConfig::builder()
                .root_certs(RootCerts::PlatformVerifier)
                .build(),
        )
        .proxy(proxy)
}

/// The proxy for `url` under the curl conventions: `http_proxy` for HTTP,
/// `https_proxy` for HTTPS, `all_proxy` for either, each name lowercase first.
/// `no_proxy` lists host suffixes that go direct, or `*` for every host. Empty
/// values and proxies other than HTTP or HTTPS are ignored.
fn proxy_address(url: &Url, variable: impl Fn(&str) -> Option<String>) -> Option<Url> {
    let lookup = |name: &str| {
        variable(name)
            .or_else(|| variable(&name.to_ascii_uppercase()))
            .filter(|value| !value.trim().is_empty())
    };
    let host = url.host_str()?.to_ascii_lowercase();
    if let Some(bypass) = lookup("no_proxy") {
        let bypass = bypass.trim();
        if bypass == "*"
            || bypass
                .split(',')
                .map(|entry| entry.trim().trim_start_matches('.').to_ascii_lowercase())
                .any(|suffix| !suffix.is_empty() && host.ends_with(&suffix))
        {
            return None;
        }
    }
    let name = match url.scheme() {
        "http" => "http_proxy",
        "https" => "https_proxy",
        _ => return None,
    };
    let proxy = lookup(name).or_else(|| lookup("all_proxy"))?;
    Url::parse(proxy.trim())
        .ok()
        .filter(|proxy| matches!(proxy.scheme(), "http" | "https"))
}

#[cfg(test)]
mod tests {
    use super::proxy_address;
    use url::Url;

    fn select(url: &str, variables: &[(&str, &str)]) -> Option<String> {
        let url = Url::parse(url).unwrap();
        proxy_address(&url, |name| {
            variables
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        })
        .map(|proxy| proxy.to_string())
    }

    #[test]
    fn proxy_follows_the_request_scheme_with_all_proxy_as_fallback() {
        let both = [
            ("HTTP_PROXY", "http://plain:1/"),
            ("https_proxy", "http://secure:2/"),
            ("ALL_PROXY", "http://any:3/"),
        ];
        assert_eq!(
            select("http://192.168.1.1:5000/desc.xml", &both).as_deref(),
            Some("http://plain:1/")
        );
        assert_eq!(
            select("https://example.org/", &both).as_deref(),
            Some("http://secure:2/")
        );
        let https_only = [("HTTPS_PROXY", "http://secure:2/")];
        assert_eq!(
            select("http://192.168.1.1:5000/desc.xml", &https_only),
            None
        );
        let http_only = [("http_proxy", "http://plain:1/")];
        assert_eq!(select("https://example.org/", &http_only), None);
        let fallback = [("all_proxy", "http://any:3/"), ("https_proxy", " ")];
        assert_eq!(
            select("https://example.org/", &fallback).as_deref(),
            Some("http://any:3/")
        );
        let lowercase_first = [
            ("http_proxy", "http://lower:1/"),
            ("HTTP_PROXY", "http://upper:1/"),
        ];
        assert_eq!(
            select("http://example.org/", &lowercase_first).as_deref(),
            Some("http://lower:1/")
        );
        let socks = [("all_proxy", "socks5://any:3/")];
        assert_eq!(select("https://example.org/", &socks), None);
    }

    #[test]
    fn no_proxy_suffixes_and_wildcard_go_direct() {
        let proxy = ("ALL_PROXY", "http://any:3/");
        let listed = [proxy, ("NO_PROXY", "localhost, .Example.org,,192.168.1.1")];
        assert_eq!(select("https://cdn.example.org/", &listed), None);
        assert_eq!(select("http://192.168.1.1:5000/", &listed), None);
        assert_eq!(
            select("https://example.net/", &listed).as_deref(),
            Some("http://any:3/")
        );
        let every = [proxy, ("no_proxy", "*")];
        assert_eq!(select("https://example.net/", &every), None);
    }
}
