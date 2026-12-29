//! DNS retains native lookup errors until a guest command chooses its default result.
use std::{
    net::{IpAddr, Ipv4Addr},
    sync::{Arc, RwLock},
};
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostEntry {
    pub name: String,
    pub aliases: Vec<String>,
    pub addresses: Vec<IpAddr>,
}
impl HostEntry {
    pub(super) fn ipv4(&self) -> impl Iterator<Item = Ipv4Addr> + '_ {
        self.addresses.iter().filter_map(|address| match address {
            IpAddr::V4(address) => Some(*address),
            _ => None,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupFailure {
    Socket(i32),
    InvalidInput,
    OutOfMemory,
}
impl std::fmt::Display for LookupFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DNS lookup: {self:?}")
    }
}
impl std::error::Error for LookupFailure {}
pub trait HostLookup: Send + Sync {
    fn by_name(&self, name: &str) -> Result<HostEntry, LookupFailure>;
    fn by_address(&self, address: IpAddr) -> Result<HostEntry, LookupFailure>;
}
#[derive(Default)]
pub struct NativeLookup;
impl NativeLookup {
    fn forward(&self, name: &str) -> Result<HostEntry, LookupFailure> {
        let mut hostname = name.to_owned();
        if hostname.is_empty() {
            hostname = dns_lookup::get_hostname().map_err(|_| LookupFailure::Socket(-1))?;
        }
        let hints = dns_lookup::AddrInfoHints {
            flags: 2,
            ..Default::default()
        }; // AI_CANONNAME on Linux and Windows.
        let entries = dns_lookup::getaddrinfo(Some(&hostname), None, Some(hints))
            .map_err(native_lookup_error)?;
        let mut entry = HostEntry {
            name: hostname,
            aliases: vec![],
            addresses: vec![],
        };
        let mut canonical = false;
        for item in entries {
            let item = item.map_err(|_| LookupFailure::Socket(-1))?;
            if !canonical && let Some(name) = item.canonname {
                entry.name = name;
                canonical = true;
            }
            let address = item.sockaddr.ip();
            if !entry.addresses.contains(&address) {
                entry.addresses.push(address);
            }
        }
        #[cfg(target_os = "linux")]
        if dns_lookup::get_hostname()
            .is_ok_and(|local| name.eq_ignore_ascii_case(&local) || name.is_empty())
        {
            let interfaces = netdev::get_interfaces();
            append_local_addresses(
                &mut entry,
                interfaces.iter().flat_map(|interface| {
                    interface
                        .ip_addrs()
                        .into_iter()
                        .map(|address| (interface.is_up(), interface.is_loopback(), address))
                }),
            );
        }
        Ok(entry)
    }
}
#[cfg(any(target_os = "linux", test))]
fn append_local_addresses(
    entry: &mut HostEntry,
    interfaces: impl Iterator<Item = (bool, bool, IpAddr)>,
) {
    let addresses: Vec<_> = interfaces.filter(|(up, _, _)| *up).collect();
    let nonloop4 = addresses
        .iter()
        .any(|(_, loopback, ip)| !loopback && ip.is_ipv4());
    let nonloop6 = addresses
        .iter()
        .any(|(_, loopback, ip)| !loopback && ip.is_ipv6());
    for (_, loopback, address) in addresses {
        if loopback
            && if address.is_ipv4() {
                nonloop4
            } else {
                nonloop6
            }
        {
            continue;
        }
        if !entry.addresses.contains(&address) {
            entry.addresses.push(address);
        }
    }
}
impl HostLookup for NativeLookup {
    fn by_name(&self, name: &str) -> Result<HostEntry, LookupFailure> {
        if let Some(address) = parse_ip(name) {
            self.by_address(address)
        } else {
            validate_native_name(name)?;
            self.forward(name)
        }
    }
    fn by_address(&self, address: IpAddr) -> Result<HostEntry, LookupFailure> {
        if address.is_unspecified() {
            return Err(LookupFailure::InvalidInput);
        }
        reverse_entry(
            dns_lookup::lookup_addr(&address).map_err(native_lookup_error),
            |name| self.forward(name),
        )
    }
}
fn validate_native_name(name: &str) -> Result<(), LookupFailure> {
    let length = name.encode_utf16().count();
    if length > 255 || length == 255 && !name.ends_with('.') {
        Err(LookupFailure::InvalidInput)
    } else {
        Ok(())
    }
}
fn reverse_entry(
    reverse: Result<String, LookupFailure>,
    forward: impl FnOnce(&str) -> Result<HostEntry, LookupFailure>,
) -> Result<HostEntry, LookupFailure> {
    let name = reverse?;
    match forward(&name) {
        Err(LookupFailure::Socket(_)) => Ok(HostEntry {
            name,
            aliases: vec![],
            addresses: vec![],
        }),
        result => result,
    }
}
pub(super) fn parse_ip(text: &str) -> Option<IpAddr> {
    if text.contains(':') {
        let text = if let Some(bracketed) = text.strip_prefix('[') {
            let (address, suffix) = bracketed.split_once(']')?;
            if !suffix.is_empty() {
                let port = suffix.strip_prefix(':')?;
                let valid = if let Some(hex) = port.strip_prefix("0x") {
                    hex.bytes().all(|ch| ch.is_ascii_hexdigit())
                } else {
                    port.bytes().all(|ch| ch.is_ascii_digit())
                };
                if !valid {
                    return None;
                }
            }
            address
        } else {
            text
        };
        if text.contains(']') || text.contains('/') {
            return None;
        }
        let address = text.split_once('%').map_or(text, |(address, _)| address);
        return address.parse().ok();
    }
    let parts: Vec<_> = text.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let mut combined = 0u32;
    for (index, part) in parts.iter().enumerate() {
        let (digits, base) =
            if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
                (hex, 16)
            } else if part.len() > 1 && part.starts_with('0') {
                (&part[1..], 8)
            } else {
                (*part, 10)
            };
        if digits.is_empty()
            || !digits.bytes().all(|x| match base {
                16 => x.is_ascii_hexdigit(),
                8 => (b'0'..=b'7').contains(&x),
                _ => x.is_ascii_digit(),
            })
        {
            return None;
        }
        let value = u32::from_str_radix(digits, base).ok()?;
        if index + 1 == parts.len() {
            let bits = 32 - 8 * index;
            if bits < 32 && value >= 1u32 << bits {
                return None;
            }
            combined |= value;
        } else {
            if value > 255 {
                return None;
            }
            combined |= value << (24 - 8 * index);
        }
    }
    Some(Ipv4Addr::from(combined).into())
}
fn native_lookup_error(error: dns_lookup::LookupError) -> LookupFailure {
    #[cfg(windows)]
    {
        LookupFailure::Socket(error.error_num())
    }
    #[cfg(not(windows))]
    {
        // Retry, argument and family failures use native errno values. Missing
        // hosts, nonrecoverable failures and generic resolver failures use
        // distinct service error values.
        use dns_lookup::LookupErrorKind as K;
        match error.kind() {
            K::Again => LookupFailure::Socket(11),
            K::NoName | K::NoData => LookupFailure::Socket(-131073),
            K::Fail => LookupFailure::Socket(11003),
            K::Badflags => LookupFailure::Socket(22),
            K::Family => LookupFailure::Socket(97),
            K::Memory => LookupFailure::OutOfMemory,
            _ => LookupFailure::Socket(-131074),
        }
    }
}
pub struct Resolver {
    entries: RwLock<Vec<(String, IpAddr)>>,
    lookup: Arc<dyn HostLookup>,
}
impl Default for Resolver {
    fn default() -> Self {
        Self::new(Arc::new(NativeLookup))
    }
}
impl Resolver {
    pub fn new(lookup: Arc<dyn HostLookup>) -> Self {
        Self {
            entries: RwLock::new(vec![]),
            lookup,
        }
    }
    pub fn reload_hosts(&self, hosts: &str, environment: &str) {
        self.clear_hosts();
        for line in hosts.lines() {
            self.add_hosts_line(line, environment);
        }
    }
    pub(super) fn clear_hosts(&self) {
        self.entries.write().unwrap().clear();
    }
    pub(super) fn add_hosts_line(&self, line: &str, environment: &str) {
        if line.starts_with('#') {
            return;
        }
        let words: Vec<_> = line
            .split([' ', '\t'])
            .map(str::trim)
            .filter(|word| !word.is_empty())
            .collect();
        if words.is_empty() {
            return;
        }
        if words.len() < 2 {
            log::warn!(target: "Msg::ServiceBsd", "Invalid entry in hosts file: {line}");
            return;
        }
        let first = words[0];
        let Some(address) = parse_ip(first) else {
            log::warn!(
                target: "Msg::ServiceBsd",
                "Failed to parse IP address in hosts file: {first}"
            );
            return;
        };
        let mut entries = self.entries.write().unwrap();
        for pattern in &words[1..] {
            let pattern = pattern.replace('%', environment);
            if let Some(entry) = entries.iter_mut().find(|entry| entry.0 == pattern) {
                entry.1 = address;
            } else {
                entries.push((pattern, address));
            }
        }
    }
    pub(super) fn reverse_lookup(&self, address: IpAddr) -> Result<HostEntry, LookupFailure> {
        self.lookup.by_address(address)
    }
    pub fn lookup(&self, host: &str) -> Result<HostEntry, LookupFailure> {
        for (pattern, address) in self.entries.read().unwrap().iter() {
            if wildcard(pattern, host) {
                log::info!(target: "Msg::ServiceBsd", "Redirecting '{host}' to: {address}");
                return Ok(HostEntry {
                    name: pattern.clone(),
                    aliases: Vec::new(),
                    addresses: vec![*address],
                });
            }
        }
        self.lookup.by_name(host)
    }
}
pub fn guest_lookup_error(code: i32, default_gai: i32) -> (i32, i32) {
    let netdb = match code {
        11001 => 1,
        11002 => 2,
        11003 => 3,
        11004 => 4,
        _ => -1,
    };
    let gai = match code {
        11001 => 7,
        10060 => 2,
        _ => default_gai,
    };
    (netdb, gai)
}
pub(super) fn ascii(text: &str) -> impl Iterator<Item = u8> + '_ {
    text.encode_utf16()
        .map(|unit| if unit <= 127 { unit as u8 } else { b'?' })
}

fn wildcard(pattern: &str, text: &str) -> bool {
    if pattern.is_empty() || text.is_empty() {
        return false;
    }
    if let Some(suffix) = pattern.strip_prefix('*')
        && !suffix.contains(['*', '?'])
    {
        // The leading-star fast path compares the literal suffix with ASCII
        // case folding, without processing escapes or per-unit uppercase conversion.
        return text
            .get(text.len().saturating_sub(suffix.len())..)
            .is_some_and(|end| end.eq_ignore_ascii_case(suffix));
    }
    let pattern: Vec<_> = pattern.encode_utf16().collect();
    let text: Vec<_> = text.encode_utf16().collect();
    let (mut p, mut t, mut star, mut matched) = (0, 0, None, 0);
    while t < text.len() {
        if p < pattern.len() && pattern[p] == u16::from(b'*') {
            star = Some(p);
            p += 1;
            matched = t;
            continue;
        }
        let mut next = p;
        if pattern.get(next) == Some(&u16::from(b'\\')) {
            next += 1;
            // A terminal escape reaches the final state while processing
            // either the final name character or the end-of-name iteration.
            if next == pattern.len() && t + 1 == text.len() {
                return true;
            }
        }
        if let Some(&unit) = pattern.get(next)
            && (unit == u16::from(b'?') || invariant_upper(unit) == invariant_upper(text[t]))
        {
            p = next + 1;
            t += 1;
        } else if let Some(index) = star {
            matched += 1;
            t = matched;
            p = index + 1;
        } else {
            return false;
        }
    }
    while p < pattern.len() && pattern[p] == u16::from(b'*') {
        p += 1;
    }
    p == pattern.len() || p + 1 == pattern.len() && pattern[p] == u16::from(b'\\')
}
fn invariant_upper(unit: u16) -> u16 {
    // Preserve dotless i and avoid expanding a UTF-16 unit into multiple units.
    // The configured long-s pattern maps to S.
    if unit == 0x131 {
        return unit;
    }
    let Some(ch) = char::from_u32(u32::from(unit)) else {
        return unit;
    };
    let mut upper = ch.to_uppercase();
    let first = upper.next().unwrap();
    if upper.next().is_none() && first.len_utf16() == 1 {
        first as u16
    } else {
        unit
    }
}
pub fn blocked(host: &str) -> bool {
    // Regex '$' permits one final LF; its default '.' cannot cross any other LF.
    let host = host.strip_suffix('\n').unwrap_or(host);
    if host.contains('\n') {
        return false;
    }
    let host = host.to_ascii_lowercase();
    host == "accounts.nintendo.com"
        || [
            "-lp1.n.n.srv.nintendo.net",
            "-lp1.s.n.srv.nintendo.net",
            "-lp1.lp1.t.npln.srv.nintendo.net",
            "-lp1.znc.srv.nintendo.net",
            "-lp1.p.srv.nintendo.net",
            "-sb-api.accounts.nintendo.com",
            "-sb.accounts.nintendo.com",
        ]
        .iter()
        .any(|suffix| host.ends_with(suffix))
}
#[cfg(test)]
mod tests {
    use super::*;
    struct FixtureLookup(Result<HostEntry, LookupFailure>);
    impl HostLookup for FixtureLookup {
        fn by_name(&self, _name: &str) -> Result<HostEntry, LookupFailure> {
            self.0.clone()
        }
        fn by_address(&self, _address: IpAddr) -> Result<HostEntry, LookupFailure> {
            self.0.clone()
        }
    }
    #[test]
    fn reverse_lookup_keeps_empty_entry_on_forward_failure() {
        for raw in [11001, 11, -131073] {
            let entry = reverse_entry(Ok("controlled".into()), |name| {
                assert_eq!(name, "controlled");
                Err(LookupFailure::Socket(raw))
            })
            .unwrap();
            assert_eq!(
                entry,
                HostEntry {
                    name: "controlled".into(),
                    aliases: vec![],
                    addresses: vec![]
                }
            );
        }
        assert_eq!(
            reverse_entry(Err(LookupFailure::Socket(11001)), |_| panic!(
                "forward after failed PTR"
            )),
            Err(LookupFailure::Socket(11001))
        );
        assert_eq!(
            reverse_entry(Ok("controlled".into()), |_| Err(LookupFailure::OutOfMemory)),
            Err(LookupFailure::OutOfMemory)
        );
    }
    #[test]
    fn dns_rejects_255_units_without_final_dot_before_lookup() {
        assert_eq!(
            validate_native_name(&"a".repeat(255)),
            Err(LookupFailure::InvalidInput)
        );
        assert_eq!(
            validate_native_name(&format!("{}.", "a".repeat(254))),
            Ok(())
        );
        assert_eq!(validate_native_name(&"a".repeat(254)), Ok(()));
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn native_dns_error_codes_map_unix_resolver_failures() {
        for (gai, raw) in [(-2, -131073), (-3, 11), (-4, 11003), (-1, 22), (-6, 97)] {
            assert_eq!(
                native_lookup_error(dns_lookup::LookupError::new(gai)),
                LookupFailure::Socket(raw)
            );
            assert_eq!(
                guest_lookup_error(raw, 14),
                if raw == 11003 { (3, 14) } else { (-1, 14) }
            );
        }
    }
    #[test]
    fn legacy_ipv4_and_scoped_ipv6_parse_without_dns() {
        for input in ["127.1", "0177.0.0.1", "0x7f000001", "127.0.1", "2130706433"] {
            assert_eq!(parse_ip(input), Some(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        }
        for input in ["127.0.0.256", "1..2", "1.2.3.4.5", "0x", "+1", "1 ", "1/24"] {
            assert_eq!(parse_ip(input), None);
        }
        assert_eq!(parse_ip("fe80::1%999"), Some("fe80::1".parse().unwrap()));
        let resolver = Resolver::new(Arc::new(FixtureLookup(Err(LookupFailure::InvalidInput))));
        resolver.reload_hosts("127.1 controlled\nfe80::1%999 ipv6", "lp1");
        assert_eq!(
            resolver.lookup("controlled").unwrap().addresses,
            [IpAddr::V4(Ipv4Addr::LOCALHOST)]
        );
        assert_eq!(
            resolver.lookup("ipv6").unwrap().addresses,
            ["fe80::1".parse::<IpAddr>().unwrap()]
        );
    }
    #[test]
    fn ipv6_literals_validate_brackets_scope_and_ignored_port() {
        let local = Some("::1".parse().unwrap());
        for input in [
            "[::1]",
            "[::1]:80",
            "[::1]:0x50",
            "[::1]:999999999999999",
            "[::1]:",
            "[::1]:0x",
        ] {
            assert_eq!(parse_ip(input), local, "{input}");
        }
        for input in [
            "fe80::1%999]",
            "fe80::1%999/128",
            "[::1",
            "::1]",
            "[::1]:0X50",
            "[::1]garbage",
            "[::1]:-1",
            "[::1]:80x",
        ] {
            assert_eq!(parse_ip(input), None, "{input}");
        }
        for input in ["[fe80::1%999]:80", "fe80::1%unknown interface"] {
            assert_eq!(parse_ip(input), Some("fe80::1".parse().unwrap()), "{input}");
        }
    }
    #[test]
    fn local_hostname_appends_up_interfaces_in_native_order() {
        let v4 = |last| IpAddr::V4(Ipv4Addr::new(192, 0, 2, last));
        let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let mut entry = HostEntry {
            name: "controlled".into(),
            aliases: vec![],
            addresses: vec![loopback],
        };
        append_local_addresses(
            &mut entry,
            [
                (false, false, v4(9)),
                (true, true, loopback),
                (true, false, v4(2)),
                (true, false, v4(2)),
                (true, false, v4(1)),
            ]
            .into_iter(),
        );
        assert_eq!(entry.addresses, [loopback, v4(2), v4(1)]);
        let mut only_loop = HostEntry {
            name: "controlled".into(),
            aliases: vec![],
            addresses: vec![],
        };
        append_local_addresses(
            &mut only_loop,
            [
                (true, true, loopback),
                (true, true, IpAddr::V6(std::net::Ipv6Addr::LOCALHOST)),
            ]
            .into_iter(),
        );
        assert_eq!(
            only_loop.addresses,
            [loopback, IpAddr::V6(std::net::Ipv6Addr::LOCALHOST)]
        );
    }
    #[test]
    fn native_ip_literal_uses_reverse_then_forward_canonical_name() {
        let resolver = Resolver::default();
        let (name, _) = dns_lookup::getnameinfo(&"127.0.0.1:0".parse().unwrap(), 0).unwrap();
        let entry = resolver.lookup("127.0.0.1").unwrap();
        assert_eq!(entry.name, name);
    }
    #[test]
    fn hosts_reload_keeps_first_wildcard_and_updates_duplicates() {
        let resolver = Resolver::default();
        resolver.reload_hosts(
            "# ignored\ninvalid host\n127.0.0.2 *.%.example foo\n127.0.0.3 foo\n",
            "lp1",
        );
        let entry = resolver.lookup("GAME.lp1.EXAMPLE").unwrap();
        assert_eq!(entry.name, "*.lp1.example");
        assert_eq!(entry.addresses, [IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2))]);
        assert_eq!(
            resolver.lookup("foo").unwrap().addresses,
            [IpAddr::V4(Ipv4Addr::new(127, 0, 0, 3))]
        );
        resolver.reload_hosts("127.0.0.4 foo", "lp1");
        assert_eq!(
            resolver.lookup("foo").unwrap().addresses,
            [IpAddr::V4(Ipv4Addr::new(127, 0, 0, 4))]
        );
    }
    #[test]
    fn blacklist_matches_blocked_domains_and_boundaries() {
        assert!(blocked("ACCOUNTS.NINTENDO.COM"));
        assert!(blocked("foo-lp1.lp1.t.npln.srv.nintendo.net"));
        assert!(blocked("foo-lp1.znc.srv.nintendo.net"));
        assert!(!blocked("accounts.nintendo.com.example"));
        assert!(!blocked("ctest.cdn.nintendo.net"));
    }
}
