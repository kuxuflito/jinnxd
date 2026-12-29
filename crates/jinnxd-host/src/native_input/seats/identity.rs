//! Controller identities, stable across connections unlike driver IDs, which
//! follow the connection order. Identity forms:
//!
//! - `serial:vvvv:pppp:<serial>`: a controller that reports a serial number;
//! - `model:vvvv:pppp`: every controller of that model (lowercase hex);
//! - `guid:<guid>`: every controller with this SDL GUID (its CRC zeroed), for
//!   controllers that report no vendor and product; a model too;
//! - `pair:<length of left>:<left><right>`: a Joy-Con pair, from both sides;
//! - `keyboard`: the keyboard.

pub(crate) const KEYBOARD: &str = "keyboard";
const SERIAL: &str = "serial:";
const MODEL: &str = "model:";
const PAIR: &str = "pair:";
const GUID: &str = "guid:";

/// A controller reporting vendor 0 and product 0 has no model.
pub(in crate::native_input) fn has_model(vendor: u16, product: u16) -> bool {
    vendor != 0 || product != 0
}
pub(in crate::native_input) fn model(vendor: u16, product: u16) -> String {
    format!("{MODEL}{vendor:04x}:{product:04x}")
}
/// The serial form when `serial` is set, otherwise the model form, or empty
/// without a model.
pub(in crate::native_input) fn of(vendor: u16, product: u16, serial: Option<&str>) -> String {
    match serial.filter(|serial| !serial.trim().is_empty()) {
        Some(serial) => format!("{SERIAL}{vendor:04x}:{product:04x}:{serial}"),
        None if has_model(vendor, product) => model(vendor, product),
        None => String::new(),
    }
}
/// A Joy-Con pair; empty when either side has no identity.
pub(in crate::native_input) fn pair(left: &str, right: &str) -> String {
    if left.is_empty() || right.is_empty() {
        String::new()
    } else {
        format!("{PAIR}{}:{left}{right}", left.len())
    }
}
/// The identity and model of a controller with driver ID `driver_id`: a
/// missing model falls back to the driver ID's, a missing identity to the
/// model.
pub(in crate::native_input) fn complete(
    driver_id: &str,
    identity: String,
    model: String,
) -> (String, String) {
    let model = if model.is_empty() {
        from_driver_id(driver_id).unwrap_or_default()
    } else {
        model
    };
    let identity = if identity.is_empty() {
        model.clone()
    } else {
        identity
    };
    (identity, model)
}

pub(in crate::native_input) fn split_pair(identity: &str) -> Option<(&str, &str)> {
    let rest = identity.strip_prefix(PAIR)?;
    let (length, body) = rest.split_once(':')?;
    if length.is_empty() || !length.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let length: usize = length.parse().ok()?;
    if length == 0 || length >= body.len() || !body.is_char_boundary(length) {
        return None;
    }
    Some(body.split_at(length))
}

/// A setup saved under this identity applies to every controller of a model:
/// a model, a GUID, or a pair of both.
pub(in crate::native_input) fn is_model(identity: &str) -> bool {
    if let Some((left, right)) = split_pair(identity) {
        return is_model(left) && is_model(right);
    }
    identity.starts_with(MODEL) || identity.starts_with(GUID)
}

/// The identity a controller reporting a serial number has.
pub(in crate::native_input) fn is_serial(identity: &str) -> bool {
    identity.starts_with(SERIAL)
}

/// The model of a controller known only by its identity: the model form of
/// a serial number, otherwise the identity itself.
pub(in crate::native_input) fn model_of(identity: &str) -> String {
    match identity
        .strip_prefix(SERIAL)
        .map(|rest| rest.splitn(3, ':').collect::<Vec<_>>())
    {
        Some(parts) if parts.len() == 3 => format!("{MODEL}{}:{}", parts[0], parts[1]),
        _ => identity.to_owned(),
    }
}

/// The vendor a serial or model identity names.
pub(in crate::native_input) fn vendor_of(identity: &str) -> Option<u16> {
    let rest = identity
        .strip_prefix(SERIAL)
        .or_else(|| identity.strip_prefix(MODEL))?;
    u16::from_str_radix(rest.split(':').next()?, 16).ok()
}

/// A well-formed identity.
pub(in crate::native_input) fn is_valid(identity: &str) -> bool {
    if identity == KEYBOARD {
        return true;
    }
    if let Some((left, right)) = split_pair(identity) {
        return is_valid(left) && is_valid(right) && left != KEYBOARD && right != KEYBOARD;
    }
    if let Some(guid) = identity.strip_prefix(GUID) {
        return parse_guid(guid).is_some_and(|parsed| parsed == guid);
    }
    let hex = |part: &str| part.len() == 4 && part.bytes().all(|b| b.is_ascii_hexdigit());
    let parts: Vec<&str> = identity.splitn(4, ':').collect();
    match parts.as_slice() {
        ["model", vendor, product] => hex(vendor) && hex(product),
        ["serial", vendor, product, serial] => {
            hex(vendor) && hex(product) && !serial.trim().is_empty()
        }
        _ => false,
    }
}

/// A GUID in its lowercase hyphenated form, or `None` when `text` is not one
/// or is all zero.
fn parse_guid(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let well_formed = bytes.len() == 36
        && bytes.iter().enumerate().all(|(index, &b)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        });
    let guid = text.to_ascii_lowercase();
    (well_formed && guid.bytes().any(|b| b != b'0' && b != b'-')).then_some(guid)
}

/// The model identity behind a driver ID, for a controller that is not
/// connected: `n-<guid>` gives the GUID's vendor and product, `<left>_<right>`
/// the pair of both. A GUID without them gives `guid:<guid>`. `None` when the
/// ID is not the driver's.
pub(in crate::native_input) fn from_driver_id(driver_id: &str) -> Option<String> {
    if let Some((left, right)) = driver_id.split_once('_') {
        return Some(pair(&from_driver_id(left)?, &from_driver_id(right)?));
    }
    let (index, guid) = driver_id.split_once('-')?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let text = parse_guid(guid)?;
    // The driver writes SDL's GUID bytes b0..b15 as
    // "b2b3b1b0-b5b4-b6b7-b8b9-b10..b15". SDL keeps the vendor (little
    // endian) in b4..b5 and the product in b8..b9, with b6..b7 and b10..b11
    // zero; other layouts carry neither.
    if &text[14..18] != "0000" || &text[24..28] != "0000" {
        return Some(format!("{GUID}{text}"));
    }
    let vendor = u16::from_str_radix(&text[9..13], 16).ok()?;
    let product = u16::from_str_radix(&format!("{}{}", &text[21..23], &text[19..21]), 16).ok()?;
    Some(if has_model(vendor, product) {
        model(vendor, product)
    } else {
        format!("{GUID}{text}")
    })
}
