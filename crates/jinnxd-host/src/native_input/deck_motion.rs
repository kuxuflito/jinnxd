//! Motion of a Deck-style Valve controller, read from its hidraw nodes.
//!
//! SDL's driver for the controller stays off under Steam because it writes
//! settings Steam manages (see `steam::VALVE`), so Steam's virtual gamepad for
//! it has no motion source in SDL. The controller sends its state reports to
//! every reader of its hidraw node: jinnxd opens the node read-only and
//! decodes the motion fields of those reports. It writes nothing to the
//! device.
//!
//! The report layout and scales are those of the Steam Deck state report
//! (`SteamDeckStatePacket_t` after `ValveInReportHeader_t`), which a ROG Ally
//! under InputPlumber also sends.
use std::{
    fs::File,
    io::{self, Read},
    path::PathBuf,
    time::{Duration, Instant},
};

/// The length of a Deck state report.
const REPORT_LENGTH: usize = 64;
/// The first bytes of every Valve report: report version 1 as a
/// little-endian `u16`.
const VALVE_REPORT_VERSION: [u8; 2] = [1, 0];
/// The header of a Deck state report: the report version, message type 9
/// (Deck state) and the report length.
const DECK_STATE_HEADER: [u8; 4] = [1, 0, 9, REPORT_LENGTH as u8];
/// How long the nodes stay open without a Deck state report before the
/// controller counts as not Deck-style. A Deck sends 250 reports a second, a
/// ROG Ally under InputPlumber about 450.
const IDENTIFICATION_TIME: Duration = Duration::from_secs(2);
/// The byte offset of the accelerometer's X, Y and Z, each a little-endian
/// `i16`.
const ACCELEROMETER: usize = 24;
/// The byte offset of the gyroscope's X, Y and Z, each a little-endian `i16`.
const GYROSCOPE: usize = 30;
/// Accelerometer counts per g: its range of ±2 g spans the `i16` range.
const ACCELEROMETER_COUNTS_PER_G: f32 = 16384.;
/// Gyroscope counts per °/s: its range of ±2000 °/s spans the `i16` range.
const GYROSCOPE_COUNTS_PER_DEGREE: f32 = 32768. / 2000.;

/// Why a Deck-style controller has no motion source.
#[derive(Debug)]
pub(super) enum DeckMotionError {
    /// No hidraw node has the controller's vendor and product ID.
    NoNode,
    /// The controller's nodes exist, but none opens for reading.
    Unreadable { path: PathBuf, error: io::Error },
    /// The hidraw nodes cannot be listed.
    Scan(io::Error),
}
impl std::fmt::Display for DeckMotionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoNode => f.write_str("no hidraw node of its model"),
            Self::Unreadable { path, error } => {
                write!(f, "{} cannot be read: {error}", path.display())
            }
            Self::Scan(error) => write!(f, "the hidraw nodes cannot be listed: {error}"),
        }
    }
}
impl std::error::Error for DeckMotionError {}

/// An accelerometer reading in g and a gyroscope reading in °/s, in SDL's
/// axes for a gamepad.
pub(super) type DeckReading = ([f32; 3], [f32; 3]);

/// An open hidraw node of the controller.
struct Node {
    path: PathBuf,
    file: File,
}

/// What `DeckMotion::read_reports` found.
#[derive(Debug)]
pub(super) enum ReportState {
    /// A node supplies Deck state reports, or may still start to.
    Open,
    /// The last open nodes failed with this read error: the controller
    /// went away.
    Gone(io::Error),
    /// No node sent a Deck state report within `IDENTIFICATION_TIME`, or
    /// every candidate sent other reports: not a Deck-style controller.
    NotDeckStyle,
}

/// The open hidraw nodes of one Deck-style controller and its newest motion.
///
/// A controller can have several nodes, of which only one sends state
/// reports (the Steam Deck's third USB interface). All stay open until one
/// sends a Deck state report; that one is then the controller's node. A node
/// that first sends a Valve report of another type closes at once.
pub(super) struct DeckMotion {
    /// The controller's name as the kernel reports it.
    name: String,
    nodes: Vec<Node>,
    opened: Instant,
    /// The newest reading, once a node has sent a Deck state report.
    reading: Option<DeckReading>,
}
impl DeckMotion {
    /// Opens every hidraw node of the controller with these vendor and product
    /// IDs (see `steam::vendor_product`) for reading, without blocking.
    pub(super) fn open(vendor_product: u32) -> Result<Self, DeckMotionError> {
        let mut name = String::new();
        let mut nodes = Vec::new();
        let mut unreadable = None;
        for (path, node_name) in hidraw_nodes(vendor_product).map_err(DeckMotionError::Scan)? {
            match open_read_only(&path) {
                Ok(file) => {
                    if name.is_empty() {
                        name = node_name;
                    }
                    nodes.push(Node { path, file });
                }
                Err(error) => unreadable = Some(DeckMotionError::Unreadable { path, error }),
            }
        }
        if nodes.is_empty() {
            return Err(unreadable.unwrap_or(DeckMotionError::NoNode));
        }
        Ok(Self {
            name,
            nodes,
            opened: Instant::now(),
            reading: None,
        })
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// The newest reading, once the controller has sent a state report.
    pub(super) fn reading(&self) -> Option<DeckReading> {
        self.reading
    }

    /// Reads every report waiting on the open nodes, keeping the newest Deck
    /// state report's reading. Closes nodes that went away or that send other
    /// Valve reports before any node sent a Deck state report, and every node
    /// when none sent one within `IDENTIFICATION_TIME` of opening.
    pub(super) fn read_reports(&mut self, now: Instant) -> ReportState {
        let mut failure = None;
        let mut index = 0;
        while index < self.nodes.len() {
            match read_newest(&mut self.nodes[index].file) {
                Ok(NodeReports::None) => index += 1,
                Ok(NodeReports::OtherValveReport) if self.reading.is_none() => {
                    self.nodes.swap_remove(index);
                }
                Ok(NodeReports::OtherValveReport) => index += 1,
                Ok(NodeReports::DeckState(reading)) => {
                    if self.reading.is_none() {
                        log::info!(
                            target: "Hid",
                            "{} ({}) supplies the motion of Steam's virtual gamepad.",
                            self.name,
                            self.nodes[index].path.display()
                        );
                        self.nodes.swap(0, index);
                        self.nodes.truncate(1);
                        index = 0;
                    }
                    self.reading = Some(reading);
                    index += 1;
                }
                Err(error) => {
                    self.nodes.swap_remove(index);
                    failure = Some(error);
                }
            }
        }
        if self.nodes.is_empty()
            && let Some(error) = failure
        {
            return ReportState::Gone(error);
        }
        if self.reading.is_some() {
            return ReportState::Open;
        }
        if self.nodes.is_empty() || now >= self.opened + IDENTIFICATION_TIME {
            self.nodes.clear();
            return ReportState::NotDeckStyle;
        }
        ReportState::Open
    }
}

/// The reports a node had waiting.
enum NodeReports {
    None,
    /// The reading of the newest Deck state report.
    DeckState(DeckReading),
    /// Valve reports of other types, and no Deck state report.
    OtherValveReport,
}

/// Reads the reports waiting on `file` until none is left.
fn read_newest(file: &mut File) -> io::Result<NodeReports> {
    let mut newest = NodeReports::None;
    let mut buffer = [0; REPORT_LENGTH];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => return Ok(newest),
            Ok(length) => {
                let report = &buffer[..length];
                if let Some(reading) = decode(report) {
                    newest = NodeReports::DeckState(reading);
                } else if report.starts_with(&VALVE_REPORT_VERSION)
                    && matches!(newest, NodeReports::None)
                {
                    newest = NodeReports::OtherValveReport;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(newest),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Decodes the motion of a Deck state report into SDL's units and axes for a
/// gamepad: SDL's X is the controller's X, its Y the controller's Z and its Z
/// the controller's negated Y. Returns `None` for any other report.
fn decode(report: &[u8]) -> Option<DeckReading> {
    if report.len() != REPORT_LENGTH || report[..4] != DECK_STATE_HEADER {
        return None;
    }
    let field = |offset: usize| f32::from(i16::from_le_bytes([report[offset], report[offset + 1]]));
    let sdl_axes = |offset: usize, counts: f32| {
        [field(offset), field(offset + 4), -field(offset + 2)].map(|value| value / counts)
    };
    Some((
        sdl_axes(ACCELEROMETER, ACCELEROMETER_COUNTS_PER_G),
        sdl_axes(GYROSCOPE, GYROSCOPE_COUNTS_PER_DEGREE),
    ))
}

/// The device paths and names of the hidraw nodes with these vendor and
/// product IDs.
#[cfg(target_os = "linux")]
fn hidraw_nodes(vendor_product: u32) -> io::Result<Vec<(PathBuf, String)>> {
    let mut nodes = Vec::new();
    for entry in std::fs::read_dir("/sys/class/hidraw")? {
        let entry = entry?;
        let Ok(uevent) = std::fs::read_to_string(entry.path().join("device/uevent")) else {
            continue;
        };
        let value = |key: &str| {
            uevent
                .lines()
                .find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
        };
        if value("HID_ID").and_then(hid_vendor_product) == Some(vendor_product) {
            nodes.push((
                PathBuf::from("/dev").join(entry.file_name()),
                value("HID_NAME").unwrap_or_default().to_owned(),
            ));
        }
    }
    Ok(nodes)
}
/// Other platforms have no hidraw nodes.
#[cfg(not(target_os = "linux"))]
fn hidraw_nodes(_vendor_product: u32) -> io::Result<Vec<(PathBuf, String)>> {
    Ok(Vec::new())
}

/// The vendor and product ID of a kernel `HID_ID` value, `BUS:VENDOR:PRODUCT`
/// in hexadecimal.
#[cfg(target_os = "linux")]
fn hid_vendor_product(hid_id: &str) -> Option<u32> {
    let mut fields = hid_id.split(':').skip(1);
    let mut number = || u32::from_str_radix(fields.next()?, 16).ok();
    let (vendor, product) = (number()?, number()?);
    Some(super::steam::vendor_product(vendor as u16, product as u16))
}

/// Opens `path` for reading only, with reads that return at once when no
/// report waits.
fn open_read_only(path: &std::path::Path) -> io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    options.open(path)
}

#[cfg(test)]
mod tests {
    use super::decode;

    const DECK_AT_REST: &str = "01000940c37f4c0900000000000000000000000000000000eefc2dfba8400000000000008b0c7102ba05c4800000000086fda307e7056003000000002e001c00";

    fn report(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn decodes_resting_motion_from_deck_state_reports() {
        // A ROG Ally under InputPlumber and a Steam Deck, both at rest.
        for hex in [
            "01000940370b0a0000000000000000000000000000000000f4f6acfe81bffcfffdff000000000000000000000000000000000000000000000000000000000000",
            DECK_AT_REST,
        ] {
            let (accelerometer, gyroscope) = decode(&report(hex)).unwrap();
            let g = accelerometer
                .iter()
                .map(|axis| axis * axis)
                .sum::<f32>()
                .sqrt();
            assert!((g - 1.).abs() < 0.03, "{accelerometer:?}");
            assert!(
                gyroscope.iter().all(|axis| axis.abs() < 1.),
                "{gyroscope:?}"
            );
        }
        // The Deck lies face up: gravity reads on SDL's +Y.
        let (accelerometer, _) = decode(&report(DECK_AT_REST)).unwrap();
        assert!((accelerometer[1] - 1.).abs() < 0.03, "{accelerometer:?}");
        assert!(accelerometer[0].abs() < 0.1 && accelerometer[2].abs() < 0.1);
        let mut other = report(
            "01000940380b0a00000000000000000000000000000000000cf784fe9dbffcff0200020000000000000000000000000000000000000000000000000000000000",
        );
        other[2] = 1;
        assert_eq!(decode(&other), None);
    }
}
