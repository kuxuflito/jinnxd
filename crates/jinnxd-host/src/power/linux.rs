//! Where Linux reports power: the amdgpu driver's chip report, the graphics
//! card's hardware monitor, NVIDIA's library and the processor's energy
//! counters, which most distributions let only root read.
use super::{
    DrawingGpu, PowerDraw,
    amd_chip::{self, ChipPower},
    energy::EnergyCounter,
    nvidia::NvidiaGpu,
    sysfs::{self, read_number},
};
use jinnxd_vulkan::Vendor;
use std::{
    fs, io,
    path::{Path, PathBuf},
};

pub(super) struct Sources {
    chip: Option<AmdChip>,
    /// Opened only where the chip does not report its processor.
    processor: Option<ProcessorEnergy>,
    card: Option<Card>,
}

/// The report of the AMD chip that holds the processor.
struct AmdChip {
    report: PathBuf,
    /// The hardware monitor's figure for the whole chip, in microwatts.
    package: Option<PathBuf>,
    /// The graphics card the chip shares its power budget with (SmartShift),
    /// whose power the figure for the chip includes.
    partner: Option<PathBuf>,
    /// Whether the report gives the processor's power.
    reports_processor: bool,
    /// Whether the game is drawn on this chip's GPU.
    draws: bool,
}

/// The processor package's energy counters, for processors that report no
/// other way.
struct ProcessorEnergy {
    package: EnergyCounter,
    /// The package's own GPU, where it draws the game and has a counter.
    gpu: Option<EnergyCounter>,
}

/// A GPU with a power report of its own.
enum Card {
    /// The amdgpu driver's hardware monitor, in microwatts.
    Amd(PathBuf),
    Energy(EnergyCounter),
    Nvidia(NvidiaGpu),
}

impl Sources {
    /// None while a driver is too busy to tell whether its GPU is part of
    /// the processor's chip.
    pub(super) fn open(gpu: Option<DrawingGpu>) -> Option<Self> {
        let chip = AmdChip::find(gpu).ok()?;
        let draws_on_chip = chip.as_ref().is_some_and(|chip| chip.draws);
        let reports_processor = chip.as_ref().is_some_and(|chip| chip.reports_processor);
        Some(Self {
            processor: if reports_processor {
                None
            } else {
                ProcessorEnergy::open(gpu)
            },
            card: gpu.filter(|_| !draws_on_chip).and_then(Card::open),
            chip,
        })
    }

    pub(super) fn read(&mut self) -> PowerDraw {
        let mut draw = self
            .processor
            .as_mut()
            .map(ProcessorEnergy::read)
            .unwrap_or_default();
        if let Some(card) = &mut self.card {
            draw.gpu = card.watts();
        }
        if let Some(chip) = &self.chip {
            let power = chip.read();
            draw.processor = draw.processor.or(power.and_then(|power| power.processor));
            if chip.draws {
                draw.gpu = power.and_then(|power| power.gpu);
            }
        }
        draw
    }
}

impl AmdChip {
    /// The machine's chip, if it has one. An error while a report is busy.
    fn find(gpu: Option<DrawingGpu>) -> io::Result<Option<Self>> {
        let gpu = gpu.map(|gpu| gpu.address.to_string());
        for device in drm_devices() {
            let report = device.join("gpu_metrics");
            let table = match sysfs::read(&report) {
                Ok(table) => table,
                Err(error) if error.kind() == io::ErrorKind::ResourceBusy => return Err(error),
                // Other drivers have no such report.
                Err(_) => continue,
            };
            if let Some(power) = amd_chip::parse(&table, None) {
                return Ok(Some(Self {
                    package: amd_monitor(&device),
                    partner: drm_devices().find(|card| card.join("smartshift_dgpu_power").exists()),
                    reports_processor: power.processor.is_some(),
                    draws: device.file_name().and_then(|name| name.to_str()) == gpu.as_deref(),
                    report,
                }));
            }
        }
        Ok(None)
    }

    /// None when any of the chip's figures cannot be read: each is needed to
    /// tell the processor's.
    fn read(&self) -> Option<ChipPower> {
        let package = match &self.package {
            Some(package) => {
                let partner = match &self.partner {
                    Some(partner) => card_watts(partner)?,
                    None => 0.,
                };
                Some(read_microwatts(package)? - partner)
            }
            None => None,
        };
        amd_chip::parse(&sysfs::read(&self.report).ok()?, package)
    }
}

/// The devices of the machine's GPUs, some more than once.
fn drm_devices() -> impl Iterator<Item = PathBuf> {
    fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|card| fs::canonicalize(card.path().join("device")).ok())
}

/// The watts the AMD graphics card `device` draws: zero while it is powered
/// off, which reading its monitor could end, and none when the reading fails.
fn card_watts(device: &Path) -> Option<f32> {
    let status = fs::read_to_string(device.join("power/runtime_status")).ok()?;
    if status.trim() == "suspended" {
        return Some(0.);
    }
    read_microwatts(&amd_monitor(device)?)
}

/// The power figure of the amdgpu hardware monitor of `device`, which has a
/// file only for a figure the device reports.
fn amd_monitor(device: &Path) -> Option<PathBuf> {
    monitors(device).find_map(|monitor| {
        ["power1_average", "power1_input"]
            .into_iter()
            .map(|name| monitor.join(name))
            .find(|path| path.exists())
    })
}

/// The hardware monitors of `device`.
fn monitors(device: &Path) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(device.join("hwmon"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|monitor| monitor.path())
}

fn read_microwatts(path: &Path) -> Option<f32> {
    read_number(path).map(|microwatts| microwatts as f32 / 1e6)
}

impl ProcessorEnergy {
    fn open(gpu: Option<DrawingGpu>) -> Option<Self> {
        const PACKAGE: &str = "/sys/class/powercap/intel-rapl:0";
        // A processor's own GPU sits on the root bus.
        let own_gpu = gpu.is_some_and(|gpu| gpu.address.on_root_bus());
        Some(Self {
            package: zone_counter(Path::new(PACKAGE))?,
            gpu: own_gpu
                .then(|| {
                    (0..)
                        .map(|part| PathBuf::from(format!("{PACKAGE}:{part}")))
                        .map_while(|zone| Some((fs::read_to_string(zone.join("name")).ok()?, zone)))
                        .find(|(name, _)| name.trim() == "uncore")
                        .and_then(|(_, zone)| zone_counter(&zone))
                })
                .flatten(),
        })
    }

    fn read(&mut self) -> PowerDraw {
        let gpu = self.gpu.as_mut().and_then(EnergyCounter::watts);
        PowerDraw {
            processor: self
                .package
                .watts()
                .map(|package| (package - gpu.unwrap_or(0.)).max(0.)),
            gpu,
        }
    }
}

/// The energy counter of a `powercap` zone.
fn zone_counter(zone: &Path) -> Option<EnergyCounter> {
    EnergyCounter::open(
        zone.join("energy_uj"),
        read_number(&zone.join("max_energy_range_uj")),
    )
}

impl Card {
    fn open(gpu: DrawingGpu) -> Option<Self> {
        let device = PathBuf::from(format!("/sys/bus/pci/devices/{}", gpu.address));
        match gpu.vendor {
            Vendor::Amd => amd_monitor(&device).map(Self::Amd),
            Vendor::Nvidia => NvidiaGpu::open(gpu.address).map(Self::Nvidia),
            _ => monitors(&device)
                .find_map(|monitor| EnergyCounter::open(monitor.join("energy1_input"), None))
                .map(Self::Energy),
        }
    }

    fn watts(&mut self) -> Option<f32> {
        match self {
            Self::Amd(path) => read_microwatts(path),
            Self::Energy(counter) => counter.watts(),
            Self::Nvidia(gpu) => gpu.watts(),
        }
    }
}
