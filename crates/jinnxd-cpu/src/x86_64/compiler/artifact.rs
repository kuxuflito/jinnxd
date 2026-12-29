pub(super) mod symbols;
use super::CompileError;
use symbols::{Address, Symbol};

type Patches = Vec<(u32, Address)>;
thread_local! {
    static RELOCATIONS: std::cell::RefCell<Option<Patches>> = const { std::cell::RefCell::new(None) };
}
struct RestoreCollection(Option<Patches>);
impl Drop for RestoreCollection {
    fn drop(&mut self) {
        RELOCATIONS.with(|slot| *slot.borrow_mut() = self.0.take());
    }
}
pub(super) fn record_symbol(offset: usize, address: Address) {
    RELOCATIONS.with(|slot| {
        if let Some(patches) = slot.borrow_mut().as_mut() {
            patches.push((
                u32::try_from(offset).expect("bounded native emission"),
                address,
            ));
        }
    });
}
pub(super) struct NativeImage {
    pub(super) code: Vec<u8>,
    pub(super) canonical: Vec<u8>,
    pub(super) relocations: Vec<(u32, Symbol)>,
}
pub(super) fn collect<F>(emit: F) -> Result<NativeImage, CompileError>
where
    F: FnOnce() -> Result<Vec<u8>, CompileError>,
{
    let previous = RELOCATIONS.with(|slot| slot.replace(Some(Vec::new())));
    let _restore = RestoreCollection(previous);
    let code = emit()?;
    let mut canonical = code.clone();
    let patches = RELOCATIONS.with(|slot| slot.borrow_mut().take().unwrap());
    let mut relocations = Vec::with_capacity(patches.len());
    for (offset, address) in patches {
        let start = offset as usize;
        if code.get(start..start + 8) != Some(&(address.value as u64).to_le_bytes()) {
            return Err(CompileError::Artifact(
                "address relocation differs from emitted immediate".into(),
            ));
        }
        canonical[start..start + 8].fill(0);
        relocations.push((offset, address.symbol));
    }
    Ok(NativeImage {
        code,
        canonical,
        relocations,
    })
}

#[cfg(test)]
fn record_address(offset: usize, value: usize) {
    record_symbol(offset, Address::new(value, Symbol::Integer));
}

#[cfg(test)]
mod relocation_tests {
    use super::*;
    fn immediate(address: usize) -> Vec<u8> {
        let mut bytes = vec![0x48, 0xb8];
        bytes.extend_from_slice(&(address as u64).to_le_bytes());
        bytes
    }
    #[test]
    fn failed_nested_emission_restores_outer_collection() {
        let outer = collect(|| {
            record_address(2, 0x1234);
            let inner = collect(|| {
                record_address(2, 0x4321);
                Ok(immediate(0x4321))
            })?;
            assert_eq!(inner.relocations, [(2, Symbol::Integer)]);
            assert!(collect(|| Err(CompileError::Artifact("stopped emission".into()))).is_err());
            let panicked = std::panic::catch_unwind(|| {
                let _ =
                    collect(|| -> Result<Vec<u8>, CompileError> { panic!("interrupted emission") });
            });
            assert!(panicked.is_err());
            record_address(12, 0x5678);
            Ok([immediate(0x1234), immediate(0x5678)].concat())
        })
        .unwrap();
        assert_eq!(
            outer.relocations,
            [(2, Symbol::Integer), (12, Symbol::Integer)]
        );
        assert!(RELOCATIONS.with(|slot| slot.borrow().is_none()));
    }
}
