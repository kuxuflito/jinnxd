use super::*;

pub(super) fn supports(id: u32) -> bool {
    matches!(id, 12 | 13 | 19 | 26 | 27 | 30 | 31 | 100 | 101 | 120 | 400)
}

impl FileSystemProxyService {
    pub(super) fn base_control(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let id = context.command_id;
        let argument = match id {
            12 | 100 | 101 | 120 => Some(u32_at(context, 0)?),
            30 | 31 => {
                u32_at(context, 0)?;
                Some(u32_at(context, 4)?)
            }
            _ => None,
        };
        // This HLE stub does not call the captured base proxy.
        if id == 120 {
            let storage_id = argument.unwrap_or(0);
            crate::stub!(
                class "ServiceFs",
                "OpenCloudBackupWorkStorageFileSystem",
                "storageId" = match storage_id {
                    0 => "Nand".to_owned(),
                    1 => "SdCard".to_owned(),
                    other => (other as i32).to_string(),
                }
            );
            return Err(native("cloud backup work storage is not implemented"));
        }
        let owner = self.program.lock().unwrap();
        let program = owner
            .as_ref()
            .ok_or_else(|| native("disposed base filesystem proxy"))?;
        let permission = match id {
            12 => match argument.unwrap() {
                0 => (1 << 16) | (1 << 7) | (1 << 1),
                10 | 21..=26 => (1 << 16) | (1 << 7),
                27 | 28 => (1 << 7) | (1 << 2),
                20 | 29..=33 => 1 << 7,
                _ => return Ok(fs_error(FsError::INVALID_ARGUMENT)),
            },
            13 => 1 << 7,
            19 => 1 << 26,
            30 => 1 << 8,
            31 => 1 << 4,
            100 => 1 << 12,
            101 if argument == Some(2) => 1 << 62,
            101 => 0,
            _ => {
                return match id {
                    26 => Err(native("SD card formatting is not implemented")),
                    27 => Ok(ServiceReply {
                        data: vec![0],
                        ..ServiceReply::default()
                    }),
                    400 => Ok(ServiceReply {
                        objects: vec![Some(Arc::new(DeviceOperatorService {
                            storage: Mutex::new(Some(self.owner.storage.clone())),
                        }))],
                        ..ServiceReply::default()
                    }),
                    _ => unreachable!(),
                };
            }
        };
        if !program.has(permission) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        match id {
            12 | 13 => Err(native("raw BIS storage creator is unavailable")),
            19 => Err(native("SD card formatting is not implemented")),
            100 => {
                if argument.unwrap() > 1 {
                    return Ok(fs_error(FsError::INVALID_ARGUMENT));
                }
                Err(native("base filesystem creation is not implemented"))
            }
            101 => Err(native("base filesystem creation is not implemented")),
            30 => match argument.unwrap() {
                0 | 1 => Ok(fs_error(FsError::fs(2520))),
                2 => Ok(ServiceReply {
                    objects: vec![Some(Arc::new(StorageService::new(
                        Arc::new(DefaultGameCardWriter),
                        self.owner.xc2_menu_fix(),
                    )))],
                    ..ServiceReply::default()
                }),
                _ => Ok(fs_error(FsError::INVALID_ARGUMENT)),
            },
            // The creator opens the root's read storage before checking the FS partition.
            31 => Ok(fs_error(FsError::fs(2520))),
            _ => unreachable!(),
        }
    }
}

struct DeviceOperatorService {
    storage: Mutex<Option<Arc<EmulatedStorage>>>,
}
impl Service for DeviceOperatorService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 200 | 202)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let storage = self.storage.lock().unwrap();
        let Some(storage) = storage.as_ref() else {
            return finish(Err(native("disposed device operator")));
        };
        match context.command_id {
            0 => ServiceReply {
                data: vec![storage.sd_inserted() as u8],
                ..ServiceReply::default()
            },
            // This provider has no attached card; it does not consult the
            // configured gamecard image.
            200 => ServiceReply {
                data: vec![0],
                ..ServiceReply::default()
            },
            202 => ServiceReply {
                data: vec![0; 4],
                ..fs_error(FsError::fs(2951))
            },
            _ => unreachable!(),
        }
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.storage.lock().unwrap().take();
        Ok(())
    }
}

/// The unattached writer reports zero available raw bytes plus the key area.
/// The HLE child only exposes read and size queries.
struct DefaultGameCardWriter;
impl Storage for DefaultGameCardWriter {
    fn size(&self) -> jinnxd_filesystem::Result<u64> {
        Ok(0x1000)
    }
    fn read(&self, offset: i64, destination: &mut [u8]) -> jinnxd_filesystem::Result<()> {
        self.read_into(offset, jinnxd_filesystem::ReadBuffer::Owned(destination))
    }
    fn read_into(
        &self,
        offset: i64,
        destination: jinnxd_filesystem::ReadBuffer<'_>,
    ) -> jinnxd_filesystem::Result<()> {
        if destination.is_empty() {
            return Ok(());
        }
        let offset = u64::try_from(offset).map_err(|_| FsError::OUT_OF_RANGE)?;
        if offset > 0x1000 || destination.len() as u64 > 0x1000 - offset {
            return Err(FsError::OUT_OF_RANGE);
        }
        Err(FsError::fs(6348))
    }
    fn write(&self, _: i64, _: &[u8]) -> jinnxd_filesystem::Result<()> {
        Err(FsError::fs(3001))
    }
    fn flush(&self) -> jinnxd_filesystem::Result<()> {
        Ok(())
    }
    fn set_size(&self, _: i64) -> jinnxd_filesystem::Result<()> {
        Err(FsError::fs(6302))
    }
}
