use super::*;

pub(super) fn supports(id: u32) -> bool {
    matches!(
        id,
        511 | 523
            | 702
            | 710
            | 720
            | 810
            | 1000
            | 1004
            | 1005
            | 1006
            | 1007
            | 1008
            | 1009
            | 1011
            | 1012
            | 1014
            | 1016
            | 1017
    )
}

impl FileSystemProxyService {
    pub(super) fn control(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let id = context.command_id;
        // These HLE handlers run directly without a proxy object.
        match id {
            1000 => {
                let partition = u32_at(context, 0)?;
                let path = path(context, 0)?;
                let host_path = path.split(|&b| b == 0).next().unwrap_or_default();
                crate::stub!(
                    class "ServiceFs",
                    "SetBisRootForHost",
                    "partitionId" = bis_partition_name(partition),
                    "path" = String::from_utf8_lossy(host_path)
                );
                return Err(native("host BIS root override is not implemented"));
            }
            1004 => {
                self.owner
                    .access_log_mode
                    .store(u32_at(context, 0)? as i32, Ordering::Relaxed);
                return Ok(ServiceReply::default());
            }
            1005 => {
                return Ok(ServiceReply {
                    data: self
                        .owner
                        .access_log_mode
                        .load(Ordering::Relaxed)
                        .to_le_bytes()
                        .to_vec(),
                    ..ServiceReply::default()
                });
            }
            1006 => {
                let text = read_log(context)?;
                if let Some(sink) = &self.owner.access_log_sink {
                    sink(text.trim_end_matches('\n'));
                }
                return Ok(ServiceReply::default());
            }
            1016 => return Ok(ServiceReply::default()),
            _ => {}
        }
        let mut count = 0;
        let mut bytes = Vec::new();
        match id {
            523 => {
                context
                    .data
                    .first()
                    .ok_or_else(|| native("truncated device detection signal"))?;
                u32_at(context, 4)?;
                u32_at(context, 8)?;
            }
            702 | 710 | 720 => {
                u64_at(context, 0)?;
            }
            810 => {
                count = u32_at(context, 0)? as i32;
                let range = input(context)?;
                bytes = memory(context, range)?;
            }
            1012 => {
                u32_at(context, 0)?;
            }
            1017 => {
                context
                    .data
                    .get(..32)
                    .ok_or_else(|| native("truncated access-log application info"))?;
            }
            _ => {}
        }
        let owner = self.program.lock().unwrap();
        let program = owner
            .as_ref()
            .ok_or_else(|| native("disposed base filesystem proxy"))?;
        let permission = match id {
            511 => Some(1 << 16),
            523 => Some(1 << 62),
            702 | 710 | 720 => Some(1 << 32),
            810 => Some(1 << 34),
            _ => None,
        };
        if permission.is_some_and(|permission| !program.has(permission)) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        match id {
            511 => Err(native("system data update notification is not implemented")),
            523 => Err(native("device detection simulation is not implemented")),
            702 | 710 | 720 => Err(native("access failure detection is not implemented")),
            810 => {
                if count == 0 {
                    return Ok(ServiceReply::default());
                }
                if count < 0 {
                    return Err(native("negative program index map slice"));
                }
                // HLE constructs a byte array even for an empty buffer, so its
                // span is nonnull. Only complete 32-byte records are cast.
                if bytes.len() / 32 < count as usize {
                    return Ok(fs_error(FsError::fs(6062)));
                }
                let entries: Vec<_> = bytes
                    .chunks_exact(32)
                    .take(count as usize)
                    .map(|bytes| jinnxd_catalog::ProgramIndexMapEntry {
                        program_id: u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                        main_program_id: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
                        program_index: bytes[16],
                    })
                    .collect();
                self.owner.index_map.reset(&entries);
                Ok(ServiceReply::default())
            }
            // These operations require the global debug flag in addition to
            // NPDM permissions. The global debug flag is disabled.
            1007 | 1008 => Ok(fs_error(FsError::fs(6400))),
            1009 => {
                // Reports are empty and buffer pool counters are zero.
                Ok(ServiceReply {
                    data: vec![0; 128],
                    ..ServiceReply::default()
                })
            }
            1011 => {
                let index = self
                    .owner
                    .index_map
                    .get(program.program_id)
                    .map_or(0, |entry| i32::from(entry.program_index));
                let count = self.owner.index_map.count() as i32;
                Ok(ServiceReply {
                    data: [index, count]
                        .into_iter()
                        .flat_map(i32::to_le_bytes)
                        .collect(),
                    ..ServiceReply::default()
                })
            }
            // All stack usage reports are zero.
            1012 => Ok(ServiceReply {
                data: 0u32.to_le_bytes().to_vec(),
                ..ServiceReply::default()
            }),
            1014 | 1017 => Err(native("backend access logging is not implemented")),
            _ => unreachable!(),
        }
    }
}

fn read_log(context: &mut RequestContext<'_>) -> Result<String, ServiceFault> {
    let range = input(context)?;
    let mut bytes = Vec::new();
    for offset in 0..range.size {
        let mut byte = [0];
        context
            .host
            .read(range.address.wrapping_add(offset), &mut byte)
            .map_err(ServiceFault::Host)?;
        if byte[0] == 0 {
            break;
        }
        bytes.push(byte[0]);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}
/// Formats a BIS partition name for logs.
fn bis_partition_name(id: u32) -> String {
    match id {
        0 => "BootPartition1Root",
        10 => "BootPartition2Root",
        20 => "UserDataRoot",
        21 => "BootConfigAndPackage2Part1",
        22 => "BootConfigAndPackage2Part2",
        23 => "BootConfigAndPackage2Part3",
        24 => "BootConfigAndPackage2Part4",
        25 => "BootConfigAndPackage2Part5",
        26 => "BootConfigAndPackage2Part6",
        27 => "CalibrationBinary",
        28 => "CalibrationFile",
        29 => "SafeMode",
        30 => "User",
        31 => "System",
        32 => "SystemProperEncryption",
        33 => "SystemProperPartition",
        34 => "SignedSystemPartitionOnSafeMode",
        35 => "DeviceTreeBlob",
        36 => "System0",
        other => return (other as i32).to_string(),
    }
    .to_owned()
}
