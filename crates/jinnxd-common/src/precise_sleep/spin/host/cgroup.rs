//! The PAL's literal current-cgroup lookup; failure leaves affinity unchanged.
use std::{ffi::OsStr, fs, os::unix::ffi::OsStrExt};

pub(super) fn single_cpu_quota() -> Option<bool> {
    let v2 = version()?;
    let mounts = fs::read("/proc/self/mountinfo").ok()?;
    let (root, mount) = hierarchy_mount(&mounts, v2)?;
    let groups = fs::read("/proc/self/cgroup").ok()?;
    let group = group_path(&groups, v2)?;
    let mut path = current_path(root, mount, group);
    let mut read = |name: &[u8]| {
        let end = path.len();
        path.extend_from_slice(name);
        let value = fs::read(OsStr::from_bytes(&path)).ok();
        path.truncate(end);
        value
    };
    let (quota, period) = if v2 {
        let value = read(b"/cpu.max")?;
        let line = c_bytes(value.split_inclusive(|b| *b == b'\n').next()?);
        // PAL strtok_r uses a literal space delimiter, not C whitespace.
        let mut fields = line.split(|b| *b == b' ').filter(|v| !v.is_empty());
        let quota = fields.next()?;
        let period = fields.next()?;
        if quota == b"max" {
            return None;
        }
        (number(quota)?, number(period)?)
    } else {
        let quota = number(&read(b"/cpu.cfs_quota_us")?)?;
        if quota <= 0 {
            return None;
        }
        let period = number(&read(b"/cpu.cfs_period_us")?)?;
        if period <= 0 {
            return None;
        }
        (quota, period)
    };
    if quota <= period {
        return Some(true);
    }
    let count = quota as f64 / period as f64 + 0.999_999_999;
    if count <= -1.0 {
        // Its truncated value has no defined C unsigned conversion.
        return None;
    }
    Some(count < f64::from(u32::MAX) && count as u32 == 1)
}

#[expect(
    unsafe_code,
    reason = "the cgroup filesystem version is identified through native statfs"
)]
fn version() -> Option<bool> {
    // SAFETY: statfs fills the local output before it is read on success;
    // the input is a static, NUL-terminated path and no pointer is retained.
    unsafe {
        let mut stats = std::mem::MaybeUninit::<libc::statfs>::uninit();
        if libc::statfs(c"/sys/fs/cgroup".as_ptr(), stats.as_mut_ptr()) != 0 {
            return None;
        }
        Some(stats.assume_init().f_type == 0x6367_7270)
    }
}

fn hierarchy_mount(mounts: &[u8], v2: bool) -> Option<(&[u8], &[u8])> {
    let mut selected = None;
    for line in mounts.split_inclusive(|b| *b == b'\n') {
        let line = c_bytes(line);
        let Some(separator) = line.windows(3).position(|v| v == b" - ") else {
            break;
        };
        let mut tail = tokens(&line[separator + 3..]);
        let (Some(kind), Some(_), Some(options)) = (tail.next(), tail.next(), tail.next()) else {
            break;
        };
        if kind.starts_with(b"cgroup") && (v2 || options.split(|b| *b == b',').any(|v| v == b"cpu"))
        {
            let mut head = tokens(line);
            let (Some(root), Some(mount)) = (head.nth(3), head.next()) else {
                break;
            };
            // The PAL overwrites its output for every match, retaining the last.
            selected = Some((root, mount));
        }
    }
    selected
}

fn group_path(groups: &[u8], v2: bool) -> Option<&[u8]> {
    for line in groups.split_inclusive(|b| *b == b'\n') {
        let line = c_bytes(line);
        if v2 {
            if let Some(path) = line.strip_prefix(b"0::")
                && let Some(path) = tokens(path).next()
            {
                return Some(path);
            }
        } else {
            let mut fields = line.splitn(3, |b| *b == b':');
            let id = fields.next()?;
            let controllers = fields.next()?;
            let path = tokens(fields.next()?).next()?;
            // A failed v1 scanset aborts discovery, including empty fields.
            if id.is_empty() || controllers.is_empty() {
                return None;
            }
            if controllers.split(|b| *b == b',').any(|v| v == b"cpu") {
                return Some(path);
            }
        }
    }
    None
}

fn current_path(root: &[u8], mount: &[u8], group: &[u8]) -> Vec<u8> {
    let prefix = if root.len() != 1 && group.starts_with(root) {
        root.len()
    } else {
        0
    };
    let mut path = Vec::with_capacity(mount.len() + group.len() - prefix);
    path.extend_from_slice(mount);
    // Literal byte prefix, even when it is not a path-component boundary.
    path.extend_from_slice(&group[prefix..]);
    path
}

fn c_bytes(value: &[u8]) -> &[u8] {
    &value[..value.iter().position(|b| *b == 0).unwrap_or(value.len())]
}
fn whitespace(value: u8) -> bool {
    value == b' ' || (b'\t'..=b'\r').contains(&value)
}
fn tokens(value: &[u8]) -> impl Iterator<Item = &[u8]> {
    c_bytes(value)
        .split(|b| whitespace(*b))
        .filter(|v| !v.is_empty())
}
fn number(value: &[u8]) -> Option<i64> {
    let value = c_bytes(value.split_inclusive(|b| *b == b'\n').next()?);
    let mut digits = value
        .iter()
        .copied()
        .skip_while(|b| whitespace(*b))
        .peekable();
    let negative = digits.peek() == Some(&b'-');
    if negative || digits.peek() == Some(&b'+') {
        digits.next();
    }
    let mut count = 0;
    let mut number = 0i64;
    for digit in digits.take_while(u8::is_ascii_digit) {
        let digit = i64::from(digit - b'0');
        number = number.checked_mul(10)?;
        number = if negative {
            number.checked_sub(digit)?
        } else {
            number.checked_add(digit)?
        };
        count += 1;
    }
    (count != 0).then_some(number)
}
