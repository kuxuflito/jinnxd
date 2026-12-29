// Fixed-size guest time-zone rules, independent of the host time-zone database.
const CONVERSION: u32 = (903 << 9) | 116;
const NOT_FOUND: u32 = (200 << 9) | 116;
const ATS: usize = 16;
const TYPES: usize = 8016;
const TTIS: usize = 9016;
const CHARS: usize = 11064;
const DEFAULT: usize = 11576;
const REPEAT: i64 = 12_622_780_800;
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TimeZoneError {
    Result(u32),
    Native(&'static str),
}
impl From<u32> for TimeZoneError {
    fn from(code: u32) -> Self {
        Self::Result(code)
    }
}
impl std::fmt::Display for TimeZoneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Result(code) => write!(f, "time result {code:#x}"),
            Self::Native(message) => f.write_str(message),
        }
    }
}
impl std::error::Error for TimeZoneError {}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TimeZoneRule {
    wire: Vec<u8>,
}
impl Default for TimeZoneRule {
    fn default() -> Self {
        Self {
            wire: vec![0; 0x4000],
        }
    }
}
fn i32le(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn i64le(bytes: &[u8], offset: usize) -> i64 {
    i64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn put32(bytes: &mut [u8], offset: usize, value: i32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468
}
fn leap(year: i64) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}
fn month_days(year: i64, month: usize) -> i64 {
    [
        31,
        if leap(year) { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ][month]
}
impl TimeZoneRule {
    pub fn parse(binary: &[u8]) -> Result<Self, TimeZoneError> {
        let mut rule = Self::default();
        rule.parse_into(binary)?;
        Ok(rule)
    }
    pub fn parse_into(&mut self, binary: &[u8]) -> Result<(), TimeZoneError> {
        self.wire.fill(0);
        if binary.len() < 44 {
            return Err(CONVERSION.into());
        }
        let count = |offset| i32::from_be_bytes(binary[offset..offset + 4].try_into().unwrap());
        let (gmt, std, leaps, times, types, chars) = (
            count(20),
            count(24),
            count(28),
            count(32),
            count(36),
            count(40),
        );
        if !(0..50).contains(&leaps)
            || !(1..128).contains(&types)
            || !(0..1000).contains(&times)
            || !(0..50).contains(&chars)
            || (std != 0 && std != types)
            || (gmt != 0 && gmt != types)
        {
            return Err(CONVERSION.into());
        }
        let required = times * 9 + types * 6 + chars + leaps * 12 + std + gmt;
        if binary.len() - 44 < required as usize {
            return Err(CONVERSION.into());
        }
        put32(&mut self.wire, 0, times);
        put32(&mut self.wire, 4, types);
        put32(&mut self.wire, 8, chars);
        let mut pos = 44;
        let mut retained = 0usize;
        for i in 0..times as usize {
            let time = i64::from_be_bytes(binary[pos..pos + 8].try_into().unwrap());
            pos += 8;
            self.wire[TYPES + i] = 1;
            if retained != 0 && time <= i64le(&self.wire, ATS + (retained - 1) * 8) {
                if time < i64le(&self.wire, ATS + (retained - 1) * 8) {
                    return Err(CONVERSION.into());
                }
                self.wire[TYPES + i - 1] = 0;
                retained -= 1;
            }
            self.wire[ATS + retained * 8..ATS + retained * 8 + 8]
                .copy_from_slice(&time.to_le_bytes());
            retained += 1;
        }
        retained = 0;
        for i in 0..times as usize {
            let kind = binary[pos];
            pos += 1;
            if i32::from(kind) >= types {
                return Err(CONVERSION.into());
            }
            if self.wire[TYPES + i] != 0 {
                self.wire[TYPES + retained] = kind;
                retained += 1;
            }
        }
        put32(&mut self.wire, 0, retained as i32);
        for i in 0..types as usize {
            let offset = i32::from_be_bytes(binary[pos..pos + 4].try_into().unwrap());
            let dst = binary[pos + 4];
            let abbreviation = binary[pos + 5];
            pos += 6;
            if dst >= 2 || i32::from(abbreviation) >= chars {
                return Err(CONVERSION.into());
            }
            put32(&mut self.wire, TTIS + i * 16, offset);
            self.wire[TTIS + i * 16 + 4] = dst;
            put32(&mut self.wire, TTIS + i * 16 + 8, i32::from(abbreviation));
        }
        self.wire[CHARS..CHARS + chars as usize]
            .copy_from_slice(&binary[pos..pos + chars as usize]);
        pos += chars as usize;
        // Leap records are not skipped; the GMT loop also tests the STD count.
        for field in [12, 13] {
            for i in 0..types as usize {
                if std != 0 {
                    let value = *binary
                        .get(pos)
                        .ok_or(TimeZoneError::Native("time-zone flag span index"))?;
                    pos += 1;
                    if value >= 2 {
                        return Err(CONVERSION.into());
                    }
                    self.wire[TTIS + i * 16 + field] = value;
                }
            }
        }
        if binary.len() - pos > 256 {
            return Err(TimeZoneError::Native(
                "POSIX time-zone name exceeds 256 bytes",
            ));
        }
        self.merge_footer(&binary[pos..])?;
        self.finish()?;
        Ok(())
    }
    fn same_type(&self, left: u8, right: u8) -> Result<bool, TimeZoneError> {
        let l = TTIS + usize::from(left) * 16;
        let r = TTIS + usize::from(right) * 16;
        Ok(self.wire[l..l + 8] == self.wire[r..r + 8]
            && self.wire[l + 12..l + 14] == self.wire[r + 12..r + 14]
            && self.abbreviation(left)? == self.abbreviation(right)?)
    }
    fn abbreviation(&self, kind: u8) -> Result<&[u8], TimeZoneError> {
        let start = CHARS + i32le(&self.wire, TTIS + usize::from(kind) * 16 + 8) as usize;
        let rest = self
            .wire
            .get(start..CHARS + 512)
            .ok_or(TimeZoneError::Native("time-zone abbreviation span index"))?;
        let len = rest
            .iter()
            .position(|byte| *byte == 0)
            .ok_or(TimeZoneError::Native("unterminated time-zone abbreviation"))?;
        Ok(&rest[..len])
    }
    fn finish(&mut self) -> Result<(), TimeZoneError> {
        let count = i32le(&self.wire, 0) as usize;
        let types = i32le(&self.wire, 4) as usize;
        if count > 1 {
            for i in 1..count {
                if self.same_type(self.wire[TYPES + i], self.wire[TYPES])?
                    && i64le(&self.wire, ATS + i * 8).wrapping_sub(i64le(&self.wire, ATS)) == REPEAT
                {
                    self.wire[12] = 1;
                    break;
                }
            }
            for i in (0..count - 1).rev() {
                if self.same_type(self.wire[TYPES + count - 1], self.wire[TYPES + i])?
                    && i64le(&self.wire, ATS + (count - 1) * 8)
                        .wrapping_sub(i64le(&self.wire, ATS + i * 8))
                        == REPEAT
                {
                    self.wire[13] = 1;
                    break;
                }
            }
        }
        let mut default = if self.wire[TYPES..TYPES + count].contains(&0) {
            -1
        } else {
            0
        };
        if default < 0 && count > 0 && self.wire[TTIS + usize::from(self.wire[TYPES]) * 16 + 4] != 0
        {
            default = i32::from(self.wire[TYPES]) - 1;
            while default >= 0 && self.wire[TTIS + default as usize * 16 + 4] != 0 {
                default -= 1;
            }
        }
        if default < 0 {
            default = 0;
            while (default as usize) < types && self.wire[TTIS + default as usize * 16 + 4] != 0 {
                default += 1;
            }
            if default as usize == types {
                default = 0;
            }
        }
        put32(&mut self.wire, DEFAULT, default);
        Ok(())
    }
    pub fn decode(wire: &[u8]) -> Self {
        Self {
            wire: wire.to_vec(),
        }
    }
    pub fn encode(&self) -> &[u8] {
        &self.wire
    }
    fn transition(&self, index: i32) -> Result<i64, TimeZoneError> {
        if !(0..1000).contains(&index) {
            return Err(TimeZoneError::Native("time-zone transition span index"));
        }
        Ok(i64le(&self.wire, ATS + index as usize * 8))
    }
    fn extrapolate(&self, time: i64) -> Result<Option<(i64, i64)>, TimeZoneError> {
        let count = i32le(&self.wire, 0);
        let first = i64le(&self.wire, ATS);
        // Byte 13 enables times before the first transition; byte 12 enables later times.
        if !((self.wire[13] != 0 && time < first)
            || (self.wire[12] != 0 && time > self.transition(count.wrapping_sub(1))?))
        {
            return Ok(None);
        }
        let before = time < first;
        let distance = if before {
            first.wrapping_sub(time)
        } else {
            time.wrapping_sub(self.transition(count.wrapping_sub(1))?)
        };
        let cycles = distance.wrapping_sub(1) / REPEAT + 1;
        let shift = cycles.wrapping_mul(REPEAT);
        let shifted = if before {
            time.wrapping_add(shift)
        } else {
            time.wrapping_sub(shift)
        };
        if shifted < first && shifted > self.transition(count.wrapping_sub(1))? {
            return Err(NOT_FOUND.into());
        }
        let years = cycles.wrapping_mul(400);
        Ok(Some((
            shifted,
            if before { years.wrapping_neg() } else { years },
        )))
    }
    fn calendar(&self, time: i64) -> Result<([i64; 6], [u8; 24]), TimeZoneError> {
        if self.wire.len() != 0x4000 {
            return Err(CONVERSION.into());
        }
        let count = i32le(&self.wire, 0);
        let first = i64le(&self.wire, ATS);
        let at = |index| self.transition(index);
        if let Some((shifted, years)) = self.extrapolate(time)? {
            let (mut calendar, info) = self.calendar(shifted)?;
            calendar[0] = calendar[0].wrapping_add(years);
            return Ok((calendar, info));
        }
        let kind = if count == 0 || time < first {
            i32le(&self.wire, DEFAULT) as usize
        } else {
            let mut low = 1;
            let mut high = count;
            while low < high {
                let mid = (low + high) / 2;
                if time < at(mid)? {
                    high = mid;
                } else {
                    low = mid + 1;
                }
            }
            if !(0..1000).contains(&(low - 1)) {
                return Err(TimeZoneError::Native("time-zone type span index"));
            }
            usize::from(self.wire[TYPES + (low - 1) as usize])
        };
        if kind >= 128 {
            return Err(TimeZoneError::Native("time-zone type span index"));
        }
        let offset = i32le(&self.wire, TTIS + kind * 16);
        // Keep a 64-bit year for leap-day accumulation, but narrow
        // that year to signed 32 bits for every year/month length lookup.
        let mut year = 1970i64;
        let mut time_days = time / 86400;
        let mut seconds = time % 86400;
        let year_days = |year: i64| {
            if leap(i64::from(year as i32)) {
                366
            } else {
                365
            }
        };
        let leap_days =
            |year: i64| year.div_euclid(4) - year.div_euclid(100) + year.div_euclid(400);
        while time_days < 0 || time_days >= year_days(year) {
            let mut delta = time_days / 366;
            if delta == 0 {
                delta = if time_days < 0 { -1 } else { 1 };
            }
            let next = year
                .checked_add(delta)
                .ok_or(TimeZoneError::Result((902 << 9) | 116))?;
            time_days -= (next - year) * 365 + leap_days(next - 1) - leap_days(year - 1);
            year = next;
        }
        let mut day_of_year = time_days;
        seconds += i64::from(offset);
        day_of_year += seconds.div_euclid(86400);
        seconds = seconds.rem_euclid(86400);
        while day_of_year < 0 {
            year = year
                .checked_sub(1)
                .ok_or(TimeZoneError::Result((902 << 9) | 116))?;
            day_of_year += year_days(year);
        }
        while day_of_year >= year_days(year) {
            day_of_year -= year_days(year);
            year = year
                .checked_add(1)
                .ok_or(TimeZoneError::Result((902 << 9) | 116))?;
        }
        let mut info = [0; 24];
        let weekday = (4 + ((year - 1970) % 7) + leap_days(year - 1) - leap_days(1969)
            + day_of_year)
            .rem_euclid(7);
        info[..4].copy_from_slice(&(weekday as u32).to_le_bytes());
        info[4..8].copy_from_slice(&(day_of_year as u32).to_le_bytes());
        let mut month = 0usize;
        let mut day = day_of_year;
        while day >= month_days(i64::from(year as i32), month) {
            day -= month_days(i64::from(year as i32), month);
            month += 1;
        }
        let abbreviation = self.abbreviation(kind as u8)?;
        let len = abbreviation.len().min(8);
        info[8..8 + len].copy_from_slice(&abbreviation[..len]);
        info[16] = self.wire[TTIS + kind * 16 + 4];
        info[20..].copy_from_slice(&offset.to_le_bytes());
        Ok((
            [
                year,
                month as i64,
                day + 1,
                seconds / 3600,
                seconds / 60 % 60,
                seconds % 60,
            ],
            info,
        ))
    }
    pub fn to_calendar(&self, time: i64) -> Result<[u8; 32], TimeZoneError> {
        let (calendar, info) = self.calendar(time)?;
        let mut result = [0; 32];
        result[..2].copy_from_slice(&(calendar[0] as i16).to_le_bytes());
        result[2] = (calendar[1] + 1) as u8;
        for i in 2..6 {
            result[i + 1] = calendar[i] as u8;
        }
        result[8..].copy_from_slice(&info);
        Ok(result)
    }
    pub fn to_posix(&self, calendar: &[u8]) -> Result<i64, TimeZoneError> {
        if calendar.len() < 8 {
            return Err(CONVERSION.into());
        }
        let mut target = [
            i64::from(i16::from_le_bytes(calendar[..2].try_into().unwrap())),
            i64::from((calendar[2] as i8).wrapping_sub(1)),
            i64::from(calendar[3] as i8),
            i64::from(calendar[4] as i8),
            i64::from(calendar[5] as i8),
            i64::from(calendar[6] as i8),
        ];
        target[3] += target[4].div_euclid(60);
        target[4] = target[4].rem_euclid(60);
        target[2] += target[3].div_euclid(24);
        target[3] = target[3].rem_euclid(24);
        target[0] += target[1].div_euclid(12);
        target[1] = target[1].rem_euclid(12);
        let mut year = target[0] + 1900;
        let mut day = target[2];
        while day <= 0 {
            year -= 1;
            day += if leap(year + i64::from(target[1] > 1)) {
                366
            } else {
                365
            };
        }
        while day > 366 {
            day -= if leap(year + i64::from(target[1] > 1)) {
                366
            } else {
                365
            };
            year += 1;
        }
        while day > month_days(year, target[1] as usize) {
            day -= month_days(year, target[1] as usize);
            target[1] += 1;
            if target[1] >= 12 {
                target[1] = 0;
                year += 1;
            }
        }
        target[0] = year - 1900;
        target[2] = day;
        let saved = if (0..60).contains(&target[5]) {
            0
        } else if year < 1970 {
            let saved = target[5] - 59;
            target[5] = -59;
            saved
        } else {
            let saved = target[5];
            target[5] = 0;
            saved
        };
        let mut low = i64::MIN;
        let mut high = i64::MAX;
        loop {
            let mut pivot = (low / 2 + high / 2).clamp(low, high);
            let direction = match self.calendar(pivot) {
                Ok((candidate, _)) => candidate.cmp(&target),
                Err(TimeZoneError::Native(message)) => return Err(TimeZoneError::Native(message)),
                Err(TimeZoneError::Result(_)) => {
                    if pivot > 0 {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Less
                    }
                }
            };
            if direction == std::cmp::Ordering::Equal {
                return pivot
                    .checked_add(saved)
                    .ok_or(super::time::OVERFLOW)
                    .map_err(Into::into);
            }
            if pivot == low {
                if pivot == i64::MAX {
                    return Err(NOT_FOUND.into());
                }
                pivot += 1;
                low += 1;
            } else if pivot == high {
                if pivot == i64::MIN {
                    return Err(NOT_FOUND.into());
                }
                pivot -= 1;
                high -= 1;
            }
            if low > high {
                return Err(NOT_FOUND.into());
            }
            if direction == std::cmp::Ordering::Greater {
                high = pivot;
            } else {
                low = pivot;
            }
        }
    }
}
#[derive(Clone, Copy)]
enum TransitionRule {
    Julian(i32, i32),
    Ordinal(i32, i32),
    Month(i32, i32, i32, i32),
}
struct PosixName<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> PosixName<'a> {
    fn byte(&self) -> Result<u8, TimeZoneError> {
        self.bytes
            .get(self.position)
            .copied()
            .ok_or(TimeZoneError::Native("POSIX name span index"))
    }
    fn number(&mut self, min: i32, max: i32) -> Result<Option<i32>, TimeZoneError> {
        if self.position >= self.bytes.len() {
            return Ok(None);
        }
        let mut number = 0i32;
        if !self.byte()?.is_ascii_digit() {
            return Ok(None);
        }
        loop {
            number = number
                .wrapping_mul(10)
                .wrapping_add(i32::from(self.byte()? - b'0'));
            if number > max {
                return Ok(None);
            }
            self.position += 1;
            if self.position >= self.bytes.len() {
                return Ok(None);
            }
            if !self.byte()?.is_ascii_digit() {
                break;
            }
        }
        Ok((number >= min).then_some(number))
    }
    fn offset(&mut self) -> Result<Option<i32>, TimeZoneError> {
        if self.position >= self.bytes.len() {
            return Ok(None);
        }
        let negative = self.byte()? == b'-';
        if matches!(self.byte()?, b'-' | b'+') {
            self.position += 1;
        }
        let Some(hours) = self.number(0, 167)? else {
            return Ok(None);
        };
        let mut seconds = hours * 3600;
        if self.byte()? == b':' {
            self.position += 1;
            let Some(minutes) = self.number(0, 59)? else {
                return Ok(None);
            };
            seconds += minutes * 60;
            if self.byte()? == b':' {
                self.position += 1;
                let Some(value) = self.number(0, 60)? else {
                    return Ok(None);
                };
                seconds += value;
            }
        }
        Ok(Some(if negative { -seconds } else { seconds }))
    }
    fn name(&mut self, daylight: bool) -> Result<Option<(usize, usize)>, TimeZoneError> {
        let quoted = self.byte()? == b'<';
        if quoted {
            self.position += 1;
        }
        let start = self.position;
        while self.byte()? != 0
            && if quoted {
                self.byte()? != b'>'
            } else {
                !self.byte()?.is_ascii_digit() && !matches!(self.byte()?, b',' | b'-' | b'+')
            }
        {
            self.position += 1;
        }
        if quoted && self.byte()? != b'>' {
            return Ok(None);
        }
        // Use the absolute cursor as the unquoted daylight-name length.
        let length = if daylight && !quoted {
            self.position
        } else {
            self.position - start
        };
        if quoted {
            self.position += 1;
        }
        if length == 0 {
            return Ok(None);
        }
        Ok(Some((start, length)))
    }
    fn rule(&mut self) -> Result<Option<TransitionRule>, TimeZoneError> {
        let mut kind = self.byte()?;
        let mut month = 0;
        let mut week = 0;
        let day = if kind == b'J' {
            self.position += 1;
            let Some(day) = self.number(1, 365)? else {
                return Ok(None);
            };
            day
        } else if kind == b'M' {
            self.position += 1;
            let Some(value) = self.number(1, 12)? else {
                return Ok(None);
            };
            month = value;
            let dot = self.byte()?;
            self.position += 1;
            if dot != b'.' {
                return Ok(None);
            }
            let Some(value) = self.number(1, 5)? else {
                return Ok(None);
            };
            week = value;
            let dot = self.byte()?;
            self.position += 1;
            if dot != b'.' {
                return Ok(None);
            }
            let Some(day) = self.number(0, 6)? else {
                return Ok(None);
            };
            day
        } else if kind.is_ascii_digit() {
            kind = b'D';
            let Some(day) = self.number(0, 365)? else {
                return Ok(None);
            };
            day
        } else {
            return Ok(None);
        };
        let time = if self.byte()? == b'/' {
            self.position += 1;
            let Some(time) = self.offset()? else {
                return Ok(None);
            };
            time
        } else {
            7200
        };
        Ok(Some(match kind {
            b'J' => TransitionRule::Julian(day, time),
            b'M' => TransitionRule::Month(month, week, day, time),
            _ => TransitionRule::Ordinal(day, time),
        }))
    }
}
impl TransitionRule {
    fn seconds(self, year: i64, offset: i32) -> i64 {
        let (days, time) = match self {
            Self::Julian(day, time) => (
                i64::from(day - 1) + i64::from(leap(year) && day >= 60),
                time,
            ),
            Self::Ordinal(day, time) => (i64::from(day), time),
            Self::Month(month, week, day, time) => {
                let weekday = (days_from_civil(year, i64::from(month), 1) + 4).rem_euclid(7);
                let mut d = (i64::from(day) - weekday).rem_euclid(7);
                for _ in 1..week {
                    if d + 7 >= month_days(year, (month - 1) as usize) {
                        break;
                    }
                    d += 7;
                }
                let prior: i64 = (0..month - 1).map(|m| month_days(year, m as usize)).sum();
                (prior + d, time)
            }
        };
        days * 86400 + i64::from(time) + i64::from(offset)
    }
}
impl TimeZoneRule {
    fn posix(name: &[u8]) -> Result<Option<Self>, TimeZoneError> {
        let mut parser = PosixName {
            bytes: name,
            position: 0,
        };
        let Some(standard) = parser.name(false)? else {
            return Ok(None);
        };
        let Some(std_offset) = parser.offset()? else {
            return Ok(None);
        };
        let mut chars = standard.1 + 1;
        if chars > 512 {
            return Ok(None);
        }
        let mut rule = Self::default();
        let mut daylight_name = None;
        if parser.byte()? == 0 {
            put32(&mut rule.wire, 4, 1);
            put32(&mut rule.wire, TTIS, -std_offset);
        } else {
            let Some(daylight) = parser.name(true)? else {
                return Ok(None);
            };
            chars += daylight.1 + 1;
            if chars > 512 {
                return Ok(None);
            }
            daylight_name = Some(daylight);
            let dst_offset = if !matches!(parser.byte()?, 0 | b',' | b';') {
                let Some(offset) = parser.offset()? else {
                    return Ok(None);
                };
                offset
            } else {
                std_offset - 3600
            };
            // The default-rule span has no terminating NUL.
            if parser.byte()? == 0 {
                parser = PosixName {
                    bytes: b",M4.1.0,M10.5.0",
                    position: 0,
                };
            }
            if matches!(parser.byte()?, b',' | b';') {
                parser.position += 1;
                let Some(start) = parser.rule()? else {
                    return Ok(None);
                };
                let separator = parser.byte()?;
                parser.position += 1;
                if separator != b',' {
                    return Ok(None);
                }
                let Some(end) = parser.rule()? else {
                    return Ok(None);
                };
                if parser.byte()? != 0 {
                    return Ok(None);
                }
                put32(&mut rule.wire, 4, 2);
                put32(&mut rule.wire, TTIS, -dst_offset);
                rule.wire[TTIS + 4] = 1;
                put32(&mut rule.wire, TTIS + 8, (standard.1 + 1) as i32);
                put32(&mut rule.wire, TTIS + 16, -std_offset);
                let mut count = 0;
                let mut year = 1770i64;
                let mut limit = 2171i64;
                while year < limit {
                    let mut start_time = start.seconds(year, std_offset);
                    let mut end_time = end.seconds(year, dst_offset);
                    let reversed = end_time < start_time;
                    if reversed {
                        std::mem::swap(&mut start_time, &mut end_time);
                    }
                    let year_seconds = if leap(year) { 366 * 86400 } else { 365 * 86400 };
                    if reversed
                        || (start_time < end_time
                            && end_time - start_time
                                < year_seconds + i64::from(std_offset - dst_offset))
                    {
                        if count > 998 {
                            break;
                        }
                        let jan = days_from_civil(year, 1, 1) * 86400;
                        for (time, kind) in [
                            (start_time, u8::from(reversed)),
                            (end_time, u8::from(!reversed)),
                        ] {
                            rule.wire[ATS + count * 8..ATS + count * 8 + 8]
                                .copy_from_slice(&(jan + time).to_le_bytes());
                            rule.wire[TYPES + count] = kind;
                            count += 1;
                        }
                        limit = year + 401;
                    }
                    year += 1;
                }
                put32(&mut rule.wire, 0, count as i32);
                if count == 0 {
                    put32(&mut rule.wire, 4, 1);
                } else if year - 1770 > 400 {
                    rule.wire[12] = 1;
                    rule.wire[13] = 1;
                }
            } else {
                if parser.byte()? == 0 {
                    return Ok(None);
                }
                // Accept an otherwise unrecognized suffix with two static types.
                put32(&mut rule.wire, 4, 2);
                put32(&mut rule.wire, TTIS, -std_offset);
                put32(&mut rule.wire, TTIS + 16, -dst_offset);
                rule.wire[TTIS + 20] = 1;
                put32(&mut rule.wire, TTIS + 24, (standard.1 + 1) as i32);
            }
        }
        let standard_bytes = name
            .get(standard.0..standard.0 + standard.1)
            .ok_or(TimeZoneError::Native("POSIX standard name span"))?;
        rule.wire[CHARS..CHARS + standard.1].copy_from_slice(standard_bytes);
        if let Some((start, length)) = daylight_name {
            let bytes = name
                .get(start..start + length)
                .ok_or(TimeZoneError::Native("POSIX daylight name span"))?;
            rule.wire[CHARS + standard.1 + 1..CHARS + chars - 1].copy_from_slice(bytes);
        }
        put32(&mut rule.wire, 8, chars as i32);
        Ok(Some(rule))
    }
    fn merge_footer(&mut self, footer: &[u8]) -> Result<(), TimeZoneError> {
        if footer.len() <= 2
            || footer[0] != b'\n'
            || footer[footer.len() - 1] != b'\n'
            || i32le(&self.wire, 4) + 2 > 128
        {
            return Ok(());
        }
        let mut name = [0; 255];
        name[..footer.len() - 2].copy_from_slice(&footer[1..footer.len() - 1]);
        let Some(mut temp) = Self::posix(&name)? else {
            return Ok(());
        };
        let types = i32le(&temp.wire, 4) as usize;
        let mut chars = i32le(&self.wire, 8) as usize;
        let mut abbreviations = 0;
        for i in 0..types {
            let abbreviation = temp.abbreviation(i as u8)?.to_vec();
            let found = (0..chars).find(|&j| {
                let rest = &self.wire[CHARS + j..CHARS + 512];
                rest.iter()
                    .position(|&b| b == 0)
                    .is_some_and(|len| rest[..len] == abbreviation)
            });
            let at = found.unwrap_or(chars);
            if found.is_some() {
                abbreviations += 1;
            } else if at + abbreviation.len() < 50 {
                self.wire[CHARS + at..CHARS + at + abbreviation.len()]
                    .copy_from_slice(&abbreviation);
                chars = at + abbreviation.len() + 1;
                abbreviations += 1;
            }
            if found.is_some() || at + abbreviation.len() < 50 {
                put32(&mut temp.wire, TTIS + i * 16 + 8, at as i32);
            }
        }
        if abbreviations == types {
            put32(&mut self.wire, 8, chars as i32);
            let mut count = i32le(&self.wire, 0) as usize;
            while count > 1 && self.wire[TYPES + count - 1] == self.wire[TYPES + count - 2] {
                count -= 1;
            }
            let base = i32le(&self.wire, 4) as usize;
            let temporary_count = i32le(&temp.wire, 0) as usize;
            let start = (0..temporary_count)
                .find(|&i| {
                    count == 0
                        || i64le(&self.wire, ATS + (count - 1) * 8) < i64le(&temp.wire, ATS + i * 8)
                })
                .unwrap_or(temporary_count);
            for i in start..temporary_count {
                let time = i64le(&temp.wire, ATS + i * 8);
                if count < 1000 {
                    self.wire[ATS + count * 8..ATS + count * 8 + 8]
                        .copy_from_slice(&time.to_le_bytes());
                    self.wire[TYPES + count] = base as u8 + temp.wire[TYPES + i];
                    count += 1;
                }
            }
            self.wire[TTIS + base * 16..TTIS + (base + types) * 16]
                .copy_from_slice(&temp.wire[TTIS..TTIS + types * 16]);
            put32(&mut self.wire, 4, (base + types) as i32);
            put32(&mut self.wire, 0, count as i32);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parser_uses_eight_byte_transitions_and_calendar_offsets() {
        let mut binary = vec![0u8; 44];
        binary[32..36].copy_from_slice(&1i32.to_be_bytes());
        binary[36..40].copy_from_slice(&2i32.to_be_bytes());
        binary[40..44].copy_from_slice(&8i32.to_be_bytes());
        binary.extend(3600i64.to_be_bytes());
        binary.push(1);
        binary.extend(0i32.to_be_bytes());
        binary.extend([0, 0]);
        binary.extend(3600i32.to_be_bytes());
        binary.extend([1, 4]);
        binary.extend(b"UTC\0DST\0");
        let rule = TimeZoneRule::parse(&binary).unwrap();
        let before = rule.to_calendar(3599).unwrap();
        assert_eq!(&before[..7], &[0xb2, 7, 1, 1, 0, 59, 59]);
        assert_eq!(&before[8..12], &4u32.to_le_bytes());
        assert_eq!(&before[16..20], b"UTC\0");
        let after = rule.to_calendar(3600).unwrap();
        assert_eq!(&after[..7], &[0xb2, 7, 1, 1, 2, 0, 0]);
        assert_eq!(after[24], 1);
        assert_eq!(&after[28..32], &3600i32.to_le_bytes());
        let roundtrip = rule.to_posix(&after[..8]).unwrap();
        assert_eq!(roundtrip, 3600);
    }
    #[test]
    fn calendar_narrows_year_for_month_lengths_at_large_posix_times() {
        let calendar = TimeZoneRule::default()
            .to_calendar(135_536_080_908_960_000)
            .unwrap();
        assert_eq!(&calendar[..7], &[0x34, 8, 3, 1, 0, 0, 0]);
        assert_eq!(&calendar[12..16], &59u32.to_le_bytes());
    }
    #[test]
    fn timezone_rejects_excess_counts_and_converts_default_rule() {
        let mut binary = vec![0; 44];
        binary[36..40].copy_from_slice(&128i32.to_be_bytes());
        assert_eq!(
            TimeZoneRule::parse(&binary),
            Err(TimeZoneError::Result((903 << 9) | 116))
        );
        let calendar = TimeZoneRule::default().to_calendar(-1).unwrap();
        assert_eq!(&calendar[..7], &[0xb1, 7, 12, 31, 23, 59, 59]);
        assert_eq!(calendar[24], 0);
    }
}

#[cfg(test)]
mod footer_tests {
    use super::*;
    fn binary(footer: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0; 44];
        bytes[36..40].copy_from_slice(&1i32.to_be_bytes());
        bytes[40..44].copy_from_slice(&4i32.to_be_bytes());
        bytes.extend(0i32.to_be_bytes());
        bytes.extend([0, 0]);
        bytes.extend(b"OLD\0");
        bytes.push(b'\n');
        bytes.extend(footer);
        bytes.push(b'\n');
        bytes
    }
    #[test]
    fn invalid_long_daylight_footer_skips_name_copy() {
        let mut footer = vec![b'A'; 150];
        footer.extend(b"0D,X");
        let rule = TimeZoneRule::parse(&binary(&footer)).unwrap();
        assert_eq!(i32le(rule.encode(), 4), 1);
        assert_eq!(&rule.encode()[CHARS..CHARS + 4], b"OLD\0");
    }
    #[test]
    fn posix_merge_appends_suffix_despite_overlapping_years() {
        let rule = TimeZoneRule::parse(&binary(b"<STD>0<DST>,J365/167,J1/-167")).unwrap();
        assert_eq!(i32le(rule.encode(), 0), 1000);
        assert!(i64le(rule.encode(), ATS + 2 * 8) < i64le(rule.encode(), ATS + 8));
        assert_eq!(&rule.encode()[TYPES..TYPES + 4], &[2, 1, 2, 1]);
    }
    #[test]
    fn posix_standard_type_keeps_transitionless_default() {
        let rule = TimeZoneRule::parse(&binary(b"<NEW>-2")).unwrap();
        assert_eq!(i32le(rule.encode(), 4), 2);
        assert_eq!(i32le(rule.encode(), TTIS + 16), 7200);
        assert_eq!(&rule.encode()[CHARS..CHARS + 8], b"OLD\0NEW\0");
        let calendar = rule.to_calendar(0).unwrap();
        assert_eq!(calendar[4], 0);
        assert_eq!(&calendar[16..20], b"OLD\0");
    }
    #[test]
    fn posix_dst_transitions_repeat_every_400_years() {
        let rule = TimeZoneRule::parse(&binary(b"<STD>0<DST>,M3.2.0/2,M11.1.0/2")).unwrap();
        let winter = rule.to_calendar(1_704_067_200).unwrap(); // 2024-01-01 UTC
        let summer = rule.to_calendar(1_719_792_000).unwrap(); // 2024-07-01 UTC
        assert_eq!(winter[24], 0);
        assert_eq!(&winter[16..20], b"STD\0");
        assert_eq!(summer[24], 1);
        assert_eq!(summer[4], 1);
        assert_eq!(&summer[16..20], b"DST\0");
        let repeated = rule.to_calendar(1_719_792_000 + REPEAT * 2).unwrap();
        assert_eq!(i16::from_le_bytes(repeated[..2].try_into().unwrap()), 2824);
        assert_eq!(repeated[24], 1);
        assert_eq!(repeated[4], 1);
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;
    fn binary(times: i32, std: i32, gmt: i32) -> Vec<u8> {
        let mut bytes = vec![0; 44];
        bytes[20..24].copy_from_slice(&gmt.to_be_bytes());
        bytes[24..28].copy_from_slice(&std.to_be_bytes());
        bytes[32..36].copy_from_slice(&times.to_be_bytes());
        bytes[36..40].copy_from_slice(&1i32.to_be_bytes());
        bytes[40..44].copy_from_slice(&1i32.to_be_bytes());
        bytes
    }
    #[test]
    fn std_gmt_flag_counts_and_overlong_footer_are_native_faults() {
        let mut bytes = binary(0, 1, 0);
        bytes.extend([0; 6]);
        bytes.extend([0, 0]);
        assert!(matches!(
            TimeZoneRule::parse(&bytes),
            Err(TimeZoneError::Native(_))
        ));
        let mut bytes = binary(0, 0, 0);
        bytes.extend([0; 7]);
        bytes.extend([0; 257]);
        let result = std::panic::catch_unwind(|| TimeZoneRule::parse(&bytes));
        assert!(matches!(result, Ok(Err(TimeZoneError::Native(_)))));
    }
    #[test]
    fn guest_rule_counts_types_and_abbreviations_keep_native_faults() {
        let mut wire = vec![0; 0x4000];
        put32(&mut wire, 0, 1001);
        assert!(matches!(
            TimeZoneRule::decode(&wire).to_calendar(0),
            Err(TimeZoneError::Native(_))
        ));
        put32(&mut wire, 0, 0);
        put32(&mut wire, DEFAULT, 128);
        assert!(matches!(
            TimeZoneRule::decode(&wire).to_calendar(0),
            Err(TimeZoneError::Native(_))
        ));
        put32(&mut wire, DEFAULT, 0);
        wire[CHARS..CHARS + 512].fill(b'A');
        assert!(matches!(
            TimeZoneRule::decode(&wire).to_calendar(0),
            Err(TimeZoneError::Native(_))
        ));
    }
    #[test]
    fn oversized_transition_count_needs_span_access_to_fault() {
        let mut wire = vec![0; 0x4000];
        put32(&mut wire, 0, 1001);
        let calendar = TimeZoneRule::decode(&wire).to_calendar(-1).unwrap();
        assert_eq!(&calendar[..7], &[0xb1, 7, 12, 31, 23, 59, 59]);
    }
    #[test]
    fn shift_guard_checks_first_before_reading_last_transition() {
        let mut wire = vec![0; 0x4000];
        put32(&mut wire, 4, 1);
        put32(&mut wire, 8, 1);
        wire[12] = 1;
        wire[13] = 1;
        wire[ATS..ATS + 8].copy_from_slice(&5i64.to_le_bytes());
        // The earlier-time branch skips the invalid last transition index.
        assert_eq!(
            TimeZoneRule::decode(&wire).extrapolate(1).unwrap(),
            Some((12_622_780_801, -400))
        );
        wire[12] = 0;
        wire[ATS..ATS + 8].copy_from_slice(&i64::MAX.to_le_bytes());
        // With the later-time branch disabled, the shifted comparison reads that index.
        assert!(matches!(
            TimeZoneRule::decode(&wire).extrapolate(1),
            Err(TimeZoneError::Native(_))
        ));
    }
    #[test]
    fn shift_guard_rejects_wrap_before_calendar_recursion() {
        let mut wire = vec![0; 0x4000];
        put32(&mut wire, 0, 2);
        wire[13] = 1;
        wire[ATS..ATS + 8].copy_from_slice(&i64::MAX.to_le_bytes());
        wire[ATS + 8..ATS + 16].copy_from_slice(&i64::MIN.to_le_bytes());
        // The shift wraps to -9223372031393142015, between reversed bounds.
        assert_eq!(
            TimeZoneRule::decode(&wire).extrapolate(1),
            Err(TimeZoneError::Result(NOT_FOUND))
        );
    }
    #[test]
    fn duplicate_transitions_keep_scratch_type_tail_in_wire_rule() {
        let mut bytes = binary(2, 0, 0);
        bytes.extend(42i64.to_be_bytes());
        bytes.extend(42i64.to_be_bytes());
        bytes.extend([0, 0]);
        bytes.extend([0; 7]);
        let rule = TimeZoneRule::parse(&bytes).unwrap();
        assert_eq!(i32le(rule.encode(), 0), 1);
        assert_eq!(rule.encode()[TYPES], 0);
        assert_eq!(rule.encode()[TYPES + 1], 1);
    }
}
