use super::{
    data::CoreData,
    tables::{self, Field},
};
pub(super) struct MiiRandom {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}
impl MiiRandom {
    pub fn new(nanos: u64) -> Self {
        Self {
            x: 123456789,
            y: 362436069,
            z: (nanos >> 32) as u32,
            w: nanos as u32,
        }
    }
    pub fn next(&mut self) -> u32 {
        let t = self.x ^ (self.x << 11);
        self.x = self.y;
        self.y = self.z;
        self.z = self.w;
        self.w = (self.w ^ (self.w >> 19)) ^ (t ^ (t >> 8));
        self.w
    }
    fn below(&mut self, end: u32) -> u32 {
        self.next() % end
    }
    fn range(&mut self, start: u32, end: u32) -> u8 {
        (self.below(1 - start + end) + start) as u8
    }
    fn sample(&mut self, distribution: &[u8]) -> u8 {
        distribution[self.below(distribution.len() as u32) as usize]
    }
    pub fn build(
        &mut self,
        mut age: u32,
        mut gender: u8,
        mut race: u32,
    ) -> Result<CoreData, &'static str> {
        use Field::*;
        if gender == 2 {
            gender = self.below(2) as u8
        }
        if age == 3 {
            age = match self.below(10) {
                8.. => 2,
                4..=7 => 1,
                _ => 0,
            }
        }
        if race == 3 {
            race = match self.below(10) {
                8.. => 0,
                4..=7 => 1,
                _ => 2,
            }
        }
        let axis = if gender == 1 && age == 0 {
            self.below(3) as u8
        } else {
            0
        };
        let index = (3 * age + 9 * u32::from(gender) + race) as usize;
        let mut core = CoreData([0; 48]);
        for (i, c) in "no name".encode_utf16().enumerate() {
            core.0[28 + i * 2..30 + i * 2].copy_from_slice(&c.to_le_bytes())
        }
        core.set(FacelineType, self.sample(tables::FACELINE[index]));
        core.set(
            FacelineColor,
            self.sample(tables::FACELINE_COLOR[(3 * u32::from(gender) + race) as usize]),
        );
        core.set(
            FacelineWrinkle,
            self.sample(tables::FACELINE_WRINKLE[index]),
        );
        core.set(FacelineMake, self.sample(tables::FACELINE_MAKE[index]));
        core.set(HairType, self.sample(tables::HAIR_TYPE[index]));
        let hair_color = [8, 1, 2, 3, 4, 5, 6, 7]
            [self.sample(tables::HAIR_COLOR[(3 * race + age) as usize]) as usize];
        core.set(HairColor, hair_color);
        core.set(HairFlip, self.below(2) as u8);
        core.set(EyeType, self.sample(tables::EYE_TYPE[index]));
        let (key1, key2) = if gender != 0 { (4, 3) } else { (2, 4) };
        let rotation = (32 - tables::EYE_ROTATE_TABLE[key1] + key2)
            .wrapping_sub(32 - tables::EYE_ROTATE_TABLE[core.value(EyeType) as usize]);
        core.set(
            EyeColor,
            [8, 9, 10, 11, 12, 13][self.sample(tables::EYE_COLOR[race as usize]) as usize],
        );
        core.set(EyeScale, 4);
        core.set(EyeAspect, 3);
        core.set(EyeRotate, rotation);
        core.set(EyeX, 2);
        core.set(EyeY, axis + 12);
        core.set(EyebrowType, self.sample(tables::EYEBROW_TYPE[index]));
        let (key, y) = if race == 2 { (6, 9) } else { (0, 10) };
        let rotation = (32 - tables::EYEBROW_ROTATE_TABLE[key] + 6)
            .wrapping_sub(32 - tables::EYEBROW_ROTATE_TABLE[core.value(EyebrowType) as usize]);
        core.set(EyebrowColor, hair_color);
        core.set(EyebrowScale, 4);
        core.set(EyebrowAspect, 3);
        core.set(EyebrowRotate, rotation);
        core.set(EyebrowX, 2);
        core.set(EyebrowY, axis + y);
        core.set(NoseType, self.sample(tables::NOSE_TYPE[index]));
        core.set(NoseScale, if gender == 1 { 3 } else { 4 });
        core.set(NoseY, axis + 9);
        let mouth_color = if gender == 1 { self.range(0, 4) } else { 0 };
        core.set(MouthType, self.sample(tables::MOUTH_TYPE[index]));
        core.set(MouthColor, [19, 20, 21, 22, 23][mouth_color as usize]);
        core.set(MouthScale, 4);
        core.set(MouthAspect, 3);
        core.set(MouthY, axis + 13);
        core.set(BeardColor, hair_color);
        core.set(MustacheScale, 4);
        if gender == 0 && age != 0 && self.below(10) < 2 {
            let flags = self.below(3);
            core.set(BeardType, if flags & 1 != 0 { self.range(1, 5) } else { 0 });
            core.set(
                MustacheType,
                if flags & 2 != 0 { self.range(1, 5) } else { 0 },
            );
            core.set(MustacheY, 10);
        } else {
            core.set(MustacheType, 0);
            core.set(BeardType, 0);
            core.set(MustacheY, axis + 10)
        }
        let start = self.below(100) as u8;
        let glass = tables::GLASS_TYPE[age as usize];
        let mut kind = 0;
        // Advance while the sampled value is below the threshold. A zero
        // threshold stops the scan; fail if the table ends first.
        while start < glass[kind] {
            kind += 1;
            if kind >= glass.len() {
                return Err("random glass type exceeds value count");
            }
        }
        core.set(GlassType, kind as u8);
        core.set(GlassColor, 8);
        core.set(GlassScale, 4);
        core.set(GlassY, axis + 10);
        core.set(MoleType, 0);
        core.set(MoleScale, 4);
        core.set(MoleX, 2);
        core.set(MoleY, 20);
        core.set(Height, 64);
        core.set(Build, 64);
        core.set(Gender, gender);
        core.set(FavoriteColor, self.range(0, 11));
        core.set(RegionMove, 0);
        core.set(FontRegion, 0);
        core.set(Type, 0);
        Ok(core)
    }
}
