use super::*;

#[derive(Clone, Copy)]
pub(super) struct CubeFace {
    y_major: u32,
    z_major: u32,
    sign: u32,
}

impl Emitter {
    pub(super) fn cube_face(&mut self, direction: [u32; 3]) -> CubeFace {
        let [x, y, z] =
            direction.map(|component| self.comparison_math(spv::GlslStd450Op::FAbs, [component]));
        // Prefers Z over Y and Y over X on equal magnitudes; Vulkan leaves the tie to the
        // implementation.
        let y_major = self
            .b
            .f_ord_greater_than_equal(self.boolean, None, y, x)
            .unwrap();
        let xy = self.cube_select(y_major, y, x);
        let z_major = self
            .b
            .f_ord_greater_than_equal(self.boolean, None, z, xy)
            .unwrap();
        let xy = self.cube_select(y_major, direction[1], direction[0]);
        let major = self.cube_select(z_major, direction[2], xy);
        let zero = self.float_constant(0.0);
        let negative = self
            .b
            .f_ord_less_than(self.boolean, None, major, zero)
            .unwrap();
        let minus_one = self.float_constant(-1.0);
        let one = self.float_constant(1.0);
        let sign = self.cube_select(negative, minus_one, one);
        CubeFace {
            y_major,
            z_major,
            sign,
        }
    }

    fn cube_face_components(&mut self, face: CubeFace, [x, y, z]: [u32; 3]) -> [u32; 3] {
        let xy = self.cube_select(face.y_major, y, x);
        let major = self.cube_select(face.z_major, z, xy);
        let major = self.b.f_mul(self.float, None, major, face.sign).unwrap();
        let signed_z = self.b.f_mul(self.float, None, z, face.sign).unwrap();
        let signed_x = self.b.f_mul(self.float, None, x, face.sign).unwrap();
        let negative_z = self.b.f_negate(self.float, None, signed_z).unwrap();
        let negative_y = self.b.f_negate(self.float, None, y).unwrap();
        let s = self.cube_select(face.y_major, x, negative_z);
        let s = self.cube_select(face.z_major, signed_x, s);
        let t = self.cube_select(face.y_major, signed_z, negative_y);
        let t = self.cube_select(face.z_major, negative_y, t);
        [s, t, major]
    }

    pub(super) fn cube_face_coordinates(
        &mut self,
        face: CubeFace,
        direction: [u32; 3],
    ) -> [u32; 2] {
        let [s, t, major] = self.cube_face_components(face, direction);
        let half = self.float_constant(0.5);
        let scale = self.b.f_div(self.float, None, half, major).unwrap();
        [s, t].map(|component| {
            let projected = self.b.f_mul(self.float, None, component, scale).unwrap();
            self.b.f_add(self.float, None, projected, half).unwrap()
        })
    }

    pub(super) fn cube_face_gradient(
        &mut self,
        face: CubeFace,
        direction: [u32; 3],
        derivative: [u32; 3],
    ) -> [u32; 2] {
        let [s, t, major] = self.cube_face_components(face, direction);
        let [ds, dt, dmajor] = self.cube_face_components(face, derivative);
        let half = self.float_constant(0.5);
        let relative = self.b.f_div(self.float, None, dmajor, major).unwrap();
        let scale = self.b.f_div(self.float, None, half, major).unwrap();
        [(s, ds), (t, dt)].map(|(component, derivative)| {
            let change = self.b.f_mul(self.float, None, component, relative).unwrap();
            let change = self.b.f_sub(self.float, None, derivative, change).unwrap();
            self.b.f_mul(self.float, None, change, scale).unwrap()
        })
    }

    pub(super) fn cube_tap_direction(
        &mut self,
        face: CubeFace,
        coordinates: [u32; 2],
        size: u32,
    ) -> [u32; 3] {
        let direction = self.direction_from_cube_face(face, coordinates);
        // Takes a corner tap from the face its projected direction selects, without averaging
        // the adjacent faces.
        let neighbor = self.cube_face(direction);
        let coordinates = self.cube_face_coordinates(neighbor, direction);
        let half = self.float_constant(0.5);
        let last = self.b.f_sub(self.float, None, size, half).unwrap();
        let coordinates = coordinates.map(|coordinate| {
            let position = self.b.f_mul(self.float, None, coordinate, size).unwrap();
            let texel = self.comparison_math(spv::GlslStd450Op::Floor, [position]);
            let center = self.b.f_add(self.float, None, texel, half).unwrap();
            let center = self.comparison_math(spv::GlslStd450Op::FClamp, [center, half, last]);
            self.b.f_div(self.float, None, center, size).unwrap()
        });
        self.direction_from_cube_face(neighbor, coordinates)
    }

    pub(super) fn direction_from_cube_face(
        &mut self,
        face: CubeFace,
        coordinates: [u32; 2],
    ) -> [u32; 3] {
        let two = self.float_constant(2.0);
        let one = self.float_constant(1.0);
        let [s, t] = coordinates.map(|coordinate| {
            let scaled = self.b.f_mul(self.float, None, coordinate, two).unwrap();
            self.b.f_sub(self.float, None, scaled, one).unwrap()
        });
        let signed_s = self.b.f_mul(self.float, None, s, face.sign).unwrap();
        let signed_t = self.b.f_mul(self.float, None, t, face.sign).unwrap();
        let negative_s = self.b.f_negate(self.float, None, signed_s).unwrap();
        let negative_t = self.b.f_negate(self.float, None, t).unwrap();
        let x = self.cube_select(face.y_major, s, face.sign);
        let x = self.cube_select(face.z_major, signed_s, x);
        let y = self.cube_select(face.y_major, face.sign, negative_t);
        let y = self.cube_select(face.z_major, negative_t, y);
        let z = self.cube_select(face.y_major, signed_t, negative_s);
        let z = self.cube_select(face.z_major, face.sign, z);
        [x, y, z]
    }

    fn cube_select(&mut self, condition: u32, yes: u32, no: u32) -> u32 {
        self.b.select(self.float, None, condition, yes, no).unwrap()
    }
}
