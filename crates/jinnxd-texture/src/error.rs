use std::fmt;

/// Invalid host input or geometry outside the implemented texture boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    InvalidGeometry,
    UnsupportedGeometry,
    SizeOverflow,
    AllocationFailed,
    CoordinateOutOfRange,
    BufferTooSmall { required: usize, actual: usize },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry => f.write_str("invalid texture geometry"),
            Self::UnsupportedGeometry => f.write_str("unsupported texture geometry"),
            Self::SizeOverflow => f.write_str("texture size exceeds host addressable storage"),
            Self::AllocationFailed => f.write_str("texture metadata allocation failed"),
            Self::CoordinateOutOfRange => f.write_str("texture coordinate is out of range"),
            Self::BufferTooSmall { required, actual } => {
                write!(f, "texture buffer needs {required} bytes, has {actual}")
            }
        }
    }
}
impl std::error::Error for LayoutError {}
