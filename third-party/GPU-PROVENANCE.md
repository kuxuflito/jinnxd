# GPU blend recognition and shader support layout

The following code in `jinnxd-gpu` is derived from Ryubing at
`475615f0431b4995b03c930c5089d20f6f3570e0`:

- `crates/jinnxd-gpu/src/advanced_blend.rs`: blend-microcode recognition and
  its lookup entries derive from
  `src/Ryujinx.Graphics.Gpu/Engine/Threed/Blender/AdvancedBlendManager.cs`
  and `src/Ryujinx.Graphics.Gpu/Engine/Threed/Blender/AdvancedBlendPreGenTable.cs`.
- `crates/jinnxd-gpu/src/support_buffer.rs`: the shader support layout for
  BGRA flags, viewport values, render scales and transform-feedback fields
  derives from `src/Ryujinx.Graphics.Shader/SupportBuffer.cs`.

Copyright (c) Ryujinx Team and Contributors, under the MIT License reproduced
in [NOTICE](../NOTICE).
