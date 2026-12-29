# Vulkan capabilities and formats

The native device capability, driver quirk and format behavior in
`crates/jinnxd-vulkan/src/capabilities/` and `format.rs` is adapted from Ryubing
at `475615f0431b4995b03c930c5089d20f6f3570e0`, principally
`Ryujinx.Graphics.Vulkan/VulkanInitialization.cs`, `VulkanRenderer.cs`,
`HardwareCapabilities.cs`, `FormatCapabilities.cs`, `FormatTable.cs`,
`Ryujinx.Graphics.GAL/Capabilities.cs`, `Format.cs`, and
`Ryujinx.Common/Helpers/Patterns.cs`. What jinnxd adds to that behaviour is its
own.

Copyright (c) Ryujinx Team and Contributors, under the MIT License reproduced
in [NOTICE](../NOTICE).
