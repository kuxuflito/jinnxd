# Renderer voice ordering

`crates/jinnxd-audio/src/renderer/index_sort.rs` adapts the comparison-sort
algorithm from .NET runtime 10.0.9, licensed under MIT by the .NET Foundation
and Contributors. The notice is retained in `dotnet-runtime-10.0.9/LICENSE.TXT`.

Source:
[ArraySortHelper.cs](https://github.com/dotnet/runtime/blob/v10.0.9/src/libraries/System.Private.CoreLib/src/System/Collections/Generic/ArraySortHelper.cs).
The audio renderer sorts voices by priority and order, and mixes by distance
from the final mix, with this routine: equal keys keep its order, which
determines the generated samples and mix order. No .NET runtime is linked or
shipped.
