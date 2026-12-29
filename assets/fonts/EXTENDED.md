# Extended shared font

`extended.ttf`, family Jinnxd Extended, provides 1,028 guest character mappings
from the measured extended-font repertoire. The 1,022 private-use mappings
contain 744 observed empty-square aliases and 278 non-square symbols. Controls
and spaces retain their numeric advances. Empty-square aliases are fallback
slots, not substitutes for unresolved symbols.

`tools/fonts/extended-mapping.json` assigns every guest identifier to a licensed
glyph or an original drawing recipe. Filled and outline control variants,
controller sides and attachment states, cursor poses and player numbers, and
eight clockwise loading phases remain distinct. The ten crossed-box aliases
retain their visible form; raised `er`, `re` and `e` use licensed text. The
question-box symbol occupies E06B; E06C is an empty-square alias.

With fontTools from `tools/fonts/requirements.txt`:

```sh
python3 tools/fonts/extended.py --sources target/font-sources --fetch
```

The script verifies the pinned source digests, builds static TrueType
outlines at 1,024 units per em, and enforces the measured 180,236-byte payload
allocation. It requires no firmware, host font selection, FontForge or SVG
converter. The original drawing recipes and explicit mappings are reviewable
source; the source notices and artist provenance are in
`third-party/shared-fonts/Extended-Derivative-NOTICE.txt`.

Source shape and spacing differ from the console font. Repertoire and metric
checks do not establish game-wide visual compatibility; representative guest
menus and control prompts require integration evidence.
