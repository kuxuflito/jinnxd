"""Pinned inputs and recipes for the embedded shared fonts."""

GOOGLE = "https://raw.githubusercontent.com/google/fonts/a24c920263576ec723d64c1b26f8afabb841601d/ofl"
CJK = "https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/Variable/TTF"

CHINESE_TITLE_BYTES = 7_972_112
CHINESE_EXTENDED_BYTES = 200 * 1024

# Each input records its URL, digest, licence file, copyright and trademark notices.
SOURCES = {
    "NotoSansTC-VF.ttf": (
        f"{CJK}/Subset/NotoSansTC-VF.ttf",
        "ac091cc8cd19e848202afc8fe6d3809b4526c8fdbdb4be82da20c4f785949591",
        "Noto-CJK-OFL.txt", "© 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'.",
        "Source is a trademark of Adobe in the United States and/or other countries.",
    ),
    "IBMPlexSansTC-Regular.ttf": (
        "https://raw.githubusercontent.com/IBM/plex/71f558992315a12ca1f06a2215d57962a1992162/packages/plex-sans-tc/fonts/complete/ttf/unhinted/IBMPlexSansTC-Regular.ttf",
        "a411899a70de84a29b726c9abf7d34166d5a49f4807abc7aabbb037c2fc19451",
        "IBM-Plex-OFL.txt", "Copyright © 2017 IBM Corp. with Reserved Font Name \"Plex\". Copyright 2018 IBM Corp. All rights reserved.",
        "IBM Plex® is a trademark of IBM Corp, registered in many jurisdictions worldwide.",
    ),
    "DroidSansFallbackFull.ttf": (
        "https://raw.githubusercontent.com/aosp-mirror/platform_frameworks_base/1cdfff555f4a21f71ccc978290e2e212e2f8b168/data/fonts/DroidSansFallbackFull.ttf",
        "2392015530438bafc48edfc4aee6d9de2387f627a6134d8ab3dfcc99d21c8240",
        "Droid-Apache-2.0.txt", "Digitized data copyright Google Corporation © 2006. Copyright (c) 2005-2008, The Android Open Source Project.",
        "Droid is a trademark of Google and may be registered in certain jurisdictions.",
    ),
    "MPLUS1p-Regular.ttf": (
        f"{GOOGLE}/mplus1p/MPLUS1p-Regular.ttf",
        "2f294ad496432b1608f070d310e3aa2adcf1de4af429f4901df97ec4bd361ed1",
        "MPLUS-OFL.txt", "Copyright 2016 The M+ Project Authors.",
        "",
    ),
    "NotoSansJP-VF.ttf": (
        f"{CJK}/Subset/NotoSansJP-VF.ttf",
        "f4b373b226668ee33a6e54b02823dcd2d1209f17159f777421ae8c2275160369",
        "Noto-CJK-OFL.txt", "© 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'.",
        "Source is a trademark of Adobe in the United States and/or other countries.",
    ),
    "assets/ui/font.ttf": (
        None, "478c558ea716033cd60c03438f628dfa75694dcf6b5f6d505a2f05fd2b4f3823",
        "Noto-Sans-OFL.txt", "Copyright 2022 The Noto Project Authors (https://github.com/notofonts/latin-greek-cyrillic).",
        "Noto is a trademark of Google LLC.",
    ),
    "NanumGothic-Regular.ttf": (
        f"{GOOGLE}/nanumgothic/NanumGothic-Regular.ttf",
        "76f45ef4a6bcff344c837c95a7dcc26e017e38b5846d5ae0cdcb5b86be2e2d31",
        "Nanum-OFL.txt", "Copyright (c) 2010, NHN Corporation (http://www.nhncorp.com). Copyright © 2011 NHN Corporation. All rights reserved. Font designed by Sandoll Communications Inc.",
        "NanumGothic Regular is a registered trademark of NHN Corporation.",
    ),
    "NotoSansCJKkr-VF.ttf": (
        f"{CJK}/NotoSansCJKkr-VF.ttf",
        "7715af52f5fe77153ce5678546258993982d2da61abea8d25fb89eb5aaec5ca6",
        "Noto-CJK-OFL.txt", "© 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'.",
        "Source is a trademark of Adobe in the United States and/or other countries.",
    ),
    "NotoSansCJKsc-VF.ttf": (
        f"{CJK}/NotoSansCJKsc-VF.ttf",
        "990c807e79c25662a5a9ecf7f971baeb2bf2eab9a559e5ecf15cdfdb8561d21f",
        "Noto-CJK-OFL.txt", "© 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'.",
        "Source is a trademark of Adobe in the United States and/or other countries.",
    ),
    "NotoSansMath-Regular.ttf": (
        f"{GOOGLE}/notosansmath/NotoSansMath-Regular.ttf",
        "8242bd1e55368b27e32455260754cf9aa58f3ad7ea80664b66c21f1b09910d6c",
        "Noto-Google-OFL.txt", "Copyright 2012 Google Inc. All Rights Reserved. Copyright 2018 Google LLC. All Rights Reserved.",
        "Noto is a trademark of Google Inc.",
    ),
    "NotoSansSymbols2-Regular.ttf": (
        f"{GOOGLE}/notosanssymbols2/NotoSansSymbols2-Regular.ttf",
        "876598db5f1e3bef2bc77c4d94c5b0d5d2c1620be4878a06f18fb5434e331688",
        "Noto-Google-OFL.txt", "Copyright 2012 Google Inc. All Rights Reserved. Copyright 2017 Google Inc. All Rights Reserved.",
        "Noto is a trademark of Google Inc.",
    ),
}

FONTS = {
    "chinese-traditional": {
        "family": "Jinnxd Chinese Traditional",
        "sources": (
            "IBMPlexSansTC-Regular.ttf", "NotoSansTC-VF.ttf", "assets/ui/font.ttf",
            "NotoSansMath-Regular.ttf", "NotoSansSymbols2-Regular.ttf", "MPLUS1p-Regular.ttf",
        ),
        "aliases": "chinese-traditional-aliases.txt",
        "exact_cmap": True,
        "notice": "Traditional-Chinese-Derivative-NOTICE.txt",
        "licence": "IBM-Plex-OFL.txt",
        "compact_metrics": True,
        # Measured empty tab/CR advance 283 at 1000 em, scaled to 1024 em.
        "control_advance": 290,
        "control_vertical_bearing": 0,
        # Independent installed/embedded maxima leave 920 bytes in shared memory.
        "max_bytes": 3_813_376,
    },
    "standard": {
        "family": "Jinnxd Standard",
        "sources": ("MPLUS1p-Regular.ttf", "NotoSansJP-VF.ttf", "assets/ui/font.ttf"),
        # This cap reserves room for the largest independent selection of other fonts.
        "max_bytes": 2_105_344,
    },
    "korean": {
        "family": "Jinnxd Korean",
        "sources": (
            "NanumGothic-Regular.ttf", "NotoSansCJKkr-VF.ttf", "assets/ui/font.ttf",
            "NotoSansMath-Regular.ttf", "NotoSansSymbols2-Regular.ttf", "MPLUS1p-Regular.ttf",
        ),
        # Replacing Korean must not increase the standard recipe's reserved size.
        "max_bytes": 3_672_868,
    },
    "chinese-simplified": {
        "family": "Jinnxd Chinese Simplified",
        "sources": ("DroidSansFallbackFull.ttf", "NotoSansCJKsc-VF.ttf", "NotoSansMath-Regular.ttf"),
        "exact_cmap": True,
        "notice": "Chinese-Derivative-NOTICE.txt",
        # The two SC payload caps share the measured installed title budget.
        "max_bytes": CHINESE_TITLE_BYTES - CHINESE_EXTENDED_BYTES,
    },
    "chinese-simplified-extended": {
        "family": "Jinnxd Chinese Simplified Extended",
        "exact_cmap": True,
        "notice": "Chinese-Derivative-NOTICE.txt",
        "sources": (
            "DroidSansFallbackFull.ttf", "NotoSansCJKsc-VF.ttf", "assets/ui/font.ttf", "NotoSansMath-Regular.ttf",
            "NotoSansSymbols2-Regular.ttf", "MPLUS1p-Regular.ttf",
        ),
        "aliases": "chinese-simplified-extended-aliases.txt",
        "control_vertical_bearing": 1024,
        "max_bytes": CHINESE_EXTENDED_BYTES,
    },
}
