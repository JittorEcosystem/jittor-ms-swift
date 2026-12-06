# Matched CPU utility dependency profile

This isolated profile retains the accepted teacher, math and multi-teacher dependency versions and the exact ms-swift 673 source. Core and Compat are pinned to Root-reviewed CPU commit `109dec4ded2b49446a10c889afc8a7a3c90796da`, which integrates public Core `c54064342b9a70ef041462d725cd93c713286484`. The existing accepted Native prefix and its original evidence are reused; only Candidate is installed into a fresh prefix by the ordinary pip resolver.

Installation must preserve the pip report, `pip check`, complete distributions and RECORD payloads. Root checks that common Native/Candidate distribution versions match, protects the prior accepted prefixes, and verifies the explicit Compat-delivered Torch shim ownership without editing RECORD. The exact relative symlink shares the profile registry and the physical-wheel/Jittor namespace identity checks. A dependency recipe and successful installation do not by themselves qualify original tests, models, datasets, training, devices or performance.

The profile explicitly pins `regex==2026.12.2` to match the accepted Native inventory after a newer transitive release was observed during resolution. The ordinary resolver still checks every common distribution version.
