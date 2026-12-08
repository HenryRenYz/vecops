<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Memory runtime configuration

`hardware/` contains the machine templates accepted by the memory runtime.
`policies/` contains sample arena policies. Historical measurements under
`calibration/reference/` retain the original schema and values. See the
[calibration guide](calibration/README.md) for executable overlay requirements.

CMake installs these files under `share/vecops/memory`. The Python SDK carries
the same directory under `vecops/_sdk/share/vecops/memory`. Point the runtime
to the selected template and, when applicable, policy and calibration
individually.

The DDR spill template changes the inter-socket DDR reference estimate for
deployments using remote spill. The standard Flat template leaves this
endpoint rate unspecified.
