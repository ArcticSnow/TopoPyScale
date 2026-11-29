---
hide:
  - navigation
  - toc
---

# Config builder

Build the `config.yml` of a project in the browser. Each value is checked as you type it, and the panel on the right
shows what the target variables take (ERA5 fields, DEM parameters, horizons) and the file, with only the keys that
differ from their defaults. Download it into the project folder, then run `topopyscale check config.yml`.

In a terminal, also over SSH on a server, `topopyscale init` asks the same questions (see
[Quick Start](02_quickstart.md#interactive-setup)). Both are generated from the code, so they list the keys, defaults
and options of the version of the documentation; `topopyscale check` stays the reference.

<link rel="stylesheet" href="../config_builder/builder.css">
<div id="tps-builder"></div>
<script src="../config_builder/data.js"></script>
<script src="../config_builder/builder.js"></script>
