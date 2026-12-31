# R2M5 — The converter plugin: its environment, its zip and its sources

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2026-12-30 (accepted on 2026-12-30: the user accepted the plugin spec).

## Decision

The plugin follows the plugin spec of freemocap: `specs/plugins/` on the branch `dom/plugins`, interface
`2.1.0-alpha.1`.

1. **Module.** The plugin is `roboflow_exporter/plugin/`. Its name in FreeMoCap is `roboflow`.
2. **Environment.** `export_env/` is the project of the plugin. The export of the published models uses the same
   environment. On Linux, torch comes from the CPU index of PyTorch.
3. **Zip.** `freemocap_plugin_kit.pack` makes the zip. `[tool.freemocap.pack]` in `export_env/pyproject.toml` keeps the
   publishing layer out of it.
4. **Helper.** `freemocap-plugin-kit` is a wheel file in `export_env/`. The plugin takes no package from git. It uses the
   helper for each thing that the helper has, for example names, licences, the place in a pipeline and the zip.
5. **ONNX Runtime.** The plugin has its own `onnxruntime`, only to compare each converted file with upstream
   ([ADR-R71A](R71A-comparison-before-an-import.md)).
6. **Sources.** The user gives a weights file of the computer, or picks a model of a Roboflow account. The account
   uses "Sign in with Roboflow", by the decision of the user. The plugin never asks for an API key.
7. **Pipeline.** RF-DETR gives boxes and no points. The plugin offers each installed pipeline that has one box
   detector, and puts the model in the place of that detector. The user can import only the model.
8. **Sign-in.** The plugin is a public OAuth client. It registers itself for each import, and uses PKCE and a callback
   address on the computer. It has no client secret. It keeps no token, and revokes the token after the download.
9. **Systems.** `systems` names Windows and Linux. An other system joins after a test on it.
10. **Version of an import.** The source version of each import is `1.0.0`. A new import with the same name replaces the
    old one, so an update of the plugin must not change the key of a model.
11. **Settings of a file.** From the settings of a checkpoint, only three numbers go to `rfdetr`: `num_queries`,
    `num_select` and `group_detr`. Each other setting can name a file or an address, so it does not go there.

The class of each slot: [ADR-BGT9](BGT9-which-class-slot-has-which-name.md).

## Reason

- Item 2: a published model and the model of a user then come from the same packages. In the old lock file, torch
  of PyPI brought 2.2 GB of NVIDIA packages on Linux. The export uses only the CPU.
- Item 3: the repository also has the decision log, the tools and the exports. A user does not need them.
- Item 4: the computer of a user can have no git.
- Item 7: FreeMoCap tracks only with a pipeline that gives points.
- Item 8: an app of the Roboflow dashboard is a confidential client, and each of its token calls needs the client
  secret [@roboflow-oauth-reference]. A desktop program of open source cannot keep a secret. Roboflow publishes an
  address where a client registers itself, and accepts a client with no secret [@roboflow-oauth-discovery]. The
  callback address must match the registered address exactly [@roboflow-oauth-start], so a free port needs a new
  registration.

## Limits

- Linux: the session that writes the plugin spec ran the plugin of commit 3fcbca3 in a container with Ubuntu 24.04, on
  the CPU, on 2026-12-30. The install, the conversion and the check of skellytracker passed. No Linux test had a window.
- The tests use a small copy of the rules of Roboflow. Two runs used the real service on 2026-12-30, with one
  RF-DETR nano model of a free account. Roboflow accepted the registration, the scopes, the download and the revoke
  calls. The access token lasted 24 hours, and Roboflow also gave a refresh token. The documentation describes the
  registration only for MCP clients, so Roboflow can change it.
- The free plan includes the download of weights with the Python package of Roboflow [@roboflow-weights-download]. The
  plugin uses the same address of the API. The MCP server of Roboflow has a tool for the same download
  [@roboflow-mcp-tools]. It is the alternative when the API refuses the token of the plugin.

## Not repeated

- The sidecar of the plugin has the format `2.0.0-alpha.2`. The skellytracker that this repository pins reads
  only `2.0.0-alpha.1`, the format of the published sidecar. Check the plugin with a newer skellytracker.

## Open work

See [open-work.md](../open-work.md).
