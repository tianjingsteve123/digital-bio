# Illustration sources

These four HTML fragments are the editable sources for the diagrams in the
[model explainer](../index.html). The exported HTML files in the parent directory
are ready to open in a browser: no Python, package installation, account, network
connection or model weights are needed.

To regenerate them with an installed `visualize` renderer, run this command from
`viz/model_explainer/`:

```bash
python3 sources/export.py --renderer /path/to/visualize/scripts/render.py
```

The exporter preserves each source fragment and adds the standalone renderer's
theme, native controls and browser-local state persistence. It then:

- Removes unused icon and tooltip CDN loaders and prohibits external requests.
- Labels the documents as Chinese (`zh-CN`).
- Keeps 16 px padding when opened directly and removes it when embedded.
- Reports content-height changes to the containing guide with
  `rfd4-explainer-size` messages. The guide validates the sending frame.

The calculations are small teaching examples. Their relationship to the released
model and this repository's reference implementation is documented in
[model-explained.md](../../../docs/model-explained.md).

Browser-local storage remembers only control settings. No data is transmitted.
If storage is unavailable, the diagrams remain usable for the current session.
