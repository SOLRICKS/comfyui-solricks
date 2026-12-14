# Contributing to SOLRICKS

Bug reports, feature requests, fixes and documentation improvements are welcome.

## Reporting issues

Check the existing [issues](https://github.com/SOLRICKS/comfyui-solricks/issues) and the [README](README.md) before opening a new issue. For a bug, describe how to reproduce it with the smallest relevant workflow and include your environment, node settings and error logs. Remove private data from logs and workflow files.

## Development

1. Fork the repository and create a branch for your change.
2. Install the node pack and its dependencies in your ComfyUI Python environment as described in the [README](README.md).
3. Keep changes focused, preserve existing workflow compatibility where possible, and add regression tests for bug fixes or new behavior.
4. Run the relevant suites in [tests/README.md](tests/README.md). On Windows, `tests\\run_all_tests.bat` runs the available test suites.
5. Open a pull request against `main` and describe the change, why it is needed, and how it was tested.

For GPU or video-processing changes, report the hardware, software versions, model, settings and workload used. Compare equivalent workflows and note any tests skipped because of hardware or dependency limitations. CPU regression tests alone do not establish GPU performance or visual quality.

Do not commit generated videos, large model weights, credentials or local configuration. Keep changes consistent with the existing code and the [MIT License](LICENSE); respect the separate licenses of third-party model weights.
