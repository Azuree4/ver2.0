# Laser Simulator V2 development notes

- V2 is a desktop simulator based on the V1 workflow and UI.
- Recognition and camera/machine calibration use `khu_shade/v3` through `vision/vision_adapter.py` and the v3 assets in its config.
- Keep the v1 source and khu_shade source assets unchanged; V2 owns its integration and UI behavior.
- Use pathlib for paths and keep UI, vision, geometry, and simulation responsibilities separate.
- This application simulates laser placement only and does not connect to laser hardware.
