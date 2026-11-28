# Third-party code and data

No third-party source code is copied. The tensor tests and training scripts in `code/` call, unchanged:
LeRobot 0.7.0 (policies, training, evaluation; Apache-2.0), transformers 5.22 (VLMs; Apache-2.0) and PEFT (LoRA; Apache-2.0).
Method licences: Diffusion Policy (MIT), ACT (MIT); simulator gym-pusht (Apache-2.0); base VLM weights per
`licenses/MODEL_LICENSES.md`. Data: `lerobot/pusht` (MIT, downloaded at run time, not redistributed); SoC-VQA and
SoC-Reach are generated locally. No weights are released from this repository (see the model repositories).
