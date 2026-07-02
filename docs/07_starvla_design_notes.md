# StarVLA Design Notes

The reference tree includes `starVLA/dataloader`, `starVLA/training`, and scripts such as `train_vlajepa_robochallenge_aloha_dlc_16ppu.sh`.

Design ideas reused here:

- script entrypoints per experiment family
- YAML configs with data/model/trainer fields
- dataset statistics cache
- VLM adapter separated from action model
- action horizon as an explicit policy dimension

Design ideas intentionally simplified:

- no large model download
- no mandatory transformers dependency
- no full distributed trainer in the first version
- no video frame decoding in the default smoke-test path
