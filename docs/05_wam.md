# WAM

World Action Model training adds an auxiliary latent future prediction target.

The policy still predicts actions for behavior cloning. In parallel, a latent dynamics model predicts a future latent from current latent and the action chunk. This can shape representations before or during policy fine-tuning.

At inference time, a policy may not explicitly roll the world model forward. The world loss can still help because it trained the encoder to preserve dynamics-relevant information.

WAM and VLA action heads are complementary: VLA decides how to fuse multimodal context into actions; WAM adds a representation objective around action-conditioned future prediction.
