# smart-buildings-learned

Behavior-cloned policy files for the NeurIPS 2026 Smart Buildings
competition (Kaggle). These are the learned policy overlay files that the
RL fine-tuning notebook needs on top of the public starter kit.

## Files

- `learned_features.py`: shared per-zone, per-AHU and building feature
  builder plus the numpy MLP inference used by the cloned policy.
- `learned_bc.py`: the behavior-cloned policy (`LearnedBCPolicy`), a
  small shared-weight network that works on any building size.
- `learned_bc_weights.npz.b64`: the v2 weights, base64 encoded,
  retrained on building_train_1 (atlanta_2, denver_7) plus
  building_train_2 (atlanta_3, denver_8). 4,711 params. This set
  passed the Step 0 transfer check: it beats the rule-based v2 policy
  on held-out weather and on a building it never saw. The weights are
  stored base64 encoded because the snapshot push used to publish this
  repo takes text files only. Decode with
  `base64 -d learned_bc_weights.npz.b64 > learned_bc_weights.npz`.

## How it is used

The RL training notebook clones the public starter kit from
https://github.com/smart-buildings-2026/starter-kit, then downloads
these files into `smart_buildings/baselines/`, decodes the base64
weights into `learned_bc_weights.npz`, and verifies the weights
decode to 4,711 params. No other files from this repo are used.

## License

MIT, same as the training notebook that consumes these files.
