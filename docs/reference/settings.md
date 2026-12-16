# Store settings

*Generated from `server/models.py`.* Changed on the Store Configuration page (ADMIN), stored in `store_settings`, pushed to edge nodes with the next heartbeat.

| Key | Default | Meaning |
|---|---|---|
| `threshold.CONCEALMENT` | `0.7` | GUESS: ST-GCN probability needed (on 2 of the last 3 windows) |
| `threshold.DAMAGE` | `0.75` | GUESS |
| `buffer.pre_s` | `5.0` | spec: 5 s before the event |
| `buffer.post_s` | `5.0` | spec: 5 s after the event |
| `cooldown_s` | `30.0` | GUESS: one alert per person+behaviour per 30 s |
| `window_frames` | `30` | ST-GCN window: 30 frames = 2 s at 15 fps |
| `lock_on` | `["CONCEALMENT", "DAMAGE"]` | behaviours that put a hold on the POS |
| `clip_retention_days` | `30` | GUESS: delete clips of closed incidents after 30 days |
