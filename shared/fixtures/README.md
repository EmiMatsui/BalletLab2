# Shared fixtures

Synthetic data, or data explicitly cleared for the repository. Private recordings and anything
derived from them belong in `data/`, which Git ignores.

## motions.json

Movements of a stick figure facing the camera, each with answers worked out by hand. No recording of
a person is involved. `backend/tests/synthetic_motion.py` turns them into pose sequences.

- `channels`: `[seconds, value]` points. The figure rests at each point and moves smoothly between
  them. It keeps the first value before the first point and the last value after the last one.

  | Channel | Meaning | Default |
  |---|---|---|
  | `left_knee`, `right_knee`, `left_elbow`, `right_elbow` | Joint angle, 180 is straight | 180 |
  | `left_leg`, `right_leg`, `left_arm`, `right_arm` | Degrees away from hanging straight down, to the side | 0 for legs, 15 for arms |
  | `hips_x` | Place in the picture, in torso lengths | 0 |
  | `facing` | 1 faces the camera, 0 is side-on, -1 faces away | 1 |

- `hidden`: landmarks that are missing from one time up to another. `"all"` means nobody was found.
- `expected`: lowest, highest and other values, movements with their times in seconds, repetitions,
  and measurements that must have no value.
- `family` describes the movement for readers. The code never sees it. The `unregistered` motion has
  none, because the app must also handle movements nobody has named.
