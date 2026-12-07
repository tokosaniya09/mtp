# G2 seed 100: Gazebo + PX4 SITL vs Python, 'always' method (exact sensing, paper controller)

Gazebo run: 0.02 to 50.02 s, 2492 control samples (median step 20.0 ms, max 148.0 ms).
Leader tracking in Gazebo (true - reference): median 0.123 m, max 0.336 m. Metrics over t >= 5 s.

| Follower | Quantity | Python median / max / RMS | Gazebo median / max / RMS |
|---|---|---|---|
| f2 | formation error (m) | 0.236 / 0.576 / 0.298 | 0.299 / 0.864 / 0.442 |
| f2 | velocity estimate error (m/s) | 0.047 / 0.101 / 0.052 | 0.049 / 0.141 / 0.058 |
| f2 | abs(mu) (N) | 0.116 / 0.233 / 0.135 | 0.144 / 0.370 / 0.185 |
| f2 | mean abs(d mu/dt) (N/s) | 0.074 | 0.100 |
| f2 | tilt (deg), Gazebo only | | 0.52 / 1.37 / - |
| f3 | formation error (m) | 0.226 / 0.544 / 0.281 | 0.445 / 1.016 / 0.580 |
| f3 | velocity estimate error (m/s) | 0.007 / 0.013 / 0.007 | 0.008 / 0.036 / 0.009 |
| f3 | abs(mu) (N) | 0.159 / 0.325 / 0.189 | 0.192 / 0.494 / 0.262 |
| f3 | mean abs(d mu/dt) (N/s) | 0.100 | 0.133 |
| f3 | tilt (deg), Gazebo only | | 0.51 / 1.28 / - |

Frame offsets world - PX4 local (m): [[-0.229, -5.318, -0.077], [-4.225, -6.265, 0.068], [-4.224, -4.358, 0.068]]
