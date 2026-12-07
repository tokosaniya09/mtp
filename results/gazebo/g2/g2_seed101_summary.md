# G2 seed 101: Gazebo + PX4 SITL vs Python, 'always' method (exact sensing, paper controller)

Gazebo run: 0.00 to 50.00 s, 2485 control samples (median step 20.0 ms, max 40.0 ms).
Leader tracking in Gazebo (true - reference): median 0.104 m, max 0.160 m. Metrics over t >= 5 s.

| Follower | Quantity | Python median / max / RMS | Gazebo median / max / RMS |
|---|---|---|---|
| f2 | formation error (m) | 0.230 / 0.350 / 0.228 | 0.408 / 0.655 / 0.422 |
| f2 | velocity estimate error (m/s) | 0.048 / 0.091 / 0.050 | 0.047 / 0.091 / 0.051 |
| f2 | abs(mu) (N) | 0.131 / 0.219 / 0.130 | 0.157 / 0.320 / 0.170 |
| f2 | mean abs(d mu/dt) (N/s) | 0.087 | 0.100 |
| f2 | tilt (deg), Gazebo only | | 0.59 / 1.27 / - |
| f3 | formation error (m) | 0.211 / 0.309 / 0.210 | 0.554 / 0.716 / 0.548 |
| f3 | velocity estimate error (m/s) | 0.007 / 0.012 / 0.007 | 0.008 / 0.015 / 0.008 |
| f3 | abs(mu) (N) | 0.179 / 0.299 / 0.178 | 0.229 / 0.441 / 0.241 |
| f3 | mean abs(d mu/dt) (N/s) | 0.115 | 0.134 |
| f3 | tilt (deg), Gazebo only | | 0.55 / 1.15 / - |

Frame offsets world - PX4 local (m): [[-1.702, -5.801, -0.016], [-5.601, -6.762, 0.121], [-5.601, -4.74, 0.223]]
