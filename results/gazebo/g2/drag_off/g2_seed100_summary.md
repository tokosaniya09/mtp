# G2 seed 100: Gazebo + PX4 SITL vs Python, 'always' method (exact sensing, paper controller)

Gazebo run: 0.02 to 50.02 s, 2464 control samples (median step 20.0 ms, max 40.0 ms).
Leader tracking in Gazebo (true - reference): median 0.092 m, max 0.132 m. Metrics over t >= 5 s.

| Follower | Quantity | Python median / max / RMS | Gazebo median / max / RMS |
|---|---|---|---|
| f2 | formation error (m) | 0.236 / 0.576 / 0.298 | 0.258 / 0.648 / 0.311 |
| f2 | velocity estimate error (m/s) | 0.047 / 0.101 / 0.052 | 0.044 / 0.109 / 0.052 |
| f2 | abs(mu) (N) | 0.116 / 0.233 / 0.135 | 0.119 / 0.250 / 0.146 |
| f2 | mean abs(d mu/dt) (N/s) | 0.074 | 0.088 |
| f2 | tilt (deg), Gazebo only | | 0.47 / 1.00 / - |
| f3 | formation error (m) | 0.226 / 0.544 / 0.281 | 0.274 / 0.644 / 0.308 |
| f3 | velocity estimate error (m/s) | 0.007 / 0.013 / 0.007 | 0.007 / 0.016 / 0.008 |
| f3 | abs(mu) (N) | 0.159 / 0.325 / 0.189 | 0.173 / 0.366 / 0.205 |
| f3 | mean abs(d mu/dt) (N/s) | 0.100 | 0.128 |
| f3 | tilt (deg), Gazebo only | | 0.43 / 0.93 / - |

Frame offsets world - PX4 local (m): [[-0.223, -5.306, 0.04], [-4.228, -6.325, 0.086], [-4.227, -4.318, 0.02]]
