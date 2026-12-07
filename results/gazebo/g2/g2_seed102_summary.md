# G2 seed 102: Gazebo + PX4 SITL vs Python, 'always' method (exact sensing, paper controller)

Gazebo run: 0.02 to 50.01 s, 2488 control samples (median step 20.0 ms, max 40.0 ms).
Leader tracking in Gazebo (true - reference): median 0.082 m, max 0.141 m. Metrics over t >= 5 s.

| Follower | Quantity | Python median / max / RMS | Gazebo median / max / RMS |
|---|---|---|---|
| f2 | formation error (m) | 0.293 / 0.465 / 0.288 | 0.437 / 0.745 / 0.478 |
| f2 | velocity estimate error (m/s) | 0.047 / 0.100 / 0.051 | 0.050 / 0.103 / 0.053 |
| f2 | abs(mu) (N) | 0.131 / 0.221 / 0.142 | 0.155 / 0.340 / 0.181 |
| f2 | mean abs(d mu/dt) (N/s) | 0.074 | 0.085 |
| f2 | tilt (deg), Gazebo only | | 0.62 / 1.47 / - |
| f3 | formation error (m) | 0.282 / 0.411 / 0.273 | 0.614 / 0.899 / 0.615 |
| f3 | velocity estimate error (m/s) | 0.007 / 0.011 / 0.007 | 0.007 / 0.016 / 0.008 |
| f3 | abs(mu) (N) | 0.186 / 0.307 / 0.199 | 0.224 / 0.491 / 0.262 |
| f3 | mean abs(d mu/dt) (N/s) | 0.100 | 0.117 |
| f3 | tilt (deg), Gazebo only | | 0.59 / 1.38 / - |

Frame offsets world - PX4 local (m): [[-0.1, -4.366, 0.064], [-4.078, -5.384, -0.087], [-4.08, -3.393, 0.037]]
