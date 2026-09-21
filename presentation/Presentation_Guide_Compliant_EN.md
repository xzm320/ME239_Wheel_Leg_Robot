# Three-minute presentation

## Slide 1

0:00–0:25. We study fast wheel-leg locomotion on uneven ground. Terrain impacts disturb wheel contact and body roll. Our proposal combines passive compliance with feedback control. The simulation uses no terrain preview.

## Slide 2

0:25–0:55. The control vehicle has serial two-link legs. Our 4-bar vehicle has compliant hips, a diamond linkage and a telescopic crossbar. They share the chassis footprint, wheel track, wheels, road and actuator limits. The 4-bar has a lower initial stance and more mass. Each receives separately tuned gains; both use the same control signals and completion criterion.

## Slide 3

0:55–1:35. We lengthened the nominal crossbar span from 150 to 240 millimetres and lowered the initial trunk origin by 54 millimetres. Softer x-z hip springs allow passive travel. Four spring-damper hinges let the lower links bend slightly. The crossbar keeps enough position stiffness to support the body while its passive spring is softer. These are model assumptions, not measured hardware properties.

## Slide 4

1:35–2:25. On the same fixed 130-metre rough section, control's best tested completed run averages 4.96 metres per second at a 6.2 command. The 4-bar averages 5.62 at a 6.5 command. Peak roll is 24.8 and 23.2 degrees. At the same 6.5 command, control's chassis touches the terrain near x equals 44 metres; 4-bar reaches x equals 140 metres. We now call a run failed when the chassis contacts terrain, the body remains at or beyond 90 degrees for half a second, leaves the lane, or misses the time limit. A momentary 45-degree tilt may recover. These are fixed-seed simulation observations, not hardware limits. Data: results/comparison_contact_control_20260921.json and results/final_fourbar_compliant_pid_20260921.json.

## Slide 5

2:25–3:00. The revised 4-bar is faster on this particular road. The changes combine geometry, passive compliance and controller tuning, so we cannot attribute the gain to one component yet. Next we will test multiple terrain seeds and remove one design feature at a time. Later we can add terrain feedforward or a small residual reinforcement-learning controller.