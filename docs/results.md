# Historical results and provenance

Values from Table 5.1, printed page 17 (PDF page 22), of the [2026 BME VIK TDK paper](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/tdk-vik-2026.pdf). Nominal DC speed tracking, eight-second mixed reference, evaluation seed 501; PPO and ICM use selected checkpoints trained with seed 123 for 1000 iterations. All three outer controllers share the inner current regulator in the reported study.

| Controller | Speed MAE [rad/s] | Speed RMSE [rad/s] | RMS armature current [A] | Peak armature current [A] |
| --- | ---: | ---: | ---: | ---: |
| PPO | 9.878 | 48.706 | 0.6590 | 3.7514 |
| PPO + ICM | 10.397 | 49.548 | 0.6607 | 3.7507 |
| PI | 7.703 | 49.096 | 0.6712 | 3.7882 |

These are historical paper results, not a fresh run of the current package. PI has lower MAE; PPO has slightly lower RMSE and RMS current. One training seed and one evaluation profile do not establish general PPO or ICM benefit. See the limitations below.

## Source identity

Research document: [Reinforcement learning for electric-drive speed control](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/tdk-vik-2026.pdf).
Author metadata and document links are listed in the [public portfolio source](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/components/records.js).

PDF SHA-256: `e30574f70f9c2d797a44fbdc8192c781aafe9ea8ccf167ac7be9ebe302c4e2f0`.

The numbers above were checked against the rendered PDF table. No new training,
simulation or independent replication was performed to produce this summary.

## Limits of this evidence

The source paper describes matched physical tasks and fixed controllers within each case (Chapter 4). Its DC comparison uses a single training seed and one evaluation seed. The source repository does not distribute the selected checkpoints or raw generated evidence, so this table alone does not provide end-to-end reproduction. RMS current is a loading indicator, not a measured efficiency gain. The nominal DC table does not establish robustness or generalize to PMSM.

The TD3 and PPO/ICM studies use different experimental setups. Do not rank TD3
against PPO by comparing numbers across these documents.

## Reproduction work still required

Archive the original configurations, raw measurements, source revision,
checkpoint provenance and dependency environment. Provide commands to regenerate
the tables. Run a fresh multi-seed study under the [benchmark protocol](benchmarking.md)
before describing new results as a reproducible benchmark of this release.
