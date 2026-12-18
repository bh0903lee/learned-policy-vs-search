# Check of the released DMGG code on its own task

Online Resource 1, Sect. S2, reports that the code released by the authors of DMGG (https://github.com/hoyunchoi/DMGG,
commit `cca7be79f0aa357cf9f97e157e5d67a2c993f880`) reaches a single assortativity target in 200 of 200 evaluation trials.
`evaluation_200.csv` holds the outcome of each trial. The DMGG code itself is not redistributed here.

Two changes were made to it:

1. `DMGG/RL/rewire_policy.py`: `evaluate.py` imports a class `EvalRewirePolicy` that the repository does not define. It
   was added as an empty subclass of `RewirePolicy`.
2. `DMGG/env/rewire_env.py`, `RewireEnv.reset`: when the drawn graph admits no assortativity in the target range, the
   original stops with an assertion; the changed version draws another graph, up to 200 times.

Settings:

    python DMGG/train.py --graph_types WS --num_nodes_range 200 201 --mean_degree_range 6.0 6.1 \
        --target_rho_range 0.05 0.15 --tolerance 0.02 --max_rewires 3000 --n_steps 512 --num_envs 8 --total_timesteps 100000
    python DMGG/evaluate.py --exp_id <id> --graph_type WS --num_nodes 200 --mean_degree 6 --graph_seed 0 \
        --target 0.10 --tolerance 0.02 --max_rewires 3000 --num_graphs 200

The 200 trials share one target value (0.10, inside the training range) and the degree sequence of one WS graph
(`reset_method` soft: each trial starts from a new graph with this degree sequence). They do not test other targets or
degree sequences.
