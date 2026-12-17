# What runs: the Python functions that the port must cover

Made by `port/scope.py` from 89 decisions and references in the paper's configurations. Leave out what is not listed, and the statements
of a listed function that did not run. The sample can miss a rare branch: where one could be reached, write `unimplemented!` with the Python
file and line in the message, and port it when a row reaches it.

In all 2829 statements run, in 460 functions and 53 files.

Used by: E exact solver, B our planner (`--planner mcts`), F IPF + RTS, N I-NTMCP; a lower-case `p` after the letter means that it runs on Pursuit-Evasion only.

## baselines/intmcp.py (81 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `_Wrapped.__init__` | 77 | 1 of 1 | N |
| `_Wrapped.__hash__` | 80 | 1 of 1 | N |
| `_Wrapped.__eq__` | 83 | 1 of 1 | N |
| `_Wrapped.__str__` | 86 | 1 of 1 | N |
| `_EpisodeEnded.__repr__` | 114 | 1 of 1 | N |
| `POSGAdapter.__init__` | 136 | 13 of 14 | N |
| `POSGAdapter.initial_belief` | 175 | 1 of 1 | N |
| `POSGAdapter.r_min` | 179 | 1 of 1 | N |
| `POSGAdapter.r_max` | 183 | 1 of 1 | N |
| `POSGAdapter.get_agent_action_space` | 186 | 1 of 1 | N |
| `POSGAdapter.get_init_belief` | 192 | 1 of 1 | N |
| `POSGAdapter.sample_initial_state` | 195 | 1 of 1 | N |
| `POSGAdapter.sample_initial_obs` | 198 | 1 of 1 | N |
| `POSGAdapter.reinvigorate_fn` | 202 | 1 of 1 | N |
| `POSGAdapter._state` | 215 | 4 of 4 | N |
| `POSGAdapter.step` | 251 | 9 of 9 | N |
| `INTMCPAgent.__init__` | 316 | 19 of 32 | N |
| `INTMCPAgent.search` | 391 | 9 of 9 | N |
| `INTMCPAgent.update_root` | 403 | 11 of 12 | N |
| `_trees` | 509 | 3 of 3 | N |

## baselines/intmcp_pe.py (56 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PursuitModel.__init__` | 91 | 4 of 5 | Np |
| `chaser_observation` | 99 | 2 of 2 | Np |
| `chaser_action` | 111 | 1 of 1 | Np |
| `INTMCPPursuitAgent.__init__` | 132 | 19 of 25 | Np |
| `INTMCPPursuitAgent._clear` | 179 | 3 of 3 | Np |
| `INTMCPPursuitAgent.search` | 184 | 12 of 12 | Np |
| `INTMCPPursuitAgent.update_root` | 199 | 10 of 11 | Np |
| `pursuit_agent` | 213 | 5 of 6 | Np |

## baselines/rts.py (64 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `RTSConfig.__post_init__` | 65 | 5 of 8 | F |
| `RTSPlanner.__init__` | 77 | 7 of 7 | F |
| `RTSPlanner.set_initial_belief` | 86 | 2 of 2 | F |
| `RTSPlanner.model` | 90 | 2 of 2 | F |
| `RTSPlanner.update_root` | 97 | 2 of 2 | F |
| `RTSPlanner.policy_for` | 103 | 10 of 12 | F |
| `RTSPlanner._q_values` | 117 | 4 of 4 | F |
| `RTSPlanner._continuation` | 127 | 2 of 12 | F |
| `RTSPlanner._observation_laws` | 151 | 14 of 14 | F |
| `RTSPlanner._weighted_continuation` | 168 | 16 of 17 | F |

## belief/canonical.py (32 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `stable_value` | 38 | 13 of 15 | E B F |
| `digest` | 69 | 1 of 1 | E B F |
| `physics_identity` | 76 | 1 of 1 | E B F |
| `atom_sort_key` | 103 | 1 of 1 | F |
| `belief_digest` | 112 | 3 of 3 | E B F |
| `canonical_mass` | 123 | 1 of 1 | F |
| `canonical_mass_and_digest` | 128 | 3 of 3 | B |
| `_row_encodings` | 142 | 6 of 6 | E B F |
| `_frame_encodings` | 162 | 2 of 2 | E B F |
| `_compact` | 172 | 1 of 1 | E B F |

## belief/compressed_filter.py (19 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `CompressedInteractiveFilter.__init__` | 62 | 9 of 13 | B |
| `CompressedInteractiveFilter.initial_belief` | 103 | 1 of 1 | B |
| `CompressedInteractiveFilter._update` | 106 | 2 of 2 | B |
| `CompressedInteractiveFilter.compress` | 110 | 7 of 11 | B |

## belief/finite_belief.py (55 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `MentalModel.__post_init__` | 35 | 9 of 14 | E B F |
| `MentalModel.__hash__` | 57 | 1 of 1 | E B F |
| `InteractiveState.__post_init__` | 78 | 2 of 3 | E B F |
| `FiniteBelief.__post_init__` | 99 | 15 of 21 | E B F |
| `FiniteBelief.from_groups` | 126 | 11 of 14 | E B F |
| `FiniteBelief._set_normalized` | 149 | 6 of 6 | E B F |
| `FiniteBelief.__hash__` | 162 | 1 of 1 | E B F |
| `FiniteBelief.__eq__` | 165 | 1 of 1 | E B F |
| `_normalized` | 178 | 9 of 10 | E B F |

## belief/finite_filter.py (70 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `_check_distribution_cached` | 55 | 4 of 7 | E B F |
| `checked_distribution` | 65 | 1 of 1 | E B F |
| `InteractiveFilter.__init__` | 80 | 5 of 6 | E B F |
| `InteractiveFilter.action_distribution` | 88 | 6 of 7 | E B F |
| `InteractiveFilter._advance` | 109 | 1 of 1 | E B F |
| `InteractiveFilter._validate_policy` | 121 | 5 of 6 | E B F |
| `FiniteInteractiveFilter.__init__` | 141 | 3 of 4 | E B F |
| `FiniteInteractiveFilter.initial_belief` | 152 | 1 of 1 | E B |
| `FiniteInteractiveFilter._update` | 155 | 41 of 43 | E B F |
| `FiniteInteractiveFilter._update.append` | 170 | 3 of 4 | E B F |

## belief/frame.py (5 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `AgentFrame.__post_init__` | 32 | 1 of 1 | E B F |
| `AgentFrame.__repr__` | 37 | 1 of 1 | B F |
| `AgentFrame.__eq__` | 40 | 2 of 3 | E B F |
| `AgentFrame.__hash__` | 49 | 1 of 1 | E B F |

## belief/particle_filter.py (54 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `ParticleInteractiveFilter.__init__` | 80 | 5 of 8 | F |
| `ParticleInteractiveFilter._rng` | 147 | 1 of 1 | F |
| `PublishedParticleFilter.__init__` | 175 | 2 of 2 | F |
| `PublishedParticleFilter.initial_belief` | 179 | 7 of 7 | F |
| `PublishedParticleFilter._particles` | 188 | 6 of 8 | F |
| `PublishedParticleFilter._update` | 199 | 33 of 39 | F |

## belief/resampling.py (10 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `stratified_draws` | 30 | 10 of 10 | B |

## domains/pursuit_evasion.py (107 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PursuitEvasionModel.__init__` | 127 | 11 of 15 | Ep Bp Fp Np |
| `PursuitEvasionModel._fov` | 160 | 1 of 1 | Ep Bp Fp |
| `PursuitEvasionModel._walls` | 164 | 1 of 1 | Ep Bp Fp |
| `PursuitEvasionModel.initial_distribution` | 167 | 3 of 3 | Ep Bp Fp |
| `PursuitEvasionModel.is_briefing` | 175 | 1 of 1 | Ep Bp Fp |
| `PursuitEvasionModel._move` | 183 | 10 of 10 | Ep Bp Fp |
| `PursuitEvasionModel._adjacent_walls` | 196 | 3 of 3 | Ep Bp Fp Np |
| `PursuitEvasionModel._ahead` | 207 | 6 of 6 | Ep Bp Fp Np |
| `PursuitEvasionModel._fov_successors` | 216 | 25 of 25 | Ep Bp Fp Np |
| `PursuitEvasionModel._field_of_view` | 246 | 9 of 9 | Ep Bp Fp Np |
| `PursuitEvasionModel._heard` | 261 | 2 of 2 | Ep Bp Fp |
| `PursuitEvasionModel.transition_distribution` | 269 | 7 of 7 | Ep Bp Fp |
| `PursuitEvasionModel.observation_distribution` | 278 | 7 of 8 | Ep Bp Fp |
| `PursuitEvasionModel._outcome` | 288 | 7 of 8 | Ep Bp Fp |
| `PursuitEvasionModel.get_reward` | 299 | 7 of 7 | Ep Bp Fp |
| `PursuitEvasionModel.reward_bounds` | 308 | 1 of 1 | Bp |
| `PursuitEvasionModel.is_terminal` | 311 | 1 of 1 | Ep Bp Fp |
| `PursuitEvasionModel.get_all_actions` | 314 | 1 of 1 | Ep Bp Fp |
| `PursuitEvasionModel.get_all_observations` | 317 | 4 of 5 | Fp |

## domains/runner_chaser.py (57 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `RunnerChaserModel.__init__` | 70 | 8 of 10 | E B F N |
| `RunnerChaserModel.initial_distribution` | 83 | 1 of 1 | E B F N |
| `RunnerChaserModel._move` | 86 | 10 of 10 | E B F N |
| `RunnerChaserModel._neighbours` | 99 | 11 of 11 | E B F N |
| `RunnerChaserModel.transition_distribution` | 113 | 4 of 4 | E B F N |
| `RunnerChaserModel._surroundings` | 119 | 3 of 3 | E B F N |
| `RunnerChaserModel.observation_distribution` | 132 | 4 of 4 | E B F N |
| `RunnerChaserModel._outcome` | 138 | 6 of 6 | E B F N |
| `RunnerChaserModel.get_reward` | 147 | 5 of 5 | E B F N |
| `RunnerChaserModel.reward_bounds` | 154 | 1 of 1 | B N |
| `RunnerChaserModel.is_terminal` | 157 | 1 of 1 | E B F N |
| `RunnerChaserModel.get_all_actions` | 160 | 1 of 1 | E B F N |
| `RunnerChaserModel.get_all_observations` | 163 | 2 of 2 | F N |

## domains/tiger.py (38 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `TigerModel.__init__` | 64 | 4 of 6 | E B F N |
| `TigerModel.initial_distribution` | 75 | 1 of 1 | E B F N |
| `TigerModel.transition_distribution` | 78 | 3 of 3 | E B F N |
| `TigerModel.observation_distribution` | 83 | 2 of 2 | E B F N |
| `TigerModel.is_terminal` | 99 | 1 of 1 | E B F N |
| `TigerModel.get_all_actions` | 102 | 1 of 1 | E B F N |
| `TigerModel.get_all_observations` | 105 | 1 of 1 | F N |
| `_observation_law` | 162 | 11 of 11 | E B F N |
| `JointTigerModel.__init__` | 200 | 4 of 5 | E B F N |
| `JointTigerModel.get_reward` | 207 | 9 of 9 | E B F N |
| `JointTigerModel.reward_bounds` | 218 | 1 of 1 | B N |

## domains/uav.py (44 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `UAVModel.__init__` | 56 | 10 of 15 | E B F N |
| `UAVModel.cells` | 84 | 1 of 1 | E B F N |
| `UAVModel.initial_distribution` | 87 | 2 of 2 | E B F N |
| `UAVModel.transition_distribution` | 97 | 1 of 1 | E B F N |
| `UAVModel.observation_distribution` | 100 | 6 of 6 | E B F N |
| `UAVModel.get_reward` | 108 | 4 of 4 | E B F N |
| `UAVModel.reward_bounds` | 114 | 3 of 3 | B N |
| `UAVModel.is_terminal` | 119 | 1 of 1 | E B F N |
| `UAVModel.get_all_actions` | 122 | 1 of 1 | E B F N |
| `UAVModel.get_all_observations` | 125 | 4 of 4 | F N |
| `_row_report` | 133 | 5 of 5 | E B F N |
| `_move` | 143 | 2 of 2 | E B F N |
| `_transition` | 149 | 3 of 3 | E B F N |
| `_target_report` | 156 | 1 of 1 | E B F N |

## domains/wumpus/model.py (88 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `WumpusModel.__init__` | 73 | 2 of 3 | E B F N |
| `WumpusModel.initial_distribution` | 82 | 1 of 1 | E B F N |
| `WumpusModel.transition_distribution` | 87 | 1 of 1 | E B F N |
| `WumpusModel.observation_distribution` | 90 | 1 of 1 | E B F N |
| `WumpusModel.get_reward` | 93 | 15 of 16 | E B F N |
| `WumpusModel.reward_bounds` | 111 | 1 of 1 | B N |
| `WumpusModel.is_terminal` | 114 | 1 of 1 | E B F N |
| `WumpusModel.get_all_actions` | 117 | 1 of 1 | E B F N |
| `WumpusModel.get_all_observations` | 120 | 4 of 4 | F N |
| `WumpusModel._next_state` | 135 | 16 of 17 | E B F N |
| `WumpusModel._move` | 177 | 7 of 7 | E B F N |
| `WumpusModel._percepts` | 186 | 24 of 24 | E B F N |
| `_adjacent` | 214 | 1 of 1 | E B F N |
| `_in_line_of_fire` | 218 | 9 of 10 | E B F N |
| `_uniform_prior` | 232 | 4 of 4 | E B F N |

## domains/wumpus/state.py (15 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `AgentPose.forward` | 21 | 12 of 12 | E B F N |
| `AgentPose.turn_left` | 38 | 1 of 1 | E B F N |
| `AgentPose.turn_right` | 41 | 1 of 1 | E B F N |
| `AgentPose.pos` | 44 | 1 of 1 | E B F N |

## experiments/bootstrapper.py (37 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `HierarchyBuilder.__init__` | 40 | 1 of 1 | B F |
| `HierarchyBuilder.build` | 43 | 32 of 35 | B F |
| `_validate_prior` | 121 | 4 of 7 | B F |

## experiments/profile.py (21 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `own_options` | 24 | 4 of 4 | B |
| `modeled_options` | 33 | 1 of 1 | B |
| `switch_off` | 47 | 13 of 22 | B |
| `planner_options` | 74 | 1 of 1 | B |
| `level_options` | 79 | 1 of 1 | B |
| `_check` | 91 | 1 of 2 | B |

## experiments/reachable_decisions.py (280 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `make_physics` | 96 | 24 of 31 | E B F N |
| `history` | 146 | 15 of 17 | E |
| `_check_prior` | 176 | 5 of 7 | E B F N |
| `_wide_rows` | 186 | 2 of 2 | E B F |
| `reference` | 193 | 25 of 31 | E |
| `_p_first` | 258 | 2 of 2 | E |
| `_decoded` | 264 | 1 of 1 | E B F N |
| `_planner` | 269 | 26 of 36 | B F |
| `_loss` | 381 | 3 of 4 | B F N |
| `decide` | 388 | 90 of 125 | B F N |
| `certified_options` | 617 | 6 of 7 | B F N |
| `modeled_options` | 632 | 10 of 13 | B F N |
| `_heuristic` | 655 | 1 of 1 | B |
| `_write` | 659 | 4 of 4 | E B F N |
| `build_parser` | 666 | 53 of 53 | E B F N |
| `main` | 756 | 13 of 18 | E B F N |

## experiments/wide_prior.py (20 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `grid` | 27 | 2 of 3 | E B F |
| `opponent_models` | 34 | 11 of 14 | E B F |
| `prior_rows` | 57 | 3 of 3 | E B F |
| `prior_digest` | 64 | 1 of 1 | E B F |
| `true_opponent` | 69 | 3 of 3 | E |

## experiments/wumpus_qualification.py (16 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `nested_levels` | 70 | 5 of 6 | E B F |
| `ModeledAgent.__init__` | 101 | 1 of 1 | E |
| `ModeledAgent.act` | 104 | 6 of 9 | E |
| `ModeledAgent.observe` | 117 | 2 of 2 | E |
| `_model_at` | 313 | 2 of 2 | E |

## i-ntmcp/envs/pe/action.py (9 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PEAction.__str__` | 28 | 1 of 1 | Np |
| `get_action_space` | 32 | 8 of 8 | Np |

## i-ntmcp/envs/pe/grid.py (140 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `loc_to_coord` | 21 | 1 of 1 | Np |
| `coord_to_loc` | 26 | 1 of 1 | Np |
| `manhattan_dist` | 31 | 1 of 1 | Np |
| `Grid.__init__` | 42 | 8 of 8 | Np |
| `Grid.locs` | 61 | 1 of 1 | Np |
| `Grid.num_locs` | 66 | 1 of 1 | Np |
| `Grid.runner_goal_locs` | 71 | 5 of 6 | Np |
| `Grid.get_runner_goal_locs` | 80 | 2 of 3 | Np |
| `Grid.loc_to_coord` | 120 | 2 of 2 | Np |
| `Grid.coord_to_loc` | 125 | 3 of 3 | Np |
| `Grid.manhattan_dist` | 131 | 1 of 1 | Np |
| `Grid.get_neighbouring_locs` | 135 | 14 of 15 | Np |
| `Grid.get_neighbour` | 160 | 15 of 15 | Np |
| `get_fov` | 224 | 13 of 13 | Np |
| `_get_fov_successors` | 250 | 27 of 27 | Np |
| `_get_fov_successor` | 290 | 14 of 15 | Np |
| `_check_expand_fov` | 316 | 2 of 2 | Np |
| `get_pe8_grid` | 323 | 2 of 2 | Np |
| `_convert_map_to_grid` | 361 | 24 of 24 | Np |
| `load_grid` | 422 | 3 of 3 | Np |

## i-ntmcp/envs/pe/model.py (95 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PEModel.__init__` | 30 | 6 of 6 | Np |
| `PEModel.action_space` | 48 | 1 of 1 | Np |
| `PEModel.r_min` | 52 | 1 of 1 | Np |
| `PEModel.r_max` | 56 | 1 of 1 | Np |
| `PEModel.initial_belief` | 154 | 2 of 9 | Np |
| `PEModel.sample_initial_obs` | 178 | 3 of 3 | Np |
| `PEModel.get_init_belief` | 183 | 5 of 5 | Np |
| `PEModel._get_init_runner_belief` | 191 | 3 of 3 | Np |
| `PEModel._get_init_runner_belief.init_belief_fn` | 192 | 1 of 1 | Np |
| `PEModel._get_init_chaser_belief` | 204 | 8 of 9 | Np |
| `PEModel._get_init_chaser_belief.init_belief_fn` | 205 | 6 of 7 | Np |
| `PEModel.step` | 225 | 6 of 6 | Np |
| `PEModel._get_next_state` | 236 | 9 of 9 | Np |
| `PEModel.get_agent_next_loc` | 261 | 14 of 14 | Np |
| `PEModel._get_obs` | 281 | 3 of 3 | Np |
| `PEModel._get_runner_obs` | 286 | 2 of 2 | Np |
| `PEModel._get_chaser_obs` | 297 | 2 of 2 | Np |
| `PEModel._get_agent_obs` | 303 | 4 of 4 | Np |
| `PEModel._get_wall_obs` | 313 | 4 of 4 | Np |
| `PEModel._get_opponent_seen` | 327 | 2 of 2 | Np |
| `PEModel._get_opponent_heard` | 334 | 1 of 1 | Np |
| `PEModel._get_reward` | 339 | 5 of 6 | Np |
| `PEModel.is_terminal` | 347 | 5 of 6 | Np |
| `PEModel.runner_start_loc` | 373 | 1 of 1 | Np |

## i-ntmcp/envs/pe/obs.py (13 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PEChaserObs.__init__` | 45 | 3 of 3 | Np |
| `PEChaserObs.__str__` | 50 | 1 of 1 | Np |
| `PEChaserObs.__eq__` | 53 | 1 of 1 | Np |
| `PEChaserObs.__hash__` | 59 | 1 of 1 | Np |
| `PERunnerObs.__init__` | 74 | 4 of 4 | Np |
| `PERunnerObs.__str__` | 84 | 1 of 1 | Np |
| `PERunnerObs.__eq__` | 87 | 1 of 1 | Np |
| `PERunnerObs.__hash__` | 93 | 1 of 1 | Np |

## i-ntmcp/envs/pe/policies.py (86 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PESPPolicy.__init__` | 27 | 11 of 12 | Np |
| `PESPPolicy.get_action` | 55 | 4 of 6 | Np |
| `PESPPolicy.get_action_init_values` | 101 | 18 of 21 | Np |
| `PESPPolicy.get_value` | 140 | 1 of 1 | Np |
| `PESPPolicy.update` | 143 | 10 of 11 | Np |
| `PESPPolicy._sample_sp_action` | 186 | 12 of 12 | Np |
| `PESPPolicy._get_action_sp_dists` | 213 | 10 of 10 | Np |
| `PESPPolicy._get_sp_dist` | 231 | 1 of 1 | Np |
| `PESPPolicy._get_loc_and_goal_loc` | 234 | 8 of 13 | Np |
| `PESPPolicy._get_loc_from_history` | 256 | 11 of 12 | Np |

## i-ntmcp/envs/pe/shortest_path.py (17 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `all_shortest_paths` | 11 | 4 of 4 | Np |
| `dijkstra` | 20 | 13 of 13 | Np |

## i-ntmcp/envs/pe/state.py (7 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PEState.__init__` | 10 | 7 of 7 | Np |

## i-ntmcp/model/action.py (31 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `Action.get_null_action` | 18 | 1 of 1 | N |
| `DiscreteAction.__init__` | 26 | 1 of 1 | Np |
| `DiscreteAction.__hash__` | 32 | 1 of 1 | Np |
| `DiscreteAction.__eq__` | 35 | 1 of 1 | Np |
| `NullAction.__hash__` | 45 | 1 of 1 | N |
| `NullAction.__eq__` | 48 | 1 of 1 | N |
| `NullAction.__str__` | 51 | 1 of 1 | N |
| `JointAction.__init__` | 67 | 1 of 1 | N |
| `JointAction.get_agent_action` | 74 | 1 of 1 | N |
| `JointAction.__getitem__` | 84 | 1 of 1 | Np |
| `JointAction.construct_joint_action_space` | 97 | 5 of 5 | Np |
| `JointAction.get_agent_action_space` | 110 | 5 of 5 | Np |
| `JointAction._add_next_actions` | 119 | 11 of 11 | Np |

## i-ntmcp/model/belief.py (8 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `InitialParticleBelief.__init__` | 117 | 2 of 2 | N |
| `InitialParticleBelief.sample` | 124 | 1 of 1 | N |
| `ParticleBelief.__init__` | 162 | 2 of 2 | N |
| `ParticleBelief.sample` | 166 | 1 of 1 | N |
| `ParticleBelief.add_particle` | 177 | 1 of 1 | N |
| `ParticleBelief.size` | 188 | 1 of 1 | N |

## i-ntmcp/model/history.py (35 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `AgentHistory.__init__` | 14 | 2 of 2 | N |
| `AgentHistory.extend` | 19 | 3 of 3 | N |
| `AgentHistory.get_last_step` | 35 | 1 of 1 | N |
| `AgentHistory.get_init_history` | 40 | 3 of 3 | N |
| `AgentHistory.__hash__` | 47 | 1 of 1 | N |
| `AgentHistory.__eq__` | 50 | 2 of 3 | N |
| `AgentHistory.__str__` | 55 | 5 of 5 | N |
| `AgentHistory.__repr__` | 62 | 1 of 1 | N |
| `AgentHistory.__getitem__` | 65 | 1 of 1 | N |
| `AgentHistory.__iter__` | 68 | 1 of 1 | N |
| `AgentHistoryIterator.__init__` | 75 | 2 of 2 | N |
| `AgentHistoryIterator.__next__` | 82 | 4 of 4 | N |
| `JointHistory.__init__` | 92 | 2 of 2 | N |
| `JointHistory.get_init_history` | 97 | 2 of 3 | N |
| `JointHistory.get_agent_history` | 111 | 1 of 1 | N |
| `JointHistory.extend` | 115 | 4 of 4 | N |

## i-ntmcp/model/observation.py (8 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `Observation.get_null_obs` | 22 | 1 of 1 | N |
| `NullObservation.__hash__` | 49 | 1 of 1 | N |
| `NullObservation.__eq__` | 52 | 1 of 1 | N |
| `NullObservation.__str__` | 55 | 1 of 1 | N |
| `JointObservation.__init__` | 71 | 1 of 1 | N |
| `JointObservation.get_agent_obs` | 78 | 1 of 1 | N |
| `JointObservation.get_joint_null_obs` | 93 | 2 of 2 | N |

## i-ntmcp/model/posg.py (7 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `POSGModel.__init__` | 22 | 3 of 3 | N |
| `POSGModel.get_agent_action_space` | 121 | 4 of 4 | Np |

## i-ntmcp/policy/base_policy.py (16 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `BasePolicy.__init__` | 19 | 9 of 9 | N |
| `BasePolicy.update` | 88 | 1 of 1 | N |
| `BasePolicy.reset_history` | 96 | 1 of 1 | N |
| `BasePolicy._log_info1` | 127 | 1 of 1 | N |
| `BasePolicy._log_info2` | 131 | 1 of 1 | N |
| `BasePolicy._log_debug` | 135 | 1 of 1 | N |
| `BasePolicy._log_debug1` | 139 | 1 of 1 | N |
| `BasePolicy._log_debug2` | 143 | 1 of 1 | N |

## i-ntmcp/policy/random_policy.py (3 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `RandomPolicy.get_action` | 13 | 1 of 1 | N |
| `RandomPolicy.get_action_init_values` | 16 | 1 of 1 | N |
| `RandomPolicy.get_value` | 21 | 1 of 1 | N |

## i-ntmcp/tree/history_state.py (5 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `HistoryState.__init__` | 17 | 3 of 3 | N |
| `HistoryState.initial_belief` | 39 | 2 of 5 | N |

## i-ntmcp/tree/node.py (25 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `Node.__init__` | 13 | 8 of 8 | N |
| `Node.get_child` | 29 | 6 of 6 | N |
| `Node.get_new_node` | 48 | 1 of 1 | N |
| `Node.has_child` | 57 | 4 of 4 | N |
| `Node.value_str` | 64 | 1 of 1 | N |
| `Node.clear_belief` | 68 | 2 of 2 | N |
| `Node.is_root` | 73 | 1 of 1 | N |
| `Node.__repr__` | 86 | 1 of 1 | N |
| `NullNode.__init__` | 107 | 1 of 1 | N |

## i-ntmcp/tree/nst.py (340 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `NestedSearchTree.__init__` | 40 | 21 of 22 | N |
| `NestedSearchTree.step` | 88 | 10 of 11 | N |
| `NestedSearchTree._collect_nested_statistics` | 104 | 7 of 7 | N |
| `NestedSearchTree._reset_step_statistics` | 133 | 1 of 1 | N |
| `NestedSearchTree._init_update` | 144 | 7 of 7 | N |
| `NestedSearchTree._initial_nested_update` | 155 | 19 of 19 | N |
| `NestedSearchTree.update` | 184 | 8 of 8 | N |
| `NestedSearchTree._nested_update` | 196 | 8 of 8 | N |
| `NestedSearchTree._prune` | 211 | 5 of 5 | N |
| `NestedSearchTree._prune_traverse` | 220 | 12 of 12 | N |
| `NestedSearchTree.get_nested_history_dist` | 246 | 9 of 9 | N |
| `NestedSearchTree.update_history_dist` | 262 | 17 of 20 | N |
| `NestedSearchTree.get_action` | 304 | 12 of 12 | N |
| `NestedSearchTree._get_level_sims` | 334 | 4 of 4 | N |
| `NestedSearchTree._nested_sim` | 344 | 18 of 18 | N |
| `NestedSearchTree.simulate` | 374 | 30 of 32 | N |
| `NestedSearchTree.rollout` | 429 | 23 of 25 | N |
| `NestedSearchTree.get_joint_sim_action` | 474 | 3 of 3 | N |
| `NestedSearchTree.get_joint_action` | 482 | 10 of 10 | N |
| `NestedSearchTree.get_action_by_history` | 504 | 2 of 2 | N |
| `NestedSearchTree.get_action_from_node` | 509 | 18 of 19 | N |
| `NestedSearchTree.sample_action` | 538 | 10 of 11 | N |
| `NestedSearchTree.traverse` | 575 | 4 of 4 | N |
| `NestedSearchTree.expand` | 582 | 7 of 7 | N |
| `NestedSearchTree._reinvigorate_histories` | 598 | 12 of 13 | N |
| `NestedSearchTree._handle_depleted_node` | 613 | 3 of 6 | N |
| `NestedSearchTree._reinvigorate` | 627 | 6 of 6 | N |
| `NestedSearchTree._reinvigorate_belief` | 641 | 16 of 20 | N |
| `NestedSearchTree._rejection_sample` | 715 | 15 of 21 | N |
| `NestedSearchTree._format_msg` | 930 | 1 of 1 | N |
| `NestedSearchTree.initialize` | 969 | 22 of 29 | N |

## model/pomdp.py (12 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `POMDPModel.update_rollout_memory` | 123 | 1 of 1 | B |
| `POMDPModel.sample_initial_state` | 137 | 1 of 1 | N |
| `POMDPModel.sample_transition` | 140 | 1 of 1 | E F N |
| `POMDPModel.sample_observation` | 145 | 1 of 1 | E F N |
| `POMDPModel.observation_probability` | 154 | 4 of 4 | F |
| `_sample` | 167 | 4 of 4 | E F N |

## planning/chance_scoring.py (167 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `_Ctx.node_bounds` | 154 | 2 of 3 | B |
| `_Span.__init__` | 163 | 4 of 4 | B |
| `score_tree` | 173 | 14 of 16 | B |
| `_intersect` | 220 | 1 of 1 | B |
| `exact_two_step` | 224 | 4 of 5 | B |
| `_untried_interval` | 240 | 9 of 9 | B |
| `_value` | 269 | 30 of 33 | B |
| `_action_values` | 307 | 53 of 74 | B |
| `deviation_bound` | 401 | 32 of 36 | B |
| `deviation_bound.d` | 428 | 1 of 1 | B |
| `deviation_bound.expanded` | 435 | 4 of 5 | B |
| `deviation_bound.branch_sum` | 442 | 8 of 9 | B |
| `deviation_bound.e` | 454 | 5 of 7 | B |

## planning/config.py (25 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `PlannerConfig.__post_init__` | 123 | 24 of 42 | B F |
| `PlannerConfig.certified_search` | 168 | 1 of 1 | B F |

## planning/exploration.py (9 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `HorizonBoundUCB.__init__` | 33 | 5 of 7 | B |
| `HorizonBoundUCB.for_agent` | 43 | 1 of 1 | B |
| `HorizonBoundUCB.return_width` | 46 | 3 of 5 | B |

## planning/frontier_bounds.py (90 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `FrontierBounds.__init__` | 68 | 8 of 10 | B |
| `FrontierBounds._kernel` | 88 | 16 of 16 | B |
| `FrontierBounds.qbar` | 120 | 17 of 17 | B |
| `FrontierBounds.alpha_lo` | 146 | 17 of 17 | B |
| `FrontierBounds._node_bounds` | 170 | 32 of 39 | B |

## planning/generative_model.py (12 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `InteractiveGenerativeModel.__init__` | 22 | 1 of 1 | B F |
| `InteractiveGenerativeModel.tree_step` | 25 | 11 of 11 | F |

## planning/i_pomcp.py (224 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `IPOMCPPlanner.__init__` | 82 | 17 of 17 | B |
| `IPOMCPPlanner.set_initial_belief` | 112 | 2 of 2 | B |
| `IPOMCPPlanner.model` | 116 | 2 of 2 | B |
| `IPOMCPPlanner.update_root` | 120 | 5 of 5 | B |
| `IPOMCPPlanner.policy_for` | 145 | 12 of 15 | B |
| `IPOMCPPlanner.modeled_solution` | 163 | 6 of 13 | B |
| `IPOMCPPlanner._resolved_search` | 187 | 13 of 13 | B |
| `IPOMCPPlanner._search` | 248 | 2 of 2 | B |
| `IPOMCPPlanner._tree` | 257 | 4 of 4 | B |
| `IPOMCPPlanner._bounds_for` | 343 | 3 of 3 | B |
| `IPOMCPPlanner._simulate_certified` | 349 | 11 of 43 | B |
| `IPOMCPPlanner._directed_step` | 421 | 41 of 41 | B |
| `IPOMCPPlanner._tolerance` | 484 | 1 of 1 | B |
| `IPOMCPPlanner._directed_action` | 495 | 11 of 11 | B |
| `IPOMCPPlanner._directed_action.width` | 504 | 1 of 1 | B |
| `IPOMCPPlanner._expand` | 519 | 17 of 29 | B |
| `IPOMCPPlanner._exact_tail` | 557 | 9 of 9 | B |
| `IPOMCPPlanner._refresh` | 571 | 17 of 17 | B |
| `IPOMCPPlanner._prune` | 594 | 4 of 8 | B |
| `IPOMCPPlanner._close` | 607 | 9 of 9 | B |
| `IPOMCPPlanner._resolved` | 626 | 9 of 10 | B |
| `IPOMCPPlanner._history_successor` | 646 | 1 of 1 | B |
| `IPOMCPPlanner._physical_marginal` | 655 | 4 of 4 | B |
| `_GrowingSearch.__init__` | 686 | 5 of 5 | B |
| `_GrowingSearch.grow` | 693 | 16 of 21 | B |
| `seed_config` | 735 | 1 of 1 | B |
| `_policy` | 745 | 1 of 1 | B |

## planning/node.py (22 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `CertifiedState.__init__` | 34 | 4 of 4 | B |
| `POMCPNode.__init__` | 50 | 9 of 9 | B |
| `POMCPNode.get_child` | 78 | 1 of 1 | B |
| `POMCPNode.create_child` | 81 | 4 of 4 | B |
| `POMCPNode.value_estimate` | 87 | 4 of 5 | B |

## planning/policy.py (17 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `greedy_policy` | 23 | 5 of 6 | E B F N |
| `plausible_sets` | 36 | 8 of 9 | B |
| `plausible_policy` | 57 | 4 of 4 | B |

## planning/random_planner.py (3 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `RandomPlanner.__init__` | 13 | 3 of 4 | E B F |

## planning/solver_bank.py (86 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `SolverBank.__init__` | 51 | 16 of 19 | E B F |
| `SolverBank.search_model` | 125 | 2 of 3 | B F |
| `SolverBank.physical_prior` | 140 | 4 of 4 | E B F |
| `SolverBank.register_solver` | 156 | 2 of 3 | E B F |
| `SolverBank.replace_solver` | 161 | 3 of 5 | F |
| `SolverBank.has_solver` | 169 | 1 of 1 | E B F |
| `SolverBank.get_solver` | 172 | 1 of 1 | E B F |
| `SolverBank.get_solver_for_frame` | 175 | 3 of 4 | E B F |
| `SolverBank.stream_seed` | 185 | 1 of 1 | E B F |
| `SolverBank.search_seed` | 189 | 1 of 1 | B F |
| `SolverBank.policy` | 201 | 1 of 1 | E B F |
| `SolverBank.policy_status` | 221 | 2 of 2 | B |
| `SolverBank.deviation` | 230 | 4 of 6 | B |
| `SolverBank._evaluate_policy` | 244 | 9 of 9 | E B F |
| `SolverBank._expected_rewards` | 258 | 12 of 13 | B F |
| `SolverBank._continuation_law` | 289 | 14 of 15 | B |
| `SolverBank.frontier_bounds` | 324 | 10 of 11 | B |

## planning/solver_types.py (1 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `SolverKey.__repr__` | 20 | 1 of 1 | B F |

## planning/stopping.py (9 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `ModeledResolution.__post_init__` | 46 | 3 of 6 | B |
| `ModeledResolution.checkpoints` | 54 | 6 of 7 | B |

## reference/best_response.py (66 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `BestResponseReference.__init__` | 44 | 6 of 8 | E F |
| `BestResponseReference.q_values` | 60 | 3 of 4 | E F |
| `BestResponseReference.branches` | 69 | 2 of 2 | E F |
| `BestResponseReference._enumerate` | 77 | 22 of 24 | E F |
| `BestResponseReference._advanced` | 133 | 4 of 4 | E F |
| `BestResponseReference._immediate` | 149 | 12 of 12 | E F |
| `BestResponseReference._q` | 166 | 10 of 11 | E F |
| `BestResponseReference._check_model` | 181 | 7 of 11 | E F |

## reference/exact_agent.py (72 statements run)

| Function | Line | Statements run | Used by |
|---|---|---|---|
| `ExactIPOMDPPlanner.__init__` | 31 | 5 of 5 | E F |
| `ExactIPOMDPPlanner.set_initial_belief` | 39 | 1 of 1 | E F |
| `ExactIPOMDPPlanner.model` | 42 | 2 of 2 | E |
| `ExactIPOMDPPlanner.q_values` | 46 | 1 of 1 | E F |
| `ExactIPOMDPPlanner.policy_for` | 49 | 3 of 4 | E F |
| `ExactIPOMDPPlanner.update_root` | 60 | 1 of 1 | E |
| `build_exact_agent` | 71 | 32 of 36 | E |
| `build_exact_agent.create` | 97 | 27 of 31 | E |
