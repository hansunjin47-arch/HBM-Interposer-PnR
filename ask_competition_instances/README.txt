Interposer C4 placement and routing - instances with reference solutions
==============================================================================

9 instances (3 per tier). Each instance folder has two subfolders:

  problem/
    input_<tier>_<k>.yaml   problem parameters (layout size, number of routing layers,
                            component sizes, spacing rules, nets per group, C4 density
                            window, per-layer length ratio, group length skew sigma, eta).
                            Parameters are commented inside the file. Units: um.
    micro_bump.csv          fixed micro bumps on the top layer: group, micro_id, micro_x, micro_y
                            (group = dummy rows are dummy bumps; the others are signal nets,
                            net name = <group>_<micro_id>, e.g. G1_0001)
    C4_candidate.csv        candidate C4 bump positions on the bottom layer: candidate_id, C4_x, C4_y
    *.png                   plots of the two csv files (reference only)

  solution/                 reference solution from a heuristic algorithm
    routing_result.json     one entry per net: netname and the polyline of each layer
                            (m1 = C4 side ... m4 = micro bump side), coordinates in um
    routing_metrics.csv     per-net routing length, bend count and per-layer length
    summary.json            validation result (feasible, violations) and objective
    routing_result_*.png    layer-wise, projection and 3D plots

Task: choose a C4 bump for every signal net (placement) and route each net from its
C4 bump to its micro bump over the layers (routing), satisfying the constraints in the yaml.
Objective = total routing length (um) + eta x total bend count (eta = 25).

Reference solutions (all feasible, 0 violations)

  Instance            N   Groups   Routing length (um)   Bends   Objective
  small_1           100     1            90,879.72         893    113,204.72
  small_2           100     3            52,711.85         339     61,186.85
  small_3           100     1            70,124.16         391     79,899.16
  medium_1          556     3           370,313.27       2,168    424,513.27
  medium_2          556     3           422,504.56       2,327    480,679.56
  medium_3          556     3           350,521.77       1,886    397,671.77
  large_1           902     5           510,017.39       3,204    590,117.39
  large_2           902     3           448,284.71       3,020    523,784.71
  large_3           902     5           599,633.66       3,563    688,708.66
