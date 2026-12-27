# Selection of the default parameters

The default parameters of EGRO were selected with irace (López-Ibáñez et al., 2016) on the 24 functions of the BBOB suite.
The comparison with other algorithms uses the CEC 2017 suite and real-world problems, and none of the BBOB functions is
there. Some base functions appear in both suites, among them Rastrigin and Rosenbrock, but each suite shifts, rotates, and
transforms them in its own way. L-SHADE was tuned in the same manner: its parameters were chosen on CEC 2013 functions, and
its comparison used the CEC 2014 suite (Tanabe and Fukunaga, 2014).

The steps and the decision rule below were written before the first run.

## Steps

A run has 10,000 evaluations per variable, and its cost is the final error, with 1e-8 as the smallest value. The three
steps use different instances of the functions. An instance is a version of a function with its own shift and rotation.

1. **Races:** two independent races of irace for each instantiation, each with a budget of 5,000 runs, on functions of
   10 and 30 variables. The races used 4,970 to 5,000 of these runs. Each race starts from the values used during the
   development of the method (`start_*.txt`).
2. **Selection:** each race returns its three best configurations. They run together with the starting values on instances
   that were not used before, ten per function, with 10 and 30 variables. The score of a configuration in a function is the
   mean of log10 of the error. Among the tuned configurations, the one with the lowest mean rank goes to the next step.
3. **Confirmation:** this configuration and the starting values run on another 15 instances per function, with 10, 30, and
   50 variables.

The starting values are replaced when two conditions hold in the confirmation:

- over the 72 pairs of function and number of variables, the score is significantly lower (paired Wilcoxon test, 5%);
- the score is not significantly higher with 10, with 30, or with 50 variables.

## Result

In the confirmation, the selected configuration of EGRO-CMA has a lower error than the starting one in 54 of the 72 pairs, and
that of EGRO-PSO in 56. Both conditions hold for the two instantiations, so the selected values are the defaults of the
library. The table counts the functions in which the score of the selected configuration is lower, equal, and higher than
that of the starting one, with the p-value of the test.

| Variables | EGRO-CMA | p | EGRO-PSO | p |
|---|---|---:|---|---:|
| 10 | 14 / 6 / 4 | 0.009 | 18 / 2 / 4 | 0.0029 |
| 30 | 19 / 2 / 3 | 8.1e-05 | 19 / 2 / 3 | 1.2e-04 |
| 50 | 21 / 2 / 1 | 9.5e-07 | 19 / 2 / 3 | 1.6e-05 |
| All | 54 / 10 / 8 | 1.7e-09 | 56 / 6 / 10 | 3.8e-09 |

A repetition of the races on another computer can select other values, because their sequence depends on small numerical
differences between the runs.

## Choices outside the selection

The coefficients of EGRO-PSO before the classification are those of Clerc and Kennedy (2002). The internal parameters of
CMA-ES are those of the package `cma`.

Two choices of the development phase were made on CEC 2017 functions, in the version of the package `opfunu`. The spread
of a group decreases with the length of the descent, and this relation was chosen among six variants, in runs on ten
functions with 10 variables. The coefficients of Clerc and Kennedy were chosen among three sets, in runs on six functions
with 10 and 30 variables.

## Files

| File | Content |
|---|---|
| `parameters_cma.txt`, `parameters_pso.txt` | Values allowed for each parameter. |
| `start_cma.txt`, `start_pso.txt` | Starting configurations. |
| `selected_cma.txt`, `selected_pso.txt` | Selected configurations, which are the default values of the library. |
| `race.R` | One race of irace. |
| `tune.py` | The three steps and the decision rule. |
| `results/configurations.csv` | The configurations of the second step. |
| `results/tests.csv` | Every run of the second and third steps. |
| `results/races.csv` | Every run of the four races, with the values of the configuration evaluated. |

The value `dim` of the parameter `T_g_unit` makes the limit of a descent proportional to the number of variables: the
number of evaluations is `T_g` times the number of variables, divided by 10.

## Commands

```bash
python experiments/tuning/tune.py --check                              # recompute the decision from results/
python experiments/tuning/tune.py --folder tuning_runs --workers 24    # repeat everything: about 30,000 runs
```

The first command needs only the library. The second one needs R with the packages `irace` and `jsonlite`, and the Python
package `ioh`. When it is interrupted, it continues from the runs stored in the folder.

## References

- M. Clerc and J. Kennedy. The particle swarm: explosion, stability, and convergence in a multidimensional complex space.
  *IEEE Transactions on Evolutionary Computation* 6(1), 58–73, 2002.
- M. López-Ibáñez, J. Dubois-Lacoste, L. Pérez Cáceres, M. Birattari, and T. Stützle. The irace package: iterated racing for
  automatic algorithm configuration. *Operations Research Perspectives* 3, 43–58, 2016.
- R. Tanabe and A. S. Fukunaga. Improving the search performance of SHADE using linear population size reduction. *IEEE
  Congress on Evolutionary Computation*, 1658–1665, 2014.
