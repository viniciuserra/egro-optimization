# One race of irace (Lopez-Ibanez et al., 2016) over the parameters of EGRO.
#
#   Rscript race.R <race> <search space> <starting configuration> <seed> <runs> <folder>
#
# This script does not execute the runs. Each call of irace to the algorithm becomes a request file in
# <folder>, and tune.py answers it with the costs. The training instances are in
# <folder>/instances_<race>.txt, one per line, in blocks of five: one function of each group of the
# BBOB suite. Each instance has its own seed, hence deterministic = 1.
# Output: <folder>/elites_<race>.json and irace_<race>.Rdata.
suppressMessages({library(irace); library(jsonlite)})
arguments <- commandArgs(TRUE)
race <- arguments[1]; folder <- arguments[6]
parameters <- readParameters(arguments[2], digits = 4)
requests <- 0L

ask <- function(experiments, exec_target_runner, scenario, target_runner) {
  requests <<- requests + 1L
  name <- sprintf("%s_%05d", race, requests)
  content <- lapply(experiments, function(e) list(instance = as.character(e$instance), configuration = as.list(e$configuration)))
  temporary <- file.path(folder, paste0("writing_", name, ".json"))
  write(toJSON(content, auto_unbox = TRUE, digits = NA), temporary)
  file.rename(temporary, file.path(folder, paste0("request_", name, ".json")))
  answer <- file.path(folder, paste0("answer_", name, ".json"))
  while (!file.exists(answer)) Sys.sleep(0.2)
  costs <- fromJSON(answer)
  stopifnot(length(costs) == length(experiments), all(is.finite(costs)))
  lapply(costs, function(value) list(cost = value))
}

scenario <- list(
  parameters = parameters,
  targetRunner = function(experiment, scenario) stop("the runs are executed by tune.py"),
  targetRunnerParallel = ask,
  instances = readLines(file.path(folder, paste0("instances_", race, ".txt"))), sampleInstances = 0, deterministic = 1,
  blockSize = 5, firstTest = 2, eachTest = 1, elitistNewInstances = 2,
  maxExperiments = as.integer(arguments[5]), seed = as.integer(arguments[4]),
  initConfigurations = readConfigurationsFile(arguments[3], parameters),
  execDir = folder, logFile = file.path(folder, paste0("irace_", race, ".Rdata"))
)
elites <- removeConfigurationsMetaData(irace(checkScenario(defaultScenario(scenario))))
write(toJSON(list(race = race, irace = as.character(packageVersion("irace")), r = R.version.string, elites = elites),
             auto_unbox = TRUE, dataframe = "rows", digits = NA, pretty = TRUE),
      file.path(folder, paste0("elites_", race, ".json")))
