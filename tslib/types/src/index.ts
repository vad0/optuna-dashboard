export type TrialState = "Running" | "Complete" | "Pruned" | "Fail" | "Waiting"
export type TrialStateFinished = "Complete" | "Fail" | "Pruned"
export type StudyDirection = "maximize" | "minimize"

export type FloatDistribution = {
  type: "FloatDistribution"
  low: number
  high: number
  step: number | null
  log: boolean
}

export type IntDistribution = {
  type: "IntDistribution"
  low: number
  high: number
  step: number
  log: boolean
}

export type CategoricalChoiceType = {
  pytype: string
  value: string
}

export type CategoricalDistribution = {
  type: "CategoricalDistribution"
  choices: CategoricalChoiceType[]
}

export type TrialIntermediateValue = {
  step: number
  value: number
}

export type Distribution =
  | FloatDistribution
  | IntDistribution
  | CategoricalDistribution

export type Attribute = {
  key: string
  value: string
}

export type AttributeSpec = {
  key: string
  sortable: boolean
}

export type StudySummary = {
  id: number
  name: string
  directions: StudyDirection[]
}

export type Study = {
  id: number
  name: string
  directions: StudyDirection[]
  union_search_space: SearchSpaceItem[]
  intersection_search_space: SearchSpaceItem[]
  union_user_attrs: AttributeSpec[]
  datetime_start?: Date
  trials: Trial[]
  metric_names?: string[]
}

export type Trial = {
  trial_id: number
  study_id: number
  number: number
  state: TrialState
  values?: number[]
  params: TrialParam[]
  intermediate_values: TrialIntermediateValue[]
  user_attrs: Attribute[]
  datetime_start?: Date
  datetime_complete?: Date
  constraints: number[]
}

export type TrialParam = {
  name: string
  param_internal_value: number
  param_external_value: string
  param_external_type: string
  distribution: Distribution
}

export type SearchSpaceItem = {
  name: string
  distribution: Distribution
}

export type ParamImportance = {
  name: string
  importance: number
}

// A condition on one parameter of the Analytics page: a trial satisfies it when it sampled the
// parameter and the value is in the range, bounds included, or among the choices.
export type ParamRangeCondition = {
  kind: "range"
  name: string
  // A bound that is null is open.
  low: number | null
  high: number | null
}

export type ParamChoicesCondition = {
  kind: "choices"
  name: string
  values: string[]
}

export type ParamCondition = ParamRangeCondition | ParamChoicesCondition

// The expected objective of a branch along one parameter, the branch's other parameters held at
// its GP optimum. A parameter with a single value in the branch's trials has that value alone,
// with the estimate at the optimum.
export type GpProfile = {
  name: string
  // In Optuna's internal representation: the number itself, or the index of a category.
  values: number[]
  // The categories of a categorical parameter, null for a numeric one.
  labels: string[] | null
  // One series per quantile level, each as long as `values`.
  quantiles: number[][]
  optimum_value: number | null
}

// The completed trials that sample the same parameters, and the GP fitted to them. A study whose
// objective asks for a parameter only on some of its paths has several branches.
export type GpBranch = {
  // What sets the branch apart from the others: empty when the study has one branch.
  label: string
  // Every parameter that the branch's trials sample, sorted.
  params: string[]
  n_completed_trials: number
  // 0 when the branch has too few trials for a fit.
  n_fitted_trials: number
  // The branch's completed trials that satisfy the conditions.
  n_conditioned_trials: number
  // null without a GP: the branch has too few trials, or no parameter that varies. The estimate
  // of a branch without such a parameter is the mean of its trials' values.
  nu: number | null
  noise_sd: number | null
  log_marginal_likelihood: number | null
  // null when the branch has no fit, or no point that satisfies the conditions.
  optimum: {
    params: { name: string; value: string }[]
    quantiles: number[]
  } | null
  // The best of the branch's completed trials that satisfy the conditions, null when none does.
  best_trial: {
    number: number
    value: number
    quantiles: number[]
  } | null
  profiles: GpProfile[]
  // Whether the branch's optimum is the study's overall optimum: the best of the branches'.
  overall: boolean
  // Why the branch has no optimum.
  note: string | null
}

export type GpProfiles = {
  n_completed_trials: number
  // The completed trials that satisfy the conditions.
  n_conditioned_trials: number
  // The conditions that the optima and the profiles keep to.
  conditions: ParamCondition[]
  quantile_levels: number[]
  // The level whose best point of a branch is the branch's optimum.
  optimum_quantile: number
  branches: GpBranch[]
}
