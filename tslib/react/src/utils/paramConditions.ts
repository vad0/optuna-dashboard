import * as Optuna from "@optuna/types"

// The types are in @optuna/types, because the server takes the conditions too.
export type ParamRangeCondition = Optuna.ParamRangeCondition
export type ParamChoicesCondition = Optuna.ParamChoicesCondition
export type ParamCondition = Optuna.ParamCondition

const satisfies = (trial: Optuna.Trial, condition: ParamCondition): boolean => {
  const param = trial.params.find((p) => p.name === condition.name)
  if (param === undefined) {
    return false
  }
  if (condition.kind === "choices") {
    return condition.values.includes(param.param_external_value)
  }
  const value = param.param_internal_value
  return (
    (condition.low === null || condition.low <= value) &&
    (condition.high === null || value <= condition.high)
  )
}

export const filterTrialsByParamConditions = <T extends Optuna.Trial>(
  trials: T[],
  conditions: ParamCondition[]
): T[] => {
  if (conditions.length === 0) {
    return trials
  }
  return trials.filter((t) => conditions.every((c) => satisfies(t, c)))
}
