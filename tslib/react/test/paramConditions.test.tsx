import * as Optuna from "@optuna/types"
import { describe, expect, test } from "vitest"
import { filterTrialsByParamConditions } from "../src/utils/paramConditions"

const floatDistribution: Optuna.Distribution = {
  type: "FloatDistribution",
  low: 0,
  high: 10,
  step: null,
  log: false,
}
const categoricalDistribution: Optuna.Distribution = {
  type: "CategoricalDistribution",
  choices: [
    { pytype: "<class 'str'>", value: "foo" },
    { pytype: "<class 'str'>", value: "bar" },
  ],
}

const trial = (
  number: number,
  x: number | null,
  kind: "foo" | "bar"
): Optuna.Trial => ({
  trial_id: number,
  study_id: 1,
  number: number,
  state: "Complete",
  values: [number],
  intermediate_values: [],
  user_attrs: [],
  constraints: [],
  params: [
    ...(x === null
      ? []
      : [
          {
            name: "x",
            param_internal_value: x,
            param_external_value: String(x),
            param_external_type: "float",
            distribution: floatDistribution,
          },
        ]),
    {
      name: "kind",
      param_internal_value: kind === "foo" ? 0 : 1,
      param_external_value: kind,
      param_external_type: "str",
      distribution: categoricalDistribution,
    },
  ],
})

describe("filterTrialsByParamConditions", () => {
  const trials = [
    trial(0, 1, "foo"),
    trial(1, 2, "bar"),
    trial(2, 3, "foo"),
    trial(3, null, "bar"),
  ]
  const numbers = (kept: Optuna.Trial[]) => kept.map((t) => t.number)

  test("no conditions keep every trial", () => {
    expect(filterTrialsByParamConditions(trials, [])).toBe(trials)
  })

  test("a range includes its bounds", () => {
    const kept = filterTrialsByParamConditions(trials, [
      { kind: "range", name: "x", low: 2, high: 3 },
    ])
    expect(numbers(kept)).toEqual([1, 2])
  })

  test("a bound that is null is open", () => {
    expect(
      numbers(
        filterTrialsByParamConditions(trials, [
          { kind: "range", name: "x", low: null, high: 2 },
        ])
      )
    ).toEqual([0, 1])
    expect(
      numbers(
        filterTrialsByParamConditions(trials, [
          { kind: "range", name: "x", low: 2, high: null },
        ])
      )
    ).toEqual([1, 2])
  })

  test("a trial that did not sample the parameter is dropped", () => {
    const kept = filterTrialsByParamConditions(trials, [
      { kind: "range", name: "x", low: null, high: null },
    ])
    expect(numbers(kept)).toEqual([0, 1, 2])
  })

  test("choices keep the trials with one of the values", () => {
    expect(
      numbers(
        filterTrialsByParamConditions(trials, [
          { kind: "choices", name: "kind", values: ["bar"] },
        ])
      )
    ).toEqual([1, 3])
    expect(
      filterTrialsByParamConditions(trials, [
        { kind: "choices", name: "kind", values: [] },
      ])
    ).toEqual([])
  })

  test("a trial satisfies all the conditions", () => {
    const kept = filterTrialsByParamConditions(trials, [
      { kind: "range", name: "x", low: 2, high: null },
      { kind: "choices", name: "kind", values: ["foo"] },
    ])
    expect(numbers(kept)).toEqual([2])
  })
})
