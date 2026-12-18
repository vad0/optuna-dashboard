import * as Optuna from "@optuna/types"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import * as plotly from "plotly.js-dist-min"
import { beforeEach, describe, expect, test, vi } from "vitest"
import { PlotSlice } from "../src/components/PlotSlice"

vi.mock("plotly.js-dist-min", () => ({
  react: vi.fn(() => Promise.resolve()),
}))

// The profiles of the "single-objective" study: x1 and x2 in [0, 10], x3 in {foo, bar}. Its trials
// all sample the same parameters, so it has one branch.
const branch: Optuna.GpBranch = {
  label: "",
  params: ["x1", "x2", "x3"],
  n_completed_trials: 100,
  n_fitted_trials: 100,
  n_conditioned_trials: 100,
  nu: 2.5,
  noise_sd: 0.1,
  log_marginal_likelihood: -10,
  optimum: {
    params: [
      { name: "x1", value: "2.5" },
      { name: "x2", value: "5" },
      { name: "x3", value: "bar" },
    ],
    quantiles: [-1, -0.5, 0, 0.5, 1],
  },
  best_trial: { number: 7, value: 0.3, quantiles: [0, 0.2, 0.4, 0.6, 0.8] },
  profiles: [
    {
      name: "x1",
      values: [0, 2.5, 5, 7.5, 10],
      labels: null,
      quantiles: [
        [3, -1, 5, 28, 60],
        [4, -0.5, 6, 29, 62],
        [5, 0, 7, 30, 64],
        [6, 0.5, 8, 31, 66],
        [7, 1, 9, 32, 68],
      ],
      optimum_value: 2.5,
    },
    {
      name: "x3",
      values: [0, 1],
      labels: ["foo", "bar"],
      quantiles: [
        [1, -1],
        [2, -0.5],
        [3, 0],
        [4, 0.5],
        [5, 1],
      ],
      optimum_value: 1,
    },
  ],
  overall: true,
  note: null,
}

const gpProfiles: Optuna.GpProfiles = {
  n_completed_trials: 100,
  n_conditioned_trials: 100,
  conditions: [],
  quantile_levels: [0.1, 0.25, 0.5, 0.75, 0.9],
  optimum_quantile: 0.5,
  branches: [branch],
}

// The profiles of the "single-objective-dynamic" study, which is maximized: the category "foo"
// samples x1 in [0, 10], and the category "bar" samples x2 in [-10, 0]. Each has a branch.
const foo: Optuna.GpBranch = {
  label: "category = foo",
  params: ["category", "x1"],
  n_completed_trials: 30,
  n_fitted_trials: 30,
  n_conditioned_trials: 30,
  nu: 2.5,
  noise_sd: 0.1,
  log_marginal_likelihood: -5,
  optimum: {
    params: [
      { name: "category", value: "foo" },
      { name: "x1", value: "10" },
    ],
    quantiles: [62, 63, 64, 65, 66],
  },
  best_trial: { number: 3, value: 60, quantiles: [58, 59, 60, 61, 62] },
  profiles: [
    {
      name: "category",
      values: [0],
      labels: ["foo"],
      quantiles: [[62], [63], [64], [65], [66]],
      optimum_value: 0,
    },
    {
      name: "x1",
      values: [0, 5, 10],
      labels: null,
      quantiles: [
        [2, 7, 62],
        [3, 8, 63],
        [4, 9, 64],
        [5, 10, 65],
        [6, 11, 66],
      ],
      optimum_value: 10,
    },
  ],
  overall: true,
  note: null,
}

const bar: Optuna.GpBranch = {
  label: "category = bar",
  params: ["category", "x2"],
  n_completed_trials: 20,
  n_fitted_trials: 20,
  n_conditioned_trials: 20,
  nu: 1.5,
  noise_sd: 0.2,
  log_marginal_likelihood: -7,
  optimum: {
    params: [
      { name: "category", value: "bar" },
      { name: "x2", value: "-5" },
    ],
    quantiles: [-2, -1, 0, 1, 2],
  },
  best_trial: { number: 9, value: -0.5, quantiles: [-3, -2, -1, 0, 1] },
  profiles: [
    {
      name: "category",
      values: [1],
      labels: ["bar"],
      quantiles: [[-2], [-1], [0], [1], [2]],
      optimum_value: 1,
    },
    {
      name: "x2",
      values: [-10, -5, 0],
      labels: null,
      quantiles: [
        [-27, -2, -27],
        [-26, -1, -26],
        [-25, 0, -25],
        [-24, 1, -24],
        [-23, 2, -23],
      ],
      optimum_value: -5,
    },
  ],
  overall: false,
  note: null,
}

const branched: Optuna.GpProfiles = {
  n_completed_trials: 50,
  n_conditioned_trials: 50,
  conditions: [],
  quantile_levels: [0.1, 0.25, 0.5, 0.75, 0.9],
  optimum_quantile: 0.5,
  branches: [foo, bar],
}

const BLUE = "rgb(31, 119, 180)"
const ORANGE = "rgb(244, 114, 48)"

type Trace = Record<string, unknown> & { name?: string }

const lastPlot = (): { traces: Trace[]; layout: Partial<plotly.Layout> } => {
  const calls = vi.mocked(plotly.react).mock.calls
  const [, traces, layout] = calls[calls.length - 1]
  return { traces: traces as Trace[], layout: layout as Partial<plotly.Layout> }
}

const names = (traces: Trace[]) =>
  traces.filter((t) => t.showlegend !== false).map((t) => t.name)

// The names of the legend's entries of a branch.
const namesOf = (traces: Trace[], label: string) =>
  names(traces.filter((t) => t.legendgroup === label))

const marker = (trace: Trace) =>
  trace.marker as {
    symbol?: string
    color?: unknown
    size?: number
    line?: { color?: string }
  }

const selectParam = async (name: string) => {
  await act(async () => {
    fireEvent.mouseDown(screen.getByRole("combobox"))
  })
  await act(async () => {
    fireEvent.click(
      within(screen.getByRole("listbox")).getByText(`Param ${name}`)
    )
  })
}

describe("PlotSlice with GP profiles", () => {
  const study = window.mockStudies.find((s) => s.name === "single-objective")
  if (study === undefined) {
    throw new Error("The single-objective study is not in the test assets")
  }

  beforeEach(() => {
    vi.mocked(plotly.react).mockClear()
  })

  test("draws only the trials without profiles", async () => {
    await act(async () => {
      render(<PlotSlice study={study} />)
    })
    const { traces, layout } = lastPlot()
    expect(traces.map((t) => t.name)).toEqual([
      "Infeasible Trial",
      "Feasible Trial",
    ])
    expect(layout.showlegend).toBe(false)
    expect((traces[1].marker as { colorscale: unknown }).colorscale).toBe(
      "Blues"
    )
  })

  test("draws the bands, the median and the optimum of a numeric parameter", async () => {
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={gpProfiles} />)
    })
    const { traces, layout } = lastPlot()
    expect(names(traces)).toEqual([
      "GP 10-90%",
      "GP 25-75%",
      "Feasible Trial",
      "GP median",
      "GP optimum 2.5",
    ])
    expect(layout.showlegend).toBe(true)
    // A study of one branch has nothing to group the legend by.
    expect(traces.every((t) => t.legendgroup === undefined)).toBe(true)
    expect(layout.legend?.traceorder).toBe("normal")

    const outer = traces.find((t) => t.name === "GP 10-90%") as Trace
    expect(outer.x).toEqual([0, 2.5, 5, 7.5, 10])
    expect(outer.y).toEqual(branch.profiles[0].quantiles[0])
    expect(outer.fill).toBe("tonexty")
    // The line that the band is filled up to is the upper quantile.
    expect(traces[traces.indexOf(outer) - 1].y).toEqual(
      branch.profiles[0].quantiles[4]
    )
    const median = traces.find((t) => t.name === "GP median") as Trace
    expect(median.y).toEqual(branch.profiles[0].quantiles[2])
    expect((median.line as { width: number }).width).toBe(2)
    const optimum = traces.find((t) => t.name === "GP optimum 2.5") as Trace
    expect(optimum.x).toEqual([2.5, 2.5])
    // The optimum is marked on the median, at the value the server gives for it.
    const mark = traces.find(
      (t) => t.name === "GP median at the GP optimum"
    ) as Trace
    expect(mark.x).toEqual([2.5])
    expect(mark.y).toEqual([0])
    expect(marker(mark).symbol).toBe("star")
    // The trials leave the blue to the GP.
    const trials = traces.find((t) => t.name === "Feasible Trial") as Trace
    expect((trials.marker as { colorscale: unknown }).colorscale).not.toBe(
      "Blues"
    )
  })

  test("draws the line of the quantile that the optimum is of", async () => {
    const cautious = { ...gpProfiles, optimum_quantile: 0.9 }
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={cautious} />)
    })
    const { traces } = lastPlot()
    expect(names(traces)).toEqual([
      "GP 10-90%",
      "GP 25-75%",
      "Feasible Trial",
      "GP median",
      "GP 90%",
      "GP optimum 2.5",
    ])
    const upper = traces.find((t) => t.name === "GP 90%") as Trace
    expect(upper.y).toEqual(branch.profiles[0].quantiles[4])
    expect((upper.line as { width: number }).width).toBe(2)
    // The median gives the thick line up to the quantile of the optimum.
    const median = traces.find((t) => t.name === "GP median") as Trace
    expect((median.line as { width: number }).width).toBe(1)
    const mark = traces.find(
      (t) => t.name === "GP 90% at the GP optimum"
    ) as Trace
    expect(mark.x).toEqual([2.5])
    expect(mark.y).toEqual([1])
  })

  test("marks the optimum on the median for a quantile that is not drawn", async () => {
    const unknown = { ...gpProfiles, optimum_quantile: 0.95 }
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={unknown} />)
    })
    const { traces } = lastPlot()
    expect(names(traces)).toEqual([
      "GP 10-90%",
      "GP 25-75%",
      "Feasible Trial",
      "GP median",
      "GP optimum 2.5",
    ])
    expect(
      traces.find((t) => t.name === "GP median at the GP optimum")
    ).toBeDefined()
  })

  test("draws the profile when no trial is kept", async () => {
    await act(async () => {
      render(
        <PlotSlice study={{ ...study, trials: [] }} gpProfiles={gpProfiles} />
      )
    })
    expect(names(lastPlot().traces)).toContain("GP median")
  })

  test("draws a box per category of a categorical parameter", async () => {
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={gpProfiles} />)
    })
    await act(async () => {
      fireEvent.mouseDown(screen.getByRole("combobox"))
    })
    await act(async () => {
      fireEvent.click(within(screen.getByRole("listbox")).getByText("Param x3"))
    })
    const { traces, layout } = lastPlot()
    expect(names(traces)).toEqual([
      "GP 10/25/50/75/90%",
      "Feasible Trial",
      "GP optimum bar",
    ])
    const box = traces[0]
    expect(box.type).toBe("box")
    // The boxes stand where the trials of their categories are.
    const xaxis = layout.xaxis as { tickvals: number[]; ticktext: string[] }
    const position = (label: string) =>
      xaxis.tickvals[xaxis.ticktext.indexOf(label)]
    expect(box.x).toEqual([position("foo"), position("bar")])
    expect(box.median).toEqual([3, 0])
    expect(box.lowerfence).toEqual([1, -1])
    expect(box.upperfence).toEqual([5, 1])
    const optimum = traces.find((t) => t.name === "GP optimum bar") as Trace
    expect(optimum.x).toEqual([position("bar")])
    expect(optimum.y).toEqual([0])
  })

  test("marks a category's optimum on the quantile that it is of", async () => {
    const cautious = { ...gpProfiles, optimum_quantile: 0.9 }
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={cautious} />)
    })
    await act(async () => {
      fireEvent.mouseDown(screen.getByRole("combobox"))
    })
    await act(async () => {
      fireEvent.click(within(screen.getByRole("listbox")).getByText("Param x3"))
    })
    const { traces } = lastPlot()
    const optimum = traces.find((t) => t.name === "GP optimum bar") as Trace
    // The upper fence of the box of "bar".
    expect(optimum.y).toEqual([1])
  })

  test("does not draw the profile on a multi-objective study", async () => {
    const multiObjective = {
      ...study,
      directions: [...study.directions, ...study.directions],
    }
    await act(async () => {
      render(<PlotSlice study={multiObjective} gpProfiles={gpProfiles} />)
    })
    expect(names(lastPlot().traces)).not.toContain("GP median")
  })
})

describe("PlotSlice with the GP profiles of several branches", () => {
  const study = window.mockStudies.find(
    (s) => s.name === "single-objective-dynamic"
  )
  if (study === undefined) {
    throw new Error("The single-objective-dynamic study is not in the assets")
  }
  // The trials that took the choice of the category at the place: "foo" is 0, and "bar" is 1.
  const numberOf = (choice: number) =>
    study.trials.filter((t) =>
      t.params.some(
        (p) => p.name === "category" && p.param_internal_value === choice
      )
    ).length

  beforeEach(() => {
    vi.mocked(plotly.react).mockClear()
  })

  test("draws each branch in its colour, with the trials that are its own", async () => {
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={branched} />)
    })
    await selectParam("category")
    const { traces, layout } = lastPlot()
    // The legend lists the traces of a branch under the branch's label.
    expect(layout.legend?.traceorder).toBe("grouped")
    expect(namesOf(traces, "category = foo")).toEqual([
      "GP 10/25/50/75/90%",
      "Feasible Trial",
      "Overall GP optimum foo",
    ])
    expect(namesOf(traces, "category = bar")).toEqual([
      "GP 10/25/50/75/90%",
      "Feasible Trial",
      "GP optimum bar",
    ])
    const grouped = traces.filter((t) => t.legendgroup !== undefined)
    expect(
      grouped.every(
        (t) => (t.legendgrouptitle as { text: string }).text === t.legendgroup
      )
    ).toBe(true)

    const xaxis = layout.xaxis as { tickvals: number[]; ticktext: string[] }
    const position = (label: string) =>
      xaxis.tickvals[xaxis.ticktext.indexOf(label)]
    // A branch has a box at its own category: the boxes are not side by side.
    const boxes = traces.filter((t) => t.type === "box")
    expect(boxes.map((t) => t.x)).toEqual([
      [position("foo")],
      [position("bar")],
    ])
    expect(boxes.map((t) => t.width)).toEqual([undefined, undefined])
    expect(boxes.map((t) => (t.line as { color: string }).color)).toEqual([
      BLUE,
      ORANGE,
    ])
    expect(boxes.map((t) => t.median)).toEqual([[64], [0]])

    // The trials of a branch have its marker, outlined in its colour.
    const trials = traces.filter((t) => t.name === "Feasible Trial")
    expect(trials).toHaveLength(2)
    const of = (label: string) =>
      trials.find((t) => t.legendgroup === label) as Trace
    expect((of("category = foo").x as number[]).length).toBe(numberOf(0))
    expect((of("category = bar").x as number[]).length).toBe(numberOf(1))
    expect(marker(of("category = foo")).symbol).toBe("circle")
    expect(marker(of("category = foo")).line?.color).toBe(BLUE)
    expect(marker(of("category = bar")).symbol).toBe("square")
    expect(marker(of("category = bar")).line?.color).toBe(ORANGE)
    // The trial numbers of all the branches are on one colour scale, shown once.
    const numbers = study.trials.map((t) => t.number)
    for (const t of trials) {
      const m = t.marker as { cmin: number; cmax: number }
      expect([m.cmin, m.cmax]).toEqual([
        Math.min(...numbers),
        Math.max(...numbers),
      ])
    }
    expect(
      trials.filter((t) => (t.marker as { showscale: boolean }).showscale)
    ).toHaveLength(1)

    // The overall optimum is a filled star, the optimum of another branch an open one.
    const overall = traces.find(
      (t) => t.name === "Overall GP optimum foo"
    ) as Trace
    expect(overall.x).toEqual([position("foo")])
    expect(overall.y).toEqual([64])
    expect(marker(overall).symbol).toBe("star")
    expect(marker(overall).color).toBe(BLUE)
    const other = traces.find((t) => t.name === "GP optimum bar") as Trace
    expect(other.x).toEqual([position("bar")])
    expect(other.y).toEqual([0])
    expect(marker(other).symbol).toBe("star-open")
    expect(marker(other).color).toBe(ORANGE)
    expect(marker(overall).size).toBeGreaterThan(marker(other).size as number)
  })

  test("draws a parameter of the overall optimum's branch", async () => {
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={branched} />)
    })
    await selectParam("x1")
    const { traces } = lastPlot()
    // Only the branch that samples the parameter is on the plot.
    expect(names(traces)).toEqual([
      "GP 10-90%",
      "GP 25-75%",
      "Feasible Trial",
      "GP median",
      "Overall GP optimum 10",
    ])
    expect(
      traces
        .filter((t) => t.name !== "Infeasible Trial")
        .every((t) => t.legendgroup === "category = foo")
    ).toBe(true)
    const median = traces.find((t) => t.name === "GP median") as Trace
    expect((median.line as { color: string }).color).toBe(BLUE)
    // The star stands for the optimum in the legend; the dashed line at it is in the branch's
    // colour.
    const [line, star] = traces.filter(
      (t) => t.name === "Overall GP optimum 10"
    )
    expect(line.x).toEqual([10, 10])
    expect(line.showlegend).toBe(false)
    expect((line.line as { color: string }).color).toBe(BLUE)
    expect(star.x).toEqual([10])
    expect(star.y).toEqual([64])
    expect(marker(star).symbol).toBe("star")
  })

  test("shows the level of the overall optimum on a parameter that its branch lacks", async () => {
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={branched} />)
    })
    await selectParam("x2")
    const { traces } = lastPlot()
    expect(namesOf(traces, "category = bar")).toEqual([
      "GP 10-90%",
      "GP 25-75%",
      "Feasible Trial",
      "GP median",
      "GP optimum -5",
    ])
    const median = traces.find((t) => t.name === "GP median") as Trace
    expect((median.line as { color: string }).color).toBe(ORANGE)
    const star = traces.find(
      (t) => t.name === "GP optimum -5" && t.mode === "markers"
    ) as Trace
    expect(star.y).toEqual([0])
    expect(marker(star).symbol).toBe("star-open")

    // The overall optimum has no place along x2: a line across the plot shows its level, in the
    // colour of its branch.
    expect(namesOf(traces, "category = foo")).toEqual(["Overall GP optimum 64"])
    const level = traces.find(
      (t) => t.name === "Overall GP optimum 64"
    ) as Trace
    expect(level.y).toEqual([64, 64])
    expect((level.line as { color: string; dash: string }).color).toBe(BLUE)
    expect((level.line as { color: string; dash: string }).dash).toBe("dot")
    const xs = level.x as number[]
    expect(xs[0]).toBeLessThanOrEqual(-10)
    expect(xs[1]).toBeGreaterThanOrEqual(0)
    // The dashed line at the branch's optimum reaches up to it.
    const dashed = traces.find(
      (t) => t.name === "GP optimum -5" && t.mode === "lines"
    ) as Trace
    expect((dashed.y as number[])[1]).toBe(64)
  })

  test("shows the level of the quantile that the optima are of", async () => {
    const cautious = { ...branched, optimum_quantile: 0.1 }
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={cautious} />)
    })
    await selectParam("x2")
    const { traces } = lastPlot()
    expect(namesOf(traces, "category = foo")).toEqual(["Overall GP optimum 62"])
    expect(namesOf(traces, "category = bar")).toContain("GP 10%")
  })

  test("draws the trials of a branch that has no optimum", async () => {
    // Under the condition category = bar, the branch of "foo" is left out.
    const conditioned: Optuna.GpProfiles = {
      ...branched,
      n_conditioned_trials: 20,
      branches: [
        {
          ...foo,
          n_conditioned_trials: 0,
          optimum: null,
          best_trial: null,
          profiles: [],
          overall: false,
          note: "Its trials have category = foo.",
        },
        { ...bar, overall: true },
      ],
    }
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={conditioned} />)
    })
    await selectParam("category")
    const withBoth = lastPlot().traces
    // The branch that has an optimum keeps its place in the palette.
    expect(namesOf(withBoth, "category = bar")).toEqual([
      "GP 10/25/50/75/90%",
      "Feasible Trial",
      "Overall GP optimum bar",
    ])
    expect(namesOf(withBoth, "category = foo")).toEqual(["Feasible Trial"])
    const star = withBoth.find(
      (t) => t.name === "Overall GP optimum bar"
    ) as Trace
    expect(marker(star).color).toBe(ORANGE)

    // A parameter that no branch has a profile of is drawn as without the GP.
    await selectParam("x1")
    const { traces, layout } = lastPlot()
    expect(traces.map((t) => t.name)).toEqual([
      "Infeasible Trial",
      "Feasible Trial",
    ])
    expect(layout.showlegend).toBe(false)
  })

  test("stands the boxes of the branches that share a category side by side", async () => {
    // Both branches take both categories: each has a box at each.
    const shared = (b: Optuna.GpBranch, shift: number): Optuna.GpBranch => ({
      ...b,
      profiles: [
        {
          name: "category",
          values: [0, 1],
          labels: ["foo", "bar"],
          quantiles: [1, 2, 3, 4, 5].map((q) => [q + shift, q + shift + 10]),
          optimum_value: 1,
        },
      ],
    })
    const overlapping = {
      ...branched,
      branches: [shared(foo, 0), shared(bar, 100)],
    }
    await act(async () => {
      render(<PlotSlice study={study} gpProfiles={overlapping} />)
    })
    await selectParam("category")
    const { traces, layout } = lastPlot()
    const xaxis = layout.xaxis as { tickvals: number[]; ticktext: string[] }
    const position = (label: string) =>
      xaxis.tickvals[xaxis.ticktext.indexOf(label)]
    const [first, second] = traces.filter((t) => t.type === "box")
    const [left, right] = [first.x as number[], second.x as number[]]
    // The boxes of a category are on each side of its place, and do not overlap.
    expect(left[0]).toBeLessThan(position("foo"))
    expect(right[0]).toBeGreaterThan(position("foo"))
    expect(right[0] - left[0]).toBeGreaterThanOrEqual(first.width as number)
    expect((left[0] + right[0]) / 2).toBeCloseTo(position("foo"))
    // The trials and the star of a branch stand over its boxes.
    const trials = traces.filter((t) => t.name === "Feasible Trial")
    const of = (label: string) =>
      trials.find((t) => t.legendgroup === label) as Trace
    expect(new Set(of("category = foo").x as number[])).toEqual(
      new Set([left[0]])
    )
    expect(new Set(of("category = bar").x as number[])).toEqual(
      new Set([right[1]])
    )
    const star = traces.find(
      (t) => t.name === "Overall GP optimum bar"
    ) as Trace
    expect(star.x).toEqual([left[1]])
  })
})
